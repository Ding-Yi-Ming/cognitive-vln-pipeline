import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import TransformerConv
from .data import KINDS, RELATIONS, DISCRETE, FIELDS, EDGE_FIELDS
from .directory import RegionContentEncoder, RegionToLocalFusion
from .facts import FactHead
from .passage import PassageEncoder
from .spatial import write_positions
from .inventory import Inventory, ContentReadout
from .memory import IndexedMapMemory
from .views import check


def layers(cfg, name):
    return nn.ModuleList(
        Block(
            cfg["hidden_dim"],
            cfg["heads"],
            cfg["edge_dim"],
            cfg["dropout"],
            cfg["ffn_dim"],
        )
        for _ in range(cfg[name])
    )


class Block(nn.Module):
    def __init__(self, D, HEADS, EDGE_DIM, DROPOUT, ffn_dim):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.attention = TransformerConv(
            D,
            D // HEADS,
            heads=HEADS,
            edge_dim=EDGE_DIM,
            dropout=DROPOUT,
            root_weight=False,
        )
        # TransformerConv allocates this projection even with root_weight=False.
        # The block supplies its own residual, so it never trains PyG's skip.
        self.attention.lin_skip.requires_grad_(False)
        self.project = nn.Sequential(nn.Linear(D, D, bias=False), nn.Dropout(DROPOUT))
        self.ffn = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, ffn_dim),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(ffn_dim, D),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x, edge, attr):
        if edge is not None:
            x = x + self.project(self.attention(self.norm(x), edge, attr))
        return x + self.ffn(x)


def region_features(regions, pairs):
    a, b = regions[pairs[0]], regions[pairs[1]]
    return torch.cat([a + b, (a - b).abs(), a * b], 1)


def pair_head(d):
    return nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 5))


class NodeFeatureEncoder(nn.Module):
    def __init__(self, schema, dim, d):
        super().__init__()
        self.kind = nn.Embedding(len(KINDS), d)
        self.properties = nn.Embedding(len(schema["attrs"]) + 2, 32)
        self.attribute = nn.Linear(32 * len(DISCRETE), d)
        self.numeric = nn.Sequential(
            nn.Linear(2 * len(FIELDS), d), nn.GELU(), nn.Linear(d, d)
        )
        self.projection = nn.Sequential(nn.Linear(dim, d), nn.LayerNorm(d))
        self.fuse = nn.Sequential(
            nn.LayerNorm(4 * d), nn.Linear(4 * d, d), nn.LayerNorm(d)
        )

    def forward(self, v):
        return self.fuse(
            torch.cat(
                [
                    self.kind(v.kind),
                    self.numeric(torch.cat([v.numeric, v.numeric_valid.float()], 1)),
                    self.attribute(self.properties(v.categorical).flatten(1)),
                    self.projection(v.text),
                ],
                1,
            )
        )


class LocalGraphEncoder(nn.Module):
    def __init__(self, cfg, name="local_layers"):
        super().__init__()
        self.blocks = layers(cfg, name)

    def forward(self, h, e, a):
        for block in self.blocks:
            h = (
                checkpoint(block, h, e, a, use_reentrant=False)
                if self.training and e.size(1) > 24000
                else block(h, e, a)
            )
        return h


class RegionTopologyEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = layers(cfg, "region_layers")

    def forward(self, c, h, v, attr, routes):
        rows = routes.region_rows
        if not len(rows):
            return c.clone()
        high = torch.cat([rows, (v.kind == KINDS.index("portal")).nonzero().flatten()])
        lookup = torch.full_like(v.kind, -1)
        lookup[high] = torch.arange(len(high), device=h.device)
        select = routes.topology_message_index
        edge = lookup[v.edge_index[:, select]]
        x = torch.cat([c, h[high[len(rows) :]]])
        for block in self.blocks:
            x = block(x, edge, attr[select])
        return x[: len(rows)]


class DecisionEncoder(nn.Module):
    """Pass messages along published anchor paths. Keep all other geometry intact."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg["hidden_dim"]
        self.role = nn.Linear(2, d, bias=False)
        self.edge = nn.Linear(6, cfg["edge_dim"])
        self.layers = layers({**cfg, **cfg["region_content"]}, "decision_layers")
        self.gate = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1), nn.Sigmoid())

    def forward(self, h, v):
        rows = v.decision_flags.any(1).nonzero().flatten()
        if not len(rows):
            return h
        remap = torch.full_like(v.kind, -1)
        remap[rows] = torch.arange(len(rows), device=h.device)
        edges = remap[v.decision_edges]
        features = self.edge(v.decision_features)
        state = h[rows] + self.role(v.decision_flags[rows].float())
        for layer in self.layers:
            state = layer(state, edges, features)
        updated = h[rows] + self.gate(h[rows]) * (state - h[rows])
        return h.index_copy(0, rows, updated.to(h.dtype))


class IndexedMapEncoder(nn.Module):
    def __init__(self, schema, dim, cfg):
        super().__init__()
        d, m, e = cfg["hidden_dim"], cfg["memory_dim"], cfg["edge_dim"]
        self.node_features = NodeFeatureEncoder(schema, dim, d)
        self.relation = nn.Embedding(2 * len(RELATIONS), e)
        self.edge = nn.Linear(2 * len(EDGE_FIELDS), e)
        self.local_encoder = LocalGraphEncoder(cfg)
        self.decision_encoder = DecisionEncoder(cfg)
        self.region_content_encoder = RegionContentEncoder(d)
        self.inventory = Inventory(schema, dim, cfg)
        self.region_topology_encoder = RegionTopologyEncoder(cfg)
        self.region_to_local = RegionToLocalFusion(d)
        self.local_refine = LocalGraphEncoder(cfg, "local_refine_layers")

        def project():
            return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, m), nn.LayerNorm(m))

        self.local_output, self.content_output, self.topology_output = (
            project(),
            project(),
            project(),
        )
        self.passage = PassageEncoder(d, cfg["region_topology"], cfg["dropout"])
        self.content_mix = nn.Linear(m, m, bias=False)
        self.ridge = cfg["region_content"]["ridge"]
        # Reduce interference at initialization only. No dimensions reserved
        # for counts, geometry or context, and all projections are trainable.
        with torch.no_grad():
            basis = self.inventory.semantic
            self.content_mix.weight.copy_(torch.eye(m) - basis.T @ basis)

    def batch(self, items):
        return [self(v, i) for v, i in items]

    def forward(self, visible_view, index):
        v = visible_view
        routes = check(v, index)
        rows = routes.region_rows
        h0 = self.node_features(v)
        attr = self.relation(v.edge_relation) + self.edge(v.edge_features)
        mask = routes.local_message_index
        e, a = v.edge_index[:, mask], attr[mask]
        h = self.local_encoder(h0, e, a)
        h = self.decision_encoder(h, v)
        evidence, semantic, spatial = self.inventory(v, index, h)
        c, valid = self.region_content_encoder(
            h, h0[rows], v.kind, index, v.decision_flags
        )
        c = c + evidence
        t = self.region_topology_encoder(c, h, v, attr, routes)
        t = self.passage(t, index)
        u = self.region_to_local(h, c, t, index)
        local = self.local_output(self.local_refine(u, e, a)).float()
        context = self.content_output(c).float()
        with torch.autocast(c.device.type, enabled=False):
            base = self.content_mix(0.45 * context) + 3 * semantic
            c = write_positions(base, self.content_mix, *spatial, self.ridge)
        return IndexedMapMemory(
            local.index_copy(0, rows, c),
            c,
            self.topology_output(t).float(),
            rows,
            valid,
        )


class DiagnosticHeads(nn.Module):
    """Decoders see only final memory and requested pair indices / relation queries.

    A query relation in link_score asks 'does this relation exist?'; it is not
    evidence of its existence. The rel-classification head gets no relation ID.
    """

    def __init__(self, schema, dim, cfg):
        super().__init__()
        D = cfg["memory_dim"]
        self.numeric = nn.Linear(D, len(FIELDS) * 2)
        self.contents = ContentReadout(D, len(schema["object_labels"]))
        self.category = nn.Linear(D, len(schema["labels"]))
        self.node_type = nn.Linear(D, len(KINDS))
        self.attribute_decoder = nn.ModuleList(
            nn.Linear(D, len(schema["attrs"]) + 2) for _ in DISCRETE
        )
        self.semantic_hidden = nn.Sequential(
            nn.Linear(D, D), nn.GELU(), nn.LayerNorm(D)
        )
        self.pair = nn.Sequential(
            nn.Linear(2 * D, 2 * D), nn.GELU(), nn.Linear(2 * D, len(RELATIONS) + 4)
        )
        self.link_relation = nn.Embedding(len(RELATIONS), 64)
        self.link = nn.Sequential(nn.Linear(2 * D + 64, D), nn.GELU(), nn.Linear(D, 1))
        # Input and output text adapters necessarily differ in parameter count.
        # Do not let that alter initialization of the common modules.
        with torch.random.fork_rng(devices=[]):
            self.semantic_output = nn.Linear(D, dim)

        self.region_pair = pair_head(D)
        self.fact_head = FactHead(D, schema)

    def facts(self, content, questions):
        _, estimate = self.contents(content)
        return self.fact_head(content, questions, estimate)

    def hierarchical(self, memory, pairs):
        return self.contents(memory.region_content), self.region_pair(
            region_features(memory.region_topology, pairs)
        ).float()

    def predict(self, z, endpoints):
        source, target = endpoints
        pair = self.pair(torch.cat((z[source], z[target]), 1)).float()
        x, valid = self.numeric(z).float().chunk(2, 1)
        semantic = self.semantic_output(self.semantic_hidden(z)).float()
        return dict(
            x=x,
            valid=valid,
            category=self.category(z).float(),
            kind=self.node_type(z).float(),
            categorical=[head(z).float() for head in self.attribute_decoder],
            semantic=F.normalize(semantic, dim=1),
            rel=pair[:, :-4],
            relative=pair[:, -4:],
        )

    def link_score(self, z, pairs, relation):
        source, target = pairs
        with torch.autocast(z.device.type, enabled=False):
            z = z.float()
            features = torch.cat(
                (z[source], z[target], self.link_relation(relation)), 1
            )
            return self.link(features).flatten()
