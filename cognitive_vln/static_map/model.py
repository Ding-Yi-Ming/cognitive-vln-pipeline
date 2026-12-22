import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import TransformerConv
from .data import KINDS, RELATIONS, DISCRETE, FIELDS, EDGE_FIELDS
from .directory import RegionContentEncoder, RegionToLocalFusion
from .facts import FactHead
from .inventory import Inventory, ContentReadout, KEY_WIDTH, codebook, layout
from .spatial import (
    SpatialSketch,
    approach_capacity,
    approach_positions,
    NUMERIC,
    correlations,
)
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


def residual_widths(cfg, free):
    # Small synthetic maps can have too little memory for spatial channels.
    cap = cfg["spatial_residual"]
    memory = cfg["memory_dim"]
    if free <= NUMERIC or memory <= NUMERIC + KEY_WIDTH + 16:
        return 0, 0
    local = min(cap["neighbor_width"], memory - NUMERIC - KEY_WIDTH - 16)
    return local, min(cap["diffusion_width"], local, (memory - 8) // 4)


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

        width, self.diffusion_width = residual_widths(cfg, self.inventory.free)
        self.approach_slots = approach_capacity(self.inventory.free)
        numeric = NUMERIC if width else 0
        self.sketch = SpatialSketch(schema, width) if width else None

        def project(size):
            return nn.Sequential(
                nn.LayerNorm(d), nn.Linear(d, size), nn.LayerNorm(size)
            )

        self.local_output = project(m - (numeric + KEY_WIDTH + width if width else 0))
        reserved = 2 * self.approach_slots + 1 if self.approach_slots else 0
        self.content_output = project(self.inventory.free - numeric - reserved)
        self.topology_output = project(m - 4 * self.diffusion_width)

    def spatial_memory(self, v, index, h, local, content, topology):
        rows = index["region_rows"]
        numeric = v.numeric.float().asinh()
        objects = torch.where(v.kind == KINDS.index("object"))[0]
        codes = local.new_zeros(len(h), KEY_WIDTH)
        codes[objects] = (
            self.inventory.probabilities(v.text[objects], h[objects])
            @ self.inventory.keys
        )
        local = torch.cat([numeric, codes, self.sketch.neighborhood(v), local], 1)
        fields = [numeric[rows], content]
        if self.approach_slots:
            fields.append(approach_positions(v, index, self.approach_slots))
        content = torch.cat(fields, 1)
        topology = torch.cat(
            [self.sketch.diffusion(v, rows, self.diffusion_width), topology], 1
        )
        return local, content, topology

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
        evidence, count, positions = self.inventory(v, index, h)
        c, valid = self.region_content_encoder(
            h, h0[rows], v.kind, index, v.decision_flags
        )
        c = c + evidence
        t = self.region_topology_encoder(c, h, v, attr, routes)
        u = self.region_to_local(h, c, t, index)
        local = self.local_output(self.local_refine(u, e, a)).float()
        c = self.content_output(c).float()
        t = self.topology_output(t).float()
        if self.sketch is not None:
            with torch.autocast(h.device.type, enabled=False):
                local, c, t = self.spatial_memory(v, index, h, local, c, t)
        c = torch.cat([c, count * 3, positions], 1)
        return IndexedMapMemory(
            local.index_copy(0, rows, c),
            c,
            t,
            rows,
            valid,
        )


class NumericReadout(nn.Module):
    """Use the same coordinate decoder on local rows and region contents."""

    def __init__(self, dim, residual):
        super().__init__()
        self.readout = nn.Linear(dim, 2 * NUMERIC)
        self.residual = residual

    def forward(self, z):
        value, valid = self.readout(z).float().chunk(2, 1)
        if self.residual:
            value = z[:, :NUMERIC].float().clamp(-8, 8).sinh() + 0.01 * value
        return torch.cat([value, valid], 1)


class DiagnosticHeads(nn.Module):
    """Decoders see only final memory and requested pair indices / relation queries.

    A query relation in link_score asks 'does this relation exist?'; it is not
    evidence of its existence. The rel-classification head gets no relation ID.
    """

    def __init__(self, schema, dim, cfg):
        super().__init__()
        D = cfg["memory_dim"]
        free, _ = layout(
            D, len(schema["object_labels"]), cfg["region_content"]["spatial_slots"]
        )
        width, self.diffusion_width = residual_widths(cfg, free)
        self.numeric = NumericReadout(D, bool(width))
        self.contents = ContentReadout(
            D, len(schema["object_labels"]), cfg["region_content"]["spatial_slots"]
        )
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

        self.sketch = SpatialSketch(schema, width) if width else None
        if width:
            self.register_buffer("relative_mean", torch.tensor(schema["e"]["mean"][:4]))
            self.register_buffer("relative_std", torch.tensor(schema["e"]["std"][:4]))
            self.register_buffer("class_keys", codebook(len(schema["object_labels"])))
            self.register_buffer(
                "class_rows", torch.tensor(schema["object_to_label"], dtype=torch.long)
            )
            self.affinity_scale = nn.Parameter(torch.full((len(RELATIONS),), 16.0))
            self.diffusion_readout = nn.Sequential(
                nn.Linear(16, 128), nn.GELU(), nn.Linear(128, 5)
            )
        self.region_pair = pair_head(D - 4 * self.diffusion_width)
        self.facts = FactHead(D, schema, cfg["region_content"]["spatial_slots"])

    def hierarchical(self, memory, pairs):
        t = memory.region_topology
        if self.sketch is not None:
            with torch.autocast(t.device.type, enabled=False):
                features = correlations(t.float(), pairs, self.diffusion_width)
                extra = self.diffusion_readout(features * 8)
            t = t[:, 4 * self.diffusion_width :]
            logits = extra + 0.1 * self.region_pair(region_features(t, pairs)).float()
        else:
            logits = self.region_pair(region_features(t, pairs)).float()
        return self.contents(memory.region_content), logits

    def predict(self, z, endpoints):
        source, target = endpoints
        pair = self.pair(torch.cat((z[source], z[target]), 1)).float()
        x, valid = self.numeric(z).float().chunk(2, 1)
        semantic = self.semantic_output(self.semantic_hidden(z)).float()
        categories = self.category(z).float()
        relative = pair[:, -4:]
        if self.sketch is not None:
            with torch.autocast(z.device.type, enabled=False):
                raw = z[:, :NUMERIC].float().clamp(-8, 8).sinh()
                delta = (raw[target, :3] - raw[source, :3]) * self.sketch.scale
                geom = torch.cat([delta, delta.norm(dim=1, keepdim=True)], 1)
                relative = (
                    geom - self.relative_mean
                ) / self.relative_std + 0.01 * relative
                key = z[:, NUMERIC : NUMERIC + KEY_WIDTH].float()
                agreement = 2 * key @ self.class_keys.T - key.square().sum(
                    1, keepdim=True
                )
                boost = 12 * (2 * agreement - 1).relu()
                categories = categories.index_add(1, self.class_rows, boost)
        return dict(
            x=x,
            valid=valid,
            category=categories,
            kind=self.node_type(z).float(),
            categorical=[head(z).float() for head in self.attribute_decoder],
            semantic=F.normalize(semantic, dim=1),
            rel=pair[:, :-4],
            relative=relative,
        )

    def link_score(self, z, pairs, relation):
        source, target = pairs
        with torch.autocast(z.device.type, enabled=False):
            z = z.float()
            features = torch.cat(
                (z[source], z[target], self.link_relation(relation)), 1
            )
            score = self.link(features).flatten()
            if self.sketch is not None:
                evidence = self.sketch.similarity(
                    z, pairs, relation, NUMERIC + KEY_WIDTH
                )
                score = score + self.affinity_scale[relation] * evidence
            return score
