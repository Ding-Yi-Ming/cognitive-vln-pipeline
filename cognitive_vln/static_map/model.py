import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import TransformerConv
from .data import KINDS, RELATIONS, DISCRETE, FIELDS, EDGE_FIELDS
from .directory import member_flags
from .spatial import GlobalBlock, RotaryXYZ
from .facts import FactHead
from .inventory import Inventory, ContentReadout
from .memory import IndexedMapMemory
from .views import check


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


class JointBlock(nn.Module):
    """Graph edges and unrestricted attention update one shared node sequence."""

    def __init__(self, cfg):
        super().__init__()
        self.graph = Block(
            cfg["hidden_dim"],
            cfg["heads"],
            cfg["edge_dim"],
            cfg["dropout"],
            cfg["ffn_dim"],
        )
        self.full = GlobalBlock(cfg)

    def forward(self, x, edges, attr, position):
        return self.full(self.graph(x, edges, attr), position)


class IndexedMapEncoder(nn.Module):
    def __init__(self, schema, dim, cfg):
        super().__init__()
        d, m, e = cfg["hidden_dim"], cfg["memory_dim"], cfg["edge_dim"]
        self.node_features = NodeFeatureEncoder(schema, dim, d)
        self.inventory = Inventory(schema, dim, cfg)
        self.role = nn.Linear(2, d, bias=False)
        self.relation = nn.Embedding(2 * len(RELATIONS), e)
        self.edge = nn.Linear(2 * len(EDGE_FIELDS), e)
        self.decision_edge = nn.Linear(6, e)
        self.position = RotaryXYZ(d // cfg["heads"])
        self.blocks = nn.ModuleList(
            JointBlock(cfg) for _ in range(cfg["graph_global_pairs"])
        )
        self.output = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, m), nn.LayerNorm(m))

    def batch(self, items):
        return [self(v, i) for v, i in items]

    def forward(self, visible_view, index):
        v = visible_view
        check(v, index)
        h = self.inventory(v, self.node_features(v))
        h = h + self.role(v.decision_flags.float())
        # Published decision paths exchange messages only. The navigation graph
        # still comes from the original physical edges in the exported index.
        edges = torch.cat([v.edge_index, v.decision_edges], 1)
        ordinary = self.relation(v.edge_relation) + self.edge(v.edge_features)
        attr = torch.cat([ordinary, self.decision_edge(v.decision_features)], 0)
        position = self.position(v.coordinates, v.numeric_valid[:, :3])
        for block in self.blocks:
            if self.training and (len(h) > 2048 or edges.size(1) > 24000):
                h = checkpoint(block, h, edges, attr, position, use_reentrant=False)
            else:
                h = block(h, edges, attr, position)
        return IndexedMapMemory(
            self.output(h).float(), index["region_rows"], member_flags(v.kind, index)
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
        self.facts = FactHead(D, schema)

    def hierarchical(self, memory, pairs):
        rooms = memory.region_content
        return self.contents(rooms), self.region_pair(
            region_features(rooms, pairs)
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
