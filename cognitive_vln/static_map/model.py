"""Four sparse edge-conditioned transformer blocks, retaining all node rows."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import TransformerConv

from .data import DISCRETE, EDGE_FIELDS, FIELDS, KINDS, RELATIONS
from .text import DESCRIPTIONS

D = 1024
HEADS = 8
DEPTH = 4
DROPOUT = .1
EDGE_DIM = 128
ABLATIONS = ("full", "no_gnn", "shuffle", "no_self", "no_text", "rewire")


def inputs(g, schema, vectors):
    if len(vectors) != len(g["ids"]):
        raise ValueError("text alignment")
    classes = {label: i for i, label in enumerate(schema["labels"])}
    descriptions = {label: i for i, label in enumerate(DESCRIPTIONS)}
    attrs = {key: i + 2 for i, key in enumerate(schema["attrs"])}
    # Index 0 = missing, 1 = observed but not in the training vocabulary.
    categorical = [[0 if v is None else attrs.get(f"{j}:{v}", 1)
                    for j, v in enumerate(a)] for a in g["attrs"]]
    x = {k: v for k, v in g.items() if torch.is_tensor(v)}
    for key, mask in (("x", "valid"), ("e", "ev")):
        x[key] = ((g[key] - torch.tensor(schema[key]["mean"])) /
                  torch.tensor(schema[key]["std"])).masked_fill(~g[mask], 0)
    return dict(**x, pairs=g["pairs"], text=vectors, categorical=torch.tensor(categorical),
                label=torch.tensor([classes.get(v, -1) for v in g["labels"]]),
                desc=torch.tensor([descriptions.get(v, -1) if k == KINDS.index("object") else -1
                                   for k, v in zip(g["kind"].tolist(), g["labels"])]))


def masks(g, seed, fold=0):
    # Five complementary 20% partitions for nodes. One independent set of 15%
    # of unordered pairs per fold. Seeded separately from network construction.
    device = g["kind"].device
    rng = torch.Generator(device=device).manual_seed(seed)
    n = len(g["kind"])

    def partition(size):
        return torch.randperm(size, generator=rng, device=device) % 5 == fold

    sem = torch.zeros(n, device=device, dtype=torch.bool)
    for k in range(len(KINDS)):
        indices = (g["kind"] == k).nonzero().flatten()
        sem[indices] = partition(len(indices))
    coords, size = partition(n), partition(n)
    rest = partition(n)[:, None].expand(-1, len(FIELDS) - 12)
    fields = torch.cat((coords[:, None].expand(-1, 3), size[:, None].expand(-1, 3),
                        (coords | size)[:, None].expand(-1, 6), rest), 1)
    rng.manual_seed(seed + 10_000 + fold)
    held = torch.randperm(g["pairs"], device=device, generator=rng) < max(1, round(.15 * g["pairs"]))
    return dict(sem=sem, fields=fields, held=held[g["group"]], seed=seed + fold)


def messages(g, held, hide_position, shuffle=None, rewire=None):
    keep = ~held
    edge, rel = g["edge"][:, keep], g["rel"][keep]
    values, valid = g["e"][keep], g["ev"][keep]
    if shuffle is not None:
        perm = torch.randperm(len(rel), device=rel.device,
                              generator=torch.Generator(device=rel.device).manual_seed(shuffle))
        # Shuffle relation records on the retained adjacency, never reinsert a held edge.
        rel, values, valid = rel[perm], values[perm], valid[perm]
    if rewire is not None:
        # Break neighbourhoods as a separate intervention. Reject loops and held pairs.
        n = len(g["kind"])
        rng = torch.Generator(device=edge.device).manual_seed(rewire)
        u, v = g["edge"][:, held]
        blocked = u.minimum(v) * n + u.maximum(v)
        a, b = edge
        new = a[torch.randperm(len(a), device=a.device, generator=rng)]
        invalid = (new == b) | torch.isin(new.minimum(b) * n + new.maximum(b), blocked)
        edge = torch.stack((torch.where(invalid, a, new), b))
    a, b = edge
    valid[:, :7] &= ~(hide_position[a] | hide_position[b])[:, None]
    features = torch.cat((values.masked_fill(~valid, 0), valid.float()), 1)
    # Native geometry is already directed. Add tagged reverse messages only
    # for references stored once. Reverse tags retain the original edge frame.
    rev = rel != RELATIONS.index("geometry")
    return (torch.cat((edge, edge[:, rev].flip(0)), 1),
            torch.cat((rel, rel[rev] + len(RELATIONS))),
            torch.cat((features, features[rev])))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.attention = TransformerConv(D, D // HEADS, heads=HEADS, edge_dim=EDGE_DIM,
                                         dropout=DROPOUT, root_weight=False)
        self.project = nn.Sequential(nn.Linear(D, D, bias=False), nn.Dropout(DROPOUT))
        self.ffn = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2048), nn.GELU(),
                                 nn.Dropout(DROPOUT), nn.Linear(2048, D), nn.Dropout(DROPOUT))

    def forward(self, x, edge, attr):
        if edge is not None:
            x = x + self.project(self.attention(self.norm(x), edge, attr))
        return x + self.ffn(x)


class Encoder(nn.Module):
    def __init__(self, schema, dim):
        super().__init__()
        self.kind = nn.Embedding(len(KINDS) + 1, D)
        self.properties = nn.Embedding(len(schema["attrs"]) + 3, 32)
        self.attribute = nn.Linear(32 * len(DISCRETE), D)
        self.numeric = nn.Sequential(nn.Linear(3 * len(FIELDS), 256), nn.GELU(), nn.Linear(256, D))
        self.mask = nn.Parameter(torch.zeros(D))
        self.fuse = nn.Sequential(nn.LayerNorm(4 * D), nn.Linear(4 * D, D), nn.LayerNorm(D))
        self.relation = nn.Embedding(2 * len(RELATIONS), EDGE_DIM)
        self.edge = nn.Linear(2 * len(EDGE_FIELDS), EDGE_DIM)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.output = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.LayerNorm(D))
        # Keep all common parameter initializations independent of input width.
        with torch.random.fork_rng(devices=[]):
            self.projection = nn.Sequential(nn.Linear(dim, D), nn.LayerNorm(D))

    def forward(self, g, mask=None, mode="full"):
        if mode not in ABLATIONS:
            raise ValueError(mode)
        if mask is None:
            mask = dict(sem=torch.zeros_like(g["kind"], dtype=torch.bool),
                        fields=torch.zeros_like(g["valid"]),
                        held=torch.zeros_like(g["rel"], dtype=torch.bool), seed=0)
        self_hide = torch.zeros_like(mask["sem"])
        if mode == "no_self":
            self_hide = mask["sem"] | mask["fields"].any(1)
        hide = mask["fields"] | self_hide[:, None]
        valid = g["valid"] & ~hide
        numeric = torch.cat((g["x"].masked_fill(~valid, 0), valid.float(), hide.float()), 1)
        kind = self.kind(g["kind"].masked_fill(self_hide, len(KINDS)))
        attr = self.properties(g["categorical"].masked_fill(self_hide[:, None],
                                                           self.properties.num_embeddings - 1))
        sem = self.projection(g["text"])
        sem = torch.where((mask["sem"] | self_hide | (mode == "no_text"))[:, None], self.mask, sem)
        x = self.fuse(torch.cat((kind, self.numeric(numeric), self.attribute(attr.flatten(1)), sem), 1))
        edge = attr = None
        if mode != "no_gnn":
            edge, rel, features = messages(g, mask["held"], hide[:, 0],
                                           mask["seed"] if mode == "shuffle" else None,
                                           mask["seed"] if mode == "rewire" else None)
            attr = self.relation(rel) + self.edge(features)
        for block in self.blocks:
            if self.training and edge is not None and edge.size(1) > 24000:
                x = checkpoint(block, x, edge, attr, use_reentrant=False)
            else:
                x = block(x, edge, attr)
        return self.output(x)


class Tasks(nn.Module):
    def __init__(self, schema, dim):
        super().__init__()
        self.encoder = Encoder(schema, dim)
        self.numeric = nn.Linear(D, len(FIELDS) * 2)
        self.category = nn.Linear(D, len(schema["labels"]))
        self.semantic = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.LayerNorm(D))
        self.pair = nn.Sequential(nn.Linear(2 * D, 512), nn.GELU(), nn.Linear(512, len(RELATIONS) + 4))

    def predict(self, z, endpoints):
        s, t = endpoints
        edge = self.pair(torch.cat((z[s], z[t]), 1)).float()
        x, valid = self.numeric(z).float().chunk(2, 1)
        # Transpose the input projection to decode without adding a width-dependent head.
        semantic = F.linear(self.semantic(z), self.encoder.projection[0].weight.T)
        return dict(x=x, valid=valid, category=self.category(z).float(),
                    semantic=F.normalize(semantic.float(), dim=1),
                    rel=edge[:, :-4], relative=edge[:, -4:])


def average(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def losses(g, mask, p):
    sem, fields, held = mask["sem"], mask["fields"], mask["held"]
    category = F.cross_entropy(p["category"], g["label"], ignore_index=-1, reduction="none")
    attr = (average(category, sem & (g["label"] >= 0))
            + average(F.smooth_l1_loss(p["x"], g["x"], reduction="none"), fields & g["valid"])
            + average(F.binary_cross_entropy_with_logits(
                p["valid"], g["valid"].float(), reduction="none"), fields))
    cosine = 1 - (p["semantic"] * g["text"]).sum(1)
    semantic = .8 * average(cosine, sem) + .2 * average(cosine, ~sem)
    relative = F.smooth_l1_loss(p["relative"], g["e"][held, :4], reduction="none")
    return dict(attr=attr, semantic=semantic, edge=F.cross_entropy(p["rel"], g["rel"][held]),
                relative=average(relative, g["ev"][held, :4]))
