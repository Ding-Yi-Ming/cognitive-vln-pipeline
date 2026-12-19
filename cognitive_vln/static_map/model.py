"""Local message passing, region queries and sparse topological exchange."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import TransformerConv

from .data import DISCRETE, EDGE_FIELDS, FIELDS, KINDS, RELATIONS
from .text import DESCRIPTIONS

D = 256
HEADS = 8
DEPTH = 2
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


def masks(g, seed, fold=None, node_rate=.20, edge_rate=.15):
    """Unbiased Bernoulli training masks; deterministic disjoint evaluation folds.

    Small node types are NOT forced to be masked. Parallel/opposite edges share a group.
    """
    device = g["kind"].device
    rng = torch.Generator(device=device).manual_seed(int(seed))
    n = len(g["kind"])
    def partition(size):
        if fold is None:
            return torch.rand(size, generator=rng, device=device) < node_rate
        # Random phase avoids always assigning singleton types to fold zero.
        phase = torch.randint(0, 5, (), generator=rng, device=device)
        return (torch.randperm(size, generator=rng, device=device) + phase) % 5 == fold
    sem = torch.zeros(n, device=device, dtype=torch.bool)
    for kind in range(len(KINDS)):
        rows = (g["kind"] == kind).nonzero().flatten()
        sem[rows] = partition(len(rows))
    coords, size = partition(n), partition(n)
    rest = partition(n)[:, None].expand(-1, len(FIELDS) - 12)
    fields = torch.cat((coords[:, None].expand(-1, 3), size[:, None].expand(-1, 3),
                        (coords | size)[:, None].expand(-1, 6), rest), 1)
    # Dedicated generator: edge selection independent of text embedding width.
    rng.manual_seed(int(seed) + 10000 + (0 if fold is None else fold))
    pairs = torch.rand(g["pairs"], device=device, generator=rng) < edge_rate
    return dict(sem=sem, fields=fields, held=pairs[g["group"]],
                seed=int(seed) + (0 if fold is None else fold))


def clean_mask(g):
    return dict(sem=torch.zeros_like(g["kind"], dtype=torch.bool),
                fields=torch.zeros_like(g["valid"]),
                held=torch.zeros_like(g["rel"], dtype=torch.bool), seed=0)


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
        self.ffn = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2 * D), nn.GELU(),
                                 nn.Dropout(DROPOUT), nn.Linear(2 * D, D), nn.Dropout(DROPOUT))

    def forward(self, x, edge, attr):
        if edge is not None:
            x = x + self.project(self.attention(self.norm(x), edge, attr))
        return x + self.ffn(x)


def routes(kind, edge, rel):
    """Source -> destination masks over visible messages only, including reverse tags."""
    a, b = edge
    region = kind == KINDS.index("region")
    portal = kind == KINDS.index("portal")
    high = region | portal
    # Portal anchors can exchange local geometry. Portals themselves relay between rooms.
    topology = high[a] & high[b]
    up = ~high[a] & region[b]
    down = region[a] & ~high[b]
    local = ~region[a] & ~region[b] & ~topology
    # Never mix known distinct rooms via a boundary geometry edge. Multi-membership
    # nodes still contribute to every declared room in the pooling step.
    member = up & (rel == RELATIONS.index("membership"))
    owner = torch.full_like(kind, len(kind))
    owner.scatter_reduce_(0, a[member], b[member], reduce="amin")
    # Shared boundary nodes must not choose a primary room by input row order.
    last = torch.full_like(kind, -1)
    last.scatter_reduce_(0, a[member], b[member], reduce="amax")
    owner.masked_fill_(last != owner, len(kind))
    # Approaches inherit the visible object's owner; do not use held references.
    approach = (rel == RELATIONS.index("object_approach")) & (kind[b] == KINDS.index("approach"))
    owner.scatter_reduce_(0, b[approach], owner[a[approach]], reduce="amin")
    x, y = owner[a], owner[b]
    local &= (x == y) | (x == len(kind)) | (y == len(kind))
    return local, up, topology, down


class RegionPool(nn.Module):
    """Ragged learned queries. A sparse edge list implements the attention mask."""
    def __init__(self):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(4, D) * D**-.5)
        self.read = TransformerConv((D, D), D // HEADS, heads=HEADS, edge_dim=EDGE_DIM,
                                    dropout=DROPOUT, root_weight=False)
        self.norm = nn.LayerNorm(D)
        self.summary = nn.Linear(D, D, bias=False)

    def forward(self, x, rooms, edge, attr):
        src, dst = edge
        ids = torch.zeros(len(x), dtype=torch.long, device=x.device)
        ids[rooms] = torch.arange(len(rooms), device=x.device)
        group = ids[dst]
        counts = torch.zeros_like(rooms).scatter_add_(0, group, torch.ones_like(group))
        # One query per eight incident local references, at least one, capped at four.
        sizes = ((counts + 7) // 8).clamp(1, len(self.queries))
        valid = torch.arange(len(self.queries), device=x.device)[None] < sizes[:, None]
        owner, slot = valid.nonzero(as_tuple=True)
        query = self.queries[slot] + x[rooms[owner]]
        ref, k = valid[group].nonzero(as_tuple=True)
        dest = (sizes.cumsum(0) - sizes)[group[ref]] + k
        links = torch.stack((src[ref], dest))
        update = self.read((x, query), links, attr[ref])
        slots = self.norm(query + update)
        pooled = torch.zeros_like(x[rooms]).index_add(0, owner, slots.to(x.dtype))
        context = self.summary(pooled / sizes[:, None]).to(x.dtype)
        return x.index_add(0, rooms, context), slots, rooms[owner]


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
        self.pool = RegionPool()
        self.topology = nn.ModuleList([Block(), Block()])
        self.feedback = TransformerConv(D, D // HEADS, heads=HEADS, edge_dim=EDGE_DIM,
                                        root_weight=False, dropout=DROPOUT)
        self.output = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.LayerNorm(D))
        # Keep all common parameter initializations independent of input width.
        with torch.random.fork_rng(devices=[]):
            self.projection = nn.Sequential(nn.Linear(dim, D), nn.LayerNorm(D))

    def forward(self, g, mask=None, mode="full", *, return_memory=False):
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
        rooms = (g["kind"] == KINDS.index("region")).nonzero().flatten()
        if edge is not None:
            local, up, topology, down = routes(g["kind"], edge, rel)
            le, la = edge[:, local], attr[local]
        else:
            le = la = None
        for block in self.blocks:
            if self.training and le is not None and le.size(1) > 24000:
                x = checkpoint(block, x, le, la, use_reentrant=False)
            else:
                x = block(x, le, la)

        slots, owners = x[rooms], rooms
        if edge is not None and len(rooms):
            x, slots, owners = self.pool(x, rooms, edge[:, up], attr[up])
            # Two hops let information pass through a shared portal. Only
            # regions and portals enter these layers, even on a huge map.
            high = ((g["kind"] == KINDS.index("region")) |
                    (g["kind"] == KINDS.index("portal"))).nonzero().flatten()
            index = torch.zeros_like(g["kind"])
            index[high] = torch.arange(len(high), device=x.device)
            he, ha = index[edge[:, topology]], attr[topology]
            h = x[high]
            for block in self.topology:
                h = block(h, he, ha)
            x = x.index_copy(0, high, h.to(x.dtype))
            slots = slots + x[owners]
            # Broadcast only over recorded reverse memberships / region anchors.
            update = self.feedback(x, edge[:, down], attr[down])
            x = x + update.to(x.dtype)
        z = self.output(x)
        slots = self.output(slots)
        if edge is not None and len(rooms):
            # Train the region decoder on exactly the exported slot representation.
            groups = torch.searchsorted(rooms, owners)
            pooled = torch.zeros_like(z[rooms]).index_add(0, groups, slots.to(z.dtype))
            count = torch.zeros_like(rooms).scatter_add_(0, groups, torch.ones_like(groups))
            z = z.index_copy(0, rooms, pooled / count[:, None])
        if return_memory:
            return z, slots, owners
        return z


def export_memory(result):
    nodes, slots, owners = (t.detach().cpu() for t in result)
    if not torch.isfinite(slots).all():
        raise ValueError("Nonfinite region tokens")
    return dict(embeddings=nodes.float(), region_tokens=slots.float(), region_node_index=owners)


class Tasks(nn.Module):
    """Small decoders see only Z (and requested pair indices / relation queries).

    A query relation in link_score asks 'does this relation exist?'; it is not
    evidence of its existence. The rel-classification head gets no relation ID.
    """
    def __init__(self, schema, dim):
        super().__init__()
        self.encoder = Encoder(schema, dim)
        self.numeric = nn.Linear(D, len(FIELDS) * 2)
        self.contents = nn.Linear(D, len(schema["labels"]))
        self.category = nn.Linear(D, len(schema["labels"]))
        self.node_type = nn.Linear(D, len(KINDS))
        self.attribute_decoder = nn.ModuleList(
            nn.Linear(D, len(schema["attrs"]) + 2) for _ in DISCRETE)
        self.semantic_hidden = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.LayerNorm(D))
        self.pair = nn.Sequential(nn.Linear(2 * D, 512), nn.GELU(),
                                  nn.Linear(512, len(RELATIONS) + 4))
        self.link_relation = nn.Embedding(len(RELATIONS), 64)
        self.link = nn.Sequential(nn.Linear(2 * D + 64, 256), nn.GELU(), nn.Linear(256, 1))
        # Input and output text adapters necessarily differ in parameter count.
        # Do not let that alter initialization of the common modules.
        with torch.random.fork_rng(devices=[]):
            self.semantic_output = nn.Linear(D, dim)

    def predict(self, z, endpoints):
        source, target = endpoints
        pair = self.pair(torch.cat((z[source], z[target]), 1)).float()
        x, valid = self.numeric(z).float().chunk(2, 1)
        semantic = self.semantic_output(self.semantic_hidden(z)).float()
        return dict(x=x, valid=valid, category=self.category(z).float(),
                    kind=self.node_type(z).float(),
                    categorical=[head(z).float() for head in self.attribute_decoder],
                    semantic=F.normalize(semantic, dim=1),
                    rel=pair[:, :-4], relative=pair[:, -4:])

    def link_score(self, z, pairs, relation):
        source, target = pairs
        features = torch.cat((z[source], z[target], self.link_relation(relation)), 1)
        return self.link(features).flatten().float()
