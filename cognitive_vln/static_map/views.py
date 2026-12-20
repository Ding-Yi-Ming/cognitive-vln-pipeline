"""Produce a single building view before exposing any tensor to the encoder."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .config import FIELD, STRICT
from .data import FIELDS, KINDS, RELATIONS
from .text import DESCRIPTIONS

ABLATIONS = ("full", "no_gnn", "shuffle", "no_self", "no_text", "rewire")


def inputs(g, schema, vectors):
    if len(vectors) != len(g["ids"]):
        raise ValueError("text alignment")
    classes = {label: i for i, label in enumerate(schema["labels"])}
    descriptions = {label: i for i, label in enumerate(DESCRIPTIONS)}
    attrs = {key: i + 2 for i, key in enumerate(schema["attrs"])}
    # Index 0 = missing, 1 = observed but not in the training vocabulary.
    categorical = [
        [0 if v is None else attrs.get(f"{j}:{v}", 1) for j, v in enumerate(a)] for a in g["attrs"]
    ]
    x = {k: g[k] for k in ("x", "valid", "e", "ev", "edge", "rel", "group", "kind")}
    if 'base_region' not in g and (g['rel'] == RELATIONS.index('region_parent')).any():
        raise ValueError('Explicit region group mask required for nested regions')
    x['base_region'] = g.get('base_region', g['kind'] == KINDS.index('region'))
    x['coordinates'] = g['x'][:, :3]
    x['annotated'] = torch.tensor([bool(v) for v in g['labels']])
    x['centroid'] = torch.tensor([o == 'member_centroid' for o in g['origins']])
    for key, mask in (("x", "valid"), ("e", "ev")):
        x[key] = (
            (g[key] - torch.tensor(schema[key]["mean"])) / torch.tensor(schema[key]["std"])
        ).masked_fill(~g[mask], 0)
    return dict(
        **x,
        pairs=g["pairs"],
        text=vectors,
        categorical=torch.tensor(categorical),
        label=torch.tensor([classes.get(v, -1) for v in g["labels"]]),
        desc=torch.tensor(
            [
                descriptions.get(v, -1) if k == KINDS.index("object") else -1
                for k, v in zip(g["kind"].tolist(), g["labels"])
            ]
        ),
    )


def masks(g, seed, fold=None, node_rate=0.20, edge_rate=0.15):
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
    fields = torch.cat(
        (
            coords[:, None].expand(-1, 3),
            size[:, None].expand(-1, 3),
            (coords | size)[:, None].expand(-1, 6),
            rest,
        ),
        1,
    )
    # Dedicated generator: edge selection independent of text embedding width.
    rng.manual_seed(int(seed) + 10000 + (0 if fold is None else fold))
    pairs = torch.rand(g["pairs"], device=device, generator=rng) < edge_rate
    return dict(
        sem=sem, fields=fields, held=pairs[g["group"]], seed=int(seed) + (0 if fold is None else fold)
    )


def clean_mask(g):
    return dict(
        sem=torch.zeros_like(g["kind"], dtype=torch.bool),
        fields=torch.zeros_like(g["valid"]),
        held=torch.zeros_like(g["rel"], dtype=torch.bool),
        seed=0,
    )


def messages(g, held, hide_position, shuffle=None, rewire=None):
    keep = ~held
    edge, rel = g["edge"][:, keep], g["rel"][keep]
    values, valid = g["e"][keep], g["ev"][keep]
    if shuffle is not None:
        perm = torch.randperm(
            len(rel), device=rel.device, generator=torch.Generator(device=rel.device).manual_seed(shuffle)
        )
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
    valid[:, :8] &= ~(hide_position[a] | hide_position[b])[:, None]
    features = torch.cat((values.masked_fill(~valid, 0), valid.float()), 1)
    # Native geometry is already directed. Add tagged reverse messages only
    # for references stored once. Reverse tags retain the original edge frame.
    rev = rel != RELATIONS.index("geometry")
    return (
        torch.cat((edge, edge[:, rev].flip(0)), 1),
        torch.cat((rel, rel[rev] + len(RELATIONS))),
        torch.cat((features, features[rev])),
    )


@dataclass(frozen=True)
class VisibleView:
    kind: Tensor
    kind_hidden: Tensor
    numeric: Tensor
    numeric_valid: Tensor
    numeric_hidden: Tensor
    text: Tensor
    text_hidden: Tensor
    categorical: Tensor
    edge_index: Tensor
    edge_relation: Tensor
    edge_features: Tensor
    base_region: Tensor
    node_batch: Tensor
    no_gnn: bool


def visible(g, mask=None, mode='full', protocol=FIELD):
    if mode not in ABLATIONS or protocol not in (FIELD, STRICT):
        raise ValueError('Unknown view')
    if not len(g['kind']):
        raise ValueError('Empty map')
    m = clean_mask(g) if mask is None else mask
    if (
        m['held'].shape != g['rel'].shape
        or m['fields'].shape != g['valid'].shape
        or m['sem'].shape != g['kind'].shape
    ):
        raise ValueError('Invalid mask shape')
    held = m['held']
    groups = held.new_zeros(g['pairs'])
    groups[g['group'][held]] = True
    if not torch.equal(groups[g['group']], held):
        raise ValueError('Partial endpoint group mask')
    sem = m['sem']
    hidden = sem | m['fields'].any(1) if mode == 'no_self' else torch.zeros_like(sem)
    fields = m['fields'] | hidden[:, None]
    # A target and its attached geometry share xyz. Suppress copied coordinates
    # on visible bindings, including sibling targets. Suppress derived centroids.
    a, b = g['edge']
    bound = (~m['held']) & (g['rel'] == RELATIONS.index('approach_geometry'))
    pos = fields[:, :3].any(1)
    pos[b[bound & pos[a]]] = True
    pos[a[bound & pos[b]]] = True
    member = (~m['held']) & (g['rel'] == RELATIONS.index('membership'))
    pos[b[member & pos[a] & g['centroid'][b]]] = True
    fields[:, :3] |= pos[:, None]
    fields[:, 6:12] |= pos[:, None]
    fields[:, 15:] |= pos[:, None]
    valid = g['valid'] & ~fields
    edge, rel, features = messages(
        g,
        m['held'],
        pos,
        m['seed'] if mode == 'shuffle' else None,
        m['seed'] if mode == 'rewire' else None,
    )
    hide_text = sem | hidden | (mode == 'no_text')
    text = g['strict_text'] if protocol == STRICT else g['text']
    attr_hidden = hidden | (sem if protocol == STRICT else False)
    return VisibleView(
        g['kind'],
        hidden,
        g['x'].masked_fill(~valid, 0),
        valid,
        fields,
        text.masked_fill(hide_text[:, None], 0),
        hide_text,
        g['categorical'].masked_fill(attr_hidden[:, None], -1),
        edge,
        rel,
        features,
        g['base_region'],
        torch.zeros_like(g['kind']),
        mode == 'no_gnn',
    )


@dataclass(frozen=True)
class HierarchyRoutes:
    region_rows: Tensor
    local_rows: Tensor
    base_region_mask: Tensor
    region_batch: Tensor
    member_node_rows: Tensor
    member_region_index: Tensor
    local_message_index: Tensor
    up_message_index: Tensor
    topology_message_index: Tensor
    down_message_index: Tensor
    unassigned_rows: Tensor


def hierarchy(v):
    """A batch is a list of such views. Never concatenate buildings here."""
    kind, edge, rel = v.kind, v.edge_index, v.edge_relation
    n = len(kind)
    if (
        not n
        or v.node_batch.shape != (n,)
        or v.node_batch.any()
        or edge.shape != (2, len(rel))
        or len(v.edge_features) != len(rel)
        or (edge < 0).any()
        or (edge >= n).any()
    ):
        raise ValueError('Expected a valid single map')
    region, portal = kind == KINDS.index('region'), kind == KINDS.index('portal')
    if v.base_region.shape != (n,) or (v.base_region & ~region).any():
        raise ValueError('Invalid region mask')
    high = region | portal
    rooms = region.nonzero().flatten()
    a, b = edge
    topology = high[a] & high[b]
    up = ~high[a] & region[b]
    down = region[a] & ~high[b]
    local = ~region[a] & ~region[b] & ~topology
    member = up & (rel == RELATIONS.index('membership'))
    # All memberships are retained. Only unambiguous single owners restrict local edges.
    owner = torch.full_like(kind, n)
    last = torch.full_like(kind, -1)
    base = member & v.base_region[b]
    owner.scatter_reduce_(0, a[base], b[base], reduce='amin')
    last.scatter_reduce_(0, a[base], b[base], reduce='amax')
    approach = (rel == RELATIONS.index('object_approach')) & (kind[b] == KINDS.index('approach'))
    owner.scatter_reduce_(0, b[approach], owner[a[approach]], reduce='amin')
    last.scatter_reduce_(0, b[approach], last[a[approach]], reduce='amax')
    local &= (owner[a] == owner[b]) | (owner[a] != last[a]) | (owner[b] != last[b])
    obj = member & (kind[a] == KINDS.index('object'))
    unique = torch.unique(a[obj] * n + b[obj])

    def rows(mask):
        return mask.nonzero().flatten()

    return HierarchyRoutes(
        rooms,
        rows(~region),
        v.base_region[rooms],
        v.node_batch[rooms],
        unique // n,
        torch.searchsorted(rooms, unique % n),
        rows(local),
        rows(up),
        rows(topology),
        rows(down),
        rows(~region & (last < 0)),
    )
