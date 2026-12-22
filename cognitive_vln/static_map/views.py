"""Build the clean encoder input directly. Never pass labels through the model."""

import torch
from .data import RELATIONS
from dataclasses import dataclass
from torch import Tensor
from .data import KINDS
from .map_index import validate_index


def inputs(g, schema, vectors):
    if len(vectors) != len(g["ids"]):
        raise ValueError("text alignment")
    classes = {label: i for i, label in enumerate(schema["labels"])}
    attrs = {key: i + 2 for i, key in enumerate(schema["attrs"])}
    # Index 0 = missing, 1 = observed but not in the training vocabulary.
    categorical = [
        [0 if v is None else attrs.get(f"{j}:{v}", 1) for j, v in enumerate(a)]
        for a in g["attrs"]
    ]
    x = {k: g[k] for k in ("x", "valid", "e", "ev", "edge", "rel", "group", "kind")}
    if "base_region" not in g and (g["rel"] == RELATIONS.index("region_parent")).any():
        raise ValueError("Explicit region group mask required for nested regions")
    x["base_region"] = g.get("base_region", g["kind"] == KINDS.index("region"))
    x["inventory_known"] = g.get("inventory_known", x["base_region"])
    for name in (
        "decision_flags",
        "decision_edges",
        "decision_features",
        "object_order",
    ):
        x[name] = g[name]
    x["coordinates"] = g["x"][:, :3]
    x["annotated"] = torch.tensor([bool(v) for v in g["labels"]])
    x["centroid"] = torch.tensor([o == "member_centroid" for o in g["origins"]])
    for key, mask in (("x", "valid"), ("e", "ev")):
        x[key] = (
            (g[key] - torch.tensor(schema[key]["mean"]))
            / torch.tensor(schema[key]["std"])
        ).masked_fill(~g[mask], 0)
    return dict(
        **x,
        pairs=g["pairs"],
        text=vectors,
        categorical=torch.tensor(categorical),
        label=torch.tensor([classes.get(v, -1) for v in g["labels"]]),
    )


@dataclass(frozen=True)
class VisibleView:
    kind: Tensor
    numeric: Tensor
    numeric_valid: Tensor
    text: Tensor
    categorical: Tensor
    edge_index: Tensor
    edge_relation: Tensor
    edge_features: Tensor
    base_region: Tensor
    node_batch: Tensor
    coordinates: Tensor
    decision_flags: Tensor
    decision_edges: Tensor
    decision_features: Tensor
    object_order: Tensor


@dataclass(frozen=True)
class HierarchyRoutes:
    region_rows: Tensor
    local_message_index: Tensor
    topology_message_index: Tensor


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
        raise ValueError("Expected a valid single map")
    region, portal = kind == KINDS.index("region"), kind == KINDS.index("portal")
    if v.base_region.shape != (n,) or (v.base_region & ~region).any():
        raise ValueError("Invalid region mask")
    high = region | portal
    rooms = region.nonzero().flatten()
    a, b = edge
    topology = high[a] & high[b]
    up = ~high[a] & region[b]
    local = ~region[a] & ~region[b] & ~topology
    member = up & (rel == RELATIONS.index("membership"))
    # All memberships are retained. Only unambiguous single owners restrict local edges.
    owner = torch.full_like(kind, n)
    last = torch.full_like(kind, -1)
    base = member & v.base_region[b]
    owner.scatter_reduce_(0, a[base], b[base], reduce="amin")
    last.scatter_reduce_(0, a[base], b[base], reduce="amax")
    approach = (rel == RELATIONS.index("object_approach")) & (
        kind[b] == KINDS.index("approach")
    )
    owner.scatter_reduce_(0, b[approach], owner[a[approach]], reduce="amin")
    last.scatter_reduce_(0, b[approach], last[a[approach]], reduce="amax")
    local &= (owner[a] == owner[b]) | (owner[a] != last[a]) | (owner[b] != last[b])
    return HierarchyRoutes(
        rooms, local.nonzero().flatten(), topology.nonzero().flatten()
    )


def clean_view(g):
    k = g["kind"]
    if not len(k):
        raise ValueError("empty building")
    if "node_batch" in g and g["node_batch"].any():
        raise ValueError("one building per view")
    rel = g["rel"]
    rev = rel != RELATIONS.index("geometry")
    f = torch.cat([g["e"].masked_fill(~g["ev"], 0), g["ev"].float()], 1)
    return VisibleView(
        k,
        g["x"].masked_fill(~g["valid"], 0),
        g["valid"],
        g["text"].detach(),
        g["categorical"],
        torch.cat([g["edge"], g["edge"][:, rev].flip(0)], 1),
        torch.cat([rel, rel[rev] + len(RELATIONS)]),
        torch.cat([f, f[rev]]),
        g["base_region"],
        torch.zeros_like(k),
        g["coordinates"],
        g["decision_flags"],
        g["decision_edges"],
        g["decision_features"],
        g["object_order"],
    )


def check(v, index):
    if not isinstance(v, VisibleView):
        raise ValueError("clean view required")
    if any(
        x.device != v.kind.device
        for x in (*index.values(), *vars(v).values())
        if torch.is_tensor(x)
    ):
        raise ValueError("mixed device")
    if (
        v.kind.dtype != torch.long
        or v.edge_index.dtype != torch.long
        or v.numeric_valid.dtype != torch.bool
        or v.numeric.shape != v.numeric_valid.shape
        or v.text.ndim != 2
        or len(v.text) != len(v.kind)
    ):
        raise ValueError("invalid tensors")
    flags, edges = v.decision_flags, v.decision_edges
    if (
        flags.shape != (len(v.kind), 2)
        or flags.dtype != torch.bool
        or edges.dtype != torch.long
        or edges.shape != (2, len(v.decision_features))
        or v.decision_features.shape[1:] != (6,)
        or (flags.any(1) & (v.kind != KINDS.index("geometry"))).any()
        or (edges < 0).any()
        or (edges >= len(v.kind)).any()
        or not flags.any(1)[edges].all()
        or v.coordinates.shape != (len(v.kind), 3)
        or v.object_order.shape != v.kind.shape
    ):
        raise ValueError("Invalid decision topology")
    for x in (v.numeric, v.edge_features, v.text, v.coordinates, v.decision_features):
        if not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError("nonfinite input")
    keep = v.edge_relation < len(RELATIONS)
    validate_index(
        dict(
            kind=v.kind.cpu(),
            base_region=v.base_region.cpu(),
            edge=v.edge_index[:, keep].cpu(),
            rel=v.edge_relation[keep].cpu(),
        ),
        index,
    )
    return hierarchy(v)
