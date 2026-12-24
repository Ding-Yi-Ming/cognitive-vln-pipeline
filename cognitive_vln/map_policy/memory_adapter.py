"""Read the indexed directory once per building. Only geometry crosses into Habitat."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from torch import Tensor

from ..static_map.common import load
from ..static_map.data import EDGE_FIELDS, KINDS, RELATIONS
from ..static_map.map_index import DIRECT
from ..static_map.memory import load_memory
from ..static_map.text import CHECKPOINTS
from .config import directory, static_source
from .targets import ROUTE_POINTS


@dataclass(frozen=True)
class SceneMemory:
    scene: str
    ids: list
    local: Tensor
    xyz: Tensor
    kind: Tensor
    valid: Tensor
    approach: Tensor
    centers: Tensor
    travel: Tensor
    paths: Tensor
    regions: Tensor
    topology: Tensor
    center_regions: Tensor
    descriptions: Tensor
    flags: Tensor
    links: Tensor
    link_features: Tensor
    link_counts: Tensor
    members: Tensor
    nearby: Tensor


def nearby_objects(xyz, kind, valid, count=8):
    """View-independent context, never a source of navigable edges."""
    objects = torch.where(valid & (kind == KINDS.index("object")))[0]
    result = kind.new_full((len(kind), count), -1, dtype=torch.long)
    if not len(objects):
        return result
    # Work in blocks so memory stays bounded even in large buildings.
    for idx in torch.where(valid & (kind == KINDS.index("geometry")))[0].split(512):
        delta = xyz[objects][None] - xyz[idx][:, None]
        distance = delta.norm(dim=-1).masked_fill(delta[..., 1].abs() > 2, torch.inf)
        n = min(count, len(objects))
        dist, col = distance.topk(n, largest=False)
        result[idx, :n] = objects[col].masked_fill(dist > 4, -1)
    return result


@lru_cache(maxsize=1)
def text_table(folder):
    index = load(Path(folder) / "text_index.pt")
    cache = load(Path(folder) / "neobert.pt")
    meta = cache["metadata"]
    if (meta["checkpoint"], meta["revision"]) != CHECKPOINTS["neobert"] or not meta[
        "frozen"
    ]:
        raise ValueError("Expected frozen NeoBERT map descriptions")
    return index, cache["vectors"].float()


def graph_evidence(d, scene, folder):
    index, table = text_table(folder)
    entry = index["rows"][scene]
    ids = entry["text_index"]
    if (
        entry["ids"] != d["node_ids"]
        or [index["texts"][i] for i in ids.tolist()] != d["records"]["texts"]
    ):
        raise ValueError(f"Misaligned map descriptions in {scene}")
    return assemble_evidence(d, table[ids])


def assemble_evidence(d, descriptions):
    # Context only. Neither the decision graph nor semantic links are legal actions.
    ref = d["edge_references"]
    source, approach = d["object_approach_index"]
    owner = torch.full_like(d["node_kind"], -1)
    owner[approach] = source
    a, b = ref["edge"][:, ref["rel"] == RELATIONS.index("approach_geometry")]
    if (owner[a] < 0).any():
        raise ValueError("Unlinked landmark approach")
    objects = torch.stack([owner[a], b])
    links = torch.cat([d["decision_edges"], objects], dim=1)
    delta = d["coordinates"][objects[0]] - d["coordinates"][objects[1]]
    valid = d["coordinate_valid"][objects].all(0).all(-1)
    delta = delta.masked_fill(~valid[:, None], 0)
    dist = delta.norm(dim=-1, keepdim=True)
    semantic = torch.cat(
        [delta / (1 + dist), dist.log1p(), torch.zeros_like(dist).expand(-1, 2)], 1
    )
    attrs = torch.cat([d["decision_features"].float(), semantic], 0)
    is_object = torch.arange(links.shape[1]) >= d["decision_edges"].shape[1]
    members = torch.zeros(len(d["node_ids"]), len(d["region_rows"]))
    region = torch.arange(members.shape[1]).repeat_interleave(
        d["region_member_ptr"].diff()
    )
    members[d["region_member_rows"], region] = 1
    order = links[1].argsort(stable=True)
    return (
        descriptions,
        d["decision_flags"].float(),
        links[:, order],
        torch.cat([attrs, is_object[:, None]], 1)[order],
        torch.bincount(links[1], minlength=len(d["node_ids"])),
        members,
    )


def center_membership(d, centers):
    """Rows are centers, columns follow the V3 directory, not graph row IDs."""
    owner = torch.arange(len(d["region_rows"])).repeat_interleave(
        d["region_member_ptr"].diff()
    )
    direct = (d["region_member_source"] & DIRECT) != 0
    relation = torch.zeros(len(d["node_ids"]), len(d["region_rows"]))
    relation[d["region_member_rows"][direct], owner[direct]] = 1
    weights = relation[centers]
    return weights / weights.sum(-1, keepdim=True).clamp_min(1)


def sample_tree(distances, successor, center):
    """Sample all paths to one center by arc length on its reverse Dijkstra tree.

    Binary lifting locates the last node before each mark. Ties favor the earlier
    node, exactly as in route_targets. Inaccessible rows are masked by travel.
    """
    available = np.flatnonzero(np.isfinite(distances))
    paths = np.full((len(distances), ROUTE_POINTS), center, dtype=np.int32)
    jump = successor.copy()
    jump[jump < 0] = center
    levels = []
    while np.any(jump != center):
        levels.append(jump)
        jump = jump[jump]
    marks = distances[available, None] * (1 - np.arange(1, ROUTE_POINTS) / ROUTE_POINTS)
    before = np.broadcast_to(available[:, None], marks.shape)
    for level in reversed(levels):
        other = level[before]
        before = np.where(distances[other] >= marks, other, before)
    # A single-edge tree has no intermediate levels.
    after = successor[before].clip(min=0)
    after = np.where(before == center, center, after)
    paths[available, :-1] = np.where(
        distances[before] - marks <= marks - distances[after], before, after
    )
    return paths


def route_index(valid, edges, lengths, count):
    """Give each disconnected subgraph its own budget for directed coverage."""
    rows = np.flatnonzero(valid.numpy())
    if not len(rows) or count < 1:
        raise ValueError("No usable graph centers")
    a, b = edges.numpy()
    # Sparse constructors sum parallel edges. The executor takes the shortest.
    weights = lengths.numpy().astype(np.float64)
    order = np.lexsort((weights, b, a))
    a, b = a[order], b[order]
    keep = np.ones(len(order), dtype=bool)
    keep[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    # Distances from every point TO each center. Do not create reverse edges.
    reverse = csr_matrix(
        (weights[order[keep]], (b[keep], a[keep])), shape=(len(valid), len(valid))
    )
    # Weak components only allocate capacity. A one-way sink still needs a
    # reachable reference even after its component exhausts that budget.
    n, labels = connected_components(reverse, directed=False)
    group = labels[rows]
    used = np.zeros(n, dtype=np.int64)
    best = np.full(len(rows), np.inf)
    centers = []
    costs = []
    paths = []
    while True:
        eligible = ~np.isfinite(best) | ((used[group] < count) & (best > 0.5))
        if not eligible.any():
            break
        idx = np.where(eligible, best, -np.inf).argmax()
        used[group[idx]] += 1
        center = rows[idx]
        distances, successor = dijkstra(
            reverse, directed=True, indices=int(center), return_predecessors=True
        )
        paths.append(sample_tree(distances, successor, center))
        best = np.minimum(best, distances[rows])
        centers.append(center)
        costs.append(distances.astype(np.float16))
    return (
        torch.tensor(centers, dtype=torch.long),
        torch.from_numpy(np.stack(costs, axis=1)),
        torch.from_numpy(np.stack(paths, axis=1)),
    )


class MemoryAdapter:
    def __init__(self, c, scene):
        self.scene = scene
        self.model = c["model"]
        self.map_text = c["data"]["map_text"]
        self.path = Path(c["data"]["memory_root"]) / (scene + ".pt")
        self.d = load_memory(self.path, {"scene": scene, **static_source(c)}).data

    def verified_edges(self):
        d = self.d
        g = (d["node_kind"] == KINDS.index("geometry")) & d["coordinate_valid"].all(1)
        ref = d["edge_references"]
        a, b = ref["edge"]
        j = EDGE_FIELDS.index("length_m")
        ok = (
            (ref["rel"] == RELATIONS.index("geometry"))
            & g[a]
            & g[b]
            & ref["ev"][:, j]
            & (ref["e"][:, j] > 0)
        )
        return g, ref, j, ok

    def geometry(self, c):
        d = self.d
        g, ref, j, ok = self.verified_edges()
        result = directory(c) / (self.scene + ".npz")
        np.savez(
            result,
            rows=g.nonzero().flatten().numpy(),
            xyz=d["coordinates"].numpy(),
            edge=ref["edge"][:, ok].numpy(),
            length=ref["e"][ok, j].numpy(),
            ids=np.asarray(d["node_ids"]),
        )

    def tensors(self, device):
        d = self.d
        n = len(d["node_ids"])
        approach = torch.zeros(n, dtype=torch.bool)
        approach[d["object_approach_index"][1]] = True
        valid = d["coordinate_valid"].all(1)
        g, ref, j, ok = self.verified_edges()
        centers, travel, paths = route_index(
            g,
            ref["edge"][:, ok],
            ref["e"][ok, j],
            self.model["route_centers"],
        )
        arrays = (
            d["node_embeddings"],
            d["coordinates"].masked_fill(~valid[:, None], 0),
            d["node_kind"],
            valid,
            approach,
            centers,
            travel,
            paths,
            # The V3 directory validates that local[regions] already holds content.
            d["region_rows"],
            d["region_topology"],
            center_membership(d, centers),
            *graph_evidence(d, self.scene, self.map_text),
            nearby_objects(d["coordinates"], d["node_kind"], valid),
        )
        return SceneMemory(self.scene, d["node_ids"], *(x.to(device) for x in arrays))
