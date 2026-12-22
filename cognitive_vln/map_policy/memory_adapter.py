"""Read the indexed directory once per building. Only geometry crosses into Habitat."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from torch import Tensor

from ..static_map.data import EDGE_FIELDS, KINDS, RELATIONS
from ..static_map.memory import load_memory
from .config import directory, static_source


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
    regions: Tensor
    topology: Tensor


def route_index(valid, edges, lengths, count):
    """Greedy graph covering, with explicit coverage of disconnected components."""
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
    best = np.full(len(rows), np.inf)
    centers = []
    costs = []
    while True:
        idx = best.argmax()
        if np.isfinite(best[idx]) and (len(centers) >= count or best[idx] <= 0.5):
            break
        center = rows[idx]
        distances = dijkstra(reverse, directed=True, indices=int(center))
        best = np.minimum(best, distances[rows])
        centers.append(center)
        costs.append(distances.astype(np.float16))
    return torch.tensor(centers, dtype=torch.long), torch.from_numpy(
        np.stack(costs, axis=1)
    )


class MemoryAdapter:
    def __init__(self, c, scene):
        self.scene = scene
        self.model = c["model"]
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
        centers, travel = route_index(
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
            # The V3 directory validates that local[regions] already holds content.
            d["region_rows"],
            d["region_topology"],
        )
        return SceneMemory(self.scene, d["node_ids"], *(x.to(device) for x in arrays))
