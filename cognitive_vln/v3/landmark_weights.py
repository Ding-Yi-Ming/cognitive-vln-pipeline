"""Fixed scoring controls for the ordered landmark search introduced in 289b07b."""
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class LandmarkWeights:
    lexical: float = .38
    dense: float = .82
    walk: float = .072
    proximity: float = .42
    terminal: float = 1.8
    relation: float = .55
    heading: float = .24
    weak_binding: float = .80
    portal: float = .2
    binary: bool = False

    def match(self, direct, lexical, dense):
        """Score an already admitted candidate, before spatial binding quality."""
        if self.binary:
            return 1.
        bonus = self.lexical * lexical + self.dense * max(0., dense)
        return (1. if direct else 0.) + bonus


ORIGINAL = LandmarkWeights()
UNIT = LandmarkWeights(lexical=1., dense=1., walk=1., proximity=1., terminal=1.,
                       relation=1., heading=1., weak_binding=1., portal=1.)
SINGLE_CHANGES = {
    "binary": replace(ORIGINAL, binary=True),
    "terminal": replace(ORIGINAL, terminal=1.),
    "head": replace(ORIGINAL, heading=0.),
    "relation": replace(ORIGINAL, relation=0.),
    "equal_text": replace(ORIGINAL, lexical=1., dense=1.),
    "round_text": replace(ORIGINAL, lexical=.4, dense=.8),
    "round_walk": replace(ORIGINAL, walk=.07),
}
FIXED = {
    "orig": ORIGINAL,
    **SINGLE_CHANGES,
    "unit": UNIT,
    "keepwalk": replace(UNIT, walk=ORIGINAL.walk),
    "walkonly": replace(ORIGINAL, walk=1.),
}
ABLATIONS = (*FIXED, "global", "local")


def map_scales(geometry):
    """Medians of positive reachable ordered-pair distances and adjacent lengths."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    nodes = geometry["nodes"]
    ids = {n: i for i, n in enumerate(nodes)}
    shortest = {}
    for n, node in nodes.items():
        for key in node["adjacent"]:
            edge = geometry["edges"][key]
            length = edge["length_m"]
            if edge["from"] != n or not isfinite(length) or length < 0:
                raise ValueError(f"invalid directed edge {key}")
            if edge["to"] != n:
                pair = ids[n], ids[edge["to"]]
                shortest[pair] = min(length, shortest.get(pair, float("inf")))
    positive = [x for x in shortest.values() if x > 0]
    if not positive:
        raise ValueError("normalization requires a positive map distance")
    rows, cols = zip(*shortest)
    graph = csr_matrix((list(shortest.values()), (rows, cols)), shape=(len(ids), len(ids)))
    distances = dijkstra(graph, directed=True)
    pairs = distances[np.isfinite(distances) & (distances > 0)]
    if not pairs.size:
        raise ValueError("no positive shortest path in map")
    return dict(route_m=float(np.median(pairs)), edge_m=float(np.median(positive)))


def resolve_weights(name, geometry):
    if name in FIXED:
        return FIXED[name]
    if name not in ("global", "local"):
        raise ValueError(f"unknown landmark ablation {name}")
    scales = map_scales(geometry)
    local = scales["edge_m" if name == "local" else "route_m"]
    return replace(UNIT, walk=1. / scales["route_m"], proximity=1. / local, portal=1. / local)
