"""Train-only alternatives for a fixed, ordered demonstration.

Keep the witnessed action as the imitation target. A different step may
reach the same forward reference almost as cheaply. Ignore it as a negative
without teaching it as a shortcut. Neither distance nor goal labels are
policy inputs.
"""

import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# Use the existing recovery teacher's tolerance, in metres.
COST_TOLERANCE = 0.18


def reversed_arcs(graph):
    """Distances FROM a goal here are distances TO it on the executable graph."""
    arcs = [
        (v, u, e.length) for u, links in graph.links.items() for v, e in links.items()
    ]
    n = len(graph.xyz)
    return csr_matrix(
        ([a[2] for a in arcs], ([a[0] for a in arcs], [a[1] for a in arcs])),
        shape=(n, n),
    )


def horizon(offsets, cursor, progress, radius):
    next_index = max(cursor + 1, int(np.abs(offsets - (progress + radius)).argmin()))
    return min(next_index, len(offsets) - 1)


def alternatives(row, forward, remaining, arc, on_route):
    """Use a common suffix. A turn-back must not become an easy shortcut."""
    label = row["label"]
    current = float(remaining[row["node"]])
    if (
        label["stop"]
        or not math.isfinite(current)
        or (on_route and current + COST_TOLERANCE < arc)
    ):
        return
    # STOP can satisfy the metric before the last intermediate anchor.
    # Only abstain near the terminal phase, never at an earlier return visit.
    label["optional_stop"] = forward["label"]["stop"] and row["node"] in label["hits"]
    ids = row["rows"]
    after = remaining[ids]
    cost = row["geometry"][:, 7] + after
    near = (after < current - 1e-4) & (cost <= current + COST_TOLERANCE)
    near[label["positive"]] = False
    label["neutral_moves"] = frozenset(ids[i] for i in np.flatnonzero(near))


def annotate_traces(graph, traces):
    """Share distances between paraphrases. Bound the working set per building."""
    groups = {}
    for samples in traces:
        offsets = np.asarray([row["distance_m"] for row in samples])
        for i, row in enumerate(samples):
            if row["label"]["stop"]:
                continue
            j = horizon(offsets, i, offsets[i], graph.radius)
            dest = samples[j]
            groups.setdefault(dest["node"], []).append(
                (row, dest, offsets[j] - offsets[i])
            )
    if not groups:
        return
    reverse = reversed_arcs(graph)
    nodes = list(groups)
    for start in range(0, len(nodes), 128):
        targets = nodes[start : start + 128]
        costs = dijkstra(reverse, directed=True, indices=targets).astype("f")
        for key, remaining in zip(targets, costs, strict=True):
            for row, dest, arc in groups[key]:
                alternatives(row, dest, remaining, arc, on_route=True)
