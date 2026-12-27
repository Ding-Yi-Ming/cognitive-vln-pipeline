"""Physical history and counterfactual paths on the executor's directed graph."""

from functools import lru_cache

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


@lru_cache(maxsize=768)
def roads(index):
    """Only physical edges enter this table. Keep the large matrices on the host."""
    graph = index.graph
    n = len(index.rows)
    src, dst, length, heading, exits = [], [], [], [], []
    for a, row in enumerate(index.rows):
        directions = []
        for v, edge in graph.links[row].items():
            src.append(a)
            dst.append(index.column[v])
            length.append(edge.length)
            # Identical heading convention to RouteState.advance, including
            # curved corridors and vertical segments at either end.
            delta = np.diff(np.asarray(edge.path, dtype=np.float64)[:, [0, 2]], axis=0)
            norm = np.linalg.norm(delta, axis=1)
            unit = delta[norm > 1e-6] / norm[norm > 1e-6, None]
            heading.append(unit[-1] if len(unit) else (0., 0.))
            if len(unit):
                directions.append(unit[0])
        exits.append(directions)
    width = max(1, max(map(len, exits)))
    turns = np.zeros((n, width, 2), np.float32)
    for i, values in enumerate(exits):
        if values:
            turns[i, :len(values)] = values
    matrix = csr_matrix((length, (src, dst)), shape=(n, n))
    # Never confuse the edge count on the metric shortest path with a lower
    # bound on the number of edges on ANY possible continuation.
    meters = dijkstra(matrix, directed=True).astype(np.float32)
    hops = dijkstra(matrix, directed=True, unweighted=True).clip(max=255).astype(np.uint8)
    ids = np.asarray(src, dtype=np.int64) * n + np.asarray(dst, dtype=np.int64)
    order = ids.argsort()
    attrs = np.zeros((len(ids)+1, 3), np.float32)
    if len(ids):
        attrs[:-1, :2] = np.asarray(heading)[order]
        attrs[:-1, 2] = np.asarray(length)[order]
    return meters, hops, np.sort(ids), attrs, turns


@lru_cache(maxsize=4)
@torch.inference_mode(False)
def device_roads(index, device):
    """Cache the policy's distance feature once per resident graph, never learned values."""
    meters, hops, _, _, turns = roads(index)
    distance = torch.as_tensor(meters, device=device)
    log_distance = distance.masked_fill(~distance.isfinite(), 0).log1p()
    return log_distance, torch.as_tensor(hops, device=device), torch.as_tensor(turns, device=device)


def tree_rows(index, histories, parent, device, budget):
    """History prefix and a shared Dijkstra tree per decision, never a future label.

    The real prefix occupies [0,T), right padded. Row T+j represents the
    hypothetical arrival at geometry column j. Its ancestors never include
    a sibling, even when two routes have identical metric lengths.
    """
    b, n = parent.shape
    t = max(map(len, histories))
    prefix = np.zeros((b, t), np.int64)
    sizes = np.asarray(list(map(len, histories)), np.int64)
    if not sizes.min() or sizes.max() > budget+1:
        raise ValueError("Physical history outside move budget")
    for i, seq in enumerate(histories):
        prefix[i, :len(seq)] = [index.column[u] for u in seq]
    row = np.arange(b)
    now = prefix[row, sizes-1]
    nodes = np.concatenate((prefix, np.broadcast_to(np.arange(n), (b, n))), axis=1)
    prev = np.concatenate((prefix[:, :1], prefix[:, :-1], parent), axis=1)
    meters, _, keys, values, _ = roads(index)
    lookup = prev*n + nodes
    edge = keys.searchsorted(lookup)
    valid = np.concatenate((np.arange(t)[None, :] < sizes[:, None],
                            np.isfinite(meters[now])), axis=1)
    need = valid & (prev != nodes)
    if not np.array_equal(keys[edge[need]], lookup[need]):
        raise ValueError("Arrival is missing a directed edge")
    attrs = values[np.where(need, edge, len(keys))]
    # Immediate parent in the *event* sequence, not the geometry column.
    back = np.concatenate((np.broadcast_to(np.maximum(np.arange(t)-1, 0), (b, t)),
                           np.where(parent == now[:, None], sizes[:, None]-1, parent+t)), axis=1)
    # Pointer doubling also handles a purely vertical arrival: inherit the
    # last actual heading, with the initial rotation as the final fallback.
    inherit = np.where((attrs[:, :, :2] != 0).any(-1), np.arange(t+n), back)
    for _ in range((budget+1).bit_length()):
        inherit = np.take_along_axis(inherit, inherit, axis=1)
    heading = attrs[row[:, None], inherit, :2]
    # Depth of the executor path, including its exact tie breaking.
    depth = ((np.arange(n) != now[:, None]) & valid[:, t:]).astype(np.int64)
    ancestor = parent
    for _ in range((budget+1).bit_length()):
        depth = depth + np.take_along_axis(depth, ancestor, axis=1)
        ancestor = np.take_along_axis(ancestor, ancestor, axis=1)
    depth[~valid[:, t:]] = budget+1
    time = np.concatenate((np.broadcast_to(np.arange(t), (b, t)),
                           sizes[:, None]-1+depth), axis=1)
    # Invalid slots are masked at both ends; they never affect active queries.
    return {k: torch.as_tensor(v).to(device, non_blocking=True) for k, v in dict(
        nodes=nodes, previous=prev, back=back, heading=heading, lengths=attrs[..., 2].copy(),
        time=time, depth=depth, prefix=sizes, valid=valid[:, :t],
    ).items()} | {"max_depth": int(np.minimum(depth[valid[:, t:]], budget).max(initial=0))}


def ancestry(tree, parents, budget):
    """True where an attention query can see a past event on its own path."""
    size = tree["prefix"]
    b, n = parents.shape
    t = tree["valid"].shape[1]
    axis = torch.arange(t+n, device=size.device)
    mask = torch.zeros((b, t+n, t+n), dtype=torch.bool, device=size.device)
    mask[:, :, :t] = tree["valid"][:, None] & (axis[:, None] >= axis[:t])
    # Construct root-to-leaf ancestry by following the compact parent
    # table. Repeated writes to a cell are all True. Exclude the virtual root.
    level = axis[t:] - t
    level = level.expand(b, -1)
    root = tree["nodes"].gather(1, size[:, None]-1)
    count = min(budget, n)
    # Only valid paths are scored. Stop walking at the deepest active path.
    for _ in range(min(count, tree["max_depth"])):
        mask[:, t:, t:].scatter_(2, level[..., None], True)
        level = parents.gather(1, level)
    mask[:, t:, t:].scatter_(2, root[:, None].expand(-1, n, -1), False)
    return mask
