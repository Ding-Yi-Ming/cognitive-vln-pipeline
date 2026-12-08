"""Measured-surface refinement after mask consensus (MaskClustering/OVIR-3D).

No mesh, label, RGB inference or inferred points. Keep rare independently
observed fragments, and preserve original observations for every edit.
"""
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .surface_voxels import FIELD, GRAPH_FIELD, VOXEL_M, GRAPH_VOXEL_M, encode_surface, voxel_centers

RADIUS_M = .10
MIN_NEIGHBORS = 4
POINT_RATIO = .50
MIN_COMPETING_VIEWS = 3


def density_components(cells, resolution, radius=RADIUS_M):
    """DBSCAN on measured voxel centers; isolated noise is never one object.

    Core connectivity is computed in sparse C routines, border points attach
    to their nearest core. Separate isolated cells remain separate.
    """
    ids = np.asarray(sorted(cells), dtype=np.int64)
    if len(ids) < MIN_NEIGHBORS:
        return [set(map(int, ids))] if len(ids) else []
    xyz = voxel_centers(ids, resolution)
    tree = cKDTree(xyz)
    core = tree.query_ball_point(xyz, radius+1e-9, return_length=True) >= MIN_NEIGHBORS
    core_ids = np.flatnonzero(core)
    labels = np.full(len(ids), -1, dtype=int)
    if len(core_ids):
        core_tree = cKDTree(xyz[core])
        pairs = core_tree.query_pairs(radius+1e-9, output_type="ndarray")
        graph = csr_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
                           shape=(len(core_ids), len(core_ids)))
        n, labels[core] = connected_components(graph, directed=False)
        other = np.flatnonzero(~core)
        if len(other):
            distances, neighbors = core_tree.query(xyz[other], distance_upper_bound=radius+1e-9)
            valid = np.isfinite(distances)
            labels[other[valid]] = labels[core_ids[neighbors[valid]]]
    else:
        n = 0
    groups = defaultdict(set)
    for i, (cell, label) in enumerate(zip(ids, labels)):
        groups[int(label) if label >= 0 else n+i].add(int(cell))
    return sorted(groups.values(), key=lambda p: (-len(p), min(p)))


def point_consensus(members, points, canonical, frame_ids, owners, visible, frame_positions=None):
    """Detection ratio over observable cluster views, not all camera frames.

    Only unambiguous *other* mask votes are negative evidence; ambiguous
    overlap, occlusion or missing detections do not count as contradictions.
    The ratio is measured on the existing ball-query index. Require three
    competing views; do not erase a majority of a cluster on weak evidence.
    """
    union = set().union(*(points[m] for m in members))
    if len(members) < 2 or len(visible) < MIN_COMPETING_VIEWS:
        return union, set(), False
    member_set = set(members)
    # The positive evidence can include ambiguous same-frame masks, but each
    # frame contributes at most one vote, irrespective of number of prompts.
    # First identify plausible contradictions. Avoid populating a frame
    # set for every surface cell in a large, repeatedly observed object.
    candidates = {cell for cell in union if sum(f in visible and m >= 0 and
                  m not in member_set for f,m in owners.get(cell,())) >= MIN_COMPETING_VIEWS}
    if not candidates:
        return union, set(), False
    positive = defaultdict(set)
    for m in members:
        f = frame_ids[m]
        for cell in canonical[m] & candidates:
            positive[cell].add(f)
    rejected = set()
    for cell in candidates:
        votes = positive[cell]
        other = {f for f, m in owners.get(cell, ()) if f in visible and
                 f not in votes and m >= 0 and m not in member_set}
        if len(other) < MIN_COMPETING_VIEWS or len(votes) / (len(votes)+len(other)) >= POINT_RATIO:
            continue
        if frame_positions is not None:
            locations = [frame_positions[f] for f in other if frame_positions.get(f) is not None]
            if len(locations) < 2:
                continue
            # Three image records from one position do not certify a
            # contradiction. Exact physical camera span, not grid bins.
            xyz = np.asarray(locations)
            if np.linalg.norm(xyz.max(axis=0)-xyz.min(axis=0)) < .25:
                continue
        rejected.add(cell)
    if len(rejected) > .40 * len(union):
        return union, set(), True
    return union-rejected, rejected, False


def refine_cluster(members, points, canonical, frame_ids, owners, visible, resolution, frame_positions=None):
    """Return independent groups of member masks and their retained raw cells.

    The strongest component is not automatically the sole object. Repeated
    independently dominant masks support multiple components. A single mask
    with clear independent coverage is also retained (pending review).
    Two substantial masks bridging components are evidence of a disconnected
    but single physical object; do not split blindly.
    """
    members = sorted(members)
    union, rejected, pending = point_consensus(members, points, canonical, frame_ids, owners, visible, frame_positions)
    if not union:
        return [(members, union, pending)], {"ratio_removed": 0, "fragment_removed": 0, "components": 0}
    if len(members) == 1:
        # Never turn one observation into several confirmed physical objects.
        return [(members, union, pending)], {"ratio_removed": 0, "fragment_removed": 0, "components": 1}
    components = density_components(union, resolution)
    index = {cell: i for i, cells in enumerate(components) for cell in cells}
    hist = {}
    dominant = defaultdict(list)
    for m in members:
        counts = Counter(index[c] for c in points[m] if c in index)
        hist[m] = counts
        if counts:
            k = min(counts, key=lambda i: (-counts[i], i))
            if counts[k] / sum(counts.values()) >= .50:
                dominant[k].append(m)
    substantial = {i for i, pts in enumerate(components) if len(pts) >= MIN_NEIGHBORS}
    parents = list(range(len(components)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    # Substantial repeated co-observation, not simple bounding-box proximity.
    bridges = defaultdict(set)
    for m, counts in hist.items():
        total = sum(counts.values())
        large = [i for i, n in counts.items() if i in substantial and
                 n >= .20 * total and n >= .15 * len(components[i])]
        for j, a in enumerate(sorted(large)):
            for b in sorted(large)[j+1:]:
                bridges[a,b].add(frame_ids[m])
    def independent(a, b):
        return all(len({frame_ids[m] for m in dominant[i]
                        if hist[m].get(j,0) < .10*sum(hist[m].values())}) >= 2
                   for i,j in ((a,b),(b,a)))
    for (a,b), frames in sorted(bridges.items(), key=lambda item: -len(item[1])):
        if len(frames) < 2 or root(a) == root(b):
            continue
        left = [i for i in substantial if root(i) == root(a)]
        right = [i for i in substantial if root(i) == root(b)]
        if not any(independent(i,j) for i in left for j in right):
            parents[root(b)] = root(a)
    groups = defaultdict(set)
    for i, cells in enumerate(components):
        groups[root(i)].update(cells)
    memberships = defaultdict(list)
    purity = {}
    for m, counts in hist.items():
        combined = Counter()
        for i,n in counts.items():
            combined[root(i)] += n
        if combined:
            k = min(combined, key=lambda i: (-combined[i], i))
            memberships[k].append(m)
            purity[m] = combined[k]/sum(combined.values())
    if not memberships:
        return [(members, union, True)], {"ratio_removed": len(rejected), "fragment_removed": 0,
                                         "components": len(components)}
    group_views = {k: len({frame_ids[m] for m in ms if purity[m] >= .50})
                   for k,ms in memberships.items()}
    primary = max(memberships, key=lambda k: (group_views[k], len(groups[k]), -k))
    primary_strong = group_views[primary] >= 2
    retained = []
    removed = set()
    unresolved = pending or not primary_strong
    for k, cells in sorted(groups.items(), key=lambda kv: (kv[0] != primary, kv[0])):
        ms = memberships[k]
        if k == primary:
            continue
        independently_observed = any(purity[m] >= .70 and len(points[m] & cells) >= .30*len(cells)
                                     for m in ms)
        if group_views.get(k,0) >= 2 or independently_observed:
            retained.append((ms, cells, group_views.get(k,0) < 2))
        elif (primary_strong and len(cells) < .20 * len(union) and
              len(removed)+len(cells) <= .40 * len(union)):
            # Unsupported small disconnected points do not enlarge the main
            # object. Original masks are kept in the external lineage audit.
            removed.update(cells)
        else:
            # A large, ambiguous component is not silently discarded.
            groups[primary].update(cells)
            memberships[primary].extend(ms)
            unresolved = True
    main = (memberships[primary], groups[primary], unresolved)
    refined, statistical_removed = [], 0
    for ms, cells, pending in [main, *retained]:
        cleaned, removed_outliers = statistical_cleanup(ms, cells, points, frame_ids, resolution)
        statistical_removed += removed_outliers
        refined.append((ms, cleaned, pending))
    return refined, {"ratio_removed": len(rejected), "fragment_removed": len(removed),
                     "statistical_removed": statistical_removed, "components": len(components)}


def statistical_cleanup(members, cells, points, frame_ids, resolution):
    """Upstream 20-neighbor/2-sigma filter, constrained to weak isolated points.

    Never delete a repeatedly observed point or entire mask based on density,
    and never penalize a small/sparse candidate solely because of point count.
    Applied after component assignment, so a legitimate rare component is
    not treated as an outlier of a large neighboring object.
    """
    if len(cells) < 25 or len({frame_ids[m] for m in members}) < 3:
        return cells, 0
    ids = np.asarray(sorted(cells), dtype=np.int64)
    xyz = voxel_centers(ids, resolution)
    distances, _ = cKDTree(xyz).query(xyz, k=21)
    mean = distances[:,1:].mean(axis=1)
    threshold = max(.10, float(mean.mean()+2*mean.std()))
    candidate = set(map(int, ids[mean > threshold]))
    if not candidate or len(candidate) > .05*len(cells):
        return cells, 0
    votes = defaultdict(set)
    for m in members:
        for cell in points[m] & candidate:
            votes[cell].add(frame_ids[m])
    remove = {cell for cell in candidate if len(votes[cell]) <= 1}
    # Protect even a single rare mask's entire independent support.
    kept = cells-remove
    if any((points[m] & cells) and not (points[m] & kept) for m in members):
        return cells, 0
    return kept, len(remove)


def clipped_observation(observation, kept, original, resolution):
    """Recompute both active surface grids/XYZ from retained measured cells.

    Keep the original polygon and detector evidence unchanged. Caller writes
    the original observation to the offline audit when clipping occurs.
    """
    if not kept or kept == original:
        return observation
    xyz = voxel_centers(kept, resolution)
    values = dict(observation["values"])
    if resolution == GRAPH_VOXEL_M:
        values[GRAPH_FIELD] = encode_surface(xyz, GRAPH_VOXEL_M)
    values[FIELD] = encode_surface(xyz, VOXEL_M)
    bounds = np.quantile(xyz, [.05,.95], axis=0)
    values["center_xyz"] = np.median(xyz, axis=0).tolist()
    values["bounds_xyz"] = bounds.tolist()
    values["fusion_surface_refinement"] = {"original_cells":len(original), "retained_cells":len(kept),
                                            "resolution_m":resolution}
    return {**observation, "values":values}
