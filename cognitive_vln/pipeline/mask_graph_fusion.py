"""Offline mask-level fusion, adapted to the native measured RGB-D surfaces.

Algorithm reference: PKU-EPIC/MaskClustering (CVPR 2024), commit
eb2d41c2267cde21966f4340c37b8cf94b05c23c, graph/construction.py,
graph/iterative_clustering.py, graph/node.py and utils/mask_backprojection.py.
This is an independent sparse implementation, not redistributed upstream code.

No inferred bounding-box interiors, category-only merge, or centroid cutoff.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

from .object_fusion import summarize_observations, landmark_hint_conflict
from .surface_voxels import FIELD, GRAPH_FIELD, GRAPH_VOXEL_M, VOXEL_M, decode_surface, voxel_centers

PROTOCOL = "maskclustering_sparse_rgbd_v1"
METHOD = "maskclustering"


@dataclass
class _Node:
    members: set
    visible: set
    contained: set


def _measured(obs, field):
    v = obs["values"]
    return (frozenset() if v.get("possible_reflection") else
            decode_surface(v.get(field) or ""))


def _index(points, frame_ids, resolution):
    """Sparse point-in-mask matrix on a common scene point index.

    For fresh RGB-D use the original 3cm ball-query radius on 2.5cm
    measured cells. For historical 5cm cells only exact measured matches
    are used (there is no finer information in the archive).
    In one frame ambiguous multi-mask cells have no vote in that frame.
    """
    universe = sorted(set().union(*points))
    neighbors = None
    if resolution < .03 and universe:
        xyz = voxel_centers(universe, resolution)
        neighbors = cKDTree(xyz).query_ball_point(xyz, .03000001)
        lookup = dict(zip(universe, range(len(universe))))
    canonical = []
    owners = defaultdict(dict)
    for idx, cells in enumerate(points):
        if neighbors is not None:
            ids = {universe[j] for cell in cells for j in neighbors[lookup[cell]]}
        else:
            ids = cells
        canonical.append(ids)
        frame = frame_ids[idx]
        for cell in ids:
            old = owners[cell].get(frame)
            owners[cell][frame] = idx if old is None or old == idx else -1
    # Retain unambiguous votes only; never compare image rectangles alone.
    return canonical, {cell: tuple((f, m) for f, m in fs.items() if m >= 0)
                       for cell, fs in owners.items()}


def _overlap_counts(points, owners):
    """Sparse matrix equivalent to the upstream point-in-mask table."""
    scene = {cell: i for i, cell in enumerate(owners)}
    n = len(points)
    def sparse_columns(columns):
        lengths = np.asarray([len(x) for x in columns], dtype=np.int64)
        rows = np.fromiter((scene[p] for column in columns for p in column),
                           dtype=np.int32, count=int(lengths.sum()))
        cols = np.repeat(np.arange(n, dtype=np.int32), lengths)
        return csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                          shape=(len(scene), n))
    owned = [[] for _ in points]
    for cell, occurrences in owners.items():
        for _, mid in occurrences:
            owned[mid].append(cell)
    return (sparse_columns(points).T @ sparse_columns(owned)).tocsr()


def _mask_memberships(points, counts, frame_ids):
    """Same containment/visibility decision as upstream process_one_mask.

    Thresholds follow Matterport3D config: visibility .3, containment .8,
    undersegmentation .3. Require repeated split evidence before dropping a
    proposal; a single ambiguous view must not erase a rare small object.
    """
    visible, contained, bad, splits = [], [], set(), {}
    for i, cells in enumerate(points):
        hist = {}
        start, end = counts.indptr[i:i+2]
        for mask, n in zip(counts.indices[start:end], counts.data[start:end]):
            frame = frame_ids[mask]
            old = hist.get(frame)
            if old is None:
                hist[frame] = [int(n), int(n), int(mask)]
            else:
                old[0] += int(n)
                if n > old[1]:
                    old[1], old[2] = int(n), int(mask)
        observers, supporters = set(), set()
        split, n = 0, 0
        for frame, (n_visible, count, winner) in hist.items():
            if n_visible < max(min(3, len(cells)), .30 * len(cells)):
                continue
            n += 1
            if count / n_visible > .80:
                observers.add(frame)
                supporters.add(winner)
            else:
                split += 1
        if n >= 3 and split >= 2 and split / n > .30:
            bad.add(i)
            splits[i] = (split, n)
        visible.append(observers)
        contained.append(supporters)
    for i in range(len(points)):
        invalid = contained[i] & bad
        if invalid:
            visible[i].difference_update(frame_ids[m] for m in invalid)
            contained[i].difference_update(invalid)
    return visible, contained, bad, splits


def _incidence(sets, width):
    lengths = np.asarray([len(x) for x in sets], dtype=np.int64)
    indices = np.fromiter((x for row in sets for x in row), dtype=np.int32,
                          count=int(lengths.sum()))
    indptr = np.r_[0, np.cumsum(lengths)]
    matrix = csr_matrix((np.ones(len(indices), dtype=np.int32), indices, indptr),
                        shape=(len(sets), width))
    matrix.sort_indices()
    return matrix


def _pair_consensus(a, b, frame_ids):
    both = a.visible & b.visible
    witnesses = {frame_ids[m] for m in a.contained & b.contained} & both
    return len(both), len(witnesses), witnesses


def _edges(nodes, frame_ids, threshold, min_obs):
    """Sparse version of upstream two incidence matrix products.

    Shared contained-mask count is an upper bound on distinct witness views.
    Check actual distinct frame counts before adding each edge.
    """
    if len(nodes) < 2:
        return []
    ids = sorted(nodes)
    vis = _incidence([nodes[i].visible for i in ids], max(frame_ids)+1)
    cont = _incidence([nodes[i].contained for i in ids], len(frame_ids))
    observers = (vis @ vis.T).tocsr()
    support = (cont @ cont.T).tocoo()
    keep = support.row < support.col
    r, c, values = support.row[keep], support.col[keep], support.data[keep]
    if not len(r):
        return []
    n = np.asarray(observers[r,c]).ravel()
    keep = (n >= min_obs) & (values >= threshold*n)
    edges=[]
    for ri, ci in zip(r[keep], c[keep]):
        i,j=ids[ri],ids[ci]
        n, count, _ = _pair_consensus(nodes[i],nodes[j],frame_ids)
        if n >= min_obs and count/n >= threshold:
            edges.append((n,count,i,j))
    return sorted(edges, key=lambda e:(-e[0],-e[1],e[2],e[3]))


def _contradicts(a, b, observations, visible, contained, frame_ids):
    """Hard veto explicit discovery conflicts and repeated disjoint masks.

    Unlike unconditional connected components, do not let one uncertain
    bridge merge two objects consistently separated in common views.
    """
    for i in a:
        for j in b:
            x, y = observations[i], observations[j]
            if landmark_hint_conflict(x["values"], y["values"], same_view=frame_ids[i] == frame_ids[j]):
                return True
            jointly = visible[i] & visible[j]
            if len(jointly) < 2:
                continue
            agreement = {frame_ids[k] for k in contained[i] & contained[j]} & jointly
            if len(jointly - agreement) >= 2 and len(agreement) / len(jointly) < .5:
                return True
    return False


def consolidate_mask_graph(entities, policy, *, scene_evidence=None):
    """Fuse one raw observation per SAM landmark row and retain audit evidence."""
    started = perf_counter()
    ids = sorted(eid for eid, row in entities.items()
                 if row.get("source") == "sam31_rgbd" and row.get("kind") == "landmark")
    observations = []
    for eid in ids:
        attrs = entities[eid].get("attributes", [])
        if len(attrs) != 1:
            raise ValueError("mask graph requires raw mask observations, not previously fused entities")
        observations.append(attrs[0])
    fine = any(o["values"].get(GRAPH_FIELD) for o in observations)
    field, resolution = (GRAPH_FIELD, GRAPH_VOXEL_M) if fine else (FIELD, VOXEL_M)
    points = [_measured(o, field) for o in observations]
    # Each frame:view is an observer. Multiple masks on that view are not
    # multiple votes, even after unioning nodes.
    refs = sorted({o["frame"] for o in observations})
    frame_lookup = {ref: i for i, ref in enumerate(refs)}
    frame_ids = [frame_lookup[o["frame"]] for o in observations]
    if scene_evidence is None:
        canonical, owners = _index(points, frame_ids, resolution)
        counts = _overlap_counts(canonical, owners)
        visible, contained, bad, splits = _mask_memberships(canonical, counts, frame_ids)
        del owners
    else:
        visible, contained, bad, splits = scene_evidence.memberships(points, refs, frame_ids, resolution)
    nodes = {i: _Node({i}, set(visible[i]), set(contained[i]))
             for i in range(len(ids)) if i not in bad}
    initial = len(entities)
    blocked = []
    blocked_count = 0
    merges = []
    iterations = []
    # The original schedule is derived from all nonzero observer counts,
    # including pairs with no supporting masks. Recompute after clustering.
    vv = _incidence(visible, len(refs))
    positive = (vv @ vv.T).data
    schedule = (sorted({max(1, int(x)) for x in np.percentile(
        positive, list(range(95, -1, -5)))}, reverse=True) if len(positive) else [])
    del vv, positive
    for min_obs in schedule:
        before = len(nodes)
        edges = _edges(nodes, frame_ids, .90, min_obs)
        parents = {i:i for i in nodes}
        def root(i):
            while parents[i] != i:
                i=parents[i]
            return i
        for _, _, i, j in edges:
            i,j=root(i),root(j)
            if i==j:
                continue
            a,b=nodes[i],nodes[j]
            n,support,witnesses=_pair_consensus(a,b,frame_ids)
            if n < min_obs or support/n < .90:
                continue
            if support < 2:
                # Only allow a singleton witness with direct bilateral
                # measured surface overlap; never a one-frame bridge alone.
                pa = set().union(*(points[k] for k in a.members))
                pb = set().union(*(points[k] for k in b.members))
                common = len(pa & pb)
                if (common < min(12, min(len(pa), len(pb))) or
                    common / max(1, min(len(pa), len(pb))) < .65 or
                    common / max(1, max(len(pa), len(pb))) < .25):
                    continue
            if _contradicts(a.members, b.members, observations, visible, contained, frame_ids):
                blocked_count += 1
                if len(blocked) < 10000:
                    blocked.append([ids[i], ids[j]])
                continue
            nodes[i] = _Node(a.members | b.members, a.visible | b.visible, a.contained | b.contained)
            parents[j]=i
            del nodes[j]
            merges.append({"left": ids[i], "right": ids[j], "observers": n,
                           "supporters": support, "consensus": support/n,
                           "witness_views": [refs[f] for f in sorted(witnesses)]})
        iterations.append({"min_observers": min_obs, "before": before, "after": len(nodes)})
    recovered = []
    if scene_evidence is not None:
        # The original implementation removes under-segmented proposals.
        # Directed SAM masks can instead over-segment the object in other views.
        # Restore a split mask only to a uniquely supported cluster, never use
        # it as a bridge between two clusters; otherwise retain for review.
        for k in sorted(bad):
            candidate = _Node({k}, visible[k], contained[k])
            matches = []
            for i,node in nodes.items():
                n,support,witnesses = _pair_consensus(candidate,node,frame_ids)
                if support < 2 or support/max(1,n) < .90:
                    continue
                a=points[k]
                b=set().union(*(points[m] for m in node.members))
                common=len(a & b)
                if (common < min(12,len(a),len(b)) or common/max(1,min(len(a),len(b))) < .65
                        or common/max(1,max(len(a),len(b))) < .25):
                    continue
                if _contradicts({k},node.members,observations,visible,contained,frame_ids):
                    continue
                matches.append((i,witnesses))
            if len(matches)==1:
                i,witnesses=matches[0]
                # Only extend membership: do not newly create merge witnesses.
                nodes[i].members.add(k)
                recovered.append({"id":ids[k],"retained_id":ids[i],
                                  "witness_views":[refs[f] for f in sorted(witnesses)]})
        bad = bad - {ids.index(r["id"]) for r in recovered}
    clusters = []
    for i, node in sorted(nodes.items()):
        members = sorted(node.members)
        if len(members) < 2:
            continue
        keeper = ids[i]
        rows = [entities[ids[k]] for k in members]
        row = entities[keeper]
        row["attributes"] = [observations[k] for k in members]
        for key in ("views", "anchors", "evidence_refs"):
            row[key] = sorted({v for r in rows for v in r.get(key, [])})
        row["instance_observations"] = len(row["views"])
        row["merged_entity_ids"] = [ids[k] for k in members]
        # The center of the robust observed extent, not the median of
        # potentially highly biased local visible-surface centers.
        xyz = voxel_centers(set().union(*(points[k] for k in members)), resolution)
        if len(xyz):
            bounds = np.quantile(xyz, [.05,.95], axis=0)
            row["position"] = bounds.mean(axis=0).tolist()
        if all(o["values"].get("category") for o in row["attributes"]):
            row["category"], row["confidence"], row["detector_evidence"] = summarize_observations(
                row["attributes"], policy)
        else:
            row["confidence"] = max(r.get("confidence", 0.) for r in rows)
        clusters.append({"retained_id": keeper, "merged_ids": [ids[k] for k in members],
                         "observations": len(members), "position": row["position"]})
        for k in members:
            if k != i:
                del entities[ids[k]]
    rejected = []
    for i in sorted(bad):
        split, n = splits[i]
        rejected.append({"id": ids[i], "frame": observations[i]["frame"],
                         "split_views": split, "observed_views": n,
                         "category_hint": observations[i]["values"].get("discovery_category"),
                         "reason": "repeated_undersegmentation"})
        if scene_evidence is None:
            del entities[ids[i]]
        else:
            entities[ids[i]]["experimental_geometry_pending"] = "repeated_undersegmentation"
    return {"protocol": PROTOCOL, "method": METHOD, "before": initial,
            "after": len(entities), "removed_entities": initial-len(entities),
            "merged_clusters": len(clusters), "clusters": clusters,
            "surface_merge_count": len(merges), "surface_merge_edges": merges,
            "blocked_distinct_count": blocked_count, "blocked_distinct_pairs": blocked,
            "blocked_distinct_samples_truncated": blocked_count > len(blocked),
            "undersegment_removed": len(rejected) if scene_evidence is None else 0, "undersegment_observations": rejected,
            **({"scene_evidence": scene_evidence.stats,
                "undersegment_pending": len(rejected), "undersegment_recovered": recovered}
               if scene_evidence is not None else {}),
            "missing_surface": sum(not p for p in points), "surface_field":field,
            "surface_resolution_m": resolution, "observations":len(ids),
            "observer_views":len(refs), "iterations":iterations,
            "elapsed_seconds":round(perf_counter()-started, 3)}
