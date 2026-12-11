"""Offline mask-level fusion, adapted to the native measured RGB-D surfaces.

Algorithm reference: PKU-EPIC/MaskClustering (CVPR 2024), commit
eb2d41c2267cde21966f4340c37b8cf94b05c23c, graph/construction.py,
graph/iterative_clustering.py, graph/node.py and utils/mask_backprojection.py.
This is an independent sparse implementation, not redistributed upstream code.

No inferred bounding-box interiors, category-only merge, or centroid cutoff.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

from .object_fusion import summarize_observations, landmark_hint_conflict
from .point_landmarks import point_only, merge_point_observations
from .mask_surface_refinement import refine_cluster, clipped_observation
from .surface_voxels import FIELD, GRAPH_FIELD, GRAPH_VOXEL_M, VOXEL_M, decode_surface, voxel_centers

PROTOCOL = "maskclustering_sparse_rgbd_v4_surface_refinement"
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


def _hash_neighbors(cells):
    """Exact 3cm-radius lookup on the fixed 2.5cm integer voxel lattice.

    Only the center and six face neighbors can lie within 3cm. Build
    links by packed integer key, with field-boundary checks to prevent
    carry/wrap into another axis. This replaces a full-scene KD tree,
    not the spatial matching radius.
    """
    mask = (1 << 21) - 1
    neighbors = {cell: [cell] for cell in cells}
    for cell, adjacent in neighbors.items():
        for shift in (0, 21, 42):
            if ((cell >> shift) & mask) == mask:
                continue
            other = cell + (1 << shift)
            found = neighbors.get(other)
            if found is not None:
                adjacent.append(other)
                found.append(cell)
    return neighbors


def _index(points, frame_ids, resolution):
    """Sparse point-in-mask matrix on a common scene point index.

    For fresh RGB-D use the original 3cm ball-query radius on 2.5cm
    measured cells. For historical 5cm cells only exact measured matches
    are used (there is no finer information in the archive).
    In one frame ambiguous multi-mask cells have no vote in that frame.
    """
    universe = set().union(*points)
    neighbors = None
    if resolution == GRAPH_VOXEL_M:
        neighbors = _hash_neighbors(universe)
    elif resolution < .03 and universe:
        # Retain the general metric implementation for nonstandard grids.
        ordered = sorted(universe)
        xyz = voxel_centers(ordered, resolution)
        near = cKDTree(xyz).query_ball_point(xyz, .03000001)
        neighbors = {cell: [ordered[j] for j in ids]
                     for cell, ids in zip(ordered, near)}
    canonical = []
    owners = defaultdict(dict)
    for idx, cells in enumerate(points):
        if neighbors is not None:
            ids = set()
            for cell in cells:
                ids.update(neighbors[cell])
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
    # Different raw masks can have exactly the same visibility and
    # containment evidence. Compute the consensus for that signature once.
    grouped = defaultdict(list)
    for i in sorted(nodes):
        node = nodes[i]
        grouped[frozenset(node.visible), frozenset(node.contained)].append(i)
    signatures = list(grouped)
    groups = list(grouped.values())
    cont = _incidence([c for _, c in signatures], len(frame_ids))
    support = (cont @ cont.T).tocoo()
    keep = (support.row <= support.col) & (support.data >= threshold * min_obs)
    edges = []
    # Only pairs sharing a containing mask can ever have a positive
    # consensus. Query their observer intersections directly instead
    # of materializing the entire co-visibility adjacency matrix.
    for ri, ci, upper in zip(support.row[keep], support.col[keep], support.data[keep]):
        if ri == ci and len(groups[ri]) < 2:
            continue
        av, ac = signatures[ri]
        bv, bc = signatures[ci]
        both = av & bv
        n = len(both)
        if n < min_obs or upper < threshold*n:
            continue
        witnesses = {frame_ids[m] for m in ac & bc} & both
        count = len(witnesses)
        if count/n >= threshold:
            pairs = (combinations(groups[ri], 2) if ri == ci
                     else product(groups[ri], groups[ci]))
            edges.extend((n, count, min(i,j), max(i,j)) for i,j in pairs)
    return sorted(edges, key=lambda e:(-e[0],-e[1],e[2],e[3]))


def _observer_schedule(visible, frame_count):
    """Exact positive co-visibility percentile schedule without an N×N matrix.

    Identical visibility sets have identical overlap counts. Count their
    multiplicities, including the diagonal and both pair directions, then
    accumulate a histogram in bounded sparse blocks. This preserves the
    original linear percentile and integer truncation.
    """
    counts = Counter(frozenset(v) for v in visible if v)
    if not counts:
        return []
    unique = list(counts)
    weights = np.asarray([counts[v] for v in unique], dtype=np.int64)
    incidence = _incidence(unique, frame_count)
    histogram = np.zeros(frame_count+1, dtype=np.int64)
    # Bound the number of pair entries in a block, even in densely co-visible
    # scenes. Products of group multiplicities remain exact integers.
    step = max(1, min(512, 1000000 // len(unique)))
    for start in range(0, len(unique), step):
        block = (incidence[start:start+step] @ incidence.T).tocoo()
        np.add.at(histogram, block.data,
                  weights[start+block.row] * weights[block.col])
    cumulative = np.cumsum(histogram)
    total = int(cumulative[-1])
    if not total:
        return []
    ranks = (total-1) * (np.arange(95, -1, -5, dtype=float)/100)
    low = np.floor(ranks).astype(np.int64)
    high = np.ceil(ranks).astype(np.int64)
    a = np.searchsorted(cumulative, low, side="right")
    b = np.searchsorted(cumulative, high, side="right")
    frac = ranks-low
    # Match NumPy's two-sided linear interpolation near integer boundaries.
    quantiles = np.where(frac < .5, a+(b-a)*frac, b-(b-a)*(1-frac))
    return sorted({max(1, int(x)) for x in quantiles}, reverse=True)


def _refresh_edges(edges, nodes, changed, frame_ids, threshold=.90):
    """Recompute only relations touching merged roots; retain all others.

    The inverted containing-mask index is built from current cluster
    membership, so indirect third-view support is retained even if raw
    surfaces are disjoint. Every possible new edge must share a containing
    mask with a changed root. The returned order is identical to _edges.
    """
    changed = changed & nodes.keys()
    retained = [e for e in edges if e[2] in nodes and e[3] in nodes
                and e[2] not in changed and e[3] not in changed]
    if not changed:
        return retained
    owners = defaultdict(set)
    for i, node in nodes.items():
        for witness in node.contained:
            owners[witness].add(i)
    for i in sorted(changed):
        candidates = set().union(*(owners[m] for m in nodes[i].contained))
        for j in candidates:
            if i == j or (j in changed and j < i):
                continue
            a,b = sorted((i,j))
            n, count, _ = _pair_consensus(nodes[a], nodes[b], frame_ids)
            if n and count/n >= threshold:
                retained.append((n,count,a,b))
    return sorted(retained, key=lambda e:(-e[0],-e[1],e[2],e[3]))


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


def _consolidate_mask_graph(entities, policy):
    """Fuse one raw observation per SAM landmark row and retain audit evidence."""
    started = perf_counter()
    ids = sorted(eid for eid, row in entities.items()
                 if row.get("source") == "sam31_rgbd" and row.get("kind") == "landmark" and not point_only(row))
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
    frame_positions = {}
    for f, obs in zip(frame_ids, observations):
        p = np.asarray(obs["values"].get("camera_xyz"),dtype=float)
        if p.shape == (3,) and np.isfinite(p).all():
            frame_positions[f] = p
    phase = {}
    t = perf_counter()
    canonical, owners = _index(points, frame_ids, resolution)
    phase["spatial_index"] = round(perf_counter()-t, 3)
    t = perf_counter()
    counts = _overlap_counts(canonical, owners)
    phase["overlap_counts"] = round(perf_counter()-t, 3)
    t = perf_counter()
    visible, contained, bad, splits = _mask_memberships(canonical, counts, frame_ids)
    del counts
    phase["mask_memberships"] = round(perf_counter()-t, 3)
    nodes = {i: _Node({i}, set(visible[i]), set(contained[i]))
             for i in range(len(ids)) if i not in bad}
    initial = len(entities)
    blocked = []
    blocked_count = 0
    merges = []
    iterations = []
    # Preserve the original schedule, including co-visible pairs without
    # supporting masks, but count duplicate visibility sets only once.
    t = perf_counter()
    schedule = _observer_schedule(visible, len(refs))
    phase["observer_schedule"] = round(perf_counter()-t, 3)
    t = perf_counter()
    edges = None
    changed = set()
    for min_obs in schedule:
        before = len(nodes)
        if edges is None:
            edges = _edges(nodes, frame_ids, .90, 1)
        elif changed:
            edges = _refresh_edges(edges, nodes, changed, frame_ids)
        changed = set()
        parents = {i:i for i in nodes}
        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i=parents[i]
            return i
        for observers, _, i, j in edges:
            if observers < min_obs:
                break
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
            changed.add(i)
            changed.discard(j)
            merges.append({"left": ids[i], "right": ids[j], "observers": n,
                           "supporters": support, "consensus": support/n,
                           "witness_views": [refs[f] for f in sorted(witnesses)]})
        iterations.append({"min_observers": min_obs, "before": before, "after": len(nodes)})
    phase["graph_clustering"] = round(perf_counter()-t, 3)
    clusters = []
    refinement = Counter()
    refinement_edits = []
    refinement_started = perf_counter()
    for i, node in sorted(nodes.items()):
        members = sorted(node.members)
        groups, report = refine_cluster(members, points, canonical, frame_ids,
                                        owners, node.visible, resolution, frame_positions)
        refinement.update(report)
        refinement["split_clusters"] += len(groups) > 1
        refinement["additional_candidates"] += len(groups)-1
        if len(members) == 1:
            continue
        originals = {k: entities[ids[k]] for k in members}
        for k in members:
            del entities[ids[k]]
        retained_members = set()
        for group, cells, pending in groups:
            group = sorted(group)
            if not group:
                continue
            # Preserve an original ID belonging to this component, rather
            # than copy a parent ID into several independently movable objects.
            keeper_idx = i if i in group else group[0]
            keeper = ids[keeper_idx]
            active = []
            used = []
            for k in group:
                kept = points[k] & cells
                if not kept and points[k]:
                    continue
                obs = clipped_observation(observations[k], kept, points[k], resolution)
                if obs is not observations[k]:
                    refinement_edits.append({"mask_id":ids[k], "retained_id":keeper,
                                             "reason":"point_or_component_filter",
                                             "original_observation":observations[k]})
                active.append(obs)
                used.append(k)
            if not active:
                continue
            retained_members.update(used)
            refinement["pending_candidates"] += bool(pending)
            row = originals[keeper_idx].copy()
            row["attributes"] = active
            rows = [originals[k] for k in used]
            for key in ("views", "anchors", "evidence_refs"):
                row[key] = sorted({v for r in rows for v in r.get(key, [])})
            row["instance_observations"] = len(row["views"])
            row["merged_entity_ids"] = [ids[k] for k in used]
            if pending:
                row["fusion_geometry_review_required"] = True
            if len(groups)>1 or report["ratio_removed"] or report["fragment_removed"] or report.get("statistical_removed") or pending:
                row["fusion_surface_refinement"] = {"source_cluster":ids[i],
                    "original_mask_count":len(members), "retained_mask_count":len(used),
                    "pending":bool(pending)}
            # Only actual retained points, not the union before cleaning.
            xyz = voxel_centers(set().union(*(points[k] & cells for k in used)), resolution)
            if len(xyz):
                bounds = np.quantile(xyz, [.05,.95], axis=0)
                row["position"] = bounds.mean(axis=0).tolist()
            if all(o["values"].get("category") for o in active):
                row["category"], row["confidence"], row["detector_evidence"] = summarize_observations(
                    active, policy)
            else:
                row["confidence"] = max(r.get("confidence", 0.) for r in rows)
            entities[keeper] = row
            clusters.append({"retained_id":keeper, "merged_ids":[ids[k] for k in used],
                             "observations":len(used), "position":row["position"]})
        if not retained_members:
            raise RuntimeError("surface refinement lost all source masks")
        for k in sorted(set(members)-retained_members):
            refinement_edits.append({"mask_id":ids[k], "source_cluster":ids[i],
                                     "reason":"unsupported_disconnected_fragment",
                                     "original_observation":observations[k]})
    refinement["edited_or_removed_masks"] = len(refinement_edits)
    refinement_seconds = round(perf_counter()-refinement_started, 3)
    rejected = []
    for i in sorted(bad):
        split, n = splits[i]
        rejected.append({"id": ids[i], "frame": observations[i]["frame"],
                         "split_views": split, "observed_views": n,
                         "category_hint": (observations[i]["values"].get("discovery_category") or
                                           observations[i]["values"].get("proposal_hint")),
                         "reason": "repeated_undersegmentation"})
        del entities[ids[i]]
    return {"protocol": PROTOCOL, "method": METHOD, "before": initial,
            "after": len(entities), "removed_entities": initial-len(entities),
            "merged_clusters": len(clusters), "clusters": clusters,
            "surface_merge_count": len(merges), "surface_merge_edges": merges,
            "blocked_distinct_count": blocked_count, "blocked_distinct_pairs": blocked,
            "blocked_distinct_samples_truncated": blocked_count > len(blocked),
            "undersegment_removed": len(rejected), "undersegment_observations": rejected,
            "missing_surface": sum(not p for p in points), "surface_field":field,
            "surface_resolution_m": resolution, "observations":len(ids),
            "observer_views":len(refs), "iterations":iterations,
            "surface_refinement":dict(refinement), "surface_refinement_seconds":refinement_seconds,
            "surface_refinement_edits":refinement_edits,
            "phase_seconds": {**phase, "surface_refinement": refinement_seconds},
            "elapsed_seconds":round(perf_counter()-started, 3)}


def consolidate_mask_graph(entities, policy):
    """Fuse measured SAM surfaces; keep point-only semantics out of the graph."""
    report = _consolidate_mask_graph(entities, policy)
    report["point_landmarks"] = merge_point_observations(entities, policy)
    report["after"] = len(entities)
    report["removed_entities"] = report["before"] - report["after"]
    return report


def compact_spatial_audit(report):
    """Keep counts and lineage in the map, raw evidence in the offline audit."""
    return {k:v for k,v in report.items() if k not in {"clusters", "surface_refinement_edits"}}


def observation_domain(row):
    """Only original RGB-D references mark the native geometry domain."""
    sources={o["frame"].partition(":")[2].startswith("original_")
             for o in row.get("attributes",[])}
    return "original" if sources=={True} else "simulator" if sources=={False} else "mixed"


def consolidate_mapping_instances(entities, policy, frames, nodes, *, render_primary=False):
    """Reuse MaskClustering and glass recovery independently in each source.

    No native point or mask may alter the simulator cluster graph. Both
    populations remain available for semantic validation and identity review.
    """
    from .point_landmarks import merge_glass_point_spaces
    if not render_primary:
        report=consolidate_mask_graph(entities,policy)
        report["glass_space_dedup"]=merge_glass_point_spaces(entities,policy,frames,nodes)
        report["after"]=len(entities)
        report["removed_entities"]=report["before"]-report["after"]
        return report
    native={eid:row for eid,row in entities.items() if observation_domain(row)=="original"}
    sim={eid:row for eid,row in entities.items() if eid not in native}
    if any(observation_domain(row)=="mixed" and row.get("source")=="sam31_rgbd"
           and row.get("attributes") for row in sim.values()):
        raise ValueError("render-primary fusion requires source-pure raw SAM observations")
    reports={}
    started=perf_counter()
    before=len(entities)
    for domain,group in (("simulator",sim),("original",native)):
        if not group:
            continue
        r=consolidate_mask_graph(group,policy)
        r["glass_space_dedup"]=merge_glass_point_spaces(group,policy,frames,nodes)
        r["after"]=len(group)
        r["removed_entities"]=r["before"]-r["after"]
        reports[domain]=r
    entities.clear()
    entities.update(sim)
    entities.update(native)
    # Preserve the established audit keys and exact per-source lineage.
    report={"protocol":PROTOCOL,"method":METHOD,"source_policy":"render_primary_v1",
            "before":before,"after":len(entities),"removed_entities":before-len(entities),
            "source_counts":{k:{"before":v["before"],"after":v["after"]} for k,v in reports.items()},
            "elapsed_seconds":round(perf_counter()-started,3)}
    for key in ("merged_clusters","surface_merge_count","blocked_distinct_count",
                "undersegment_removed","missing_surface","observations","observer_views",
                "surface_refinement_seconds"):
        report[key]=sum(r.get(key,0) for r in reports.values())
    for key in ("clusters","surface_merge_edges","blocked_distinct_pairs",
                "undersegment_observations","iterations","surface_refinement_edits"):
        report[key]=[item for r in reports.values() for item in r.get(key,[])]
    report["blocked_distinct_samples_truncated"]=any(r.get("blocked_distinct_samples_truncated") for r in reports.values())
    for key in ("surface_field","surface_resolution_m"):
        report[key]=next((r[key] for r in reports.values() if key in r),None)
    for key in ("surface_refinement","phase_seconds"):
        totals=Counter()
        for r in reports.values():
            totals.update(r.get(key,{}))
        report[key]=dict(totals)
    point_reports={k:r["point_landmarks"] for k,r in reports.items()}
    report["point_landmarks"]={"sources":point_reports,
        "protocol":next((r["protocol"] for r in point_reports.values() if "protocol" in r),"none"),
        **{key:sum(r.get(key,0) for r in point_reports.values())
           for key in ("observations","landmarks","approximate_xyz","view_only")},
        "merged_observations":[entry for r in point_reports.values()
                               for entry in r.get("merged_observations",[])]}
    glass=[r["glass_space_dedup"] for r in reports.values()]
    report["glass_space_dedup"]={"protocol":glass[0]["protocol"] if glass else "none",
        "max_distance_m":glass[0]["max_distance_m"] if glass else None,
        "groups":[g for r in glass for g in r["groups"]],
        "removed":sum(r["removed"] for r in glass)}
    return report
