"""Point-only visual landmarks; no depth completion, plane or surface fusion.

A point is an approximate acquired depth sample near the mask, not a measured
object extent. Prefer foreground but allow weaker local depth proxies.
New mapping rejects observations without any local measured point; historical
point-only artifacts remain readable.
"""
from math import dist

import numpy as np

from ..habitat import camera_points

POINT_MODE = "semantic_point_only_v1"


def point_only(row):
    return row.get("localization_mode") == POINT_MODE


def point_from_mask(depth, v, u, valid, camera, max_depth):
    """Use a measured nearby point; only the preferred path certifies foreground."""
    from scipy.ndimage import distance_transform_edt
    depth = np.asarray(depth)
    z = depth[v, u]
    valid = np.asarray(valid, dtype=bool) & np.isfinite(z) & (z > .15) & (z < max_depth)
    info = {"method": POINT_MODE, "mask_pixels": len(u),
            "valid_depth_pixels": int(np.count_nonzero(valid)), "point_depth_pixels": 0}

    def choose(ys, xs, values, ids, reason):
        k = int(ids[np.argmin((xs[ids]-np.median(xs[ids]))**2 +
                               (ys[ids]-np.median(ys[ids]))**2)])
        point = camera_points(xs[k:k+1], ys[k:k+1], values[k:k+1], camera)[0].tolist()
        return point, {**info, "point_reason": reason, "point_depth_pixels": len(ids),
                       "median_range_m": float(dist(point, camera["position"]))}

    if not len(u):
        return None, {**info, "point_reason": "empty_mask"}
    h, w = depth.shape
    span = max(np.ptp(u), np.ptp(v))
    pad = max(2, min(16, int(.1 * span)))
    y0, y1 = max(0, int(v.min()) - pad), min(h, int(v.max()) + pad + 1)
    x0, x1 = max(0, int(u.min()) - pad), min(w, int(u.max()) + pad + 1)
    exterior = np.ones((y1-y0, x1-x0), bool)
    exterior[v-y0, u-x0] = False
    rim = depth[y0:y1, x0:x1][exterior]
    rim = rim[np.isfinite(rim) & (rim > .15) & (rim < max_depth)]
    if len(rim) >= 3:
        ids = np.flatnonzero(valid & (z < float(np.median(rim)) - .08))
        if len(ids):
            median_z = float(np.median(z[ids]))
            band = ids[np.abs(z[ids]-median_z) <= max(.08, .04*median_z)]
            if len(band) >= 3:
                return choose(v, u, z, band, "approximate_measured_foreground")
            if len(band):
                return choose(v, u, z, band, "approximate_sparse_foreground")
    ids = np.flatnonzero(valid)
    if len(ids):
        # Prefer a near-depth cluster over transmitted distant background.
        near = float(np.quantile(z[ids], .20))
        nearest = int(ids[np.argmin(np.abs(z[ids]-near))])
        band = ids[np.abs(z[ids]-z[nearest]) <= max(.08, .04*float(z[nearest]))]
        return choose(v, u, z, band, "approximate_mask_depth")
    # No mask depth: use a measured return immediately outside the silhouette.
    # This is a low-confidence nearby proxy, never measured object geometry.
    radius = max(2, min(32, int(np.ceil(.15 * span))))
    y0, y1 = max(0, int(v.min())-radius), min(h, int(v.max())+radius+1)
    x0, x1 = max(0, int(u.min())-radius), min(w, int(u.max())+radius+1)
    exterior = np.ones((y1-y0, x1-x0), bool)
    exterior[v-y0, u-x0] = False
    gap = distance_transform_edt(exterior)
    patch = depth[y0:y1, x0:x1]
    eligible = exterior & (gap <= radius) & np.isfinite(patch) & (patch > .15) & (patch < max_depth)
    if eligible.any():
        closest = float(gap[eligible].min())
        ys, xs = np.nonzero(eligible & (gap <= closest + 1.))
        values = patch[ys, xs]
        return choose(ys+y0, xs+x0, values, np.arange(len(xs)), "approximate_neighbor_depth")
    return None, {**info, "point_reason": "no_local_measured_depth"}


def representative_point(observations):
    """Keep an acquired point, not an invented mean or object bounding box."""
    points = [o["values"]["center_xyz"] for o in observations
              if o["values"].get("center_xyz") is not None]
    if not points:
        return None
    median = np.median(points, axis=0)
    return min(points, key=lambda p: dist(p, median))


def merge_point_observations(entities, policy, max_gap=.35):
    """Conservative same-hint point deduplication outside MaskClustering.

    Never merge co-visible masks, unlocalized observations, or a point that
    matches several possible identities. Every measured point of a cluster
    must agree; do not chain distant points. Duplicates are preferable to
    wrongly collapsing distinct objects. Existing measured instances are
    never changed by a point observation.
    """
    from .object_fusion import summarize_observations
    raw = sorted(eid for eid, row in entities.items() if point_only(row))
    kept = []
    merges = []
    def hint(row):
        values = row["attributes"][0]["values"]
        return values.get("proposal_hint") or values.get("discovery_category")
    for eid in raw:
        row = entities[eid]
        p, label = row["position"], hint(row)
        matches = []
        if p is not None and label:
            for other in kept:
                target = entities[other]
                if hint(target) != label or set(row["views"]) & set(target["views"]):
                    continue
                points = [o["values"].get("center_xyz") for o in target["attributes"]]
                if points and all(q is not None and dist(p, q) <= max_gap for q in points):
                    matches.append(other)
        if len(matches) != 1:
            kept.append(eid)
            continue
        other = matches[0]
        target = entities[other]
        target["attributes"].extend(row["attributes"])
        for field in ("views", "evidence_refs", "anchors"):
            target[field] = sorted(set(target[field]) | set(row[field]))
        target["position"] = representative_point(target["attributes"])
        target["instance_observations"] = len(target["views"])
        target["category"], target["confidence"], target["detector_evidence"] = summarize_observations(
            target["attributes"], policy)
        target.setdefault("merged_entity_ids", [other]).append(eid)
        merges.append({"retained_id": other, "merged_id": eid})
        del entities[eid]
    return {"protocol": POINT_MODE, "observations": len(raw), "landmarks": len(kept),
            "approximate_xyz": sum(entities[e]["position"] is not None for e in kept),
            "view_only": sum(entities[e]["position"] is None for e in kept),
            "merged_observations": merges}



GLASS_SPACE_PROTOCOL = "glass_point_distance_complete_link_v2"
GLASS_SPACE_M = 3.0


def glass_point_category(row):
    """Restrict the lossy spatial policy to explicitly glass point hypotheses."""
    if not point_only(row) or row.get("category") == "mirror":
        return None
    observations = row.get("detections", row.get("attributes", []))
    from .material_risk import MATERIAL_PROMPTS
    from ..sam31_detector import UNLABELED
    labels = []
    for obs in observations:
        v = obs["values"]
        if v.get("material_hint") != "glass":
            continue
        prompt = MATERIAL_PROMPTS.get(v.get("material_prompt"))
        label = prompt[0] if prompt else v.get("proposal_hint") or v.get("category")
        if label and label not in {"unlabeled",UNLABELED}:
            labels.append(label)
    if not labels:
        return None
    if row.get("category") not in (None, "unlabeled", UNLABELED):
        return row["category"]
    from collections import Counter
    votes=Counter(labels)
    return min(votes, key=lambda k: (-votes[k], k))


def captured_poses(refs, frames):
    """Actual recorded robot positions; never substitute an object XYZ."""
    return [(ref, frames[ref.split(":", 1)[0]]["pose"]["position"])
            for ref in sorted(set(refs))
            if ref.split(":", 1)[0] in frames and
            frames[ref.split(":", 1)[0]].get("pose", {}).get("position") is not None]


def glass_distance_groups(entities, frames, nodes, *, regions=None, confirmed_only=False):
    """Group same-class point-only glass hypotheses within 3 m horizontally.

    Use measured foreground points when both candidates have them; otherwise
    compare recorded robot observation positions on the same floor. Never
    compare a camera pose to an object point or use an entire room as a key.
    Every pair of constituent supports must satisfy the threshold, preventing
    transitive chains across stages. Unknown floor or position stays separate.
    """
    from collections import defaultdict
    from math import hypot
    regions=regions or {}
    station_cache={}
    def station_floor(p):
        key=tuple(p)
        if key not in station_cache:
            choices=[(dist(p,n["position"]),str(n["floor"])) for n in nodes.values()
                     if n.get("floor") is not None and n.get("adjacent")
                     and abs(p[1]-n["position"][1])<=.45]
            station_cache[key]=min(choices,default=(float("inf"),None))[1]
        return station_cache[key]
    def unique(positions):
        return [list(p) for p in sorted({tuple(map(float,p)) for p in positions
                    if p is not None and len(p)==3 and all(np.isfinite(p))})]
    def support(row):
        observations=row.get("detections",row.get("attributes",[]))
        points=unique([row.get("position"),*[o["values"].get("center_xyz") for o in observations]])
        refs=[o["frame"] for o in observations]
        refs.extend(row.get("evidence_refs",[]))
        poses=unique([p for _,p in captured_poses(refs,frames)])
        views=[v for v in row.get("views",[]) if isinstance(v,dict) and v.get("node") in nodes]
        if not poses:
            poses=unique([nodes[v["node"]]["position"] for v in views])
        floors={station_floor(p) for p in poses}
        floors.discard(None)
        floors.update(str(nodes[v["node"]]["floor"]) for v in views
                      if nodes[v["node"]].get("floor") is not None)
        owner=regions.get(row.get("region"),{}).get("floor")
        if not floors and owner is not None:
            floors.add(str(owner))
        if len(floors)!=1 or not (points or poses):
            return None
        return {"floor":next(iter(floors)),"points":points,"poses":poses}
    def compatible(a,b):
        if a["floor"]!=b["floor"]:
            return False
        if a["points"] and b["points"]:
            left,right=a["points"],b["points"]
        else:
            left,right=a["poses"],b["poses"]
        return bool(left and right) and all(hypot(p[0]-q[0],p[2]-q[2])<=GLASS_SPACE_M+1e-8
                                            for p in left for q in right)
    groups=defaultdict(list)
    ordered=sorted(entities,key=lambda eid:(entities[eid].get("position") is None,
                   -float(entities[eid].get("confidence") or 0),eid))
    for eid in ordered:
        row=entities[eid]
        label=glass_point_category(row)
        if not label or (confirmed_only and row.get("status") not in {"confirmed","corrected","gpt_observed"}):
            continue
        current=support(row)
        if current is None:
            continue
        # Carry the spatial supports of earlier merges so a later pass
        # cannot merge a distant original member through a nearer medoid.
        supports=[*row.get("glass_distance_supports",[]),current]
        if any(s["floor"]!=current["floor"] for s in supports):
            continue
        key=(label,current["floor"])
        target=next((g for g in groups[key] if all(compatible(a,b)
                     for a in supports for b in g["supports"])),None)
        if target is None:
            groups[key].append({"category":label,"floor":current["floor"],
                                "ids":[eid],"supports":supports})
        else:
            target["ids"].append(eid)
            target["supports"].extend(supports)
    return [g for key in sorted(groups) for g in groups[key] if len(g["ids"])>1]


def merge_glass_point_spaces(entities, policy, frames, nodes):
    """Pre-review distance deduplication; rooms/tiles never decide identity."""
    from .object_fusion import summarize_observations
    merged=[]
    for group in glass_distance_groups(entities,frames,nodes):
        ids=group["ids"]
        keep=ids[0]
        target=entities[keep]
        selected={}
        originals=[]
        anchors=set()
        for eid in ids:
            row=entities[eid]
            anchors.update(row.get("anchors",[]))
            for obs in row["attributes"]:
                ref=obs["frame"]
                v=obs["values"]
                rank=(v.get("center_xyz") is not None,float(v.get("confidence",0)))
                if ref not in selected or rank>selected[ref][0]:
                    selected[ref]=(rank,obs)
            originals.extend(row.get("merged_entity_ids",[eid]))
            if eid!=keep:
                del entities[eid]
        target["attributes"]=[v[1] for _,v in sorted(selected.items())]
        target["views"]=sorted(selected)
        target["evidence_refs"]=sorted(selected)
        target["anchors"]=sorted(anchors)
        target["position"]=representative_point(target["attributes"])
        target["instance_observations"]=len(selected)
        target["category"],target["confidence"],target["detector_evidence"]=summarize_observations(target["attributes"],policy)
        target["merged_entity_ids"]=sorted(set(originals))
        target["glass_distance_supports"]=group["supports"]
        merged.append({"retained_id":keep,"member_ids":ids,"original_ids":target["merged_entity_ids"],
                       "category_hint":group["category"],"floor":group["floor"],
                       "retained_views":target["views"],"distance_supports":group["supports"]})
    return {"protocol":GLASS_SPACE_PROTOCOL,"max_distance_m":GLASS_SPACE_M,
            "groups":merged,"removed":sum(len(g["member_ids"])-1 for g in merged)}
