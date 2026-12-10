"""Point-only visual landmarks; no depth completion, plane or surface fusion.

A point is an approximate acquired foreground sample, not a measured object
extent. With no such sample, preserve the RGB observation and leave XYZ null.
The downstream graph can link the observation to an existing viewing station.
"""
from math import dist

import numpy as np

from ..habitat import camera_points

POINT_MODE = "semantic_point_only_v1"


def point_only(row):
    return row.get("localization_mode") == POINT_MODE


def point_from_mask(depth, v, u, valid, camera, max_depth):
    """Pick one actual near-foreground return; never use transmitted background.

    This is deliberately a cheap depth check, not a recovery of geometry.
    If there is no nearby background reference or no distinct nearer samples,
    the position stays unknown. Do not fill it with the camera position.
    """
    info = {"method": POINT_MODE, "mask_pixels": len(u),
            "valid_depth_pixels": int(np.count_nonzero(valid)),
            "point_depth_pixels": 0}
    if len(u) < 3 or np.count_nonzero(valid) < 3:
        return None, {**info, "point_reason": "no_measured_point"}
    h, w = depth.shape
    pad = max(2, min(16, int(.1 * max(np.ptp(u), np.ptp(v)))))
    y0, y1 = max(0, int(v.min()) - pad), min(h, int(v.max()) + pad + 1)
    x0, x1 = max(0, int(u.min()) - pad), min(w, int(u.max()) + pad + 1)
    exterior = np.ones((y1-y0, x1-x0), bool)
    exterior[v-y0, u-x0] = False
    rim = depth[y0:y1, x0:x1][exterior]
    rim = rim[np.isfinite(rim) & (rim > .15) & (rim < max_depth)]
    if len(rim) < 3:
        return None, {**info, "point_reason": "no_local_depth_reference"}
    z = depth[v, u]
    reference = float(np.median(rim))
    ids = np.flatnonzero(valid & (z < reference - .08))
    if len(ids) < 3:
        return None, {**info, "point_reason": "no_distinct_foreground"}
    # Choose a measured sample near the median foreground depth and pixel
    # center. Do not project the center pixel with another pixel's depth.
    median_z = float(np.median(z[ids]))
    band = ids[np.abs(z[ids]-median_z) <= max(.08, .04*median_z)]
    if len(band) < 3:
        return None, {**info, "point_reason": "unstable_foreground_depth"}
    k = int(band[np.argmin((u[band]-np.median(u[band]))**2 +
                           (v[band]-np.median(v[band]))**2)])
    point = camera_points(u[k:k+1], v[k:k+1], z[k:k+1], camera)[0].tolist()
    return point, {**info, "point_reason": "approximate_measured_foreground",
                   "point_depth_pixels": len(band),
                   "median_range_m": float(dist(point, camera["position"]))}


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



GLASS_SPACE_PROTOCOL = "glass_point_one_per_space_v1"
GLASS_SPACE_M = 2.0


def glass_point_category(row):
    """Restrict the lossy spatial policy to explicitly glass point hypotheses."""
    if not point_only(row):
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


def merge_glass_point_spaces(entities, policy, frames, nodes, *, use_regions=False):
    """Pre-review spatial grouping only for explicit glass point hypotheses.

    Existing room ownership can group view-only replay observations.
    Before room partitioning, use a 2 m observation/point tile on the
    observed floor. Keep one strongest mask per view and audit member IDs.
    """
    from collections import defaultdict
    from math import floor
    from .object_fusion import summarize_observations
    groups=defaultdict(list)
    station_cache={}
    def station(p):
        key=tuple(p)
        if key not in station_cache:
            candidates=[(dist(p,n["position"]), ident) for ident,n in nodes.items()
                        if abs(p[1]-n["position"][1])<=.45 and n.get("adjacent")]
            station_cache[key]=min(candidates, default=(float("inf"),None))[1]
        return station_cache[key]
    for eid,row in sorted(entities.items()):
        label=glass_point_category(row)
        if label is None:
            continue
        poses=captured_poses(row.get("views", []),frames)
        if not poses:
            continue
        pos=row.get("position")
        ref,pose=min(poses,key=lambda v:(dist(v[1],pos),v[0])) if pos is not None else poses[0]
        n=station(pose)
        if n is None:
            continue
        nav=nodes[n]
        regions=nav.get("regions",[])
        if use_regions and pos is None and len(regions)==1:
            space=("region",nav["floor"],regions[0])
        else:
            x,_,z=pos if pos is not None else pose
            space=("tile",nav["floor"],floor(x/GLASS_SPACE_M),floor(z/GLASS_SPACE_M))
        groups[(label,space)].append(eid)
    merged=[]
    for (label,space),ids in sorted(groups.items()):
        if len(ids)<2:
            continue
        keep=min(ids,key=lambda eid:(entities[eid]["position"] is None,
                     -float(entities[eid].get("confidence") or 0),eid))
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
        merged.append({"retained_id":keep,"member_ids":ids,"original_ids":target["merged_entity_ids"],
                       "category_hint":label,"space":list(space),"retained_views":target["views"]})
    return {"protocol":GLASS_SPACE_PROTOCOL,"tile_m":GLASS_SPACE_M,
            "groups":merged,"removed":sum(len(g["member_ids"])-1 for g in merged)}
