"""Offline object-only replay on a frozen, reviewed map; using SAM 3.1."""
import argparse
from collections import Counter
from json import dumps
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from PIL import Image

from ..io import append_jsonl, file_digest, read_json, relpath, write_json
from ..pipeline.cli import locked
from ..pipeline.world import World
from ..worker import ResidentLabelWorker
from ..sam31_detector import IMAGE_SIZE, cached_sam_detection, open_detector, segmentation_mode, independent_labeling, detector_mode, prompt_policy
from .instance_labeler import freeze_instances, load_frozen, label_world, MODELS
from .landmark_mapping import (enabled as landmark_enabled, prepare_fixed_detection,
    fixed_landmark_prompts, configure_fixed_landmark_mapping, mark_fixed_proposals, FIXED_DETECTION_PROTOCOL)
from ..v2.build import load_depth
from ..v2.coverage import assert_connected_graph
from ..v2.detector_images import DetectorImages
from ..v2.geometry import Floor
from ..v2.semantic import previous_base_anchors, LANDMARK_HIERARCHY_PROTOCOL, SPARSE_DECISION_ANCHOR_POLICY
from ..v2.object_vocabulary import detector_request, sam31_mapping_detections, prompt_vocabulary, VOCABULARY_REVISION, object_category, object_prompt_audit
from ..pipeline.object_fusion import PROTOCOL, detector_status, LARGE_OBJECTS
from ..pipeline.spatial_dedup import continuous_furniture_replay_match
from ..pipeline.mask_graph_fusion import consolidate_mask_graph, compact_spatial_audit, METHOD, PROTOCOL as MASK_GRAPH_PROTOCOL
from .annotation import audit_region_connectivity
from .map import Observations, make_entity, rebuild_semantics, summarize
from .approach_refine import refine_object_approaches
from .object_regions import bind_object_regions
from .live_semantics import same_instance
from .targeted_object_review import run_targeted_review, ensure_final_core_regions
from .large_instance_review import mark_pending
from .semantic_keyframes import SemanticKeyframes, pose_signature, rgb_profile


REVIEWED = {"confirmed", "corrected", "gpt_observed"}


def object_stats(entities):
    rows = [e for e in entities.values() if e.get("status") not in REVIEWED]
    confidences = [e["confidence"] for e in rows if e.get("confidence") is not None]
    return {"entities": len(entities), "unreviewed": len(rows),
            "below_0_5": sum(c < .5 for c in confidences),
            "confidence_count": len(confidences),
            "reliable": sum(e.get("detector_evidence", {}).get("tier") == "reliable" for e in rows),
            "candidate": sum(e.get("detector_evidence", {}).get("tier") == "candidate" for e in rows),
            "gpt_review_confirmed": sum(e.get("gpt_object_review") == "confirmed" for e in entities.values()),
            "gpt_review_uncertain": sum(e.get("gpt_object_review") == "uncertain" for e in entities.values()),
            "global_landmarks": sum(e.get("navigation_role") == "global_landmark" for e in entities.values()),
            "categories": dict(Counter(e["category"] for e in rows)),
            "note": "Detection counts and confidence are not measured class accuracy."}


def _extend_reviewed_furniture(entity, item, eid, observer):
    """Preserve reviewed identity/label/position while retaining new masks.

    A subsequent approach refinement can use the fuller footprint. Do not
    overwrite a GPT decision or count replayed copies of the same mask twice.
    """
    detections = entity.setdefault("detections", [])
    def key(obs):
        # Frame plus the measured mask and label, not confidence (which can
        # be slightly different during a new inference).
        v = obs["values"]
        return (obs["frame"], v.get("category"), dumps(v.get("polygon"), separators=(",", ":")),
                dumps(v.get("bounds_xyz"), separators=(",", ":")))
    seen = {key(obs) for obs in detections}
    for obs in item.get("attributes", []):
        identity = key(obs)
        if identity not in seen:
            detections.append(obs)
            seen.add(identity)
    refs = list(dict.fromkeys([*entity.get("evidence_refs", []), *sorted(item.get("views", []))]))
    entity["evidence_refs"] = refs
    views = {v["frame"]: v for v in entity.get("views", [])}
    for ref in refs:
        if ref not in views and ":" in ref:
            view = observer.viewpoint(ref, entity["position"])
            if view:
                views[ref] = view
    entity["views"] = list(views.values())
    entity["instance_observations"] = len({obs["frame"] for obs in detections})
    entity["merged_entity_ids"] = sorted(set(entity.get("merged_entity_ids", [])) |
        {"resolution_" + i for i in item.get("merged_entity_ids", [eid])})


from ..performance import timed, record_details

@timed("replace_objects")
def replace_objects(data, world, capture, *, reviewer=None, independent_labels=False, region_reviewer=None):
    """Keep original region geometry and prior GPT-confirmed objects unchanged."""
    nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
    floors = [Floor.load(f) for f in data["floor_maps"]]
    observer = Observations(data["frames"], capture, nodes, floors)
    old = data["semantic"]["entities"]
    old_graph = data["decision_graph"]
    preserve_base = data["source"].get("object_label_source") in {"sam31_fixed", "yoloe_fixed"}
    retained = (previous_base_anchors(nodes, old_graph, old,
                layered=data["source"].get("landmark_hierarchy_protocol")==LANDMARK_HIERARCHY_PROTOCOL)
                if preserve_base else set())
    # The replay caller sets object_label_source for the new fixed vocabulary
    # before replacing the old entities. An old dense anchor policy is migrated
    # to the sparse policy; already-sparse structural anchors stay stable.
    # An independent-label ablation must not inherit another label model’s objects.
    # Structural geometry/regions and portal records remain in the frozen map.
    entities = {k: e for k, e in old.items() if e.get("status") in REVIEWED and not independent_labels}
    verified = list(entities.values())
    # Match against the frozen reviewed geometry, not geometry extended by
    # an earlier replay object. Otherwise a sequence of new observations
    # could accidentally chain across distinct reviewed furniture.
    reviewed_furniture = [(ident, entity, {"category": entity["category"],
                            "detections": list(entity.get("detections", []))})
                          for ident, entity in entities.items()]
    reviewed_furniture_links = []
    for eid, item in world.entities.items():
        pos = item["position"]
        category = item["category"]
        # Do not reintroduce a duplicate after consolidating a large sofa:
        # its new median may be >0.5m from the reviewed fragment.
        matches = [(ident, entity) for ident, entity, prior in reviewed_furniture
                   if continuous_furniture_replay_match(item, prior, world.object_policy)]
        if len(matches) == 1:
            ident, entity = matches[0]
            _extend_reviewed_furniture(entity, item, eid, observer)
            reviewed_furniture_links.append({"reviewed_id": ident, "replay_id": eid,
                                             "category": category})
            continue
        duplicate = any(same_instance(item,e,.15,
                         same_label=object_category(category)==object_category(e["category"]),
                         policy=world.object_policy) for e in verified
                         if category not in LARGE_OBJECTS and e["category"] not in LARGE_OBJECTS)
        if duplicate:
            continue
        ident = "resolution_" + eid
        if ident in entities:
            raise ValueError("new replay entity conflicts with reviewed identity")
        refs = sorted(item["views"])
        entity = make_entity(ident, category, category, [], pos, refs, observer,
                             detector_status(item["detector_evidence"]) if "detector_evidence" in item else
                             "multi_view_detection" if len(refs) > 1 else "unconfirmed_detection",
                             "sam31_object_replay_rgbd",
                             item["confidence"], detections=item.get("attributes", []))
        if "detector_evidence" in item:
            entity["detector_evidence"] = item["detector_evidence"]
        entity["detections"] = item.get("attributes", [])
        if "vlm_annotation" in item:
            entity["vlm_annotation"] = item["vlm_annotation"]
            entity["mask_geometry_evidence"] = item.get("mask_geometry_evidence", {})
            entity["review_evidence"] = item["vlm_annotation"]["evidence_refs"]
            annotation = item["vlm_annotation"]
            entity["status"] = ("uncertain" if annotation.get("protocol") == "vlm_discovery_metric_landmarks_v1"
                and annotation.get("requires_external_review") and item.get("gpt_object_review") != "confirmed"
                else "confirmed")
            if item.get("gpt_object_review") == "confirmed":
                entity["gpt_object_review"] = "confirmed"
        entity["instance_observations"] = len(refs)
        if "merged_entity_ids" in item:
            entity["merged_entity_ids"] = ["resolution_" + i for i in item["merged_entity_ids"]]
        entities[ident] = entity
    data["semantic"]["entities"] = entities
    data["source"]["reviewed_furniture_replay_links"] = reviewed_furniture_links
    # A new replay has a fresh candidate set; do not count the baseline
    # exclusions as exclusions from this run. The frozen map retains its audit.
    data.setdefault("semantic_observation_audit", {}).pop("object_region_binding", None)
    bind_object_regions(data, floors)
    if reviewer is None:
        mark_pending(data)
    review_audit = reviewer(data) if reviewer is not None else None
    visual_relations = {k: r for k, r in data["semantic"]["relations"].items()
                        if r.get("status") == "gpt_visual_relation"
                        and (not independent_labels or all(x in data["semantic"]["regions"] for x in (r["subject"],r["object"])))
                        and all(x in entities or x in data["semantic"]["regions"]
                                for x in (r["subject"], r["object"]))}
    require_bound=data["source"].get("object_label_source")=="sam31_fixed"
    bind_object_regions(data, floors, require_bound=require_bound)
    if region_reviewer is not None and require_bound:
        region_reviewer(data, review_audit)
    visual_relations = {k: r for k, r in visual_relations.items()
                        if all(x in entities or x in data["semantic"]["regions"]
                               for x in (r["subject"], r["object"]))}
    refine_object_approaches(data, floors, observer)
    rebuild_semantics(data, floors, retained_base_anchors=retained,
                      require_object_regions=require_bound, objects_already_bound=True)
    if preserve_base:
        new_graph = data["decision_graph"]
        new_high = set(new_graph["nodes"])
        if not retained <= new_high:
            raise ValueError("object replay cannot remove existing non-object high-level anchors")
        data["source"]["high_graph_object_replay_audit"] = {
            "previous_high_nodes": len(old_graph["nodes"]),
            "retained_base_nodes": sorted(retained),
            "current_base_nodes": len(new_graph["base_nodes"]),
            "current_object_nodes": len(new_graph["object_nodes"]),
            "removed_previous_high_nodes": sorted(set(old_graph["nodes"]) - new_high),
            "previous_base_provenance": "sparse_recorded" if old_graph.get("anchor_policy")==SPARSE_DECISION_ANCHOR_POLICY else "dense_policy_reselected",
            "anchor_policy": new_graph["anchor_policy"],
            "new_high_nodes": len(new_high),
        }
    data["semantic"]["relations"].update({k:r for k,r in visual_relations.items()
        if all(x in entities or x in data["semantic"]["regions"] for x in (r["subject"], r["object"]))})
    assert_connected_graph(nodes, edges, data["decision_graph"])
    data["region_connectivity_audit"] = audit_region_connectivity(data)
    return review_audit


def main(argv=None):
    from .boxer_mapping import replay_main
    return replay_main(argv)


if __name__ == "__main__":
    main()
