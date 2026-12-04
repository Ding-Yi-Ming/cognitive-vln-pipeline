"""Offline object-only replay on a frozen, reviewed map; legacy or current fusion."""
import argparse
from collections import Counter
from contextlib import ExitStack
from math import dist
from pathlib import Path

from ..io import append_jsonl, file_digest, read_json, relpath, write_json
from ..pipeline.cli import locked
from ..pipeline.world import World
from ..worker import ModelWorker
from ..v2.build import load_depth
from ..v2.coverage import assert_connected_graph
from ..v2.detector_images import DetectorImages
from ..v2.geometry import Floor
from ..v2.object_vocabulary import detector_request, filter_detections, prompt_vocabulary, VOCABULARY_REVISION, object_category, object_prompt_audit
from ..pipeline.object_fusion import PROTOCOL, detector_status
from .annotation import audit_region_connectivity
from .map import Observations, make_entity, rebuild_semantics, summarize
from .live_semantics import same_instance


REVIEWED = {"confirmed", "corrected", "gpt_observed"}


def pose_signature(camera):
    # Match the original offline detector sampling exactly.
    return tuple(round(float(v)/.20) for v in camera["position"]) + tuple(
        round(float(v)/.08) for v in camera["rotation_xyzw"])


def object_stats(entities):
    rows = [e for e in entities.values() if e.get("status") not in REVIEWED]
    confidences = [e["confidence"] for e in rows if e.get("confidence") is not None]
    return {"entities": len(entities), "unreviewed": len(rows),
            "below_0_5": sum(c < .5 for c in confidences),
            "confidence_count": len(confidences),
            "categories": dict(Counter(e["category"] for e in rows)),
            "note": "Detection counts and confidence are not measured class accuracy."}


def replace_objects(data, world, capture):
    """Keep original region geometry and prior GPT-confirmed objects unchanged."""
    nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
    floors = [Floor.load(f) for f in data["floor_maps"]]
    observer = Observations(data["frames"], capture, nodes, floors)
    old = data["semantic"]["entities"]
    entities = {k: e for k, e in old.items() if e.get("status") in REVIEWED}
    verified = list(entities.values())
    for eid, item in world.entities.items():
        pos = item["position"]
        if pos is None and world.legacy_fusion:
            continue
        category = item["category"]
        if world.legacy_fusion:
            duplicate = any(e["category"] == category and e["position"] is not None
                            and pos is not None and dist(e["position"], pos) < .35 for e in verified)
        else:
            duplicate = any(same_instance(item,e,.15,
                             same_label=object_category(category)==object_category(e["category"]),
                             policy=world.object_policy) for e in verified)
        if duplicate:
            continue
        ident = "resolution_" + eid
        if ident in entities:
            raise ValueError("new replay entity conflicts with reviewed identity")
        refs = sorted(item["views"])
        entity = make_entity(ident, category, category, [], pos, refs, observer,
                             detector_status(item["detector_evidence"]) if "detector_evidence" in item else
                             "multi_view_detection" if len(refs) > 1 else "unconfirmed_detection",
                             "yoloe_resolution_replay_rgbd", item["confidence"])
        if "detector_evidence" in item:
            entity["detector_evidence"] = item["detector_evidence"]
        entity["detections"] = item.get("attributes", [])
        entity["instance_observations"] = len(refs)
        entities[ident] = entity
    visual_relations = {k: r for k, r in data["semantic"]["relations"].items()
                        if r.get("status") == "gpt_visual_relation"
                        and all(x in entities or x in data["semantic"]["regions"]
                                for x in (r["subject"], r["object"]))}
    data["semantic"]["entities"] = entities
    rebuild_semantics(data, floors)
    data["semantic"]["relations"].update(visual_relations)
    assert_connected_graph(nodes, edges, data["decision_graph"])
    data["region_connectivity_audit"] = audit_region_connectivity(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, help="Frozen baseline map with detector metadata")
    parser.add_argument("--capture", required=True, help="Original capture containing config and metric depth")
    parser.add_argument("--config", default="configs/main.json", help="Detector resolution and weights")
    parser.add_argument("--output", required=True, help="New output directory; never overwrite capture/map")
    parser.add_argument("--current-vocabulary", action="store_true",
                        help="Use the current vocabulary and geometry-first evidence; not a resolution-only ablation")
    parser.add_argument("--vocabulary-tier", choices=("full","core","detail"),
                        help="Select a fixed official vocabulary (requires --current-vocabulary)")
    args = parser.parse_args(argv)
    if args.vocabulary_tier is not None and not args.current_vocabulary:
        parser.error("--vocabulary-tier requires --current-vocabulary")
    baseline, capture, output = Path(args.map).resolve(), Path(args.capture).resolve(), Path(args.output).resolve()
    if output == capture or capture in output.parents or output == baseline.parent or (output.exists() and any(output.iterdir())):
        raise FileExistsError("object replay requires a fresh output directory outside the capture")
    data = read_json(baseline)
    cfg = read_json(capture/"config.json")
    config = read_json(args.config)
    if cfg["scene"] != data["source"]["scene"]:
        raise ValueError("capture and baseline refer to different scenes")
    old_detector = data["source"]["object_detector"]
    classes = data["source"]["object_candidate_classes"]
    if not old_detector or not classes:
        raise ValueError("baseline must include detector identity and original vocabulary")
    mapping = cfg["mapping"]
    for key in ("detector_weights", "detector_rgb_resolution", "detector_imgsz"):
        if key in config["mapping"]:
            mapping[key] = config["mapping"][key]
        else:
            mapping.pop(key, None)
    modern = args.current_vocabulary or data["source"].get("instance_fusion_protocol")==PROTOCOL
    if modern and not args.current_vocabulary:
        mapping["object_evidence"] = data["source"].get("object_evidence_policy", {})
    if args.current_vocabulary:
        mapping["object_evidence"] = config["mapping"].get("object_evidence", {})
        mapping["detector_expand_observed_cues"] = False
        mapping.pop("detector_classes", None)
        mapping["detector_vocabulary_tier"] = args.vocabulary_tier or config["mapping"].get("detector_vocabulary_tier", "full")
        classes = prompt_vocabulary(mapping, [], {})
    weights = Path(mapping["detector_weights"]).resolve()
    if file_digest(weights) != old_detector["weights_sha256"]:
        raise ValueError("resolution ablation must use the exact baseline YOLO weights")
    # The map references only acquired mapping views; no evaluation poses.
    frames = data["frames"]
    acquired = {f["id"]: f for f in read_json(capture/"frames.json")}
    if any(acquired.get(k) != f for k, f in frames.items()):
        raise ValueError("map frames do not match the original acquired frame manifest")
    split = read_json(capture/"split.json")
    mapping_ids = {str(t["id"]) for t in split["mapping"]}
    if not frames or any(str(f["episode_id"]) not in mapping_ids for f in frames.values()):
        raise ValueError("object replay is restricted to original mapping task observations")
    before = object_stats(data["semantic"]["entities"])
    world = World(cfg["scene"], mapping, cfg["sensors"], legacy_fusion=not modern)
    seen, refs = set(), []
    kept, excluded = Counter(), Counter()
    with locked(output), ExitStack() as stack:
        images = stack.enter_context(DetectorImages(cfg, frames, capture, output, data["source"]["scene_identity"]))
        detector = stack.enter_context(ModelWorker(cfg["student"]["model_python"], "detector", weights, output/"detector.log"))
        for key in ("weights_sha256", "ultralytics", "prompt_free"):
            if detector.meta.get(key) != old_detector.get(key):
                raise ValueError(f"baseline detector {key} changed; not a resolution-only comparison")
        for fid, frame in frames.items():
            for view, record in frame["views"].items():
                sig = pose_signature(record["camera"])
                if sig in seen:
                    continue
                image = images.path(frame, view, record)
                raw = detector.call(detector_request(image, weights, classes, imgsz=images.imgsz))
                active, removed = filter_detections(raw, None if detector.meta["prompt_free"] else classes,
                                                     preserve_prompt_labels=not args.current_vocabulary and not detector.meta["prompt_free"])
                ref = f"{fid}:{view}"
                depth = load_depth(relpath(capture, record["depth"]))
                world.detect(active, ref, depth, record["camera"], None)
                append_jsonl(output/"detections.jsonl", {"view": ref, "image": str(image), **raw})
                kept.update(r["category"] for r in active["detections"])
                excluded.update(str(r["category"]) for r in removed)
                seen.add(sig)
                refs.append(ref)
                if len(refs) % 100 == 0:
                    print(f"Re-detected {len(refs)} original mapping views", flush=True)
        data["capture_root"] = str(capture)
        replace_objects(data, world, capture)
        after = object_stats(data["semantic"]["entities"])
        meta = {**detector.meta, "input": images.metadata()}
        data["source"]["object_detector"] = meta
        if args.current_vocabulary:
            data["source"].update(instance_fusion_protocol=PROTOCOL,
                object_vocabulary_revision=VOCABULARY_REVISION, object_evidence_policy=world.object_policy,
                object_candidate_classes=classes, object_prompt_reference_audit=object_prompt_audit(classes), object_prompt_classes=[] if detector.meta["prompt_free"] else classes,
                object_prompt_policy="fixed")
        data["source"]["object_resolution_replay"] = {
            "baseline_sha256": file_digest(baseline), "input": images.metadata(),
            "unique_detector_poses": len(seen), "gpt_object_review": False,
            "original_evaluation_poses_used": False, "current_vocabulary_and_fusion": args.current_vocabulary,
            "fusion_protocol": PROTOCOL if modern else "rgbd_instance_bounds_multiview_v1"}
        data.setdefault("semantic_observation_audit", {}).update(
            detector_refs=refs, detector_errors=[], excluded_detector_categories=dict(excluded),
            retained_unconfirmed=after["unreviewed"], semantic_complete=False,
            new_object_review_performed=False)
        write_json(output/"map.json", data)
        report = {"before": before, "after": after, "detector": meta,
                  "processed_views": len(refs), "kept_detections": dict(kept),
                  "excluded_detections": dict(excluded), "map": summarize(data)}
        write_json(output/"comparison.json", report)
        print(f"Replayed {len(refs)} views, {before['entities']} -> {after['entities']} entities; "
              f"see {output/'comparison.json'}", flush=True)

