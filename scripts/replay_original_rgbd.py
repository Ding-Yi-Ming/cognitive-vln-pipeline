"""Replay selected historical mapping views with locally matched original MP3D RGB-D.

No exploration, official labels or evaluation poses. Prepare on CPU first.
Each original photo retains its own calibration and depth. Replacements
require the production overlap gate and admitted core detections; otherwise
retain the frozen simulator keyframe. Outputs are separate from the source.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from cognitive_vln.io import file_digest, read_json, relpath, write_json
from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.pipeline.view_pipeline import admit_view
from cognitive_vln.pipeline.world import World
from cognitive_vln.sam31_detector import IMAGE_SIZE, hybrid_proposals, open_detector
from cognitive_vln.mapping.build import load_depth
from cognitive_vln.mapping.landmark_tiers import is_core_review_category
from cognitive_vln.mapping.object_vocabulary import sam31_mapping_detections
from cognitive_vln.mapping.original_photos import OriginalPhotos
from cognitive_vln.semantic.landmark_mapping import fixed_landmark_prompts, mark_fixed_proposals
from cognitive_vln.semantic.instance_labeler import freeze_instances
from PIL import Image
import numpy as np
from cognitive_vln.mapping.original_photo_selection import select_adaptive


def prepare(source, out, config):
    manifest = read_json(source / "views.json")
    capture = Path((source / "source-mapping.txt").read_text().strip()).resolve() / "capture"
    from cognitive_vln.run_identity import require_current_revision
    require_current_revision(read_json(capture / "capture.json"))
    captured = read_json(capture / "config.json")
    if manifest["scene"] != captured["scene"]:
        raise ValueError("capture/manifest scene mismatch")
    if manifest["classes"] != fixed_landmark_prompts():
        raise ValueError("frozen manifest vocabulary differs from current vocabulary")
    frames = {f["id"]: f for f in read_json(capture / "frames.json")}
    mapping = deepcopy(config["mapping"])
    mapping.setdefault("original_photos", {}).update(enabled=True, require_dataset=True)
    photos = OriginalPhotos(mapping, captured["scene"], out)
    if photos.status != "available":
        raise RuntimeError("original calibrated RGB-D unavailable: " + photos.status)
    plan, simulator = [], []
    refs = set()
    for row in manifest["views"]:
        ref = row["ref"]
        if ref in refs:
            raise ValueError("duplicate simulator view " + ref)
        refs.add(ref)
        fid, name = ref.split(":", 1)
        frame = frames[fid]
        if frame.get("geometry_reused_from"):
            raise ValueError("alias cannot provide independent original evidence")
        record = frame["views"][name]
        sim = {"ref": ref, "image": str(Path(row["image"]).resolve()),
               "depth": str(relpath(capture, record["depth"])), "camera": record["camera"],
               "source": "simulator"}
        sim["image_sha256"] = file_digest(sim["image"])
        with Image.open(sim["image"]) as im:
            rgb = np.asarray(im.convert("RGB").resize((256, 256)))
        simulator.append((record["camera"], load_depth(sim["depth"]), rgb))
        plan.append({"simulator": sim, "originals": [], "source_view": row})
    slots, extras, selection = select_adaptive(photos, simulator,
        min_gain=mapping["original_photos"].get("min_marginal_gain", .10))
    def append(i, candidate, mode, replace):
        real = photos.materialize(candidate, replace=replace)
        ref = plan[i]["simulator"]["ref"]
        fid, name = ref.split(":", 1)
        plan[i]["originals"].append({**real,
            "selection_reason": mode,
            "ref": fid + ":original_" + name + "_" + str(candidate["index"]),
            "image": str(out / real["rgb"]), "depth": str(out / real["depth"]),
            "image_sha256": file_digest(out / real["rgb"])})
    for i,(candidate, mode) in slots.items():
        append(i,candidate,mode,True)
    for i,candidate in extras:
        append(i,candidate,"marginal_novel_evidence",False)
    audit = {**photos.report(), "adaptive_selection": selection,
             "selected_simulator_keyframes": len(plan),
             "matched_keyframes": sum(bool(row["originals"]) for row in plan),
             "planned_real_views": sum(len(row["originals"]) for row in plan),
             "planned_replacements": sum(r["replaces_simulator"] for row in plan for r in row["originals"])}
    write_json(out / "original_photo_audit.json", audit)
    write_json(out / "original-plan.json", {"scene": captured["scene"], "capture": str(capture),
               "selection_protocol": "adaptive_original_novelty_v1",
               "source_manifest_sha256": file_digest(source / "views.json"),
               "source_capture_frames_sha256": file_digest(capture / "frames.json"),
               "classes": manifest["classes"], "rows": plan, "audit": audit})
    print(audit, flush=True)
    if not audit["planned_real_views"]:
        raise RuntimeError("zero original photos matched; inspect original_photo_audit.json")


def infer_real(rows, mapping, classes, out, workers):
    target = out / "sam-views"
    target.mkdir(exist_ok=True)
    def path(row):
        return target / (row["ref"].replace(":", "-") + ".json")
    def verified(row):
        p = path(row)
        if file_digest(row["image"]) != row["image_sha256"]:
            raise ValueError("changed image bytes: " + row["ref"])
        if p.is_file():
            stored = read_json(p)
            if stored["view"] != row:
                raise ValueError("stale prediction: " + row["ref"])
            return True
        return False
    pending = [r for r in rows if not verified(r)]
    model_file = out / "sam-model.json"
    if pending:
        with ExitStack() as stack:
            pool = [stack.enter_context(open_detector(mapping, out / f"sam-worker-{i}.log",
                                                       automatic=False))
                    for i in range(min(workers, len(pending)))]
            meta = pool[0].meta
            if any(w.meta != meta for w in pool):
                raise ValueError("SAM worker metadata mismatch")
            if model_file.is_file() and read_json(model_file) != meta:
                raise ValueError("SAM metadata differs from existing predictions")
            write_json(model_file, meta)
            def run_one(worker, row):
                raw = worker.call({"image": row["image"], "classes": classes, "imgsz": IMAGE_SIZE})
                write_json(path(row), {"view": row, "raw": raw})
            parts = [pending[i::len(pool)] for i in range(len(pool))]
            for w, part in zip(pool, parts):
                run_one(w, part[0])
                w.call({"control": "release_cuda_cache"})
            def consume(w, part):
                for row in part[1:]:
                    run_one(w, row)
            with ThreadPoolExecutor(max_workers=len(pool)) as executor:
                jobs = [executor.submit(consume, w, part) for w, part in zip(pool, parts)]
                for job in jobs:
                    job.result()
    return path, read_json(model_file)


def run(source, out, config, workers, freeze):
    started = perf_counter()
    plan = read_json(out / "original-plan.json")
    capture = Path(plan["capture"])
    from cognitive_vln.run_identity import require_current_revision
    require_current_revision(read_json(capture / "capture.json"))
    if (plan.get("selection_protocol") != "adaptive_original_novelty_v1"
            or plan["source_manifest_sha256"] != file_digest(source / "views.json")
            or plan["source_capture_frames_sha256"] != file_digest(capture / "frames.json")
            or plan["classes"] != fixed_landmark_prompts()):
        raise ValueError("source plan changed")
    if not plan["audit"]["planned_real_views"]:
        raise RuntimeError("refuse zero-original experiment")
    classes = plan["classes"]
    # Reuse the exact measured geometry policy from the historical experiment.
    cfg = read_json(capture / "config.json")
    world = World(plan["scene"], cfg["mapping"], cfg["sensors"])
    originals = [r for group in plan["rows"] for r in group["originals"]]
    path, meta = infer_real(originals, config["mapping"], classes, out, workers)
    counts = Counter()
    events, catalog = [], {}
    def admit(row, raw):
        if file_digest(row["image"]) != row["image_sha256"]:
            raise ValueError("changed RGB: " + row["ref"])
        active, _ = sam31_mapping_detections(hybrid_proposals(raw, {"detections": []}), classes)
        result, _ = admit_view(world, mark_fixed_proposals(active), row["ref"],
                               load_depth(row["depth"]), row["camera"], row["image"])
        catalog[row["ref"]] = row
        return result["accepted_categories"]
    # Baseline simulator output may be reused only with exact archived RGB and
    # identical detector metadata; otherwise compute the necessary fallback.
    base_meta = read_json(source / "sam-model.json")
    need = []
    for group in plan["rows"]:
        replaced = False
        for real in group["originals"]:
            accepted = admit(real, read_json(path(real))["raw"])
            replaces = real["replaces_simulator"] and any(is_core_review_category(c) for c in accepted)
            replaced |= replaces
            counts["original_segmented"] += 1
            counts["original_with_admitted_masks"] += bool(accepted)
            events.append({"ref": real["ref"], "source": real["source"], "accepted": accepted,
                           "replacement_effective": replaces})
        sim = group["simulator"]
        if replaced:
            counts["simulator_replaced"] += 1
            continue
        if group["originals"] and any(r["replaces_simulator"] for r in group["originals"]):
            counts["replacement_fallback"] += 1
        key = sim["ref"].replace(":", "-")
        saved = source / "sam-views" / (key + ".json")
        archived = source / "images" / (key + ".jpg")
        if (base_meta == meta and saved.is_file() and archived.is_file()
                and file_digest(archived) == sim["image_sha256"]):
            packet = read_json(saved)
            if packet["view"] != group["source_view"]:
                raise ValueError("baseline SAM provenance mismatch")
            accepted = admit(sim, packet["raw"])
            counts["simulator_cache_reused"] += 1
            counts["simulator_admitted"] += 1
            events.append({"ref": sim["ref"], "source": "simulator", "accepted": accepted,
                           "cache_reused": True})
        else:
            need.append(sim)
    if need:
        fallback_path, fallback_meta = infer_real(need, config["mapping"], classes, out, workers)
        if fallback_meta != meta:
            raise ValueError("fallback model mismatch")
        for sim in need:
            accepted = admit(sim, read_json(fallback_path(sim))["raw"])
            counts["simulator_fresh"] += 1
            counts["simulator_admitted"] += 1
            events.append({"ref": sim["ref"], "source": "simulator", "accepted": accepted,
                           "cache_reused": False})
    write_json(out / "view-catalog.json", catalog)
    write_json(out / "actual-image-source-audit.json", {"counts": dict(counts), "views": events})
    write_json(out / "admission-audit.json", world.sam31_range_report())
    write_json(out / "raw-instances.json", world.entities)
    audit = consolidate_mask_graph(world.entities, world.object_policy)
    write_json(out / "fusion-audit.json", audit)
    write_json(out / "fused-instances.json", world.entities)
    from cognitive_vln.semantic.landmark_mapping import landmark_extent, proposed_label_evidence
    published = {}
    for eid, row in world.entities.items():
        extent = landmark_extent(row)
        if extent is not None:
            props = proposed_label_evidence(row)
            published[eid] = {"id": eid, "category": props["proposed_category"] or "unlabeled",
                              "position": row["position"], "extent": extent,
                              "label_evidence": props, "review_status": "unreviewed"}
    write_json(out / "objects-3d.json", published)
    write_json(out / "summary.json", {"scene": plan["scene"], "image_sources": dict(counts),
               "fused_instances": len(world.entities), "published_instances": len(published),
               "wall_seconds": perf_counter() - started, "qwen_calls": 0, "gpt_calls": 0})
    if freeze:
        freeze_instances(world.entities, lambda ref: catalog[ref]["image"], out, config,
                         identity={"scene": plan["scene"], "plan_sha256": file_digest(out / "original-plan.json")},
                         metadata={"detector": meta, "object_policy": world.object_policy,
                                   "refs": list(catalog), "range_report": world.sam31_range_report(),
                                   "spatial_audit": audit},
                         view_catalog=({ref: r["camera"] for ref, r in catalog.items()},
                                       lambda ref: load_depth(catalog[ref]["depth"])))
    print(read_json(out / "summary.json"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path, help="Completed frozen-view SAM experiment")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--config", default="configs/main.json")
    p.add_argument("--original-root", help="Licensed undistorted RGB-D dataset directory")
    p.add_argument("--workers", type=int, default=2, choices=(1, 2, 3, 4))
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--freeze", action="store_true", help="Also produce native instance-review evidence")
    args = p.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    if source == out or source in out.parents or out in source.parents:
        p.error("output must be independent of source")
    config = read_json(args.config)
    if args.original_root:
        config["mapping"]["original_photos"]["root"] = str(Path(args.original_root).resolve())
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "original-plan.json").is_file():
        prepare(source, out, config)
    elif read_json(out / "original-plan.json").get("selection_protocol") != "adaptive_original_novelty_v1":
        p.error("legacy plan; choose a new output directory")
    if not args.prepare_only:
        run(source, out, config, args.workers, args.freeze)


if __name__ == "__main__":
    main()
