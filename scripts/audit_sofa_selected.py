"""Targeted sofa experiment on an already-selected RGB-D capture.
No exploration, photo reselection, full-scene SAM, or language-model review.
The historical reference is used only for ROI selection and evaluation.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np

from scripts import audit_sofa_fusion as audit


def select_views(capture, reference_cells, min_pixels, *, all_selected=False):
    from cognitive_vln.io import read_json, relpath
    from cognitive_vln.mapping.build import load_depth
    from cognitive_vln.mapping.original_photos import semantic_frames, semantic_views, is_original
    from cognitive_vln.semantic.coverage_acquisition import acquisition_decision
    from cognitive_vln.pipeline.surface_voxels import voxel_centers
    from cognitive_vln.pipeline.instance_view_geometry import world_to_camera, visible_projection

    raw = read_json(capture / "frames.json")
    xyz = voxel_centers(reference_cells, .025)
    planned, selected, entries = Counter(), [], []
    for fid, frame in semantic_frames(raw).items():
        if frame.get("geometry_reused_from"):
            continue
        for view, record in semantic_views(frame):
            plan = acquisition_decision(frame, view)
            native = is_original(record)
            if plan is not None and not plan["selected"]:
                continue
            if not native and plan is None:
                raise ValueError(f"{fid}:{view}: no frozen selection decision; use a completed selection, not dense source capture")
            source = "original" if native else "simulator"
            planned[source] += 1
            ref = f"{fid}:{view}"
            camera = record["camera"]
            rgb_path = relpath(capture, record["rgb"])
            depth_path = relpath(capture, record["depth"])
            if not rgb_path.is_file() or not depth_path.is_file():
                raise FileNotFoundError(f"{ref}: missing selected RGB or depth")
            if all_selected:
                entries.append({"ref":ref,"source":source,"selected":True,
                                "rgb":str(rgb_path),"depth":str(depth_path)})
                selected.append((ref,frame,view,record))
                continue
            # Cheap frustum test before loading the depth image. Include
            # plausible partially visible / missing-depth views conservatively.
            local = world_to_camera(xyz, camera)
            z = -local[:, 2]
            idx = np.flatnonzero(np.isfinite(local).all(1) & (z > .15))
            u = np.rint(camera["fx"] * local[idx, 0] / z[idx] + camera["cx"]).astype(int)
            v = np.rint(camera["cy"] - camera["fy"] * local[idx, 1] / z[idx]).astype(int)
            inside = (u >= 0) & (u < camera["width"]) & (v >= 0) & (v < camera["height"])
            idx, u, v = idx[inside], u[inside], v[inside]
            if not len(idx):
                continue
            depth = np.asarray(load_depth(depth_path)).squeeze()
            if depth.shape != (camera["height"], camera["width"]):
                raise ValueError(f"{ref}: mismatched depth/camera")
            measured = depth[v, u]
            possible = ~np.isfinite(measured) | (measured <= .15) | (measured >= z[idx] - .15)
            plausible_pixels = len(set(zip(u[possible].tolist(), v[possible].tolist())))
            _, pixels = visible_projection(xyz, camera, depth, voxel_m=.025, sigma_constant=.04)
            matched_pixels = len(set(map(tuple, pixels.tolist())))
            keep = max(plausible_pixels, matched_pixels) >= min_pixels
            entries.append({"ref":ref, "source":source, "frustum_cells":len(idx),
                            "depth_matched_pixels":matched_pixels,
                            "plausible_pixels":plausible_pixels, "selected":keep,
                            "rgb":str(rgb_path), "depth":str(depth_path)})
            if keep:
                selected.append((ref, frame, view, record))
    return planned, selected, entries


def run(args):
    from cognitive_vln.io import read_json, write_json, relpath, file_digest
    from cognitive_vln.mapping.original_photos import is_original
    from cognitive_vln.mapping.build import load_depth
    from cognitive_vln.pipeline.world import World
    from cognitive_vln.pipeline.view_pipeline import admit_view
    from cognitive_vln.sam31_detector import IMAGE_SIZE, open_detector, cached_sam_detection, prefetch_fixed_sam
    from cognitive_vln.mapping.object_vocabulary import detector_request, sam31_mapping_detections
    from cognitive_vln.semantic.landmark_mapping import configure_fixed_landmark_mapping, fixed_landmark_prompts, mark_fixed_proposals

    root = Path(args.selection).resolve()
    capture = root / "capture" if (root / "capture" / "frames.json").is_file() else root
    selection_root = capture.parent if capture != root else root
    if not (selection_root / "original-photo-audit.json").is_file() and (capture.parent / "original-photo-audit.json").is_file():
        selection_root = capture.parent
    out = Path(args.output).resolve()
    if out == capture or capture in out.parents or out in capture.parents:
        raise ValueError("output must be separate from selected capture")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("choose a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    cfg = read_json(capture / "config.json")
    current = read_json(args.config)
    if Path(cfg["scene"]).parent.name != "17DRP5sb8fy":
        raise ValueError("the supplied sofa reference belongs to scene 17DRP5sb8fy")
    if args.min_pixels < 1:
        raise ValueError("min-pixels must be positive")
    manifest_hash = file_digest(capture / "frames.json")
    all_landmarks = getattr(args,"all_landmarks",False)
    if all_landmarks:
        from scripts.audit_landmark_fusion import load_reference
        load_reference(args.reference)  # Validate provenance; no reference-based input selection.
    ref_cells = set() if all_landmarks else audit.reference(args.reference)
    planned, selected, ledger = select_views(capture, ref_cells, args.min_pixels,
                                              all_selected=all_landmarks)
    photo_audit = selection_root / "original-photo-audit.json"
    if photo_audit.is_file():
        expected = read_json(photo_audit)
        for key, source in (("planned_unique_originals","original"),("planned_simulator_views","simulator")):
            if key in expected and expected[key] != planned[source]:
                raise ValueError(f"frozen photo count mismatch for {source}: {expected[key]} != {planned[source]}")
    summary_path = selection_root / "summary.json"
    if summary_path.is_file():
        saved = read_json(summary_path).get("selection_manifest_sha256")
        if saved and saved != manifest_hash:
            raise ValueError("selection manifest hash changed")
    if args.refs:
        requested = read_json(args.refs)
        if not isinstance(requested,list) or not all(isinstance(r,str) for r in requested):
            raise ValueError("--refs must contain a JSON list of exact frame:view references")
        known = {x[0] for x in selected}
        if set(requested)-known:
            raise ValueError(f"requested refs outside automatically located sofa views: {sorted(set(requested)-known)}")
        selected = [x for x in selected if x[0] in set(requested)]
    target_counts = Counter("original" if is_original(x[3]) else "simulator" for x in selected)
    selection = {"capture":str(capture),"manifest_sha256":manifest_hash,
                 "planned_counts":dict(planned),"target_counts":dict(target_counts),
                 "target_refs":[x[0] for x in selected],"roi_min_pixels":args.min_pixels,
                 "all_frustum_candidates":ledger}
    write_json(out / "sofa-view-audit.json", selection)
    write_json(out / "sofa-refs.json", selection["target_refs"])
    print("Frozen selected photos:",dict(planned),
          "All landmark views:" if all_landmarks else "Sofa views:",dict(target_counts),flush=True)
    if not selected:
        raise RuntimeError("no selected sofa views; inspect ROI audit before running SAM")
    if args.select_only:
        return
    # Current production settings on the selected capture; never change the
    # capture manifest or replace a real view with a different photograph.
    mapping = {**cfg["mapping"], **current["mapping"]}
    mapping["sam31_mode"] = "hybrid"
    mapping["detector_imgsz"] = IMAGE_SIZE
    configure_fixed_landmark_mapping(mapping)
    classes = fixed_landmark_prompts(include_attribute_only=args.include_attribute_prompts)
    world = World(cfg["scene"], mapping, cfg["sensors"])
    paths = {}
    for ref, frame, view, record in selected:
        src = relpath(capture, record["rgb"])
        # Preserve exact bytes, matching historical frozen-photo replay.
        dst = out / "detector_rgb" / str(frame["id"]) / (view + ".jpg")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        paths[ref] = str(dst)
    cache = Path(args.sam_cache).resolve() if args.sam_cache else out / "sam-cache"
    if cache == capture or capture in cache.parents:
        raise ValueError("cache cannot write into selected capture")
    stats = Counter()
    with open_detector(mapping, out / "detector.log", directed_only=True) as detector:
        prefetch = prefetch_fixed_sam(detector,mapping,paths,classes,cache,out / "detector.log",imgsz=IMAGE_SIZE)
        write_json(out / "sam31-prefetch.json", prefetch)
        with (out / "detections.jsonl").open("x",encoding="utf8") as log:
            for i,(ref,frame,view,record) in enumerate(selected,1):
                image = paths[ref]
                request = detector_request(image,detector.meta["weights"],classes,imgsz=IMAGE_SIZE,hybrid_auto_policy="never")
                raw = cached_sam_detection(detector,request,cache,stats)
                active, removed = sam31_mapping_detections(raw,classes)
                active = mark_fixed_proposals(active)
                depth = load_depth(relpath(capture,record["depth"]))
                report,n = admit_view(world,active,ref,depth,record["camera"],image)
                log.write(json.dumps({"view":ref,"raw":raw,"range_filter":report,"vocabulary_excluded":removed,"new_entities":n},ensure_ascii=False)+"\n")
                log.flush()
                print(f"[{i}/{len(selected)}] {ref}: {n} raw observations",flush=True)
    raw_file = out / "raw-instances.json"
    write_json(raw_file, {"instances":world.entities,"object_policy":world.object_policy,
                         "render_primary":mapping.get("render_primary_instances",False)})
    write_json(out / "sam31_range_audit.json",world.sam31_range_report())
    write_json(out / "run-provenance.json",{"head":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "dirty":subprocess.check_output(["git","status","--porcelain"],text=True).splitlines(),
        "config":str(Path(args.config).resolve()),"prompt_classes":classes,
        "include_attribute_prompts":args.include_attribute_prompts,
        "selected_views":selection["target_refs"],"sam_stats":dict(stats),
        "qwen_calls":0,"gpt_calls":0})
    if file_digest(capture / "frames.json") != manifest_hash:
        raise RuntimeError("source manifest changed during test")
    if all_landmarks:
        from scripts.audit_landmark_fusion import evaluate
        evaluate(raw_file,args.reference,out/"landmark-fusion-audit.json",
                 render_only=not getattr(args,"skip_render_only",False))
        return
    audit.run(SimpleNamespace(raw=str(raw_file),reference=args.reference,
        output=str(out / "sofa-ablation.json"),config=args.config,
        inspect_only=False,source_policy="auto",keep_views=None,
        compare_render_only=bool(target_counts["original"] and target_counts["simulator"]),
        variants=args.variants))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection",required=True,help="latest completed selection directory or its capture directory")
    p.add_argument("--reference",required=True,help="historical sofa-reference.json (evaluation/ROI only)")
    p.add_argument("--output",required=True)
    p.add_argument("--config",default="configs/main.json")
    p.add_argument("--sam-cache",help="optional exact-image SAM cache")
    p.add_argument("--min-pixels",type=int,default=8)
    p.add_argument("--select-only",action="store_true")
    p.add_argument("--all-landmarks",action="store_true",
                   help="Use every frozen selected photo; evaluate the multi-instance reference JSON")
    p.add_argument("--skip-render-only",action="store_true",
                   help="With --all-landmarks, omit the extra render-only graph comparison")
    p.add_argument("--include-attribute-prompts",action="store_true",
                   help="Diagnostic only: replay the old full SAM prompt list for comparison")
    p.add_argument("--refs",help="optional JSON list restricting to an inspected subset of sofa refs")
    p.add_argument("--variants",nargs="+",choices=("current","historical","no-part-prompts","no-underseg-sofa"),
                   default=["current","no-part-prompts","no-underseg-sofa"])
    run(p.parse_args())


if __name__ == "__main__":
    main()
