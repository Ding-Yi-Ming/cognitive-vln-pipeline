"""Audit retained 3-D evidence in one fresh, serial SAM-cache prefix."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from cognitive_vln.io import read_json, relpath, write_json
from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.pipeline.surface_voxels import FIELD, decode_surface
from cognitive_vln.pipeline.view_pipeline import admit_view
from cognitive_vln.pipeline.world import World
from cognitive_vln.sam31_detector import hybrid_proposals
from cognitive_vln.mapping.build import load_depth
from cognitive_vln.mapping.landmark_tiers import is_core_review_category
from cognitive_vln.mapping.object_vocabulary import sam31_mapping_detections
from cognitive_vln.reasoning.landmark_mapping import mark_fixed_proposals


def read_jsonl(path):
    from json import loads
    with path.open(encoding="utf-8") as stream:
        return [loads(line) for line in stream if line.strip()]


def cached_prefix(root):
    """Bind a fresh run's cache writes to the serial localisation and admission logs."""
    geometry = root / "geometry"
    order = read_jsonl(geometry / "vlm_localization_audit.jsonl")
    admission = [row for row in read_jsonl(geometry / "semantic_sampling.jsonl")
                 if row.get("raw_proposals") is not None]
    cache = sorted((root / "sam31-view-cache").glob("*.json"), key=lambda p: p.stat().st_mtime_ns)
    if (len(order) != len(cache) or len(order) - len(admission) not in (0, 1)
            or len({p.stat().st_mtime_ns for p in cache}) != len(cache)
            or any(row["view"] != logged["view"] for row, logged in zip(admission, order))):
        raise ValueError("cannot bind the cache to a single fresh, ordered SAM run")
    return list(zip(admission, cache)), len(cache) - len(admission)


def evidence(entities, selected):
    result = []
    for entity_id, entity in entities.items():
        retained, dropped, retained_cells, dropped_cells, labels = set(), set(), set(), set(), set()
        for observation in entity["attributes"]:
            ref, values = observation["frame"], observation["values"]
            refs, cells = (retained, retained_cells) if ref in selected else (dropped, dropped_cells)
            refs.add(ref)
            cells.update(decode_surface(values.get(FIELD) or ""))
            if values.get("proposal_hint"):
                labels.add(values["proposal_hint"])
            labels.update(row["category"] for row in values.get("proposal_alternatives", []))
        result.append({
            "id": entity_id, "position": entity["position"], "proposal_labels": sorted(labels),
            "core_proposal": any(map(is_core_review_category, labels)),
            "retained_refs": sorted(retained), "discarded_refs": sorted(dropped),
            "retained_surface_cells_5cm": len(retained_cells),
            "discarded_only_surface_cells_5cm": len(dropped_cells - retained_cells),
            "total_surface_cells_5cm": len(dropped_cells | retained_cells),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping-root", type=Path, required=True)
    parser.add_argument("--acquisition", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.mapping_root.resolve()
    capture, geometry = root / "capture", root / "geometry"
    selected = {row["ref"] for row in read_json(args.acquisition)["decisions"] if row["selected"]}
    pairs, pending = cached_prefix(root)
    cfg = read_json(capture / "config.json")
    classes = read_json(geometry / "vlm_discovery.json")["prompt_classes"]
    frames = {row["id"]: row for row in read_json(capture / "frames.json")}
    world = World(cfg["scene"], cfg["mapping"], cfg["sensors"])
    started = perf_counter()
    counted = Counter()
    for index, (record, path) in enumerate(pairs, 1):
        ref = record["view"]
        raw = read_json(path)["response"]
        if raw["raw_proposal_count"] != record["raw_proposals"]:
            raise ValueError(f"cached proposal count differs from the run log at {ref}")
        raw = hybrid_proposals(raw, {"detections": []})
        active, _ = sam31_mapping_detections(raw, classes)
        frame, view = ref.split(":", 1)
        archived = frames[frame]["views"][view]
        image = geometry / "detector_rgb" / frame / f"{view}.jpg"
        result, _ = admit_view(world, mark_fixed_proposals(active), ref,
                              load_depth(relpath(capture, archived["depth"])), archived["camera"], image)
        if (result["accepted_categories"] != record["accepted_categories"]
                or len(result["rejected"]) != record["range_rejections"]):
            raise ValueError(f"replayed mask admission differs from the run log at {ref}")
        counted["retained" if ref in selected else "discarded"] += 1
        if index % 100 == 0 or index == len(pairs):
            print(f"Replayed recorded masks for {index}/{len(pairs)} views", flush=True)
    fused = consolidate_mask_graph(world.entities, world.object_policy)
    instances = evidence(world.entities, selected)
    lost = [row for row in instances if not row["retained_refs"]]
    report = {
        "audited_views": len(pairs), "uncommitted_cache_views": pending, "views_by_selection": counted,
        "mask_graph_observations": fused["observations"], "fused_candidates": len(instances),
        "candidates_with_no_retained_view": len(lost),
        "core_proposals_with_no_retained_view": sum(row["core_proposal"] for row in lost),
        "wall_seconds": perf_counter() - started, "instances": instances,
        "limits": "Only the completed prefix of a fresh cache is bound to the admission log. "
                  "Fused candidates and SAM hints are not independently labelled physical instances.",
    }
    write_json(args.out, report)
    print({key: value for key, value in report.items() if key != "instances"}, flush=True)


if __name__ == "__main__":
    main()
