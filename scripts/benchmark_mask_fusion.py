#!/usr/bin/env python3
"""Re-run association on measured observations from an exported semantic map.

Does not run detector, VLM, or modify the map. Archived post-label detections
are a selected subset of raw masks, and their inherited labels are diagnostic
references only, not ground truth or association evidence.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cognitive_vln.pipeline.object_fusion import evidence_policy
from cognitive_vln.pipeline.spatial_dedup import consolidate_spatial_entities
from cognitive_vln.pipeline.surface_voxels import FIELD, GRAPH_FIELD
from cognitive_vln.pipeline.world import World
from cognitive_vln.sam31_detector import UNLABELED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", nargs="+", default=["legacy", "conceptgraphs_geometry", "maskclustering"],
                        choices=["legacy", "conceptgraphs_geometry", "maskclustering"])
    args = parser.parse_args()
    t = perf_counter()
    original = json.loads(Path(args.map).read_text())
    source = original["semantic"]["entities"]
    data = []
    old_counts = Counter()
    labels = {}
    for eid, row in sorted(source.items()):
        if "sam31" not in row.get("source", ""):
            continue
        observations = row.get("detections", [])
        if not observations:
            continue
        old_counts[row["category"]] += 1
        for obs in observations:
            v = obs["values"]
            if row.get("position") is None or v.get("center_xyz") is None:
                continue
            if not (v.get(FIELD) or v.get(GRAPH_FIELD)):
                continue
            # Identity/category labels come from the previous VLM run and
            # are not used as positive or negative merge evidence.
            idx = len(data)
            labels[idx] = (eid, row["category"])
            data.append((obs["frame"], {**v, "category": UNLABELED}))
    # Stable integer identity for statistics, independent of entity id.
    # World.entity copies attributes; add provenance to each copy.
    print(f"Loaded {len(data)} measured archive observations from {sum(old_counts.values())} prior entities in {perf_counter()-t:.2f}s", flush=True)
    output = {"input": str(args.map), "archived_instances_with_detections": sum(old_counts.values()),
              "input_observations": len(data), "archived_category_counts": dict(old_counts),
              "limitations": "Selected post-label stored masks only; no raw metric depth, rejected masks, or GT. Inherited old labels are diagnostic, not accuracy.",
              "methods": {}}
    for method in args.methods:
        start=perf_counter()
        world=World("replay", {"cell_m": .1, "floor_bin_m": .48,
                             "instance_fusion_method": method}, {"radius_m": .1})
        for i,(ref, v) in enumerate(data):
            vals = {**v, "_benchmark_observation_id": i}
            world.entity(UNLABELED, "landmark", ref, v["center_xyz"], "sam31_rgbd",
                         float(v.get("confidence", .5)), vals)
        association_seconds=perf_counter()-start
        before=len(world.entities)
        print(f"{method}: {before} entities after admission ({association_seconds:.1f}s), consolidating...", flush=True)
        audit = consolidate_spatial_entities(world.entities, world.object_policy, method=method)
        counts, multiview, mixed, source_links = Counter(), Counter(), [], []
        used = set()
        for eid,row in world.entities.items():
            ids=[o["values"]["_benchmark_observation_id"] for o in row["attributes"]]
            used.update(ids)
            prior=Counter(labels[i][1] for i in ids)
            previous=Counter(labels[i][0] for i in ids)
            label=prior.most_common(1)[0][0]
            counts[label]+=1
            multiview[label]+=int(len(row["views"])>1)
            if len(prior)>1:
                mixed.append({"id":eid,"categories":dict(prior),"old_entities":dict(previous)})
            source_links.append({"id":eid,"old_entities":dict(previous),"categories":dict(prior),
                                 "views":len(row["views"]),"position":row["position"],"observation_ids":ids})
        out={"before_consolidation": before, "instances": len(world.entities),
             "multiview_instances":sum(multiview.values()), "stored_observations_retained":len(used),
             "category_majority_counts":dict(counts), "multiview_category_majority_counts":dict(multiview),
             "mixed_inherited_categories":len(mixed), "mixed_examples":mixed,
             "association_seconds":round(association_seconds,3), "total_seconds":round(perf_counter()-start,3),
             "audit":audit,"source_links":source_links}
        output["methods"][method]=out
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(output,indent=2))
        print(f"{method}: {len(world.entities)} instances; {sum(multiview.values())} multiview; "
              f"{len(mixed)} mixed old labels; {len(used)} observations retained; {out['total_seconds']}s",flush=True)


if __name__ == "__main__":
    main()
