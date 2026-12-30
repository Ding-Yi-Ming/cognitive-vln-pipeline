"""Prepare only original ScaleVLN tasks from newly restored human-labelled buildings."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import torch

from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from keypoint_augment import normalized, scale, select_commands
from keypoint_paths import teaching_plan


def reserved_text(data):
    # Exclude exact language overlaps. None of these episodes or answers
    # are used to generate the maps, landmarks, transitions or instructions.
    paths = [data/"r2r/R2R_VLNCE_v1-3"/s/(s+".json.gz") for s in ("train", "val_seen", "val_unseen")]
    paths.append(data/"rxr/RxR_VLNCE_v0/train/train_guide.json.gz")
    reserved = set()
    for path in paths:
        with gzip.open(path, "rt") as stream:
            for episode in json.load(stream)["episodes"]:
                reserved.add(normalized(episode["instruction"]["instruction_text"]))
    return reserved


def prepare(root, data, earlier, out):
    reserved = reserved_text(data)
    c = json.loads((root/"config.json").read_text())
    replay = json.loads((root/"data/scale/replay.json").read_text())
    known = set(json.loads((earlier/"index.json").read_text())["scenes"])
    result, rejected, steps, stats = {}, Counter(), Counter(), {}
    for rec in replay["scenes"]:
        if (out/"user-paused.json").exists():
            raise RuntimeError("Paused")
        scene = rec["scene"]
        if scene in known or scene in result or not rec.get("routes"):
            raise ValueError("Missing or repeated building")
        g = GeometryGraph.load(c, scene)
        path = root/"data/scale"/scene
        m = torch.load(path/"map.pt", map_location="cpu", weights_only=True)
        layout = json.loads((path/"layout.json").read_text())
        objects = sum(k.startswith("object/") for k in m["ids"])
        if m["scene"] != scene or m["ids"][:len(g.ids)] != g.ids or not objects or objects != len(layout["objects"]):
            raise ValueError("Prepared map cannot reproduce original graph and object indices")
        _, rows, count, reason = scale((root, scene, True), original_only=True)
        selected = select_commands(rows, reserved, Counter(), reason)
        if count != rec["routes"] or len(selected)+sum(reason.values()) != count:
            raise ValueError("Lost task")
        for row in selected:
            if row["source"] != "scale" or normalized(row["text"]) in reserved:
                raise ValueError("Unwanted data source")
            nodes, _, costs = teaching_plan(g, tuple(row["nodes"]))
            if list(nodes) != row["nodes"] or nodes[-1] not in row["stops"] or nodes[0] in row["stops"]:
                raise ValueError("Navigation replay mismatch")
            steps[costs[0]] += 1
        rejected.update(reason)
        stats[scene] = dict(kept=len(selected), rejected=reason, objects=objects, steps=len(g.ids))
        result[scene] = selected
        print(scene, len(selected), count, flush=True)
    counts = dict(kept=sum(steps.values()), plans=steps, rejected=rejected, details=stats)
    (out/"commands.json").write_text(json.dumps(result))
    (out/"quality.json").write_text(json.dumps(counts, indent=2))
    print(counts["kept"], steps, rejected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","data","earlier","out"):
        parser.add_argument(arg, type=Path)
    prepare(**vars(parser.parse_args()))
