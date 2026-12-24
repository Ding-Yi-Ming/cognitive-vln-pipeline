"""Check every newly admitted demonstration after conversion to policy tensors."""

import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from cognitive_vln.map_policy.candidates import RouteState
from cognitive_vln.map_policy.config import config, directory, read, write
from cognitive_vln.map_policy.dataset import collate
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.teacher_data import demonstration_segments
from cognitive_vln.map_policy.train import check_batch, seed_all


def validate(b):
    info = check_batch(b, set())
    target = b.targets
    for i, (_, row) in enumerate(b.records):
        y = row["label"]
        if (
            abs(
                float(b.inputs["events"][b.inputs["episode"][i], row["t"], 7])
                - math.log1p(row["distance_m"])
            )
            > 1.0e-5
            or bool(target["outcome"][i, 0]) != y["stop"]
        ):
            raise ValueError("History or STOP misaligned")
        # The order is shuffled before the tensors are scored.
        order = b.inputs["candidates"][i].tolist()
        terminal = any(
            y["destinations"][v] >= 0 and v in y["terminal"]
            for v in y.get("destinations", {})
        )
        for j, node in enumerate(order):
            wanted = -1
            if node >= 0 and terminal:
                if node not in y["hits"]:
                    wanted = 0
                elif node in y["destinations"] and node in y["terminal"]:
                    wanted = 1
            if target["outcome"][i, j + 1].item() != wanted:
                raise ValueError("Hypothetical arrival misaligned")
    return info


def verify(c):
    seed_all(c["seed"])
    root = directory(c)
    audit = Path(c["run"]) / "audit"
    if read(audit / "base.json")["counts"]["train"]["episodes"] != 10819:
        raise ValueError("Incomplete original corpus")
    recap = read(audit / "replay.json")
    cfg = c["training"]
    split = read(Path(c["data"]["memory_root"]).parent / "split_manifest.json")
    train = set(split["train"]) - set(split["val_unseen"] + split["test"])
    parts = cfg["rxr_parts"]
    meta = {
        "seed": c["seed"],
        "parts": parts,
        "segment_steps": cfg["segment_steps"],
        "scenes": {},
    }
    seen = set()
    counts = Counter()
    for entry in recap["scenes"]:
        scene = entry["scene"]
        if scene not in train or scene in meta["scenes"]:
            raise ValueError("Invalid training scene")
        with (root / "rxr" / f"{scene}.pkl").open("rb") as f:
            rows = pickle.load(f)
        with (audit / "selected" / f"{scene}.job").open("rb") as f:
            original = {x["id"]: x for x in pickle.load(f)}
        if (
            len(rows) != entry["routes"]
            or sum(len(t["samples"]) for _, _, t, _ in rows) != entry["states"]
        ):
            raise ValueError("Unexpected replay contents")
        if not rows:
            continue
        graph = GeometryGraph.load(c, scene)
        with np.load(root / (scene + ".npz")) as data:
            ids = data["ids"].tolist()
        if ids != graph.ids:
            raise ValueError("Graph and memory have different nodes")
        for key, text, trace, hits in rows:
            src = original[key]
            if key in seen or text != src["text"] or src["scene"] != scene:
                raise ValueError("Incorrect command or duplicated training episode")
            seen.add(key)
            state = RouteState(graph, trace["nodes"][0], src["rotation"])
            boundaries = {row["t"]: row for row in trace["samples"]}
            for i, (event, node) in enumerate(trace["events"]):
                if i:
                    state.advance(node)
                if state.node != node or not np.allclose(
                    state.event[0], event, atol=1.0e-5
                ):
                    raise ValueError("Wrong event or anchor")
                if i in boundaries:
                    row = boundaries[i]
                    snap = state.snapshot(i)
                    if (
                        not np.allclose(row["geometry"], snap["geometry"], atol=1.0e-5)
                        or not np.allclose(row["rotation"], state.rotation)
                        or row["rows"] != snap["rows"]
                    ):
                        raise ValueError("Candidate or orientation drift")
        meta["scenes"][scene] = []
        for i in range(parts):
            sub = rows[i::parts]
            segments = demonstration_segments(c, scene, sub, ids)
            n = 0
            for j in range(0, len(segments), cfg["rxr_batch_size"]):
                b = collate(segments[j : j + cfg["rxr_batch_size"]], shuffle=True)
                info = validate(b)
                counts.update({k: v for k, v in info.items() if k != "scene"})
                n += info["states"]
            meta["scenes"][scene].append(
                {"ids": [x[0] for x in sub], "states": n, "segments": len(segments)}
            )
        print(scene, len(rows), counts["states"], flush=True)
    if len(seen) != recap["routes"] or counts["states"] != recap["states"]:
        raise ValueError("Unexpected verified dataset size")
    meta.update(routes=len(seen), **counts)
    write(root / "rxr/verified.json", meta)
    print(len(meta["scenes"]), len(seen), counts)


if __name__ == "__main__":
    verify(config(Path(sys.argv[1])))
