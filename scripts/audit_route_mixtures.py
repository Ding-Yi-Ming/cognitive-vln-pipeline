"""Recompute every training contrast's label using the original simulator mesh."""
import json
import pickle
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from keypoint_wait import exit_if_paused


def audit(base, jobs, pairs, out):
    cfg = json.loads((base / "data/config.json").read_text())
    info = json.loads((base / "english-original.json").read_text())
    split = json.loads((pairs / "split.json").read_text())
    parts = [set(split[k]) for k in ("train", "calibration", "select")]
    if (sum(map(len, parts)) != len(set.union(*parts))
            or not set.union(*parts) <= set(info["train"]) - set(info["unseen"])):
        raise ValueError("Unverified training buildings")
    counts, bad, first, seen = Counter(), [], {}, set()
    for sc in split["train"]:
        exit_if_paused(out)
        g = GeometryGraph.load(cfg, sc)
        with (jobs / (sc + ".pkl")).open("rb") as f:
            text = {row["id"]: (source, row) for source, row in pickle.load(f)}
        nav = Surface(cfg, f"mp3d/{sc}/{sc}.glb")
        distances = {}
        for b in json.loads((pairs / (sc + ".json")).read_text()):
            for row in b["rows"]:
                k = row["eid"]
                src, raw = text[k]
                if (k in seen or src != b["source"] or raw["scene"] != sc
                        or not np.allclose(row["rotation"], raw["rotation"], atol=1e-5)):
                    raise ValueError("Wrong command or departure")
                seen.add(k)
                counts["examples"] += 1
                for arm in ("random", "mixed"):
                    group = row[arm]
                    if (len(group) != 5 or len({p[-1] for tag, p in group}) != 5
                            or not 0 < sum(row["hits"]) < 5):
                        raise ValueError("Invalid group")
                    for i, (tag, path) in enumerate(group):
                        if (len(path) > cfg["policy"]["edge_budget"] + 1 or path[0] != row["node"]
                                or any(v not in g.links[u] for u, v in zip(path, path[1:]))):
                            raise ValueError("Invalid walk")
                        end = path[-1]
                        key = (tuple(raw["goal"]), end)
                        if key not in distances:
                            distances[key] = nav.distance(g.xyz[end], raw["goal"])
                        ne = distances[key]
                        target = ne < cfg["navigation"]["success_m"]
                        if target != row["hits"][i] or target != (end in row["stops"]):
                            bad.append((sc, k, tag, end, ne))
                        counts[arm] += 1
                        counts[arm+"_positive"] += int(target)
                        if not target:
                            counts[arm+"_under4"] += int(ne < 4)
                            demo = row["route"]
                            stem = next((j for j, (u, v) in enumerate(zip(demo, path)) if u != v),
                                        min(len(demo), len(path))) - 1
                            counts[arm+"_stem"] += int(stem >= 2)
                            counts[arm+"_within2edges"] += int(abs(len(path)-len(demo)) <= 2)
                        if tag not in first:
                            first[tag] = dict(scene=sc, task=k, text=raw["text"], path=path,
                                              source=src, demo=row["route"], error_m=ne, success=target)
        print(sc, counts["examples"], len(distances), "mismatches", len(bad), flush=True)
    payload = dict(counts=dict(counts), first=first, mismatches=bad)
    (out/"audit.json").write_text(json.dumps(payload))
    print(counts)
    total = json.loads((pairs/"summary.json").read_text())["counts"]
    if (bad or counts["examples"] != total["r2r"] + total["rxr"]
            or counts["mixed_positive"] != counts["random_positive"]):
        raise ValueError("Training candidate audit failed")


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
