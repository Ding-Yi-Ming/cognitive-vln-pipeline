"""Build training-only route targets once, without caching trainable representations."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

from cognitive_vln.map_policy.auxiliary import route_key
from cognitive_vln.map_policy.config import read
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from keypoint_augment import evidence, grounded_steps, normalized
from keypoint_gemini import assess, map_evidence
from keypoint_paths import PointIndex, teaching_plan
from keypoint_plan_train import waypoint_sets
from rxr_fit_pool import jobs


def targets(index, nodes, stops, rng):
    """One optimal segmentation. Check every executed arrival against the source."""
    route, end, cost = teaching_plan(index.graph, tuple(nodes))
    if tuple(nodes) != route:
        return None
    if (not 3 <= len(route) <= 118 or route[0] in stops or route[-1] not in stops
            or not set(stops) <= index.column.keys()):
        raise ValueError("Invalid training goal set")
    positions = [0]
    while positions[-1] < len(route)-1:
        i = positions[-1]
        j = rng.choice([k for k in range(i+1, end[i]+1) if cost[k]+1 == cost[i]])
        if index.path(route[i], route[j]) != list(route[i+1:j+1]):
            raise ValueError("Route changed on execution")
        positions.append(j)
    choices = waypoint_sets(SimpleNamespace(route=route, end=end), positions, index, stops, 117)
    labels = [index.column[route[j]] for j in positions[1:]]
    if len(labels) != cost[0] or not all(y in opts for y, opts in zip(labels, choices, strict=True)):
        raise ValueError("Incomplete replay or invalid alternative")
    return dict(node=route[0], labels=labels, choices=choices, sites=[index.column[u] for u in stops])


def pack(args):
    out, scale, scene, semantic, reserved = args
    cfg = read(scale / "config.json")
    src = "scale" if semantic else "gemini"
    extra = "srdf" if semantic else "marky"
    graph = GeometryGraph.load(cfg if semantic else read(out.parent / "base-config.json"), scene)
    if semantic:
        names = evidence(graph, read(scale / "data/scale" / scene / "layout.json"))
    else:
        names = map_evidence(cfg, scene, graph)
        prior = {route_key(scene, e["start"], e["goal"]) for _, e in jobs(scene)}
    index = PointIndex(graph)
    rng = random.Random("targets/" + scene)
    cached, inputs = {}, set()
    counts = defaultdict(Counter)
    for source in (src, extra):
        path = (out / (scene + ".raw") if source == src
                else out.parent / ("srdf" if semantic else "copied") / (scene + ".jsonl"))
        if not path.exists():
            continue
        c = counts[source]
        used = set()
        with path.open() as stream, (out / source / (scene + ".jsonl")).open("w") as dest:
            for line in stream:
                r = json.loads(line)
                c["input"] += 1
                if (not r["id"].startswith(f"{source}/{scene}/") or r.get("scene", scene) != scene
                        or not math.isfinite(r["heading"]) or r["source"] != source):
                    raise ValueError("Bad auxiliary source " + r["id"])
                text, nodes = r["text"], r["nodes"]
                cmd = normalized(text)
                if source == "marky":
                    poses = r["poses"]
                    if route_key(scene, poses[0], poses[-1]) in prior:
                        c["known_pair"] += 1
                        continue
                    reason, proof = assess(text, r["heading"], r, poses, graph.xyz, names)
                    if not proof:
                        c["reject_" + reason] += 1
                        continue
                elif semantic:
                    steps = grounded_steps(r, graph, names)
                    if source == "scale" and steps != r["landmark_steps"]:
                        raise ValueError("ScaleVLN changed since verification")
                    if not steps or len(steps) < 2:
                        c["reject_order"] += 1
                        continue
                key = (cmd, nodes[0], round(r["heading"] % 360, 5))
                if not cmd or cmd in reserved or key in inputs:
                    c["reserved_or_duplicate"] += 1
                    continue
                route = tuple(nodes)
                ident = route, tuple(r["stops"])
                if ident not in cached:
                    cached[ident] = targets(index, nodes, r["stops"], rng)
                y = cached[ident]
                if not y:
                    c["changed_path"] += 1
                    continue
                inputs.add(key)
                used.add(route)
                angle = math.radians(r["heading"])/2
                item = dict(id=r["id"], text=text, **y,
                            rotation=[0., -math.sin(angle), 0., math.cos(angle)])
                dest.write(json.dumps(item, separators=(",", ":")) + "\n")
                c.update(kept=1, multi=int(len(y["labels"]) > 1), points=len(y["labels"]),
                         edges=len(nodes)-1, words=len(text.replace(".", " ").split()))
        c["routes"] = len(used)
        c["scenes"] = int(c["kept"] > 0)
    return scene, dict(counts)


def shard(out, folder, source):
    scenes = set()
    for scene, rows in read(folder / "commands.json").items():
        accepted = [r for r in rows if r["source"] == source]
        if accepted:
            scenes.add(scene)
            with (out / (scene + ".raw")).open("x") as stream:
                for r in accepted:
                    stream.write(json.dumps(r, separators=(",", ":")) + "\n")
    return scenes


def prepare(base, out):
    root = out.parent.parent
    scale = root / "scale-ordered"
    gemini = root / "volume26/gemini/data-out"
    cfg = read(base / "data/config.json")
    split = read(base / "english-original.json")
    allowed = set(split["train"])
    lab = {r["scene"] for r in read(scale / "data/scale/replay.json")["scenes"]}
    if (allowed & set(split["unseen"]) or len(lab) != 120 or lab & (allowed | set(split["unseen"]))
            or cfg["policy"]["edge_budget"] != 117 or cfg["navigation"]["success_m"] != 3
            or read(gemini / "verified.json")["coverage"]["split"] != "train"):
        raise ValueError("Wrong training sources")
    out.mkdir()
    for s in ("srdf", "marky", "gemini", "scale"):
        (out / s).mkdir()
    (out.parent / "base-config.json").write_text(json.dumps(cfg))
    with gzip.open(Path(cfg["data"]["gt_root"]) / "val_seen/val_seen.json.gz") as stream:
        reserved = {normalized(e["instruction"]["instruction_text"]) for e in json.load(stream)["episodes"]}
    reserved.update(normalized(e["text"]) for s in allowed for _, e in jobs(s)
                    if e["id"] in split["held_out_rxr"])
    reserved.update(normalized(r["text"]) for rows in read(scale / "commands.json").values()
                    for r in rows if r["source"] == "heldout")
    mp = shard(out, gemini, "gemini")
    hm = shard(out, scale, "scale")
    if not mp <= allowed or not hm <= lab:
        raise ValueError("Non-training scenes in source annotations")
    print("Prepared raw sources", len(hm), len(mp), "reserved", len(reserved))
    tasks = [(out, scale, s, s in lab, reserved) for s in sorted(lab | allowed)
             if s in (mp | hm) or (out.parent / "copied" / (s + ".jsonl")).exists()]
    totals = defaultdict(Counter)
    counts = {}
    with ProcessPoolExecutor(4) as pool:
        for scene, result in pool.map(pack, tasks):
            counts[scene] = result
            print(scene, {k: v["kept"] for k, v in result.items()})
            for source, c in result.items():
                totals[source].update(c)
    print(dict(totals))
    for src, n in [("scale", 48134), ("gemini", 174741),
                   ("marky", read(out.parent / "copied/alignment.json")["aligned"]),
                   ("srdf", read(out.parent / "srdf/alignment.json")["replayed"])]:
        if totals[src]["input"] != n or not totals[src]["kept"]:
            raise ValueError("Incomplete training catalog for " + src)
    (out / "verified.json").write_text(json.dumps(dict(parent=str(base), scale=str(scale),
                                                       totals=totals, scenes=counts)))
    for f in out.glob("*.raw"):
        f.unlink()


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
