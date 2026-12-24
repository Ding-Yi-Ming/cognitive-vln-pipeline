"""Rebuild English RxR training labels on the same directed surfaces as R2R.

Run index and select with the model Python. Replay uses the simulator Python.
The existing data directory (graph, words, R2R) stays read-only.
"""

import argparse
import math
import pickle
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from cognitive_vln.map_policy.auxiliary import index_source, route_key
from cognitive_vln.map_policy.config import action_budget, directory, read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from cognitive_vln.map_policy.instruction_quality import (
    first_angles,
    opening,
    opposite_stair_motion,
    stair_cue,
)
from cognitive_vln.map_policy.replay import dump, trace_route
from cognitive_vln.map_policy.route_alignment import Aligner


def training_assets(c, jobs):
    split = read(Path(c["data"]["memory_root"]).parent / "split_manifest.json")
    scenes = {s: g["train"][0]["asset"] for s, g in jobs.items() if g.get("train")}
    if set(scenes) != set(split["train"]) or set(scenes).intersection(
        split["val_unseen"] + split["test"]
    ):
        raise ValueError("Unexpected training building")
    return scenes


def index(c, root):
    jobs = read(directory(c) / "jobs.json")
    scenes = training_assets(c, jobs)
    excluded = {
        route_key(s, r["start"], r["goal"])
        for s, g in jobs.items()
        for r in g.get("val_seen", [])
    }
    cfg = c["training"]["auxiliary"]
    (root / "raw").mkdir(exist_ok=True)
    data = index_source(
        root / "raw",
        Path(cfg["rxr_root"]) / "train_guide",
        scenes,
        excluded,
        "rxr",
        cfg,
        c["seed"],
    )
    write(root / "input.json", data)


def reject(e, tokens):
    if len(tokens) > 160 or len(tokens) < 12 or 100 in tokens:
        return "token_coverage"
    if (
        len(e["locations"]) < 3
        or not all(math.isfinite(x) for p in e["anchors"] + e["locations"] for x in p)
        or not math.isclose(math.hypot(*e["rotation"]), 1, abs_tol=1e-4)
    ):
        return "invalid_pose"
    if math.dist(e["locations"][-1], e["goal"]) >= 1.5:
        return "end_mismatch"
    text = " ".join(re.findall("[a-z0-9]+", e["text"].lower()))
    cue = opening(text)
    angles = first_angles(e)
    if (
        cue in ("left", "right")
        and all(-150 < (1 if cue == "right" else -1) * a < -45 for a in angles)
    ) or (cue == "around" and all(abs(a) < 30 for a in angles)):
        return "opposite_opening"
    stair = stair_cue(text)
    if stair and opposite_stair_motion(e, stair):
        return "opposite_stairs"
    if re.search(r"\b(?:unintelligible|inaudible|untranscribable|cannot hear)\b", text):
        return "transcription"
    return ""


def select(c, root):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(c["data"]["text_root"]) / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    jobs = read(directory(c) / "jobs.json")
    scenes = training_assets(c, jobs)
    src = read(root / "input.json")
    rejected = Counter()
    ledger = {}
    seen = {
        r["text"].casefold()
        for group in jobs.values()
        for eps in group.values()
        for r in eps
    }
    (root / "selected").mkdir(exist_ok=True)
    for scene, n in sorted(src["scenes"].items()):
        with (root / "raw" / f"rxr-{scene}.job").open("rb") as f:
            rows = pickle.load(f)
        if len(rows) != n or any(
            e["asset"] != scenes[scene] or e["scene"] != scene for e in rows
        ):
            raise ValueError("RxR asset or count mismatch")
        # Favor new routes. Never reintroduce excluded R2R utterances.
        paths = {
            tuple(map(tuple, r["anchors"]))
            for split in jobs[scene].values()
            for r in split
        }
        random.Random(f"{c['seed']}/{scene}").shuffle(rows)
        chosen = []
        for e in rows:
            key = tuple(map(tuple, e["anchors"]))
            text = e["text"].casefold()
            reason = reject(e, tok.encode(e["text"], add_special_tokens=False).ids)
            if not reason and (key in paths or text in seen):
                reason = "duplicate"
            if reason:
                rejected[reason] += 1
                continue
            paths.add(key)
            seen.add(text)
            chosen.append(e)
        ledger[scene] = len(chosen)
        dump(root / "selected" / f"{scene}.job", chosen)
    meta = {
        "eligible": sum(ledger.values()),
        "rejected": dict(rejected),
        "scenes": ledger,
    }
    if sum(rejected.values()) + meta["eligible"] != src["counts"]["selected"]:
        raise ValueError("RxR accounting")
    write(root / "selection.json", meta)
    print(meta, flush=True)


def check_trace(graph, trace, hits, budget):
    nodes = trace["nodes"]
    if (
        len(nodes) - 1 > budget
        or [j for _, j in trace["events"]] != nodes
        or not trace["samples"]
        or trace["samples"][0]["t"] != 0
        or not trace["samples"][-1]["label"]["stop"]
        or nodes[-1] not in hits
    ):
        raise ValueError("Invalid teacher history or endpoint")
    for x in trace["samples"]:
        t = x["t"]
        label = x["label"]
        if (
            x["node"] != nodes[t]
            or label["stop"] != (t >= trace["first_stop"])
            or bool(label["positive"]) == label["stop"]
            or (label["stop"] and nodes[t] not in hits)
        ):
            raise ValueError("Invalid teacher instruction target")
        paths = graph.waypoints(nodes[t])
        if list(paths) != x["rows"] or x["candidate_ids"] != [
            graph.ids[n] for n in paths
        ]:
            raise ValueError("Teacher candidate mismatch")
        for i in label["positive"]:
            n = x["rows"][i]
            end = label["destinations"][n]
            if end <= t or paths[n].hops != tuple(nodes[t + 1 : end + 1]):
                raise ValueError("Teacher move does not execute on demonstration")


def replay_scene(args):
    c, root, scene, expected, limit = args
    with (root / "selected" / f"{scene}.job").open("rb") as f:
        eps = pickle.load(f)
    if not eps or len(eps) != expected:
        raise ValueError("Empty or stale selection")
    graph = GeometryGraph.load(c, scene)
    surface = Surface(c, eps[0]["asset"])
    align = Aligner(graph, surface, c["labels"])
    graph.waypoints = lru_cache(maxsize=1200)(graph.waypoints)
    nodes = np.array(list(graph.links), dtype=int)
    xyz = graph.xyz[nodes]
    radius = c["navigation"]["success_m"]
    skipped = Counter()
    routes = []
    for e in eps:
        if len(routes) >= limit:
            break
        # Require a genuine approach and a terminal point on the same NavMesh.
        if surface.distance(e["locations"][-1], e["goal"]) >= 1.5:
            skipped["raw_terminal"] += 1
            continue
        trace = trace_route(graph, align, e, c, training=True)
        if trace["invalid"]:
            skipped[trace["invalid"]] += 1
            continue
        if not 4 <= len(trace["samples"]) <= 32 or trace["first_stop"] == 0:
            skipped["length"] += 1
            continue
        near = nodes[np.linalg.norm(xyz - e["goal"], axis=-1) < radius + 1.0]
        hits = frozenset(
            int(i) for i in near if surface.distance(graph.xyz[i], e["goal"]) < radius
        )
        check_trace(graph, trace, hits, action_budget(c))
        routes.append((e["id"], e["text"], trace, hits))
    res = {
        "scene": scene,
        "routes": len(routes),
        "states": sum(len(t["samples"]) for _, _, t, _ in routes),
        "rejected": dict(skipped),
        "unused": expected - sum(skipped.values()) - len(routes),
    }
    dump(directory(c) / "rxr" / f"{scene}.pkl", routes)
    print(res, flush=True)
    return res


def replay(c, root, limit, workers):
    target = directory(c) / "rxr"
    target.mkdir(exist_ok=True)
    if target.is_symlink() or (target / "verified.json").exists():
        raise ValueError("Cannot overwrite verified training data")
    selected = read(root / "selection.json")["scenes"]
    if not set(selected) <= training_assets(c, read(directory(c) / "jobs.json")).keys():
        raise ValueError("Invalid RxR split")
    tasks = [
        (c, root, s, n, limit)
        for s, n in sorted(selected.items(), key=lambda r: -r[1])
        if n
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        summary = list(pool.map(replay_scene, tasks))
    total = {k: sum(row[k] for row in summary) for k in ("routes", "states")}
    if not total["routes"]:
        raise ValueError("No validated RxR routes")
    write(root / "replay.json", dict(limit=limit, scenes=summary, **total))
    print(total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("stage", choices=("index", "select", "replay"))
    parser.add_argument("--limit", type=int, default=72)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    c = read(args.config)
    root = Path(c["run"]) / "audit"
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "replay":
        replay(c, root, args.limit, args.workers)
    else:
        {"index": index, "select": select}[args.stage](c, root)
