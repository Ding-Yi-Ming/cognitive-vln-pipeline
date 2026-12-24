"""Check provenance, graph alignment and actual shuffled policy targets before training."""

import argparse
import json
import math
import pickle
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from verify_teacher_batches import validate

from cognitive_vln.map_policy.candidates import RouteState
from cognitive_vln.map_policy.config import config, directory, read, write
from cognitive_vln.map_policy.dataset import collate
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.teacher_data import (
    check_scale_scenes,
    demonstration_segments,
)
from cognitive_vln.static_map.common import load
from cognitive_vln.static_map.views import check, clean_view


def select(root, scenes, seed, limit):
    by_text = defaultdict(list)
    for scene in sorted(scenes):
        for key, _, _, text in read(root / scene / "proof.json"):
            by_text[text].append(key)
    rng = random.Random(seed)
    return {
        key
        for group in by_text.values()
        for key in rng.sample(group, min(limit, len(group)))
    }


def check_route(graph, trace, path, h, hits):
    if (
        [graph.ids[i][5:] for i in trace["nodes"] if graph.ids[i].startswith("view/")]
        != path
        or trace["nodes"][-1] not in hits
        or trace["nodes"][0] in hits
        or not 0 < trace["first_stop"] < len(trace["nodes"])
    ):
        raise ValueError("Wrong physical demonstration")
    state = RouteState(
        graph, trace["nodes"][0], [0.0, -math.sin(h / 2), 0.0, math.cos(h / 2)]
    )
    boundaries = {r["t"]: r for r in trace["samples"]}
    for i, (u, (event, node)) in enumerate(
        zip(trace["nodes"], trace["events"], strict=True)
    ):
        if i:
            state.advance(u)
        if node != u or not np.allclose(event, state.event[0], atol=1.0e-5):
            raise ValueError("Map or history mismatch")
        if i in boundaries:
            r = boundaries[i]
            snap = state.snapshot(i)
            if (
                r["rows"] != snap["rows"]
                or not np.allclose(snap["geometry"], r["geometry"], atol=1.0e-5)
                or not np.allclose(state.rotation, r["rotation"])
                or (i >= trace["first_stop"]) != r["label"]["stop"]
            ):
                raise ValueError("Wrong pose, candidate or STOP")


def verify_scene(job):
    c, rec, accepted = job
    s = rec["scene"]
    root = directory(c) / "scale" / s
    cfg = c["training"]
    graph = GeometryGraph.load(c, s)
    item = load(root / "map.pt")
    m = item["memory"]
    n = len(graph.ids)
    check(clean_view(item["inputs"]), item["index"])
    if (
        item["scene"] != s
        or m["scene"] != s
        or item["ids"] != m["ids"]
        or m["ids"][:n] != graph.ids
        or not torch.equal(m["regions"], item["index"]["region_rows"])
        or not torch.equal(m["xyz"], item["inputs"]["coordinates"])
        or not np.allclose(m["xyz"][:n].numpy(), graph.xyz, atol=1.0e-5)
    ):
        raise ValueError("Scene coordinates or node order changed")
    proof = {k: (p, h, t) for k, p, h, t in read(root / "proof.json")}
    with (Path(c["run"]) / "source" / s / "episodes.jsonl").open() as f:
        original = {
            (tuple(p), h, " ".join(t.lower().split())) for p, h, t in map(json.loads, f)
        }
    with (root / "traces.pkl").open("rb") as f:
        all_rows = pickle.load(f)
    if (
        len(all_rows) != rec["routes"]
        or len(proof) != len(all_rows)
        or sum(len(t["samples"]) for _, _, t, _ in all_rows) != rec["states"]
    ):
        raise ValueError("Replay totals changed")
    rows = [r for r in all_rows if r[0] in accepted]
    if not rows or len(rows) != len(accepted):
        raise ValueError("Missing training routes")
    seed = c["seed"] + int(s[:5])
    random.seed(seed)
    torch.manual_seed(seed)
    random.shuffle(rows)
    for key, text, trace, hits in rows:
        p, h, t = proof[key]
        if (
            (tuple(p), h, t) not in original
            or text != t
            or key != f"scale/{s}/{p[0]}/{p[-1]}"
        ):
            raise ValueError("Unmatched ScaleVLN instruction")
        check_route(graph, trace, p, h, hits)
    parts = []
    counts = Counter()
    for i in range(cfg["scale_parts"]):
        subset = rows[i :: cfg["scale_parts"]]
        with (root / f"part-{i}.pkl").open("wb") as f:
            pickle.dump(subset, f, protocol=5)
        segments = demonstration_segments(c, s, subset, m["ids"], "scale")
        size = cfg["scale_batch_size"]
        states = 0
        for j in range(0, len(segments), size):
            info = validate(collate(segments[j : j + size], shuffle=True))
            counts.update({k: v for k, v in info.items() if k != "scene"})
            states += info["states"]
        if states != sum(len(t["samples"]) for _, _, t, _ in subset):
            raise ValueError("Lost training states")
        parts.append(
            {"ids": [r[0] for r in subset], "states": states, "segments": len(segments)}
        )
    print(s, len(rows), counts["states"], flush=True)
    return s, parts, counts


def verify(c, workers):
    root = directory(c) / "scale"
    records = [r for r in read(root / "replay.json")["scenes"] if r.get("routes")]
    source = read(Path(c["run"]) / "source/index.json")
    scenes = {r["scene"] for r in records}
    split = read(Path(c["data"]["memory_root"]).parent / "split_manifest.json")
    check_scale_scenes(scenes, split)
    if len(scenes) != len(records) or not scenes <= source["scenes"].keys():
        raise ValueError("Wrong training scenes")
    cfg = c["training"]
    keep = select(root, scenes, c["seed"], cfg["auxiliary"]["max_per_text"])
    grouped = defaultdict(set)
    for key in keep:
        grouped[key.split("/")[1]].add(key)
    counts = Counter()
    parts = {}
    torch.set_num_threads(1)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for s, entries, stats in pool.map(
            verify_scene, ((c, r, grouped[r["scene"]]) for r in records)
        ):
            parts[s] = entries
            counts.update(stats)
    if {k for gs in parts.values() for g in gs for k in g["ids"]} != keep or counts[
        "corrections"
    ]:
        raise ValueError("Bad shard membership")
    write(
        root / "verified.json",
        dict(
            source=source["source"],
            seed=c["seed"],
            parts=cfg["scale_parts"],
            segment_steps=cfg["segment_steps"],
            scenes=parts,
            routes=len(keep),
            **counts,
        ),
    )
    print(len(parts), len(keep), counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    verify(config(args.config), args.workers)
