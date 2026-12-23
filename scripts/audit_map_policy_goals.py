"""Offline analysis of start-pose destination hypotheses. Never selects policy actions."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

from cognitive_vln.map_policy.config import config, directory, read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface


def candidates(logits, distances, radius, limit=10):
    """Rank reachable centers, then take a spatially separated list without goal labels."""
    order = np.argsort(-logits, kind="stable")
    order = order[np.isfinite(logits[order])]
    separated = []
    for j in order:
        if (
            not separated
            or min(distances[j, separated].min(), distances[separated, j].min())
            >= radius
        ):
            separated.append(int(j))
        if len(separated) == limit:
            break
    return order[:limit].tolist(), separated


def mass_choice(logits, distances, radius):
    """Choose one reachable center using only predicted mass in its graph neighborhood."""
    if not np.isfinite(logits.max()):
        raise ValueError("No finite highest endpoint score")
    weights = np.exp(logits - logits.max())
    vote = (distances < radius).astype(weights.dtype) @ weights
    vote[~np.isfinite(logits)] = -np.inf
    return int(vote.argmax())


def predict(c, root, checkpoint):
    import torch

    from cognitive_vln.map_policy.candidates import RouteState
    from cognitive_vln.map_policy.dataset import Segment, collate
    from cognitive_vln.map_policy.export import restore
    from cognitive_vln.map_policy.memory_adapter import MemoryAdapter
    from cognitive_vln.map_policy.rollout import ValidationRollout

    model, _ = restore(checkpoint, c, "cuda")
    scenes = ValidationRollout(c).scenes
    rng = np.random.default_rng(c["seed"])
    output = {}
    with torch.inference_mode():
        for scene, starts in scenes.items():
            graph = GeometryGraph.load(c, scene)
            mem = MemoryAdapter(c, scene).tensors("cuda")
            if mem.ids != graph.ids:
                raise ValueError("Graph and policy memory differ")
            centers = mem.centers.tolist()
            dist = mem.travel[mem.centers].float().cpu().numpy()
            rows = {}
            for i in range(0, len(starts), 32):
                seq = []
                for s in starts[i : i + 32]:
                    if s.node is None:
                        rows[s.eid] = None
                        continue
                    now = RouteState(graph, s.node, s.rotation)
                    seq.append(
                        Segment(scene, s.eid, s.words, [now.event], [now.snapshot(0)])
                    )
                if not seq:
                    continue
                batch = collate(seq).to("cuda")
                out = model(mem, batch.inputs)
                paths = out.diagnostics["path_logp"].view(len(seq), 2, -1)
                scores = paths.logsumexp(1).cpu().numpy()
                route_scores = paths.amax(1).cpu().numpy()
                for segment, z, routes in zip(seq, scores, route_scores, strict=True):
                    if np.isnan(routes).any() or not np.array_equal(
                        np.isfinite(z), np.isfinite(routes)
                    ):
                        raise ValueError("Route and endpoint masks differ")
                    ranked, separated = candidates(
                        routes, dist, c["navigation"]["success_m"]
                    )
                    if np.isnan(z).any() or not np.isfinite(z).any():
                        raise ValueError("Invalid endpoint logits")
                    raw, spread = candidates(z, dist, c["navigation"]["success_m"])
                    radius = c["navigation"]["success_m"]
                    # Use the identical reachable set and separation for a map-only control.
                    shuffled = rng.random(len(z))
                    shuffled[~np.isfinite(z)] = -np.inf
                    _, random_spread = candidates(shuffled, dist, radius, limit=5)
                    rows[segment.eid] = {
                        "routes": ranked,
                        "separated_routes": separated,
                        "raw": raw,
                        "spread": spread,
                        "mass": [mass_choice(z, dist, radius)],
                        "random": random_spread,
                    }
            output[scene] = {"centers": centers, "rows": rows}
            print(scene, len(rows), flush=True)
    write(root / "predictions.json", output)


def summarize(c, root, checkpoint):
    from cognitive_vln.map_policy.ce_data import episodes

    pred = read(root / "predictions.json")
    labels = episodes(c, "val_unseen")
    entries = read(directory(c) / "val_unseen-episodes.json")
    rollout = checkpoint.parent / "rollouts/val_unseen" / checkpoint.stem
    with gzip.open(rollout / "trajectories.jsonl.gz", "rt") as f:
        paths = {r["episode"]: r["metrics"] for r in map(json.loads, f)}
    if set(paths) != set(entries) or len(paths) != 1839 or pred.keys() != labels.keys():
        raise ValueError("Expected full Val Unseen")
    groups = defaultdict(list)
    radius = c["navigation"]["success_m"]
    controls = []
    for scene, eps in labels.items():
        graph = GeometryGraph.load(c, scene)
        surface = Surface(c, eps[0]["asset"])
        points = graph.xyz[pred[scene]["centers"]]
        poses = defaultdict(list)
        rows = pred[scene]["rows"]
        if set(rows) != {e["id"] for e in eps}:
            raise ValueError("Incomplete prediction file")

        @cache
        def close(j, goal, surface=surface, points=points):
            return surface.distance(points[j], goal) < radius

        for e in eps:
            eid = e["id"]
            r = rows[eid]
            entry = entries[eid]
            if (r is None) != (entry["start"] is None) or entry["scene"] != scene:
                raise ValueError("Wrong prediction start")
            if r is not None:
                poses[entry["start"], tuple(e["rotation"])].append(e)
            m = paths[eid]
            flags = [
                any(close(j, tuple(e["goal"])) for j in r[name][:k]) if r else False
                for name, k in [
                    ("raw", 1),
                    ("raw", 3),
                    ("raw", 5),
                    ("raw", 10),
                    ("spread", 3),
                    ("spread", 5),
                    ("spread", 10),
                    ("mass", 1),
                    ("random", 1),
                    ("random", 5),
                ]
            ]
            length = entry["length_m"]
            bucket = (
                "未对齐"
                if length is None
                else "短于8米"
                if length < 8
                else "8至12米（不含12）"
                if length < 12
                else "至少12米"
            )
            outcome = (
                "成功"
                if m["success"]
                else "未进入"
                if m["never_entered"]
                else "未接入"
                if m["unattached"]
                else "进入后失败"
            )
            for name in ("全部", bucket, outcome):
                groups[name].append(flags)
        # Hold the mapped start and heading fixed. Compare against instructions
        # for another goal at least two success radii away at the same pose.
        for group in poses.values():
            for e in group:
                goal = tuple(e["goal"])
                alternatives = [
                    a
                    for a in group
                    if a["trajectory"] != e["trajectory"]
                    and surface.distance(goal, a["goal"]) >= 2 * radius
                ]
                if alternatives:
                    pair = []
                    for key, k in [("raw", 1), ("spread", 5)]:
                        hits = [
                            any(close(j, goal) for j in rows[a["id"]][key][:k])
                            for a in [e, *alternatives]
                        ]
                        pair.extend([hits[0], np.mean(hits[1:])])
                    controls.append(pair)
    if len(groups["全部"]) != 1839:
        raise ValueError("Incomplete counts")
    results = {
        name: {"n": len(vals), "hits": np.sum(vals, axis=0).tolist()}
        for name, vals in groups.items()
    }
    control = {
        "n": len(controls),
        "rates": dict(
            zip(
                ["top1", "swapped_top1", "separated_top5", "swapped_separated_top5"],
                np.mean(controls, axis=0).tolist(),
            )
        )
        if controls
        else {},
    }
    write(root / "coverage.json", {"groups": results, "instruction_control": control})
    with (root / "候选终点覆盖率.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "分组",
                "指令数",
                "首选",
                "前3",
                "前5",
                "前10",
                "分散前3",
                "分散前5",
                "分散前10",
                "邻域概率求和首选",
                "随机首选",
                "随机分散前5",
            ]
        )
        for name, values in results.items():
            writer.writerow(
                [name, values["n"], *[f"{x / values['n']:.2%}" for x in values["hits"]]]
            )
    print(results, control, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("predict", "summarize"))
    p.add_argument("--config", default="configs/map_point_policy_large_gru.yaml")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    context = args.out / "probe-context.json"
    if args.phase == "predict":
        settings = config(args.config)
        write(context, settings)
    else:
        settings = read(context)
    checkpoint = Path(settings["run"]) / "best_rollout.pt"
    (predict if args.phase == "predict" else summarize)(settings, args.out, checkpoint)
