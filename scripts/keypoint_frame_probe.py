"""Offline direction checks using group 35 predictions. No training inputs are written."""

import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import keypoint_case_history as history
import numpy as np


def four_views(rows, kind):
    """Both yaws and both words. A half-turn swaps the two physical targets."""
    sites = defaultdict(dict)
    for r in rows:
        if r["kind"] != kind:
            continue
        scene, site, _, flip, arm = r["id"].split(":")
        key = (int(flip), int(arm))
        group = sites[scene, site]
        if key in group or r["mass"] == r["opposite"]:
            raise ValueError("Duplicate or tied view")
        group[key] = r["mass"] > r["opposite"]
    counts = Counter(sites=len(sites))
    for views in sites.values():
        if len(views) != 4:
            raise ValueError("Incomplete site")
        chosen = {flip ^ arm ^ (not ok) for (flip, arm), ok in views.items()}
        counts["fixed_place"] += int(len(chosen) == 1)
        counts["all_correct"] += int(all(views.values()))
    return dict(counts)


def face_then_walk(rows, side, straight):
    """Reuse precomputed forecasts after explicitly turning, once per physical ray."""
    table = {r["id"]: r for r in rows}
    rays = defaultdict(list)
    for r in rows:
        if r["kind"] != side:
            continue
        scene, site, _, flip, arm = r["id"].split(":")
        facing = int(flip) ^ int(arm)
        rays[f"{scene}:{site}:{straight}:{facing}:0"].append(r)
    if any(len(v) != 2 for v in rays.values()):
        raise ValueError("Both left and right must be matched to each physical ray")
    original = [r for pair in rays.values() for r in pair]
    rotated = [table[k] for k in rays]
    return {
        k: {
            field: sum(r[field] for r in group)
            for field in ("available", "hit", "side")
        }
        | {"n": len(group)}
        for k, group in (("original", original), ("rotated", rotated))
    }


def amplify(p, q):
    """Add one log likelihood ratio, original over swapped, to the original logits."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.shape != q.shape or not np.array_equal(p > 0, q > 0):
        raise ValueError("Expected shared legal support")
    weight = np.divide(p * p, q, out=np.zeros_like(p), where=q > 0)
    return weight / weight.sum(-1, keepdims=True)


def pick(probabilities, nearby):
    """Reproduce destination_choice on saved probabilities, including its tie break."""
    mass = probabilities @ nearby.T
    mass[probabilities <= 0] = -np.inf
    return np.where(mass == mass.max(1, keepdims=True), probabilities, -1).argmax(1)


def compare(c, directory):
    from keypoint_paths import PointIndex

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    result = {}
    for split in "RX":
        eps = history.raw_episodes(split)
        groups = defaultdict(list)
        with (directory / "pairedTurn35" / (split + ".pkl")).open("rb") as f:
            for r in pickle.load(f):
                groups[r["scene"]].append(r)
        records = []
        for scene, rows in groups.items():
            graph = GeometryGraph.load(c, scene)
            index = PointIndex(graph)
            surface = Surface(c, eps[rows[0]["id"]]["scene_id"])
            near = (index.distances()[0] < 3).astype(np.float64)
            p, q = [
                np.stack([r[k + "_dist"] for r in rows]).astype(float)
                for k in ("original", "changed")
            ]
            baseline, other = pick(p, near), pick(amplify(p, q), near)
            for i, r in enumerate(rows):
                u, v = map(int, index.rows[[baseline[i], other[i]]])
                saved = r["variants"]["original"]["goal"]
                if u != saved:
                    gap = float((near[baseline[i]] - near[index.column[saved]]) @ p[i])
                    print("CPU vs saved", split, r["id"], u, saved, gap)
                    if abs(gap) > 2e-6:
                        raise ValueError("Unexplained discrepancy in goal replay")
                e = eps[r["id"]]
                if (
                    Path(e["scene_id"]).stem != scene
                    or e["instruction"]["instruction_text"].split() != r["text"].split()
                ):
                    raise ValueError("Incorrect scene or instruction")
                goal = e["goals"][0]["position"]
                before, after, actual = [
                    surface.distance(graph.xyz[n], goal) < 3 for n in (u, v, saved)
                ]
                records.append(
                    {
                        "id": r["id"],
                        "scene": scene,
                        "before": bool(before),
                        "after": bool(after),
                        "original": u,
                        "amplified": v,
                        "saved": saved,
                        "saved_hit": bool(actual),
                    }
                )
        result[split] = records
    return result


def audit_objects(config, scenes):
    """Run with the model-side loader. Group by exact room set and text vector."""
    from keypoint_model import GeometryGraph, GraphInputs

    totals = Counter()
    for scene in sorted(scenes):
        m = GraphInputs(config, scene).memory(GeometryGraph.load(config, scene), "cpu")
        objects = (m.kind == 1).nonzero().flatten().tolist()
        linked = m.links[0, m.link_features[:, -1].bool()].unique().tolist()
        if not set(linked).issubset(objects):
            raise ValueError("Expected object-to-approach direction")
        seen = Counter()
        for j in objects:
            rooms = tuple(m.members[j].nonzero().flatten().tolist())
            if rooms:
                seen[rooms, m.descriptions[j].float().numpy().tobytes()] += 1
        totals.update(
            scenes=1,
            objects=len(objects),
            linked=len(linked),
            assigned=sum(seen.values()),
            repeated=sum(n for n in seen.values() if n > 1),
        )
    return totals


def main():
    parser = argparse.ArgumentParser()
    for arg in ("base", "directory", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--inventory", type=Path, help="Second map base for the CPU inventory"
    )
    args = parser.parse_args()
    cfg = history.read(args.base / "data/config.json")
    if args.inventory:
        scenes = history.read(args.directory / "native35/source-old.json")
        result = {
            "old": audit_objects(cfg, scenes),
            "new": audit_objects(
                history.read(args.inventory / "data/config.json"), scenes
            ),
        }
        print(result)
        (args.out / "inventory.json").write_text(json.dumps(result))
        return
    if cfg["navigation"]["success_m"] != 3:
        raise ValueError("Unexpected scoring radius")
    summary = {}
    for tag in ("fork35", "forkWords35"):
        rows = history.read(args.directory / tag / "measured.json")
        pair = (
            ("direct_lr", "direct_fb")
            if tag == "fork35"
            else ("direct_steps", "direct_fb_steps")
        )
        summary[tag] = face_then_walk(rows, *pair)
        for kind in sorted({r["kind"] for r in rows if r["kind"].startswith("direct")}):
            summary[kind] = four_views(rows, kind)
    print(summary)
    trials = compare(cfg, args.directory)
    for split, rows in trials.items():
        summary[split] = {
            "total": len(rows),
            "changed": sum(r["original"] != r["amplified"] for r in rows),
            "ties": sum(r["original"] != r["saved"] for r in rows),
            "saved": sum(r["saved_hit"] for r in rows),
            "before": sum(r["before"] for r in rows),
            "after": sum(r["after"] for r in rows),
            "gained": sum(r["after"] and not r["before"] for r in rows),
            "lost": sum(r["before"] and not r["after"] for r in rows),
        }
        print(split, summary[split])
    (args.out / "views.json").write_text(
        json.dumps({"summary": summary, "trials": trials})
    )


if __name__ == "__main__":
    main()
