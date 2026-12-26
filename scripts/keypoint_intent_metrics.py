"""Pair completed navigation trajectories in Habitat, outside the policy process."""
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

RXR = Path("runs/vln_paper_data/simplevln/official/eval/data/vln_data/eval_data/rxr/val_unseen")


def traces(root, split):
    rxr = split == "rxr"
    paths = (root / "rxr-en").glob("*.jsonl.gz") if rxr else [root / split / "trajectories.jsonl.gz"]
    metrics = read(root / "rxr-en/metrics.json") if rxr else None
    result = {}
    for path in paths:
        with gzip.open(path, "rt") as f:
            for row in map(json.loads, f):
                i = row["episode"]
                if i in result:
                    raise ValueError("Duplicate trajectory")
                if rxr:
                    row["metrics"] = metrics[i]
                result[i] = row
    return result


def commands(row):
    return [(d["node"], d["selected"]) for d in row["decisions"]]


def check_pair(old, new, arm):
    a, b = commands(old), commands(new)
    if old["scene"] != new["scene"] or old["nodes"][:1] != new["nodes"][:1]:
        raise ValueError("Start or building changed")
    if arm is None:
        # Different trained policies may disagree on the very first move.
        return first_change(a, b)
    if a[:1] != b[:1]:
        raise ValueError("First action changed before memory was available")
    if arm == "control":
        if a != b or any(old[k] != new[k] for k in ("nodes", "status", "metrics")):
            raise ValueError("Unmodified rollout differs from the source checkpoint")
    for j, d in enumerate(new["decisions"]):
        audit = d["intent"]
        if not j and (audit["raw_goal"] != audit["used_goal"] or audit["prior_point"] is not None):
            raise ValueError("Nonempty memory on first action")
        if arm in ("control", "route") and audit["raw_goal"] != audit["used_goal"]:
            raise ValueError("Unexpected goal intervention")
        if arm in ("control", "goal") and audit["prior_point"] is not None:
            raise ValueError("Unexpected route intervention")
        if d["decision"] == "GO_TO" and d["selected"] != audit["raw_point"] and audit["prior_point"] is None:
            raise ValueError("Pointer changed without a valid prior")
    return first_change(a, b)


def first_change(a, b):
    for j, (x, y) in enumerate(zip(a, b)):
        if x != y:
            if x[0] != y[0]:
                raise ValueError("Different poses before the first action change")
            return j
    if len(a) != len(b):
        raise ValueError("Unexplained end of trajectory")
    return None


def behavior(row, near):
    moves = [d for d in row["decisions"] if d["decision"] == "GO_TO"]
    hits = [near(d["plan"][-1]) for d in moves]
    j = hits.index(True) if any(hits) else None
    later = j is not None and j + 1 < len(hits)
    return dict(
        hit=bool(any(hits)), first_hit=bool(hits and hits[0]), later=later,
        dropped=later and not hits[j+1], moves=len(moves), meters=row["length_m"],
        missed=row["metrics"]["missed"], entered=row["metrics"]["entered"],
        never=row["metrics"]["never_entered"], limit=row["status"] == "MOVE_LIMIT",
        recovered=bool(hits and not hits[0] and row["metrics"]["success"]),
    )


def evaluate(checkpoint, dest, split, n, config, stream, *, intervention=True):
    rxr = split == "rxr"
    label = "val_unseen" if split == "r2r" else "val_seen"
    path = (RXR / "val_unseen_guide_en.json.gz" if rxr else
            Path(config["data"]["episode_root"]) / label / (label + ".json.gz"))
    with gzip.open(path) as f:
        episodes = json.load(f)["episodes"]
    old, new = traces(checkpoint, split), traces(dest, split)
    if not (len(old) == n == len(episodes) and old.keys() == new.keys() ==
            {str(e["episode_id"]) for e in episodes}):
        raise ValueError("Incomplete validation set")
    by_scene = defaultdict(list)
    for e in episodes:
        by_scene[e["scene_id"]].append(e)
    count = defaultdict(Counter)
    for asset, eps in by_scene.items():
        scene = Path(asset).stem
        surface = Surface(config, asset)
        graph = GeometryGraph.load(config, scene)
        idx = {node: j for j, node in enumerate(graph.ids)}

        @lru_cache(None)
        def distance(node, target):
            return surface.distance(graph.xyz[idx[node]], target)

        for e in eps:
            i = str(e["episode_id"])
            a, b = old[i], new[i]
            changed = check_pair(a, b, dest.name if intervention else None)
            goal = tuple(e["goals"][0]["position"])
            d = surface.distance(e["start_position"], goal)
            group = ("nonfinite" if not math.isfinite(d) else
                     "long" if d >= 12 else "middle" if d >= 8 else "short")

            def near(node):
                return distance(node, goal) < 3

            before, after = a["metrics"]["success"], b["metrics"]["success"]
            prev, now = behavior(a, near), behavior(b, near)
            groups = ["all", group, "scene_" + scene]
            if group == "long" and prev["moves"]:
                groups.append("long_attached")
                groups.append("long_initial_hit" if prev["first_hit"] else "long_initial_miss")
                if prev["dropped"]:
                    groups.append("long_control_dropped")
            if intervention and b["decisions"]:
                first = b["decisions"][0]["intent"]
                groups.append("first_goal_hit" if near(first["raw_goal"]) else "first_goal_miss")
            delta = dict(n=1, before=int(before), after=int(after),
                         gained=int(after and not before), lost=int(before and not after),
                         changed=int(changed is not None))
            for prefix, stats in (("old_", prev), ("new_", now)):
                delta.update({prefix + k: v for k, v in stats.items()})
            for key in groups:
                count[key].update(delta)
            record = dict(split=split, scene=scene, id=i, trajectory=e["trajectory_id"],
                          group=group, before=before, after=after, first_change=changed,
                          original=prev, intervention=now)
            print(json.dumps(record, allow_nan=False), file=stream)
    print(dest.name, split, "all", count["all"]["after"], "/", n,
          "long", count["long"]["after"], "/", count["long"]["n"], flush=True)
    return dict(count)


def main(checkpoint, dest, comparison=None):
    cfg = read(checkpoint.parent / "data/config.json")
    splits = {"r2r": 1839, "val_seen": 778}
    if comparison is None:
        splits["rxr"] = 3669
        out = dest
    else:
        out = comparison
        out.mkdir()
    with gzip.open(out / "cases.jsonl.gz", "wt") as stream:
        result = {split: evaluate(checkpoint, dest, split, n, cfg, stream,
                                  intervention=comparison is None)
                  for split, n in splits.items()}
    write(out / "paired.json", result)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
