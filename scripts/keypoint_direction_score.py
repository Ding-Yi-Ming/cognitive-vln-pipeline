"""Replay predictions after inference, using the same simulator mesh and stopping rule."""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from keypoint_candidate_sweep import replay
from keypoint_direction_cases import probes, right
from keypoint_paths import PointIndex
from scipy.spatial.transform import Rotation

from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface


def labels(surface, index, goal):
    p = index.graph.xyz[goal]
    return np.array(
        [
            math.dist(index.graph.xyz[u], p) < 3
            and surface.distance(index.graph.xyz[u], p) < 3
            for u in index.rows
        ]
    )


def check_view(site, kind, rot, step, goal, xyz):
    """Verify the command using the actual initial pose and target coordinates."""
    forward = Rotation.from_quat(rot).apply([0.0, 0.0, -1.0])[[0, 2]]
    aft = {"from_left": -right(forward), "from_right": right(forward)}.get(
        kind, forward
    )
    start = site["pivot"] if kind.startswith("direct") else site["start"]
    if start != site["pivot"]:
        first = (xyz[site["pivot"]] - xyz[start])[[0, 2]]
        if first @ aft < 3.5 or abs(first @ right(aft)) > 0.5:
            raise ValueError("Unexpected first move")
    target = (xyz[goal] - xyz[site["pivot"]])[[0, 2]]
    expected = (forward if kind.startswith("direct_fb") else -right(aft)) * (
        1 - 2 * step
    )
    if target @ expected < 3.5 or abs(target @ right(expected)) > 0.5:
        raise ValueError("Pose or turn sign error")
    return expected


def evaluate(surface, index, row, prob, target, opposite, pivot, side):
    g = index.graph
    good, bad = target, opposite
    if (good & bad).any() or not good.any() or not bad.any():
        raise ValueError("Overlapping or empty terminal sets")
    start = row["start"]
    chosen = row["choices"][0]
    paths = []
    votes = []
    for plan, full, end in row["plans"]:
        path = replay(index, start, plan, full)
        if path["nodes"][-1] != g.ids[end]:
            raise ValueError("Plan endpoint differs")
        paths.append(path)
        votes.append(bool(full and good[index.column[end]]))
    path = paths[chosen]
    terminal = path["path"][-1]
    delta = (terminal - g.xyz[pivot])[[0, 2]]
    error = min(
        (
            surface.distance(p, g.xyz[pivot])
            for p in path["path"]
            if math.dist(p, g.xyz[pivot]) < 1.25
        ),
        default=math.inf,
    )
    end = row["plans"][chosen][-1]
    lateral = (g.xyz[index.rows][:, [0, 2]] - g.xyz[pivot][[0, 2]]) @ side
    support = float(prob[lateral > 1.0].sum())
    against = float(prob[lateral < -1.0].sum())
    return {
        "support": support,
        "against": against,
        "more_side": support > against,
        "end": end,
        "preferred": bool(prob[good].sum() > prob[bad].sum()),
        "mass": float(prob[good].sum()),
        "opposite": float(prob[bad].sum()),
        "primary": bool(good[index.column[row["goal"]]]),
        "positive": bool(delta @ side > 0),
        "side": bool(delta @ side > 1.0),
        "available": any(votes),
        "hit": votes[chosen],
        "opposite_hit": bool(bad[index.column[end]] and row["plans"][chosen][1]),
        "via": error < 1.25,
        "via_hit": votes[chosen] and error < 1.25,
        "meters": path["length_m"],
        "projection": float(delta @ side),
    }


def heading_summary(rows):
    """Compare both commands at both headings against the same two physical targets."""
    views = defaultdict(dict)
    for r in rows:
        site, flip, arm = r["id"].rsplit(":", 2)
        key = (int(flip), int(arm))
        if key in views[site] or int(arm) != r["arm"]:
            raise ValueError("Duplicate or inconsistent orientation probe")
        views[site][key] = r
    stats = dict(sites=len(views), fixed_target=0, all_preferred=0, all_side=0, tied_sites=0)
    for cases in views.values():
        if set(cases) != {(0, 0), (0, 1), (1, 0), (1, 1)}:
            raise ValueError("Incomplete heading comparison")
        stats["all_side"] += int(all(r["side"] for r in cases.values()))
        if any(r["mass"] == r["opposite"] for r in cases.values()):
            stats["tied_sites"] += 1
            continue
        # Reversing the pose swaps the physical targets for the two commands.
        winners = {flip ^ arm ^ int(r["mass"] < r["opposite"])
                   for (flip, arm), r in cases.items()}
        stats["fixed_target"] += int(len(winners) == 1)
        stats["all_preferred"] += int(all(r["mass"] > r["opposite"] for r in cases.values()))
    return stats


def summary(items):
    result = {}
    groups = defaultdict(list)
    for r in items:
        groups[r["kind"]].append(r)
        if r["kind"] in ("from_left", "from_right"):
            groups["two"].append(r)
    for name, rows in groups.items():
        stats = {
            k: sum(int(r[k]) for r in rows)
            for k in (
                "preferred",
                "more_side",
                "primary",
                "positive",
                "side",
                "available",
                "hit",
                "opposite_hit",
                "via",
                "via_hit",
            )
        }
        stats["n"] = len(rows)
        pairs = defaultdict(list)
        for r in rows:
            pairs[r["id"].rsplit(":", 1)[0]].append(r)
        if not all(sorted(v["arm"] for v in pair) == [0, 1] for pair in pairs.values()):
            raise ValueError("Incomplete pair")
        stats["pairs"] = len(pairs)
        stats["same_end"] = sum(a["end"] == b["end"] for a, b in pairs.values())
        for k in ("preferred", "more_side", "available", "side", "hit", "via_hit"):
            stats["both_" + k] = sum(a[k] and b[k] for a, b in pairs.values())
        for tag, good, other in (
            ("targets", "mass", "opposite"),
            ("halves", "support", "against"),
        ):

            def odds(r, good=good, other=other):
                return math.log(max(1e-35, r[good]) / max(1e-35, r[other]))

            changes = [odds(a) + odds(b) for a, b in pairs.values()]
            stats[tag + "_toward"] = sum(x > 0 for x in changes)
            stats[tag + "_median"] = statistics.median(changes)
        stats["median_target_pair_mass"] = statistics.median(
            r["mass"] + r["opposite"] for r in rows
        )
        stats["median_travel"] = statistics.median(r["meters"] for r in rows)
        result[name] = stats
    return result


def run(base, out):
    c = json.loads((base / "data/config.json").read_text())
    if c["policy"]["edge_budget"] != 117 or c["navigation"]["success_m"] != 3:
        raise ValueError("Protocol changed")
    sites = json.loads((out / "sites.json").read_text())
    wording = (out / "wording.json").exists() and json.loads(
        (out / "wording.json").read_text()
    )
    predictions = json.loads((out / "trials.json").read_text())
    by_id = {x["id"]: x for x in predictions}
    if len(predictions) != len(by_id):
        raise ValueError("Repeated case")
    items = []
    for scene, rows in sites.items():
        surf = Surface(c, f"mp3d/{scene}/{scene}.glb")
        g = GeometryGraph.load(c, scene)
        idx = PointIndex(g)
        arrays = np.load(out / (scene + ".npz"))
        if not np.array_equal(arrays["rows"], idx.rows):
            raise ValueError("Graph changed")
        probs = arrays["probabilities"]
        count = 0
        for i, site in enumerate(rows):
            pivot = site["pivot"]
            sets = {u: labels(surf, idx, u) for u in (site["left"], site["right"])}
            for kind, flip, arm, start, rot, text, goal, _ in probes(site, wording):
                uid = f"{scene}:{i}:{kind}:{flip}:{arm}"
                row = by_id.pop(uid)
                side = check_view(site, kind, rot, arm, goal, g.xyz)
                if row["start"] != start or not np.isclose(probs[count].sum(), 1.0):
                    raise ValueError("Invalid input")
                (other,) = sets.keys() - {goal}
                if not math.isfinite(surf.distance(g.xyz[start], g.xyz[goal])):
                    raise ValueError("Inaccessible task")
                r = evaluate(
                    surf, idx, row, probs[count], sets[goal], sets[other], pivot, side
                )
                items.append(
                    dict(
                        id=uid, kind=kind, arm=arm, scene=scene, site=i, text=text, **r
                    )
                )
                count += 1
        if count != len(probs):
            raise ValueError("Ragged data")
    if [x["id"] for x in predictions] != [x["id"] for x in items]:
        raise ValueError("Prediction probabilities and text order do not match")
    if by_id:
        raise ValueError("Non-evaluated cases")
    stats = summary(items)
    for k, s in stats.items():
        if k.startswith("direct_"):
            s["opposite_headings"] = heading_summary(r for r in items if r["kind"] == k)
        print(k, s)
    (out / "measured.json").write_text(json.dumps(items, allow_nan=False))
    (out / "summary.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.base, a.out)
