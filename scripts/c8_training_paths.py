"""Preflight and train-only reward server for C8-J2. Run with Habitat Python.

Only the ID, attached start, rotation and instruction cross into the agent.
No validation goal or route is used for updates. The two schedules have the
same building, length band, batch size and number of updates at every step.
"""

import argparse
import gzip
import json
import math
import pickle
import random
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from cognitive_vln.map_policy.auxiliary import route_key
from cognitive_vln.map_policy.ce_data import episodes
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from cognitive_vln.map_policy.route_alignment import Aligner

C8 = Path("runs/map_point_policy_joint_c8/data")
AUX = C8 / "auxiliary"
EPOCHS = 4
PER_SCENE = 12
REPLACE = 4


def valid_start(surface, graph, node, e, stats, source):
    d = surface.distance(graph.xyz[node], e["goal"])
    # A reference can start in the success region yet require a long
    # demonstration. On these tasks terminal success alone is ambiguous.
    if not math.isfinite(d) or d < 3:
        stats[source + "_excluded_start"] += 1
        return False
    return True


def length_band(length):
    return int(length >= 8) + int(length >= 12)


def schedule(available, alternative, rng):
    """Rotate R2R routes and wordings. Replace at most one third per scene."""
    pools = defaultdict(list)
    for eid, (route, band) in available.items():
        pools[route, band].append(eid)
    for ids in pools.values():
        rng.shuffle(ids)
    n = min(PER_SCENE, len(pools))
    usage = Counter()
    paired = []
    for _ in range(EPOCHS):
        buckets = [[], [], []]
        for route, band in pools:
            buckets[band].append((route, band))
        for bucket in buckets:
            rng.shuffle(bucket)
            bucket.sort(key=lambda k: usage[k])
        picks = []
        while len(picks) < n:
            for bucket in buckets:
                if bucket and len(picks) < n:
                    picks.append(bucket.pop(0))
        rng.shuffle(picks)
        control = []
        for key in picks:
            ids = pools[key]
            control.append(ids[usage[key] % len(ids)])
            usage[key] += 1
        mixed = control.copy()
        swaps = 0
        for i, (_, band) in enumerate(picks):
            if alternative[band] and swaps < min(REPLACE, n // 3):
                mixed[i] = alternative[band].pop()
                swaps += 1
        paired.append({"r2r": control, "mixed": mixed})
    return paired


def lookup_rxr(scene, exclude, seen_text, rng, stats, graph, surface):
    """Only take traces used successfully in C8. Reject overlap before sampling."""
    index = AUX / f"rxr-{scene}.job"
    buckets = [[], [], []]
    if not index.exists():
        return {}, buckets
    with index.open("rb") as f:
        tasks = {e["id"]: e for e in pickle.load(f)}
    options = []
    for part in range(1, 5):
        with (AUX / f"rxr-{scene}-{part}.pkl").open("rb") as f:
            for eid, text, trace in pickle.load(f):
                e = tasks[eid]
                if (
                    text != e["text"]
                    or e["scene"] != scene
                    or not eid.startswith("rxr/")
                ):
                    raise ValueError("RxR metadata mismatch")
                options.append((eid, trace["events"][0][1], trace["events"][-1][1]))
    rng.shuffle(options)
    eligible = {}
    for eid, start, last in options:
        e = tasks[eid]
        key = route_key(scene, e["start"], e["goal"])
        if key in exclude or e["text"].casefold() in seen_text:
            stats["overlap"] += 1
            continue
        if not valid_start(surface, graph, start, e, stats, "rxr"):
            continue
        exclude.add(key)
        seen_text.add(e["text"].casefold())
        length = sum(
            math.dist(a, b) for a, b in zip(e["locations"], e["locations"][1:])
        )
        band = length_band(length)
        eligible[eid] = (e, start, last)
        buckets[band].append(eid)
        stats["eligible"] += 1
    return eligible, buckets


def verify_rxr(root, wanted):
    """Compare the selected English instructions and traces to both raw sources."""
    with gzip.open(root / "train_guide.json.gz", "rt") as f:
        records = {
            f"rxr/{e['episode_id']}": e
            for e in json.load(f)["episodes"]
            if f"rxr/{e['episode_id']}" in wanted
        }
    if records.keys() != wanted.keys():
        raise ValueError("Missing selected RxR instruction")
    with gzip.open(root / "train_guide_gt.json.gz", "rt") as f:
        traces = json.load(f)
    for eid, e in wanted.items():
        src = records[eid]
        gt = traces[eid.split("/")[1]]
        lang = src["instruction"]
        actions = gt["actions"]
        if not (
            lang["language"].startswith("en-")
            and " ".join(lang["instruction_text"].split()) == e["text"]
            and src["scene_id"] == e["asset"]
            and src["start_position"] == e["start"]
            and src["start_rotation"] == e["rotation"]
            and src["goals"][0]["position"] == e["goal"]
            and src["reference_path"] == e["anchors"]
            and gt["locations"] == e["locations"]
            and actions[-1] == 0
            and set(actions[:-1]) <= {1, 2, 3}
            and len(gt["locations"]) == actions.count(1) + 1
        ):
            raise ValueError("Raw RxR mismatch " + eid)


def prepare(out):
    c = read(C8 / "config.json")
    train = episodes(c, "train")
    manifest = read(
        Path("runs/static_map_spatial_c9/seed_173/neobert/split_manifest.json")
    )
    if set(train) != set(manifest["train"]) or set(train) & (
        set(manifest["val_unseen"]) | set(manifest["test"])
    ):
        raise ValueError("Scene leakage")
    held = episodes(c, "val_seen")
    held_keys = {
        route_key(s, e["start"], e["goal"]) for s, eps in held.items() for e in eps
    }
    seen_text = {
        " ".join(e["text"].split()).casefold()
        for rows in (train, held)
        for group in rows.values()
        for e in group
    }
    roster = read(C8 / "train-episodes.json")
    stats = Counter()
    plans = {}
    reward = {}
    starts = {}
    chosen = {}
    for scene, eps in sorted(train.items()):
        rng = random.Random(f"{c['seed']}/J2/{scene}")
        r2r = {e["id"]: e for e in eps}
        graph = GeometryGraph.load(c, scene)
        surface = Surface(c, eps[0]["asset"])
        align = Aligner(graph, surface, c["labels"])
        primary = {}
        exclude = held_keys.copy()
        for eid, e in r2r.items():
            entry = roster[eid]
            key = route_key(scene, e["start"], e["goal"])
            exclude.add(key)
            if entry["reason"] or key in held_keys:
                stats["r2r_excluded"] += 1
                continue
            if not valid_start(surface, graph, entry["start"], e, stats, "r2r"):
                continue
            length = sum(
                math.dist(a, b) for a, b in zip(e["locations"], e["locations"][1:])
            )
            primary[eid] = (e["trajectory"], length_band(length))
        extra, alternates = lookup_rxr(
            scene, exclude, seen_text, rng, stats, graph, surface
        )
        rows = schedule(primary, alternates, rng)
        plans[scene] = rows
        reward[scene] = {}
        starts[scene] = {}
        for eid in sorted({x for row in rows for arm in row.values() for x in arm}):
            if eid in extra:
                e, start, last = extra[eid]
                chosen[eid] = e
                stats["rxr"] += 1
            else:
                e = r2r[eid]
                start = roster[eid]["start"]
                stats["r2r"] += 1
            if (
                e["asset"] != eps[0]["asset"]
                or start != align.attach(e["start"])
                or not graph.waypoints(start)
                or surface.distance(graph.xyz[start], e["goal"]) < 3
            ):
                raise ValueError(
                    f"Inconsistent or trivially solved start {scene}/{eid}"
                )
            if eid in extra:
                nodes, _ = align.route(e, start)
                if (
                    last not in nodes
                    or not surface.distance(graph.xyz[last], e["goal"]) < 3
                ):
                    raise ValueError("RxR route mismatch " + eid)
            else:
                if (
                    roster[eid]["scene"] != scene
                    or graph.ids[start] != roster[eid]["node_ids"][0]
                ):
                    raise ValueError("R2R start mismatch")
                index = {k: i for i, k in enumerate(graph.ids)}
                nodes = [index[k] for k in roster[eid]["node_ids"]]
            if (
                len(nodes) - 1 > 117
                or not surface.distance(graph.xyz[nodes[-1]], e["goal"]) < 3
            ):
                raise ValueError(f"Unreachable endpoint {eid}")
            for u, v in zip(nodes, nodes[1:]):
                if graph.edge(u, v).length <= 0:
                    raise ValueError("Invalid directed edge")
            reward[scene][eid] = [e["asset"], e["goal"]]
            starts[scene][eid] = [start, e["rotation"], e["text"]]
        print("checked", scene, len(starts[scene]), stats["rxr"], flush=True)
    verify_rxr(Path(c["training"]["auxiliary"]["rxr_root"]), chosen)
    stats["rxr_scenes"] = sum(
        any(x.startswith("rxr/") for x in group) for group in starts.values()
    )
    if stats["rxr"] == 0 or len(plans) != 61:
        raise ValueError("Missing training tasks")
    write(out / "training_starts.json", starts)
    write(out / "training_goals.json", reward)
    write(out / "sampling.json", plans)
    write(out / "coverage.json", dict(stats))
    print(dict(stats))


def serve(out):
    """Reward-only process. Only admissible training IDs may be queried."""
    c = read(C8 / "config.json")
    goals = read(out / "training_goals.json")
    allowed = set(
        read(Path("runs/static_map_spatial_c9/seed_173/neobert/split_manifest.json"))[
            "train"
        ]
    )

    @lru_cache(maxsize=4)
    def building(scene, asset):
        # J3 alternates buildings. Retain only immutable node data and a
        # single-threaded path finder. Never share rewards across requests.
        graph = GeometryGraph.load(c, scene)
        return graph.xyz, frozenset(graph.links), Surface(c, asset)

    for line in sys.stdin:
        scene, requests = json.loads(line)
        if scene not in allowed:
            raise ValueError("Not a training scene")
        xyz, nodes, surface = building(scene, goals[scene][requests[0][0]][0])
        cache = {}
        response = []
        for eid, positions in requests:
            goal = goals[scene][eid][1]
            row = []
            for node in positions:
                if node not in nodes:
                    raise ValueError("Invalid decision node")
                key = (eid, node)
                if key not in cache:
                    cache[key] = int(
                        surface.distance(xyz[node], goal) < c["navigation"]["success_m"]
                    )
                row.append(cache[key])
            response.append(row)
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "serve"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else serve)(args.out)
