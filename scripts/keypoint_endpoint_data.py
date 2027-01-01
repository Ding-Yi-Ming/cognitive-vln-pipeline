"""Recover real English training instructions that have no action demonstration.

No invented intermediate actions. Check each start and all successful stops
against Habitat. Keep only new tasks in the original training buildings.
"""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path

from c8_equal_routes import C8, read
from rxr_fit_pool import POOL, jobs


def reachable(links, start, stops, budget=None):
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        u, step = queue.popleft()
        if u in stops:
            return True
        if budget is None or step < budget:
            for v in links[u]:
                if v not in seen:
                    seen.add(v)
                    queue.append((v, step + 1))
    return False


def exposures(base, prepared, config, split):
    """Account for every exposed primary example, including augmented sources."""
    original = {i for batch in read(prepared/"plan.json") for i in batch["ids"]}
    if len(original) != read(prepared/"prepared.json")["examples"]:
        raise ValueError("Incorrect inherited training roster")
    tag = read(prepared.parent/"base/best.json")["tag"]
    scene_tasks = defaultdict(lambda: defaultdict(set))
    exposed = set()
    for epoch in range(1, int(tag.split("-")[1]) + 1):
        schedule = read(base/f"joint-{epoch:02d}/schedule.json")
        real = {i.removeprefix("rewrite/") for src, ids in schedule
                if src in {"rxr", "r2r", "rewrite"} for i in ids}
        if real != original:
            raise ValueError("Different human routes in the generator schedule")
        exposed.update(i for src, ids in schedule if src in {"gemini", "composed", "envdrop_geometry"}
                       for i in ids)
    # The other auxiliary sources live in disjoint expansion buildings.
    for key in ("long_routes", "gemini"):
        spec = config["training"][key]
        if spec["coverage"]["split"] != "train":
            raise ValueError("Invalid generated training split")
        for scene, rows in read(Path(spec["directory"])/"commands.json").items():
            if scene not in split["train"]:
                raise ValueError("Auxiliary scene outside the training split")
            for r in rows:
                if r["id"] in exposed:
                    scene_tasks[scene][r["nodes"][0]].update(r["stops"])
                    exposed.remove(r["id"])
    if exposed:
        raise ValueError("Unknown auxiliary route in the original training schedule")
    return original, scene_tasks, tag


def prepare(base, prepared, out):
    from scipy.spatial import cKDTree
    from cognitive_vln.map_policy.auxiliary import route_key
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
    from cognitive_vln.map_policy.route_alignment import Aligner, AlignmentError

    c, cfg = read(C8/"config.json"), read(base/"data/config.json")
    split = read(base/"english-original.json")
    missing = read(base/"english-pool/missing.json")
    stop_info = read(Path(cfg["training"]["data"])/"stops.json")
    if (set(split["train"]) & set(split["unseen"]) or not set(missing) <= set(split["train"])
            or cfg["navigation"]["success_m"] != 3 or cfg["policy"]["edge_budget"] != 117
            or any(group["split"] != "train" for group in stop_info.values())
            or str(base) != read(prepared/"prepared.json")["parent"]):
        raise ValueError("Invalid split, parent or deployment settings")
    original, exposed, tag = exposures(base, prepared, cfg, split)
    # The initial dense roster also contains subsequently rejected demos.
    # They are not part of the independently enumerated missing-action pool.
    dense = {i for _, _, i in read(POOL/"roster.json")["dense"]}
    if not original <= dense:
        raise ValueError("Parent human IDs absent from training roster")
    result, totals = defaultdict(list), Counter()
    for scene, entries in sorted(missing.items()):
        graph = GeometryGraph.load(cfg, scene)
        rows = jobs(scene)
        surface = Surface(c, rows[0][1]["asset"])
        aligner = Aligner(graph, surface, c["labels"])
        ids = list(graph.links)
        tree = cKDTree(graph.xyz[ids])
        entries_by_id = {r["id"]: r["text"] for r in entries}
        prior_routes, prior_poses = set(), set()
        proposals = []
        for src, row in rows:
            i = row["id"]
            if row["scene"] != scene or i in split["held_out_rxr"]:
                raise ValueError("Mismatched scene or excluded instruction")
            key = route_key(scene, row["start"], row["goal"])
            traj = (src, str(row["trajectory"]))
            if i in dense:
                prior_routes.add(traj)
                prior_poses.add(key)
                continue
            if entries_by_id.pop(i) != row["text"] or not row["text"].strip():
                raise ValueError("Missing or changed training instruction")
            proposals.append((src, row, key, traj))
        if entries_by_id:
            raise ValueError("Training inputs missing from source episode table")
        starts = set()
        kept = []
        for src, row, key, traj in proposals:
            i = row["id"]
            goal = row["goal"]
            if traj in prior_routes or key in prior_poses:
                totals["known_reference"] += 1
                continue
            try:
                u = int(aligner.attach(row["start"]))
            except AlignmentError:
                totals["unattached"] += 1
                continue
            stops = sorted(int(ids[j]) for j in tree.query_ball_point(goal, 3.01)
                           if surface.distance(graph.xyz[ids[j]], goal) < 3.)
            if [scene, stops] != stop_info[src]["records"][i]:
                raise ValueError("Habitat and cached success sets disagree")
            if not stops or u in stops or not reachable(graph.links, u, set(stops), 117):
                totals["invalid_or_trivial"] += 1
                continue
            starts.add(u)
            kept.append(dict(id=i, text=row["text"], source=src, node=u,
                             rotation=row["rotation"], stops=stops))
        # Further exclude coincident graph departures and overlapping goal regions.
        for src, row in rows:
            if not starts or row["id"] not in original:
                continue
            u = aligner.attach(row["start"])
            if u in starts:
                exposed[scene][u].update(stop_info[src]["records"][row["id"]][1])
        for r in kept:
            if not exposed[scene][r["node"]].isdisjoint(r["stops"]):
                totals["known_graph_task"] += 1
                continue
            result[scene].append(r)
            totals[r["source"]] += 1
    if sum(totals.values()) != sum(map(len, missing.values())) or not result:
        raise ValueError("Invalid endpoint-only training partition")
    out.mkdir(exist_ok=True)
    (out/"commands.json").write_text(json.dumps(result))
    audit = dict(base=str(base), tag=tag, split="train", by_reason=totals,
                 buildings=len(result), count=sum(map(len, result.values())))
    (out/"coverage.json").write_text(json.dumps(audit))
    print("New training tasks", audit, flush=True)


def encode(base, prepared, out):
    from unittest.mock import patch
    from cognitive_vln.map_policy import language

    info = read(out/"coverage.json")
    if info["base"] != str(base) or info["split"] != "train":
        raise ValueError("Invalid endpoint supervision source")
    with patch.object(language, "corpus", lambda _: {"train": read(out/"commands.json")}):
        language.cache({**read(base/"data/config.json"), "run": str(out)})
    meta = read(out/"data/words/metadata.json")
    prior = read(base/"data/words/metadata.json")
    if any(meta[k] != prior[k] for k in ("repo", "revision", "weights")) or meta["count"] != info["count"]:
        raise ValueError("Inconsistent frozen language features")
    (out/"verified.json").write_text(json.dumps(info))
    print("Text verified", meta["count"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "encode"])
    for field in ("base", "prepared", "out"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "encode": encode}[args.mode](args.base, args.prepared, args.out)
