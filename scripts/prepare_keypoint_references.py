"""Certify complete English training routes with Habitat before fitting the policy.

Run from the project root with PYTHONPATH=. .sim/bin/python scripts/prepare_keypoint_references.py.
The original dense traces, language caches and evaluation inputs are read-only.
"""
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from c8_equal_routes import read, save_json
from keypoint_paths import teaching_plan
from rxr_fit_pool import POOL, REFERENCES, jobs

from cognitive_vln.map_policy.action_alignment import anchor_visits
from cognitive_vln.map_policy.config import action_budget
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from cognitive_vln.map_policy.route_alignment import Aligner, ordered_match
from cognitive_vln.map_policy.targets import ReferenceRoute, terminal_start


def certify(graph, surface, aligner, episode, raw, budget, radius):
    """Verify the actual executor polyline, including joins between anchor intervals."""
    route = teaching_plan(graph, raw)[0]
    if len(route) - 1 > budget:
        return {"raw": raw, "over_budget": len(route) - 1}
    limit = aligner.labels["corridor_m"]
    start = aligner.attach(episode["start"])
    if start != raw[0]:
        raise ValueError("Attachment differs from the recorded training start")

    def matches(nodes):
        points = ReferenceRoute(graph, nodes).points
        return ordered_match(points, episode["locations"], surface, limit)

    repaired = not matches(route)
    if repaired:
        proposal, _, _, _ = aligner.demonstration(episode, start, budget, radius)
        route = teaching_plan(graph, tuple(proposal))[0]
        if (route[0] != start or route[-1] != raw[-1] or len(route) - 1 > budget
                or not matches(route)):
            raise ValueError(f"Could not certify the original goal for {episode['id']}")
    anchors = episode["anchors"]
    visits = anchor_visits(graph, surface, route, anchors)
    if len(visits) != len(anchors) or any(
        surface.distance(graph.xyz[route[t]], point) > aligner.labels["anchor_attachment_m"]
        for t, point in zip(visits, anchors)
    ):
        raise ValueError(f"Missing ordered anchor for {episode['id']}")
    distances = [surface.distance(graph.xyz[u], episode["goal"]) for u in route]
    terminal = terminal_start(distances, visits, radius)
    return dict(raw=raw, nodes=route, terminal=terminal, repaired=repaired)


def check_scene(scene):
    root = Path("runs/map_point_policy_c8_j2")
    c = dict(read(root / "data/config.json"), run=str(root))
    graph = GeometryGraph.load(c, scene)
    episodes = {e["id"]: (source, e) for source, e in jobs(scene)}
    asset = f"mp3d/{scene}/{scene}.glb"
    surface = Surface(c, asset)
    aligner = Aligner(graph, surface, c["labels"])
    with (POOL / "traces" / (scene + ".pkl")).open("rb") as f:
        records = pickle.load(f)
    cache, rows = {}, {}
    for source, i, text, trace, _ in records:
        src, e = episodes[i]
        if (i in rows or src != source or e["scene"] != scene or e["asset"] != asset
                or text != e["text"] or trace["invalid"]):
            raise ValueError(f"Unmatched training trace {scene}/{i}")
        raw = tuple(trace["nodes"])
        key = (raw, tuple(e["start"]), tuple(e["goal"]),
               tuple(map(tuple, e["locations"])), tuple(map(tuple, e["anchors"])))
        if key not in cache:
            cache[key] = certify(graph, surface, aligner, e, raw, action_budget(c),
                                 c["navigation"]["success_m"])
        rows[i] = cache[key]
    return scene, rows


def main():
    roster = read(POOL / "roster.json")["dense"]
    scenes = sorted({s for _, s, _ in roster})
    manifest = read(Path("runs/v3_research/rxr-scratch-checks/en/english.json"))
    if set(scenes) != set(manifest["train"]) or set(scenes) & set(manifest["unseen"]):
        raise ValueError("Reference audit must use the training buildings only")
    with ProcessPoolExecutor(max_workers=4) as pool:
        data = {}
        for scene, rows in pool.map(check_scene, scenes):
            data[scene] = rows
            print("verified full routes", scene, len(rows), flush=True)
    ids = [(s, i) for s, rows in data.items() for i in rows]
    if len(ids) != len(roster) or set(ids) != {(s, i) for _, s, i in roster}:
        raise ValueError("Training roster changed during route verification")
    stats = Counter("over_budget" if "over_budget" in row else
                    "repaired" if row["repaired"] else "unchanged"
                    for rows in data.values() for row in rows.values())
    save_json(REFERENCES, data)
    print("verified", len(data), len(ids), dict(stats), flush=True)


if __name__ == "__main__":
    main()
