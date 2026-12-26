"""Certify complete English training routes with Habitat before fitting the policy.

Run from the project root with PYTHONPATH=. .sim/bin/python scripts/prepare_keypoint_references.py.
The original dense traces, language caches and evaluation inputs are read-only.
"""
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from c8_equal_routes import read, save_json
from keypoint_paths import shortest_path, teaching_plan
from rxr_fit_pool import POOL, REFERENCES, jobs

from cognitive_vln.map_policy.action_alignment import anchor_visits
from cognitive_vln.map_policy.config import action_budget
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from cognitive_vln.map_policy.route_alignment import Aligner, AlignmentError, ordered_match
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


def anchor_candidate(graph, surface, labels, episode, record, indices, budget, radius):
    """Remove grid detours only between consecutive mandatory physical nodes."""
    if "over_budget" in record:
        return None
    route = tuple(record["nodes"])
    anchors = episode["anchors"]
    if record["repaired"]:
        indices = anchor_visits(graph, surface, route, anchors)
    elif tuple(record["raw"]) != route:
        # The executor may have inserted arrivals within one dense edge.
        # Locate each original visit, including later visits to the same node.
        mapped = [0]
        for node in record["raw"][1:]:
            mapped.append(route.index(node, mapped[-1] + 1))
        indices = [mapped[t] for t in indices]
    if (len(indices) != len(anchors) or indices[0] != 0 or indices[-1] != len(route) - 1
            or list(indices) != sorted(indices)):
        raise ValueError("Invalid ordered anchor assignments")
    stops = sorted({0, 1, *indices})
    nodes = [route[0]]
    positions = {0: 0}
    for i, j in zip(stops, stops[1:]):
        if route[i] == route[j]:
            return None  # Preserve out-and-back legs.
        segment = shortest_path(graph, route[i], route[j])[0]
        # Roundoff can break a distance tie differently when a subpath
        # starts at a later vertex. Record the real arrivals before indexing.
        resolved = teaching_plan(graph, (route[i], *segment))[0]
        nodes.extend(resolved[1:])
        positions[j] = len(nodes) - 1
    if tuple(nodes) == route or len(nodes) > budget + 1:
        return None
    path, _, cost = teaching_plan(graph, tuple(nodes))
    if path != tuple(nodes) or path[:2] != route[:2] or path[-1] != route[-1]:
        raise ValueError("Executor changed the proposed anchor route")
    old_cost = teaching_plan(graph, route)[2][0]
    if cost[0] >= old_cost:
        return None
    visits = [positions[j] for j in indices]
    if any(path[t] != route[j] or surface.distance(graph.xyz[path[t]], p) >
           labels["anchor_attachment_m"] for j, t, p in zip(indices, visits, anchors)):
        return None
    if not ordered_match(ReferenceRoute(graph, path).points, episode["locations"],
                         surface, labels["corridor_m"]):
        return None
    distances = [surface.distance(graph.xyz[u], episode["goal"]) for u in path]
    try:
        terminal = terminal_start(distances, visits, radius)
    except AlignmentError:
        return None
    return dict(nodes=path, terminal=terminal, saved=old_cost - cost[0],
                original_visits=indices, visits=visits)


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
        key = (raw, tuple(trace["indices"]), tuple(e["start"]), tuple(e["goal"]),
               tuple(map(tuple, e["locations"])), tuple(map(tuple, e["anchors"])))
        if key not in cache:
            budget, radius = action_budget(c), c["navigation"]["success_m"]
            row = certify(graph, surface, aligner, e, raw, budget, radius)
            row["alternative"] = anchor_candidate(graph, surface, c["labels"], e, row,
                                                  trace["indices"], budget, radius)
            cache[key] = row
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
    print("verified", len(data), len(ids), dict(stats), "candidate routes",
          sum(r["alternative"] is not None for rows in data.values() for r in rows.values()),
          flush=True)


if __name__ == "__main__":
    main()
