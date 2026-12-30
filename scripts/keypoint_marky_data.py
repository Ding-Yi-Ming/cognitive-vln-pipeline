"""Project public training panoramas onto the existing MP3D training maps.

Use the original bearing. Interpolate ONLY consecutive connected reference
panoramas on Habitat's mesh. A checked segment is not a human CE trace.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

from c8_equal_routes import C8, read
from cognitive_vln.map_policy.auxiliary import route_key
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from cognitive_vln.map_policy.route_alignment import Aligner, AlignmentError
from keypoint_wait import exit_if_paused


def distribute(raw, out, scenes):
    count = Counter()
    with gzip.open(raw, "rt") as stream, ExitStack() as stack:
        files = {s: stack.enter_context((out / (s + ".raw")).open("w")) for s in scenes}
        for line in stream:
            e = json.loads(line)
            if e["language"] != "en":
                continue
            scene = e["scan"]
            if scene not in files:
                raise ValueError("Not a training building: " + scene)
            files[scene].write(line)
            count[scene] += 1
    # The official MP3D release covers 60 of the 61 eligible buildings.
    if len(count) != 60 or sum(count.values()) != 333777:
        raise ValueError("Incomplete training release")
    return count


def building(job, *, panoramas=False):
    scene, base, out, held_pairs, held_nodes = job
    cfg = read(C8 / "config.json")
    graph = GeometryGraph.load(read(base / "data/config.json"), scene)
    surface = Surface(cfg, f"mp3d/{scene}/{scene}.glb")
    align = Aligner(graph, surface, cfg["labels"])
    pano = read(Path(f"data/etp_r1/connectivity/{scene}_connectivity.json"))
    ix = {r["image_id"]: i for i, r in enumerate(pano) if r["included"]}
    xyz = {k: [r["pose"][3], r["pose"][11] - r["height"], -r["pose"][7]]
           for k, i in ix.items() for r in [pano[i]]}

    @lru_cache(None)
    def attach(k):
        try:
            return int(align.attach(xyz[k]))
        except AlignmentError:
            return None

    @lru_cache(None)
    def goals(k):
        # Use the same mesh query as validation. A radius around the unsnapped
        # point can exclude valid stops after Habitat snaps the goal.
        exit_if_paused(out)
        return sorted(int(u) for u in graph.links if surface.distance(graph.xyz[u], xyz[k]) < 3.)

    @lru_cache(None)
    def segment(a, b):
        if (not pano[ix[a]]["unobstructed"][ix[b]] or not pano[ix[b]]["unobstructed"][ix[a]]
                or attach(a) == attach(b)):
            return None
        distance = surface.distance(xyz[a], xyz[b])
        if not math.isfinite(distance) or distance > 1.5 * math.dist(xyz[a], xyz[b]) + .75:
            return None
        # Habitat owns the path buffer. align.connect performs further distance
        # queries on the same request, invalidating even the last endpoint.
        poly = np.array(surface.request.points, copy=True)
        curve = [p for u, v in zip(poly, poly[1:])
                 for p in np.linspace(u, v, max(1, math.ceil(math.dist(u, v) / .35)), endpoint=False)]
        if not curve:
            return None
        try:
            chain = align.connect(attach(a), attach(b), [*curve, poly[-1]])
        except AlignmentError:
            return None
        return list(map(int, chain[1:]))

    stats = Counter()
    used = set()
    with (out / (scene + ".raw")).open() as src, (out / (scene + ".jsonl")).open("w") as dest:
        for line in src:
            e = json.loads(line)
            path = e["path"]
            if e["scan"] != scene:
                raise ValueError("Invalid training annotation")
            if not panoramas:
                if (e["language"] != "en" or e["instruction_id"] in used
                        or not math.isfinite(e["heading"]) or abs(e["heading"]) > 2*math.pi + 1e-6):
                    raise ValueError("Invalid training annotation")
                used.add(e["instruction_id"])
            if len(path) < 2 or not all(p in ix and attach(p) is not None for p in path):
                stats["attachment"] += 1
                continue
            a, b = path[0], path[-1]
            if (route_key(scene, xyz[a], xyz[b]) in held_pairs
                    or (graph.ids[attach(a)], graph.ids[attach(b)]) in held_nodes):
                stats["held_out"] += 1
                continue
            stops = goals(b)
            if attach(a) in stops or attach(b) not in stops:
                stats["trivial_or_invalid"] += 1
                continue
            nodes, anchors = [attach(a)], [0]
            for u, v in zip(path, path[1:]):
                leg = segment(u, v)
                if not leg:
                    break
                nodes.extend(leg)
                anchors.append(len(nodes) - 1)
            if len(anchors) != len(path) or not 3 <= len(nodes) <= 118:
                stats["corridor_or_budget"] += 1
                continue
            suffix = 1 + max(j for j, node in enumerate(nodes) if node not in stops)
            row = dict(scene=scene, nodes=nodes, stops=stops, anchors=anchors,
                       poses=[xyz[k] for k in path], suffix=suffix)
            if panoramas:
                row["path"] = path
            else:
                row.update(id=f"marky/{scene}/{e['instruction_id']}", source="marky",
                           text=e["instruction"], heading=math.degrees(e["heading"]))
            dest.write(json.dumps(row, separators=(",", ":")) + "\n")
            stats["aligned"] += 1
    return scene, stats


def held_out_pairs(base):
    roster = read(base / "english-original.json")
    cfg = read(base / "data/config.json")
    scenes = set(roster["train"])
    if (scenes & set(roster["unseen"]) or cfg["policy"]["edge_budget"] != 117
            or cfg["navigation"]["success_m"] != 3):
        raise ValueError("Split or evaluation mismatch")
    exclusion = {s: (set(), set()) for s in scenes}
    seen = read(C8 / "val_seen-episodes.json")
    with gzip.open(Path(cfg["data"]["gt_root"]) / "val_seen/val_seen.json.gz") as stream:
        held = json.load(stream)["episodes"]
    if len(seen) != 778 or len(held) != len(seen):
        raise ValueError("Incomplete seen split exclusion")
    for e in held:
        s = Path(e["scene_id"]).stem
        row = seen[str(e["episode_id"])]
        if row["scene"] != s:
            raise ValueError("Held-out scene mismatch")
        exclusion[s][0].add(route_key(s, e["start_position"], e["goals"][0]["position"]))
        ids = row["node_ids"]
        if ids:
            exclusion[s][1].add((ids[0], ids[-1]))
    return exclusion


def prepare(base, raw, out):
    out.mkdir()
    exclusion = held_out_pairs(base)
    scenes = set(exclusion)
    counts = distribute(raw, out, scenes)
    print("English training annotations", sum(counts.values()), len(counts))
    totals = Counter()
    tasks = [(s, base, out, *exclusion[s]) for s in sorted(counts)]
    with ProcessPoolExecutor(3) as pool:
        for scene, stats in pool.map(building, tasks):
            if sum(stats.values()) != counts[scene]:
                raise ValueError("Dropped examples")
            totals.update(stats)
            print(scene, stats)
    print(totals)
    (out / "alignment.json").write_text(json.dumps(totals))
    for s in scenes:
        (out / (s + ".raw")).unlink()


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
