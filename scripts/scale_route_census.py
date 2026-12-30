"""Check every source route against its training surface and the policy graph."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from zipfile import ZipFile

from scipy.spatial import cKDTree

from cognitive_vln.map_policy.config import action_budget
from cognitive_vln.map_policy.geometry_graph import Surface
from cognitive_vln.map_policy.scale_navigation import physical_graph
from index_scale_routes import TRAIN, records


CODES = ("usable_geometry", "unattached", "blocked_edge", "repeated_view",
         "too_short", "over_budget", "within_goal")


def graph_summary(config, folder, scene, graph):
    path = folder/scene/(scene[6:]+".basis.navmesh")
    surface = Surface(config, path.resolve())
    g, index, segments = physical_graph(config, dict(connectivity=graph), surface)
    lengths = {edge: len(steps)-1 for edge, steps in segments.items()}
    vertices = g.xyz[:len(index)]
    radius = config["navigation"]["success_m"]
    near = set()
    for a, b in cKDTree(vertices).query_pairs(radius+.01):
        if surface.distance(vertices[a], vertices[b]) < radius:
            near.update(((a, b), (b, a)))
    return index, lengths, near


def classify(ids, graph, budget):
    index, lengths, near = graph
    route = [index.get(s) for s in ids]
    if None in route:
        return 1
    hops = [lengths.get(pair) for pair in zip(route, route[1:])]
    if None in hops:
        return 2
    if len(set(route)) != len(route):
        return 3
    if sum(hops) < 2:
        return 4
    if sum(hops) > budget:
        return 5
    if (route[0], route[-1]) in near:
        return 6
    return 0


def collect(config, catalog, reference, folder, archive, dest):
    c = json.loads(config.read_text())
    with (reference/"metadata.csv").open(encoding="utf-8-sig") as f:
        train = {r["scene"] for r in csv.DictReader(f) if r["split"] == "train"}
    manifest = Path(c["data"]["memory_root"]).parent/"split_manifest.json"
    blocked = set().union(*json.loads(manifest.read_text()).values())
    scenes = json.loads(catalog.read_text())["scenes"]
    if set(scenes) != train or any({s,s[6:]} & blocked for s in scenes):
        raise ValueError("Unexpected scene split")
    graphs, results = {}, {s:Counter() for s in scenes}
    with ZipFile(archive) as z:
        for scene in sorted(scenes):
            if (dest/"user-paused.json").exists():
                raise RuntimeError("Paused")
            name = f"r2r_preprocess_data/connectivity/{scene}_connectivity.json"
            graphs[scene] = graph_summary(c, folder, scene, json.loads(z.read(name)))
            if len(graphs) % 25 == 0:
                print("Checked graphs", len(graphs), flush=True)
        codes = bytearray()
        budget = action_budget(c)
        with z.open(TRAIN) as f:
            for r in records(f):
                scene = r["scan"]
                reason = classify(r["path"], graphs[scene], budget)
                results[scene][CODES[reason]] += 1
                codes.append(reason)
                if len(codes) % 500000 == 0:
                    print("Replayed", len(codes), flush=True)
    total = sum(results.values(), Counter())
    if any(sum(results[k].values()) != sum(v.values()) for k,v in scenes.items()):
        raise ValueError("Missing routes")
    (dest/"physical.bin").write_bytes(codes)
    result = dict(archive_entry=TRAIN, codes=CODES, total=total, scenes=results)
    (dest/"result.json").write_text(json.dumps(result, indent=2))
    print(total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "catalog", "reference", "folder", "archive", "dest"):
        parser.add_argument(name, type=Path)
    collect(**vars(parser.parse_args()))
