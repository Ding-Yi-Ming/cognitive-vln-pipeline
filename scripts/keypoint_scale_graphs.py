"""Build ScaleVLN training graphs without inventing missing semantics (Habitat)."""
import csv
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import Surface
from cognitive_vln.map_policy.scale_navigation import dump, physical_graph
from index_scale_routes import TRAIN, records


def index(folder, c, archive, meshes):
    with (folder / "official/metadata.csv").open() as f:
        train = {row["scene"] for row in csv.DictReader(f) if row["split"] == "train"}
    blocked = set().union(*read(Path(c["data"]["memory_root"]).parent / "split_manifest.json").values())
    labelled = set(read(folder / "source/index.json")["scenes"])
    files = {m.parent.name: m.resolve() for m in meshes.glob("*/*.basis.navmesh")}
    if not labelled <= files.keys():
        raise ValueError("Missing annotated scenes")
    dest = folder / "geometry"
    dest.mkdir(exist_ok=True)
    counts = Counter()
    with ZipFile(archive) as z:
        names = set(z.namelist())
        use = {}
        for s in sorted(files):
            key = f"r2r_preprocess_data/connectivity/{s}_connectivity.json"
            if key not in names:
                continue
            if s not in train or {s, s[6:]} & blocked or files[s].name != s[6:] + ".basis.navmesh":
                raise ValueError(f"Invalid train building {s}")
            if s not in labelled:
                write(dest / (s + ".json"), dict(scene=s, mesh=str(files[s]), connectivity=json.load(z.open(key))))
                use[s] = []
        with z.open(TRAIN) as stream:
            for row in records(stream):
                s = row["scan"]
                if s in use:
                    # Keep the real route, never use unsupported semantic text.
                    counts[s] += 1
                    use[s].append(row["path"])
    for scene, paths in use.items():
        write(dest / (scene + "-paths.json"), paths)
    counts = dict(counts)
    write(dest / "index.json", dict(scenes=sorted(use), counts=counts))
    print("available, semantic, extra, routes", len(files), len(labelled), len(counts), sum(counts.values()))


def areas(graph):
    # Use only connected free space. The groups have no room names or objects.
    edges = np.asarray([(u, v) for u in graph.links for v in graph.links[u]])
    n = len(graph.xyz)
    adj = csr_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
    _, group = connected_components(adj, directed=False)
    owners = np.full(n, -1, dtype=int)
    count = 0
    for part in np.unique(group):
        rows = np.flatnonzero(group == part)
        if len(rows) == 1:
            continue
        ij = edges[group[edges[:, 0]] == part]
        sub = np.searchsorted(rows, ij)
        # Each geometric vertex remains a possible target. Partition free space
        # at graph resolution, with no merging of selectable points.
        from scipy.sparse.csgraph import dijkstra
        dist = np.linalg.norm(graph.xyz[ij[:, 0]] - graph.xyz[ij[:, 1]], axis=1)
        cost = csr_matrix((dist, sub.T), shape=(len(rows), len(rows)))
        closest = np.full(len(rows), np.inf)
        while closest.max() > 2.6:
            d = dijkstra(cost, directed=False, indices=int(closest.argmax()))
            take = d < closest
            owners[rows[take]] = count
            closest[take] = d[take]
            count += 1
    if not count:
        raise ValueError("No navigable area")
    return dict(owners=owners.tolist(), rooms=list(range(count)), objects=[], anchors={}, votes={})


def build(job):
    folder, c, scene = job
    src = folder / "geometry"
    dest = folder / "data/scale" / scene
    dest.mkdir(exist_ok=True)
    raw = read(src / (scene + ".json"))
    surface = Surface(c, str(Path(raw["mesh"]).with_suffix(".glb")))
    graph, indices, edges = physical_graph(c, raw, surface)
    layout = areas(graph)
    dump(folder / "data" / (scene + ".graph"), graph)
    write(dest / "layout.json", layout)
    paths = read(src / (scene + "-paths.json"))
    random.Random(scene).shuffle(paths)
    tree = cKDTree(graph.xyz)
    hits, accepted, seen = {}, [], set()
    for path in paths:
        if len(accepted) >= 120:
            break
        route = [indices.get(k) for k in path]
        if None in route or len(set(route)) != len(route):
            continue
        links = [edges.get(pair) for pair in zip(route, route[1:])]
        start, goal = route[0], route[-1]
        if None in links or (start, goal) in seen:
            continue
        nodes = [start] + [v for part in links for v in part[1:]]
        if not 4 <= len(nodes) <= 28 or len(set(nodes)) != len(nodes):
            continue
        if goal not in hits:
            hits[goal] = [int(i) for i in tree.query_ball_point(graph.xyz[goal], 3.01)
                          if surface.distance(graph.xyz[i], graph.xyz[goal]) < 3]
        if start in hits[goal] or goal not in hits[goal]:
            continue
        accepted.append([nodes, hits[goal]])
        seen.add((start, goal))
    write(dest / "geometry.json", accepted)
    return dict(scene=scene, routes=len(accepted), points=len(graph.ids), areas=len(layout["rooms"]))


if __name__ == "__main__":
    folder, archive, meshes = map(Path, sys.argv[1:])
    c = read(folder / "config.json")
    if not (folder / "geometry/index.json").exists():
        index(folder, c, archive, meshes)
    jobs = [(folder, c, s) for s in read(folder / "geometry/index.json")["scenes"]]
    with ProcessPoolExecutor(4) as pool:
        result = []
        for row in pool.map(build, jobs):
            result.append(row)
            if not row["routes"] or len(result) % 25 == 0:
                print(len(result), row)
    write(folder / "data/scale/extra.json", dict(scenes=result))
    print("extra buildings with routes", sum(bool(r["routes"]) for r in result))
