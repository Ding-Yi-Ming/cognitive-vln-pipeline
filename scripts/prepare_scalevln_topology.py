"""Extract geometric regions exclusively from SimpleVLN ScaleVLN training meshes.

Habitat-Sim preprocessing only. No RGB, goal, reference path, instruction or
semantic label is used to construct the graph. The annotation supplies scene IDs.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

CELL = 0.20
RADIUS = 2.6
MAX_REGIONS = 96


def matched_scenes(annotations, meshes, split):
    with tarfile.open(annotations) as archive:
        with archive.extractfile("ScaleVLN/annotations.json") as source:
            counts = Counter(row["video"].split("/")[0] for row in json.load(source))
    excluded = {s for group in split.values() for s in group}
    selected = {}
    for file in sorted(meshes.glob("*/*.basis.navmesh")):
        scene = file.parent.name
        if scene not in counts:
            continue
        number, name = scene.split("-")
        if (
            name in excluded
            or scene in excluded
            or not 0 <= int(number) < 800
            or file.name != name + ".basis.navmesh"
            or scene in selected
        ):
            raise ValueError(f"Invalid HM3D train scene: {scene}")
        selected[scene] = file
    if not selected:
        raise ValueError("No ScaleVLN scenes matched")
    return counts, selected


def partition(xyz, edges):
    """Grow connected regions by surface distance, then merge adjacent fine cells.

    Each vertex in the coarse graph represents a connected set of free cells
    within one region. Every link has a verified cell crossing in both directions.
    """
    a, b = edges.T
    n = len(xyz)
    cost = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    graph = csr_matrix((cost, (a, b)), shape=(n, n))
    graph = graph.maximum(graph.T)
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Expected one connected surface")
    distances = np.full(n, np.inf)
    owner = np.full(n, -1, dtype=np.int32)
    center = np.linalg.norm(xyz - xyz.mean(0), axis=1).argmin()
    for j in range(MAX_REGIONS):
        if j:
            center = distances.argmax()
            if distances[center] <= RADIUS:
                break
        d = dijkstra(graph, indices=int(center))
        take = d < distances
        owner[take] = j
        distances[take] = d[take]
    if owner.min() < 0:
        raise ValueError("Missing region assignment")
    # A wall or an overpass can split one Cartesian bin into multiple components.
    cell = np.floor(xyz / 0.75).astype(np.int32)
    internal = (owner[a] == owner[b]) & (cell[a] == cell[b]).all(1)
    same = csr_matrix((cost[internal], (a[internal], b[internal])), shape=(n, n))
    size, group = connected_components(same, directed=False)
    keep = group[a] != group[b]
    links = np.unique(np.sort(group[edges[keep]], axis=1), axis=0)
    idx = np.unique(group, return_index=True)[1]
    coords = np.stack(
        [np.bincount(group, v) / np.bincount(group) for v in xyz.T], axis=1
    )
    # Coarse nodes are means, never deployment waypoints.
    rooms = owner[idx]
    passage = np.unique(np.sort(rooms[links], axis=1), axis=0)
    passage = passage[passage[:, 0] != passage[:, 1]]
    r = int(owner.max()) + 1
    local = rooms[links[:, 0]] == rooms[links[:, 1]]
    within = csr_matrix((np.ones(local.sum()), links[local].T), shape=(size, size))
    if connected_components(within, directed=False, return_labels=False) != r:
        raise ValueError("Surface partition is disconnected")
    return dict(
        xyz=coords.astype(np.float32),
        links=links,
        owner=rooms,
        passage=passage,
        area=(np.bincount(owner) * CELL**2).astype(np.float32),
    )


def prepare(job):
    import habitat_sim
    from cognitive_vln.semantic.official_training_map import (
        raster_navmesh,
        verified_cell_links,
        connected_parts,
    )

    source, out = job
    pf = habitat_sim.PathFinder()
    if not pf.load_nav_mesh(str(source)):
        raise ValueError(source)
    island = max(range(pf.num_islands), key=pf.island_area)
    points = raster_navmesh(pf, island, CELL)
    links = verified_cell_links(pf, points)
    keys = sorted(connected_parts(points, links)[0])
    ids = {k: i for i, k in enumerate(keys)}
    edges = np.asarray(
        [
            (i, ids[j])
            for i, k in enumerate(keys)
            for j in sorted(links[k])
            if i < ids[j]
        ],
        dtype=np.int32,
    )
    stats = dict(cells=len(keys), sampled=len(points))
    if len(keys) < 3:
        return dict(**stats, rejected="no surface")
    graph = partition(np.stack([points[k] for k in keys]), edges)
    count = len(graph["area"])
    if count < 3:
        return dict(**stats, rejected="fewer than three regions")
    np.savez(out, **graph)
    return dict(
        **stats,
        regions=count,
        geometry=len(graph["xyz"]),
        passages=len(graph["passage"]),
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--annotations", type=Path, required=True)
    cli.add_argument("--meshes", type=Path, required=True)
    cli.add_argument("--split", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    counts, scenes = matched_scenes(
        args.annotations, args.meshes, json.loads(args.split.read_text())
    )
    print("ScaleVLN annotation scenes", len(counts), "matched", len(scenes), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(f, args.out / (scene + ".npz")) for scene, f in scenes.items()]
    records = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for s, result in zip(scenes, pool.map(prepare, jobs)):
            records[s] = dict(**result, annotation_records=counts[s])
            if len(records) % 25 == 0 or len(records) == 1:
                print(len(records), s, records[s], flush=True)
    meta = dict(
        source="honglyhly/SimpleVLN_SCENCE_DATA",
        annotation="honglyhly/SimpleVLN_SFT_Data/SFT/ScaleVLN",
        cell_m=CELL,
        radius_m=RADIUS,
        max_regions=MAX_REGIONS,
        scenes=records,
        unmatched=sorted(set(counts) - set(scenes)),
    )
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2))
    print("usable", sum("regions" in m for m in records.values()), "of", len(records))


if __name__ == "__main__":
    main()
