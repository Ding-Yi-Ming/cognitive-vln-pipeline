"""Rebuild train-only ScaleVLN graphs separately from any instruction or route."""

import argparse
import csv
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from index_scale_routes import SOURCE, TRAIN, records
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from cognitive_vln.map_policy.geometry_graph import Surface
from cognitive_vln.map_policy.scale_navigation import physical_graph


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)


def catalog(v, out):
    with (v / "scale47-geometry/official/metadata.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    scenes = {r["scene"] for r in rows if r["split"] == "train"}
    blocked = {r["scene"] for r in rows if r["split"] != "train"}
    c = read(v / "scale-full/config.json")
    splits = read(Path(c["data"]["memory_root"]).parent / "split_manifest.json")
    blocked.update(set().union(*splits.values()))
    if any({k, k[6:]} & blocked for k in scenes):
        raise ValueError("Train/held-out overlap")
    surfaces = read(v / "scale47-surfaces/geometry.json")
    human = {
        p.parent.name: str(p.resolve())
        for base in ("mix13", "scale47-recover")
        for p in (v / base / "source").glob("*/map.json")
    }
    weak = {p.stem: str(p.resolve()) for p in (v / "scale47-auto-b/provisional").glob("*.json")}
    if (
        len(scenes) != 800
        or set(surfaces) != scenes
        or len(human) != 145
        or len(weak) != 655
        or set(human) & set(weak)
        or set(human) | set(weak) != scenes
        or set(human) != {k for k, r in surfaces.items() if r["semantics"]}
    ):
        raise ValueError("Inconsistent semantic sources")
    manifest = {}
    for k in sorted(scenes):
        mesh = v / "scale47-surfaces/train" / k / (k[6:] + ".basis.navmesh")
        kind = "manual" if k in human else "auto"
        manifest[k] = {
            "kind": kind,
            "mesh": str(mesh.resolve(strict=True)),
            "surface": surfaces[k],
            "source": human.get(k) or weak[k],
        }
        (out / "maps" / kind / k).mkdir(parents=True, exist_ok=True)
    save(out / "buildings.json", manifest)
    return manifest


def geometry(job):
    out, scene, spec, archive, c = job
    if (out / "user-paused.json").exists():
        raise RuntimeError("Paused")
    with ZipFile(archive) as z:
        rows = json.loads(z.read(f"r2r_preprocess_data/connectivity/{scene}_connectivity.json"))
    surface = Surface(c, Path(spec["mesh"]))
    graph, index, paths = physical_graph(c, {"connectivity": rows}, surface)
    if len(index) != spec["surface"]["attached"] or not np.isfinite(graph.xyz).all():
        raise ValueError(f"Failed attachment check in {scene}")
    arcs = []
    for i, near in graph.links.items():
        for j, edge in near.items():
            if (
                abs(sum(math.dist(p, q) for p, q in zip(edge.path, edge.path[1:])) - edge.length)
                > 1e-3
            ):
                raise ValueError(f"Bad polyline {scene} {i} {j}")
            arcs.append([i, j, edge.length, edge.path])
    edges = {(a, b) for a, b, *_ in arcs}
    used = set()
    for (a, b), chain in paths.items():
        if chain[0] != a or chain[-1] != b:
            raise ValueError("Broken viewpoint edge")
        used.update(zip(chain, chain[1:]))
    if edges != used or not edges:
        raise ValueError(f"Missing directed edge in {scene}")
    n = len(graph.ids)
    adj = csr_matrix((np.ones(len(edges)), np.array(sorted(edges)).T), shape=(n, n))
    num, group = connected_components(adj, directed=True, connection="strong")
    report = {
        "scene": scene,
        "kind": spec["kind"],
        "attached": len(index),
        "nodes": n,
        "directed_edges": len(edges),
        "islands": num,
        "isolated": int((adj.getnnz(axis=1) == 0).sum()),
        "view_edges": len(paths),
        "missed": spec["surface"]["total"] - len(index),
    }
    save(
        out / "maps" / spec["kind"] / scene / "geometry.json",
        {
            "scene": scene,
            "split": "train",
            "source": SOURCE,
            "axes": "Habitat Y-up metres",
            "ids": graph.ids,
            "xyz": graph.xyz.tolist(),
            "edges": arcs,
            "component": group.tolist(),
            "segments": list(paths.values()),
            "views": index,
            "stats": report,
        },
    )
    return scene, report


def shard(v, out, archive, cache):
    """Use the original row number, never assume synthetic path IDs are unique."""
    manifest = read(out / "buildings.json")
    previous = (v / "scale47-physical/physical.bin").read_bytes()
    counts = Counter()
    cache.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z, z.open(TRAIN) as src, ExitStack() as stack:
        handles = {k: stack.enter_context((cache / (k + ".jsonl")).open("w")) for k in manifest}
        for i, r in enumerate(records(src)):
            k = r["scan"]
            (text,) = r["instructions"]
            if not text.strip() or not math.isfinite(r["heading"]) or len(r["path"]) < 2:
                raise ValueError(f"Malformed input at {i}")
            row = [i, previous[i], r["path"], r["heading"], text, r["path_id"]]
            handles[k].write(json.dumps(row, separators=(",", ":")) + "\n")
            counts[k] += 1
            if i % 250000 == 0:
                if (out / "user-paused.json").exists():
                    raise RuntimeError("Paused")
                print(i, flush=True)
    goal = read(v / "scale47-physical/result.json")["scenes"]
    if counts != {k: sum(r.values()) for k, r in goal.items()} or sum(counts.values()) != len(
        previous
    ):
        raise ValueError("Incomplete source index")
    save(
        out / "route-index.json",
        {"counts": counts, "total": len(previous), "source": SOURCE, "entry": TRAIN},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["geometry", "routes"])
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path, default=Path("data/scalevln/og/r2r_preprocess_data.zip"))
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    root = args.out.resolve()
    v = root.parent
    if args.stage == "geometry":
        items = catalog(v, root)
        c = read(v / "scale-full/config.json")
        results = {}
        with ProcessPoolExecutor(args.workers) as pool:
            for k, row in pool.map(
                geometry, [(root, k, r, args.archive, c) for k, r in items.items()]
            ):
                results[k] = row
                if len(results) % 50 == 0:
                    print(len(results), row, flush=True)
        save(root / "geometry-audit.json", results)
    else:
        shard(v, root, args.archive, Path((root / "cache").read_text().strip()) / "routes")
