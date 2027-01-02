"""Select a fixed training sample with actual distances on original HM3D navigation meshes."""

import json
import math
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from cognitive_vln.map_policy.geometry_graph import Surface
from prepare_goal_precision import TRAIN_SUCCESS_M
from scale_map_sources import read, save
from keypoint_paths import PointIndex


def targets(base, fusion, meshes, out, probe):
    """Verify alternatives on original surfaces or by certified executable paths."""
    from collections import Counter
    from scipy.spatial import cKDTree

    buildings = read(base / "buildings.json")
    stats = Counter()
    audit = read(probe / "sites.json")["rows"]
    (out / "sites").mkdir()
    for sc, spec in sorted(buildings.items()):
        if (out / "user-paused.json").exists():
            raise SystemExit(75)
        ends = Counter()
        for folder in ("expand16-prior", "expand16-data"):
            with (fusion / folder / "rows" / (sc + ".jsonl")).open() as f:
                for row in map(json.loads, f):
                    ends[row["route"][-1]] += 1
        if not ends:
            continue
        path = (meshes / sc / Path(spec["mesh"]).name).resolve()
        with (base / "expanded/data" / (sc + ".graph")).open("rb") as stream:
            graph = pickle.load(stream)
        idx = PointIndex(graph)
        xyz = graph.xyz[idx.rows]
        tree = cKDTree(xyz)
        surface = None
        if spec["surface"]["source"] == "original" and path.is_file():
            surface = Surface({"data": {"scene_root": "/"}}, path)
            if not math.isclose(spec["surface"]["area"], surface.pf.navigable_area, rel_tol=1e-4):
                raise ValueError("Wrong ScaleVLN surface")
        mode = "surface" if surface else "path"
        stops = {}
        for goal, n in ends.items():
            # On maps without the original mesh, require an executable path
            # shorter than the threshold. The Euclidean shortcut is insufficient.
            accepted = []
            for j in tree.query_ball_point(graph.xyz[goal], TRAIN_SUCCESS_M+.01):
                u = int(idx.rows[j])
                distance = (surface.distance(graph.xyz[u], graph.xyz[goal]) if surface
                            else idx.tree(u)[0][idx.column[goal]])
                if 0 <= distance < TRAIN_SUCCESS_M:
                    accepted.append(u)
            if goal not in accepted:
                raise ValueError(f"Unverified goal {sc}/{goal}")
            stops[str(goal)] = sorted(accepted)
            stats[mode] += n
            stats["multiple"] += n * (len(accepted) > 1)
        save(out / "sites" / (sc + ".json"), dict(scene=sc, mode=mode, stops=stops))
        stats[mode+"_maps"] += 1
    for row in audit.values():
        entry = read(out / "sites" / (row["scene"] + ".json"))
        if entry["mode"] != "surface" or row["positive"] != entry["stops"][str(row["target"])]:
            raise ValueError("Mismatch with independent fixed surface sample")
    print(stats, flush=True)
    save(out / "inventory.json", dict(counts=stats, radius=TRAIN_SUCCESS_M))


def sample(base, fusion, meshes, out):
    buildings = read(base / "buildings.json")
    available = {}
    for sc, spec in buildings.items():
        path = meshes / sc / Path(spec["mesh"]).name
        if spec["surface"]["source"] == "original" and path.is_file():
            available[sc] = path.resolve()
    rng = random.Random(42016)
    sampled = defaultdict(list)
    for folder, n in [("expand16-prior", 800), ("expand16-data", 218)]:
        pool = []
        for sc in sorted(available):
            if (out / "user-paused.json").exists():
                raise SystemExit(75)
            with (fusion / folder / "rows" / (sc + ".jsonl")).open() as f:
                pool.extend((sc, r["row"], r["route"][-1]) for r in map(json.loads, f))
        print(folder, "eligible", len(pool), "sample", n, flush=True)
        for sc, key, end in rng.sample(pool, n):
            sampled[sc].append((key, end))
    rows = {}
    for sc, cases in sorted(sampled.items()):
        spec = buildings[sc]
        geo = read(base / "maps" / spec["kind"] / sc / "geometry.json")
        xyz = np.asarray(geo["xyz"], dtype=np.float32)
        surf = Surface({"data": {"scene_root": "/"}}, available[sc])
        if not math.isclose(spec["surface"]["area"], surf.pf.navigable_area, rel_tol=1e-4):
            raise ValueError(f"Changed navmesh in {sc}")
        for key, end in cases:
            # Euclidean distance is only a lower bound, never the success test.
            close = np.flatnonzero(np.linalg.norm(xyz - xyz[end], axis=-1) < TRAIN_SUCCESS_M + .01)
            hits = [int(i) for i in close if surf.distance(xyz[i], xyz[end]) < TRAIN_SUCCESS_M]
            if end not in hits:
                raise ValueError(f"Unverified surface goal {sc}/{key}")
            rows[str(key)] = dict(scene=sc, target=end, positive=hits)
    if len(rows) != 1018:
        raise ValueError("Duplicate training probe")
    print("Surface-verified ScaleVLN", len(rows), len(sampled), "buildings",
          sum(len(x["positive"]) > 1 for x in rows.values()), "with alternative sites", flush=True)
    save(out / "sites.json", dict(rows=rows, eligible_maps=len(available), radius=TRAIN_SUCCESS_M))


if __name__ == "__main__":
    if len(sys.argv) == 6:
        targets(*map(Path, sys.argv[1:]))
    else:
        sample(*map(Path, sys.argv[1:]))
