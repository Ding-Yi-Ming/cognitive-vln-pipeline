"""Counterfactual connectivity, never modifying or saving a navigation mesh."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import keypoint_case_history as hist
from keypoint_scene_audit import GT

from cognitive_vln.habitat import Habitat
from cognitive_vln.map_policy.geometry_graph import Surface


def breaks(surface, e, gt):
    pts = gt["locations"]
    x, y = e["start_position"], e["goals"][0]["position"]
    pf = surface.pf

    def island(p):
        return pf.get_island(pf.snap_point(p))

    def gap(p, q):
        return not math.isfinite(surface.distance(p, q))

    steps = [surface.distance(a, b) for a, b in zip(pts, pts[1:])]
    return {
        "disconnected": gap(x, y),
        "snapped_disconnected": gap(pf.snap_point(x), pf.snap_point(y)),
        "islands": [island(x), island(y)],
        "step_distances": [round(t, 4) if math.isfinite(t) else None for t in steps],
        "breaks": [
            (i, round(math.dist(a, b), 4), island(a), island(b))
            for i, (a, b) in enumerate(zip(pts, pts[1:]))
            if not math.isfinite(steps[i])
        ],
    }


def run(base, scene, out):
    c = hist.read(base / "data/config.json")
    assets = set()
    tasks = {}
    for s in ("R", "X"):
        eps = hist.raw_episodes(s)
        gt = hist.read(GT[s])
        for group in {tuple(sorted(v)) for v in hist.grouping(eps).values()}:
            i = group[0]
            e = eps[i]
            if Path(e["scene_id"]).stem == scene:
                assets.add(e["scene_id"])
                tasks[s + "-".join(group)] = (e, gt[i])
    (asset,) = assets
    src = Path(c["data"]["scene_root"]) / asset
    nav = src.with_suffix(".navmesh")
    before = hashlib.sha256(nav.read_bytes()).hexdigest()
    surf = Surface(c, asset)
    results = {"scene": scene, "navmesh": before, "trials": {}}
    with Habitat(
        src, 173, sensors={"pose_only": True, "load_official_navmesh": True}
    ) as h:
        results["version"] = h.hs.__version__
        for mode, overrides in (
            ("original", None),
            ("defaults", {}),
            ("height_resolution", {"cell_height": 0.05}),
            ("width_resolution", {"cell_size": 0.025}),
            ("clearance", {"agent_radius": 0.05}),
        ):
            if overrides is not None:
                opts = h.hs.NavMeshSettings()
                opts.set_defaults()
                for k, v in overrides.items():
                    setattr(opts, k, v)
                temp = h.hs.PathFinder()
                if not h.sim.recompute_navmesh(temp, opts):
                    raise ValueError("Mesh not built")
                surf.pf = temp
            opts = surf.pf.nav_mesh_settings
            rows = {i: breaks(surf, *t) for i, t in tasks.items()}
            results["trials"][mode] = {
                "settings": {
                    k: getattr(opts, k)
                    for k in dir(opts)
                    if not k.startswith("_") and not callable(getattr(opts, k))
                },
                "area": surf.pf.navigable_area,
                "islands": surf.pf.num_islands,
                "rows": rows,
            }
            print(
                mode,
                surf.pf.navigable_area,
                surf.pf.num_islands,
                Counter(
                    (
                        i[0],
                        results["trials"]["original"]["rows"][i]["disconnected"],
                        v["disconnected"],
                        bool(v["breaks"]),
                    )
                    for i, v in rows.items()
                ),
                flush=True,
            )
    if hashlib.sha256(nav.read_bytes()).hexdigest() != before:
        raise ValueError("Unexpected mesh change")
    out.write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("scene")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.base, args.scene, args.out)
