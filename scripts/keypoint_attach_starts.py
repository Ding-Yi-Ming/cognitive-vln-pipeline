"""Attach original English poses to complete, precomputed graphs. Run with Habitat."""

import argparse
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import c8_rxr_validation as rx
import numpy as np
from keypoint_candidate_sweep import references
from keypoint_endpoint_data import reachable
from rxr_fit_pool import jobs

from cognitive_vln.map_policy.ce_data import episodes
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from cognitive_vln.map_policy.route_alignment import Aligner, AlignmentError

COUNTS = {
    "r2r": 10819,
    "rxr": 19987,
    "val_unseen": 1839,
    "val_seen": 778,
    rx.SPLIT: 3669,
}


def departure(aligner, point):
    """Use the normal attachment first. Grid search is centred on the walkable
    projection only for off-surface poses. The original pose still has to pass
    Habitat's geodesic test. Never search by the goal or the reference route.
    """
    limit = aligner.labels["anchor_attachment_m"]
    surface = aligner.surface
    projected = False
    try:
        node = aligner.attach(point)
    except AlignmentError as exc:
        if str(exc) != "NO_ATTACHMENT":
            raise
        snap = np.asarray(
            surface.pf.snap_point(np.asarray(point, dtype=np.float32)), dtype=np.float32
        )
        if not np.all(np.isfinite(snap)):
            raise
        projected = True
        node = aligner.attach(snap)
    target = aligner.graph.xyz[node]
    d = surface.distance(point, target)
    if not math.isfinite(d) or d > limit:
        raise ValueError("No valid entrance on the original navigation surface")
    return int(node), float(d), projected


def attach(folder, base):
    info = read(folder / "graphs.json")
    c = read(base / "data/config.json")
    graph_root = Path(next(iter(info["maps"].values()))["path"]).parents
    src = next(p for p in graph_root if (p / "train/manifest.json").is_file())
    old = Path("runs/map_point_policy_joint_c8/data")
    label = read(old / "config.json")["labels"]
    if (
        label["anchor_attachment_m"] != 0.85
        or c["navigation"]["success_m"] != 3
    ):
        raise ValueError("Invalid study configuration")
    c["run"] = str(folder)
    c["data"].update(
        map_root=str(src),
        memory_root=str(folder / "memory"),
        map_text=str(folder / "text"),
        rxr_inputs=str(folder / "rxr"),
        surface_protocol=info["protocol"],
    )
    sets = info["splits"]
    groups = defaultdict(list)
    for split in ("val_seen", "val_unseen"):
        for sc, items in episodes(c, split).items():
            groups[sc].extend((split, e) for e in items)
    for sc, items in references(c, "rxr-en").items():
        groups[sc].extend((rx.SPLIT, e) for e in items)
    for sc in sets["train"]:
        groups[sc].extend(jobs(sc))
    if groups.keys() != info["maps"].keys():
        raise ValueError("Buildings differ")
    result = defaultdict(dict)
    diagnostics = defaultdict(dict)
    totals = defaultdict(Counter)
    for sc, items in sorted(groups.items()):
        graph = GeometryGraph.load(c, sc)
        surface = Surface(c, items[0][1]["asset"])
        aligner = Aligner(graph, surface, label)
        start_at = lru_cache(None)(lambda p, aligner=aligner: departure(aligner, p))

        def targets(goal, aligner=aligner, surface=surface, g=graph):
            # Independent label-side operation. No target enters the start selection.
            snapped = surface.pf.snap_point(np.asarray(goal, dtype=np.float32))
            if not np.all(np.isfinite(snapped)):
                return set()
            return {
                aligner.rows[k]
                for k in aligner.tree.query_ball_point(snapped, 3.01)
                if surface.distance(g.xyz[aligner.rows[k]], goal) < 3.0
            }

        targets = lru_cache(None)(targets)
        for split, e in items:
            key = e["id"]
            if (
                e["scene"] != sc
                or e["asset"] != items[0][1]["asset"]
                or key in result[split]
                or (sc in sets["val_unseen"]) != (split in ("val_unseen", rx.SPLIT))
            ):
                raise ValueError(f"Invalid split {sc}/{key}")
            u, d, projected = start_at(tuple(e["start"]))
            result[split][key] = {"scene": sc, "start": u}
            stops = targets(tuple(e["goal"]))
            ok = bool(stops) and reachable(graph.links, u, stops)
            # Compare against the raw task on the native mesh, independent
            # of the exported graph. Never correct either endpoint from this.
            native = math.isfinite(surface.distance(e["start"], e["goal"]))
            if native != math.isfinite(surface.distance(graph.xyz[u], e["goal"])):
                raise ValueError(
                    f"Attachment changed native connectivity for {sc}/{key}"
                )
            diagnostics[split][key] = {
                "scene": sc,
                "attached": True,
                "native_connected": native,
                "reachable": ok,
                "near": u in stops,
                "projection": projected,
                "meters": d,
                "stops": len(stops),
            }
            totals[split].update(
                n=1,
                projected=int(projected),
                reachable=int(ok),
                no_stop=int(not stops),
                disconnected=int(not native),
                graph_miss=int(native and not ok),
            )
        print(sc, len(items), start_at.cache_info().currsize, flush=True)
    if {k: len(v) for k, v in result.items()} != COUNTS:
        raise ValueError("Incomplete departure audit")
    data = folder / "data"
    for split, name in (
        ("val_seen", "val_seen"),
        ("val_unseen", "val_unseen"),
        ("r2r", "train"),
        ("rxr", "rxr_train"),
    ):
        write(data / f"{name}-episodes.json", result[split])
    pool = folder / "rxr"
    pool.mkdir(exist_ok=True)
    rows = read(rx.POOL / "inputs.json")
    for sc, items in rows.items():
        official = {e["id"]: e for name, e in groups[sc] if name == rx.SPLIT}
        if len(official) != len(items) or official.keys() != {r["id"] for r in items}:
            raise ValueError("Incomplete RxR inputs")
        for r in items:
            start = result[rx.SPLIT][r["id"]]
            e = official[r["id"]]
            if (
                start["scene"] != sc
                or r["text"] != e["text"]
                or r["orientation"] != e["rotation"]
            ):
                raise ValueError("Shifted RxR record")
            r["node"] = start["start"]
    write(pool / "inputs.json", rows)
    write(
        pool / "audit.json",
        {"entries": diagnostics[rx.SPLIT], "total": totals[rx.SPLIT]},
    )
    # Only immutable language tensors are shared with the previous input set.
    for link, origin in (
        (data / "words", base / "data/words"),
        (pool / "data", rx.POOL / "data"),
    ):
        if not link.exists():
            link.symlink_to(origin.resolve(strict=True))
        if not link.samefile(origin):
            raise ValueError("Invalid word features")
    c["navigation"].pop("recovery_factor", None)
    c["navigation"].pop("max_moves", None)
    c["policy"].pop("edge_budget", None)
    write(folder / "split_manifest.json", sets)
    write(folder / "attachment.json", {"counts": totals, "entries": diagnostics})
    write(data / "config.json", c)
    print(dict(totals), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("base", type=Path)
    args = p.parse_args()
    attach(args.folder.resolve(), args.base.resolve())
