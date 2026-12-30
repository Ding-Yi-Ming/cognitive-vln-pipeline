"""Independently replay the trainer columns and recheck sampled mesh goals."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from keypoint_wait import exit_if_paused


def read(p):
    return json.loads(p.read_text())


def check_mesh(job):
    """Habitat process, independent of the original projection process."""
    folder, cfg, sc, samples = job
    exit_if_paused(folder)
    graph = GeometryGraph.load(cfg, sc)
    model = Surface(cfg, f"mp3d/{sc}/{sc}.glb")
    panoramas = read(Path(f"data/etp_r1/connectivity/{sc}_connectivity.json"))
    lookup = {p["image_id"]: p for p in panoramas if p["included"]}
    with (folder / "pool" / (sc + ".jsonl")).open() as f:
        examples = {r["id"]: r for r in map(json.loads, f) if r["id"] in samples}
    if set(examples) != set(samples):
        raise ValueError("Missing sampled instruction")
    rows = sorted(graph.links)
    for eid, item in examples.items():
        p = lookup[samples[eid]["path"][-1]]
        goal = (p["pose"][3], p["pose"][11]-p["height"], -p["pose"][7])
        stops = [i for i, u in enumerate(rows) if model.distance(graph.xyz[u], goal) < 3.]
        if stops != item["sites"]:
            raise ValueError(f"Wrong mesh stop set for {eid}")
    return len(samples), len(rows)*len(samples)


def check_scene(job):
    from keypoint_gemini import annotations, tokenizer
    from keypoint_paths import PointIndex
    folder, align, catalog, cfg, sc, offsets = job
    exit_if_paused(folder)
    idx = PointIndex(GeometryGraph.load(cfg, sc))
    with (align / (sc + ".jsonl")).open() as f:
        source = {tuple(r["path"]): r for r in map(json.loads, f)}
    with (folder / "pool" / (sc + ".jsonl")).open() as f:
        rows = list(map(json.loads, f))
    current = {r["id"].split("/")[-1]: r for r in rows}
    if len(rows) != len(current):
        raise ValueError("Duplicate training id")
    seen = set()
    for kind in ("gemini", "marky"):
        old = catalog / "pool" / kind / (sc + ".jsonl")
        if old.is_file():
            with old.open() as f:
                seen.update((r["node"], r["labels"][-1]) for r in map(json.loads, f))
    tok = tokenizer()
    checks, paths = Counter(), set()
    by_pose = defaultdict(set)
    for x in annotations(sc, offsets):
        item = current.pop(x["instr_id"], None)
        if item is None:
            continue
        src = source[tuple(x["path"])]
        a = -x["heading"]/2
        if (tok.decode(x["instr_encoding"]) != item["text"]
                or item["rotation"] != [0., math.sin(a), 0., math.cos(a)]
                or (item["node"], item["labels"][-1]) in seen
                or item["id"] != f"panorama/{sc}/" + x["instr_id"]):
            raise ValueError("Duplicate endpoint or changed text, scene or pose")
        walk = [item["node"]]
        for col, alt in zip(item["labels"], item["choices"], strict=True):
            if col not in alt or len(alt) != len(set(alt)):
                raise ValueError("Invalid target or alternatives")
            walk.extend(idx.path(walk[-1], int(idx.rows[col])))
        if (walk != src["nodes"] or item["node"] in src["stops"] or walk[-1] not in src["stops"]
                or [int(idx.rows[col]) for col in item["sites"]] != src["stops"]
                or not set(item["choices"][-1]) <= set(item["sites"])
                or any(v not in idx.graph.links[u] for u, v in zip(walk, walk[1:]))):
            raise ValueError("Changed demonstration, directed edge or STOP supervision")
        paths.add(tuple(walk))
        by_pose[item["node"], tuple(item["rotation"])].add(tuple(item["sites"]))
        checks.update(checked=1, points=len(item["labels"]), edges=len(walk)-1,
                      multi=int(len(item["labels"]) > 1))
    if current:
        raise ValueError("Unmatched new examples")
    checks.update(routes=len(paths), poses=len(by_pose), contrast_poses=sum(
        any(set(a).isdisjoint(b) for a in goals for b in goals) for goals in by_pose.values()))
    return sc, checks


def main(mode, folder, align):
    meta = read(folder / "pool/verified.json")
    scenes = sorted(meta["scenes"])
    catalog = Path(meta["catalog"])
    cfg = read(catalog / "base-config.json")
    if cfg["navigation"]["success_m"] != 3. or cfg["policy"]["edge_budget"] != 117:
        raise ValueError("Unexpected evaluation rules")
    if mode == "mesh":
        samples = defaultdict(dict)
        for row in read(folder / "pool/samples.json"):
            samples[row["id"].split("/")[1]][row["id"]] = row
        if any(not samples[s] for s in scenes if meta["scenes"][s].get("kept", 0)):
            raise ValueError("Unreviewed map")
        with ProcessPoolExecutor(2) as pool:
            checked = list(pool.map(check_mesh, [(folder, cfg, s, samples[s]) for s in scenes]))
        report = dict(samples=sum(n for n, _ in checked), distances=sum(n for _, n in checked))
        (folder / "mesh.json").write_text(json.dumps(report))
    elif mode == "walk":
        from keypoint_gemini import spans
        bounds, _ = spans(set(scenes))
        totals = Counter()
        with ProcessPoolExecutor(3) as pool:
            for sc, c in pool.map(check_scene, [(folder, align, catalog, cfg, s, bounds[s]) for s in scenes]):
                expected = meta["scenes"][sc]
                for name in ("checked", "points", "edges", "routes", "multi"):
                    if c[name] != expected.get("kept" if name == "checked" else name, 0):
                        raise ValueError("Invalid verification counts for " + sc)
                print(sc, c["checked"], c["routes"], c["contrast_poses"], flush=True)
                totals.update(c)
        report = dict(totals, errors=0, scenes=len(scenes), **read(folder / "mesh.json"))
        (folder / "pool/audit.json").write_text(json.dumps(report))
    else:
        raise ValueError(mode)
    print(report)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
