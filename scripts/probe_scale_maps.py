"""Frozen transfer probe. Shuffle only the words within each training building."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
from scale_map_sources import read, save


def tasks(out, dest):
    roster = read(out / "buildings.json")
    cache = Path((out / "cache").read_text().strip())
    rng = random.Random(173)
    cases, blind = {}, [0, 6, 22, 43, 70, 548]
    sampled = []
    for kind in ("manual", "auto"):
        pool = sorted(k for k, r in roster.items() if r["kind"] == kind)
        sampled.extend(rng.sample(pool, 96))
    for scene in sorted(set(sampled) | {sorted(roster)[i] for i in blind}):
        indices = np.load(out / "replay/ids" / (scene + ".npy"), allow_pickle=False)
        valid = dict(indices.tolist())
        chosen = rng.sample(sorted(valid), min(16, len(valid))) if scene in sampled else []
        initial = min(valid) if int(scene[:5]) in blind else None
        if initial is not None and initial not in chosen:
            chosen.append(initial)
        geo = read(out / "maps" / roster[scene]["kind"] / scene / "geometry.json")
        by_id = {}
        for line in (cache / "routes" / (scene + ".jsonl")).open():
            i, code, path, h, text, _ = json.loads(line)
            if i in chosen:
                if code != 0:
                    raise ValueError("Not a feasible route")
                by_id[i] = {
                    "id": i,
                    "start": geo["views"][path[0]],
                    "goal": geo["views"][path[-1]],
                    "heading": h,
                    "text": text,
                    "bits": valid[i],
                    "kind": roster[scene]["kind"],
                }
        rows = [by_id[i] for i in chosen]
        n = min(16, len(valid)) if scene in sampled else 0
        for j, r in enumerate(rows):
            r.update(
                sample=j < n,
                hand=r["id"] == initial,
                shuffled=rows[(j + 1) % n]["text"] if j < n else r["text"],
            )
        cases[scene] = rows
    save(dest / "tasks.json", cases)


def control_maps(out, dest, cases, variant):
    """Re-index an isolated copy for the paired probe. Never alter training maps."""
    import torch
    from keypoint_complete_inputs import descriptions, write_graph

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph
    from cognitive_vln.static_map.common import dump
    from cognitive_vln.static_map.data import graph_records
    from cognitive_vln.static_map.map_index import build_index

    base = out / "inputs"
    cfg = read(base / "data/config.json")
    folder = dest / "control"
    for name in ("memory", "data", "text"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    inventory = read(base / "graphs.json")["maps"]
    maps = {}
    for k in cases:
        info = inventory[k]
        row = read(Path(info["path"]))
        if variant == "none":
            row["semantic"]["entities"].clear()
            for node in row["geometry"]["nodes"].values():
                node["entities"].clear()
            row["decision_graph"]["object_nodes"] = []
        elif variant == "shuffle" and info["pseudo_labels"]:
            objects = list(row["semantic"]["entities"].values())
            names = [o["name"] for o in objects]
            random.Random("scale-labels-173/" + k).shuffle(names)
            for obj, name in zip(objects, names, strict=True):
                obj["name"] = name
        elif variant != "all" or not info["pseudo_labels"]:
            raise ValueError("Only scan-based buildings have alternative confidence levels")
        g = graph_records(row)
        graph = GeometryGraph.load(cfg, k)
        if graph.ids[: info["nodes"]] != g["ids"][: info["nodes"]] or not torch.equal(
            g["x"][: info["nodes"], :3], torch.tensor(graph.xyz[: info["nodes"]])
        ):
            raise ValueError("Changed movement coordinates")
        graph.ids = g["ids"]
        graph.xyz = g["x"][:, :3].contiguous().numpy()
        idx = build_index(g)
        record = dict(
            info,
            bindings=idx["object_approach_index"].size(1),
            objects=len(row["semantic"]["entities"]),
            probe_only=variant,
        )
        write_graph(folder, k, graph, g, idx, record)
        maps[k] = record
    dump(folder / "graphs.json", {"maps": maps})
    dump(folder / "surface-audit.json", read(base / "surface-audit.json"))
    descriptions(folder, base)
    cfg["run"] = str(folder)
    cfg["data"].update(memory_root=str(folder / "memory"), map_text=str(folder / "text"))
    return cfg


def evaluate(out, dest, parent, checkpoint, variant):
    import torch
    from train_goal_route import (
        Start,
        encode,
        load_parent,
        read_map,
        register,
        run_plan,
    )

    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.15)
    cases = read(dest / "tasks.json")
    if variant in ("standard", "expanded"):
        folder = "expanded" if variant == "expanded" else "inputs"
        cfg = read(out / folder / "data/config.json")
    else:
        cfg = control_maps(out, dest, cases, variant)
    torch.manual_seed(cfg["seed"])
    net, tok = load_parent(cfg, parent)
    recorded = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    net.load_state_dict(recorded["weights"], strict=True)
    net.eval()
    with torch.inference_mode(), (dest / "predictions.jsonl").open("w") as f:
        for j, (scene, rows) in enumerate(cases.items()):
            if (dest / "user-paused.json").exists():
                raise RuntimeError("Paused")
            graph, m = read_map(cfg, scene)
            state = encode(net, m)
            for key in ("text", "shuffled") if variant in ("standard", "expanded") else ("text",):
                prompts = [(str(r["id"]), r[key]) for r in rows]
                register(net, tok, scene, prompts)
                starts = []
                for r in rows:
                    h = r["heading"]
                    rotation = [0.0, -math.sin(h / 2), 0.0, math.cos(h / 2)]
                    eid = str(r["id"])
                    starts.append(Start(eid, r["start"], rotation, net.bank.rows[scene, eid][0][0]))
                runs = run_plan(net, state, graph, starts, cfg["policy"]["edge_budget"])
                for r, run in zip(rows, runs, strict=True):
                    if run["status"] != "STOP" or run["episode"] != str(r["id"]):
                        raise ValueError("Unexpected trajectory")
                    r[key + "_path"] = run["nodes"]
            f.write(json.dumps([scene, rows]) + "\n")
            f.flush()
            if j % 25 == 0:
                print("Rollouts", j + 1, scene, flush=True)


def score(out, dest, variant):
    from cognitive_vln.map_policy.geometry_graph import Surface

    cfg = read(out.parent / "scale-full/config.json")
    roster = read(out / "buildings.json")
    counts, results = {}, {}
    baseline = (
        None if variant in ("standard", "expanded") else read(out / "probe/scores.json")["results"]
    )
    for line in (dest / "predictions.jsonl").open():
        k, rows = json.loads(line)
        spec = roster[k]
        surf = Surface(cfg, Path(spec["mesh"]))
        geo = read(out / "maps" / spec["kind"] / k / "geometry.json")
        positions = dict(zip(geo["ids"], geo["xyz"]))
        links = {(geo["ids"][a], geo["ids"][b]) for a, b, _, _ in geo["edges"]}
        for j, r in enumerate(rows):
            if baseline is not None:
                ref = baseline[k][j]
                if any(
                    ref[a] != r[a] for a in ("id", "start", "goal", "heading", "text", "sample")
                ):
                    raise ValueError("Unpaired control")
                r["baseline_error"] = ref["text_error"]
            for key in ("text", "shuffled") if baseline is None else ("text",):
                path = r[key + "_path"]
                if path[0] != geo["ids"][r["start"]] or any(
                    pair not in links for pair in zip(path, path[1:])
                ):
                    raise ValueError("Unverified route")
                d = surf.distance(positions[path[-1]], geo["xyz"][r["goal"]])
                if not math.isfinite(d):
                    raise ValueError("Invalid geodesic")
                r[key + "_error"] = d
            if not r["sample"]:
                continue
            for subset, include in (
                ("all", True),
                ("basic", r["bits"] & 1),
                ("full", r["bits"] & 25 == 25),
                ("needs_intermediate", r["bits"] & 32),
            ):
                if not include:
                    continue
                c = counts.setdefault(spec["kind"] + "_" + subset, Counter())
                success = r["text_error"] < 3.0
                control = r["shuffled_error" if baseline is None else "baseline_error"] < 3.0
                c.update(
                    n=1,
                    correct=success,
                    gained=success and not control,
                    lost=control and not success,
                )
                c["shuffled" if baseline is None else "baseline"] += int(control)
                if baseline is None:
                    c["same_words"] += r["text"] == r["shuffled"]
        results[k] = rows
    if set(results) != set(read(dest / "tasks.json")):
        raise ValueError("Probe missing buildings")
    print(counts)
    save(dest / "scores.json", {"counts": counts, "results": results})


def curve(path, coordinates, pieces):
    result = [coordinates[path[0]]]
    for edge in zip(path, path[1:]):
        result.extend(pieces[edge][1:])
    return result


def compare_routes(out, dest):
    """Reveal the demonstration after navigation and count exact and partial matches."""
    from cognitive_vln.map_policy.scoring import ndtw

    cache = Path((out / "cache").read_text().strip())
    variants = {
        group: read(out / group / "scores.json")["results"]
        for group in ("probe", "allobjects", "noobjects", "shuffle")
    }
    if (out / "published/scores.json").exists():
        variants["published"] = read(out / "published/scores.json")["results"]
    summary = {}
    for k, cases in variants["probe"].items():
        if (dest / "user-paused.json").exists():
            raise RuntimeError("Paused")
        kind = cases[0]["kind"]
        geo = read(out / "maps" / kind / k / "geometry.json")
        ids = geo["ids"]
        coordinates = dict(zip(ids, geo["xyz"]))
        pieces = {(ids[i], ids[j]): path for i, j, _, path in geo["edges"]}
        edges = {(p[0], p[-1]): p[1:] for p in geo["segments"]}
        requests = {r["id"]: r for r in cases if r["sample"]}
        if not requests:
            continue
        demo = {}
        with (cache / "routes" / (k + ".jsonl")).open() as f:
            for line in f:
                i, code, path, h, text, _ = json.loads(line)
                if i not in requests:
                    continue
                if code or text != requests[i]["text"] or h != requests[i]["heading"]:
                    raise ValueError("Reference mismatch")
                ids = [geo["views"][n] for n in path]
                nodes = [ids[0]]
                for pair in zip(ids, ids[1:]):
                    nodes.extend(edges[pair])
                demo[i] = [geo["ids"][n] for n in nodes]
        if set(demo) != set(requests):
            raise ValueError("Missing demonstration")
        cache_scores = {}
        for group, data in variants.items():
            if kind == "manual" and group in ("allobjects", "shuffle"):
                continue
            rows = [r for r in data[k] if r["sample"]]
            if [r["id"] for r in rows] != list(requests):
                raise ValueError("Missing paired prediction")
            for r in rows:
                ref = demo[r["id"]]
                for field in ("text", "shuffled") if group in ("probe", "published") else ("text",):
                    path = r[field + "_path"]
                    if path[0] != ref[0] or geo["ids"][r["goal"]] != ref[-1]:
                        raise ValueError("Incorrect source or goal")
                    success = r[field + "_error"] < 3.0
                    same = path[-1] == ref[-1]
                    key_path = (r["id"], tuple(path))
                    if key_path not in cache_scores:
                        cache_scores[key_path] = ndtw(
                            curve(path, coordinates, pieces), curve(ref, coordinates, pieces), 3.0
                        )
                    similarity = cache_scores[key_path]
                    for key in ("all", "detour" if r["bits"] & 32 else "direct"):
                        c = summary.setdefault(f"{kind}_{group}_{field}_{key}", Counter())
                        c.update(
                            n=1,
                            success=success,
                            goal=same,
                            exact=path == ref,
                            first=path[:2] == ref[:2],
                            sum_ndtw=similarity,
                            sum_sdtw=similarity * success,
                        )
    save(dest / "trace.json", summary)
    for key, value in sorted(summary.items()):
        if key.endswith("_all"):
            print(key, value)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["predict", "score", "trace"])
    p.add_argument("out", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--variant", choices=["standard", "none", "all", "shuffle", "expanded"], default="standard"
    )
    args = p.parse_args()
    if args.stage == "trace":
        compare_routes(args.out, args.dest)
    elif args.stage == "predict":
        if args.variant == "standard":
            tasks(args.out, args.dest)
        else:
            subset = {
                k: r
                for k, r in read(args.out / "probe/tasks.json").items()
                if args.variant in ("none", "expanded") or r[0]["kind"] == "auto"
            }
            save(args.dest / "tasks.json", subset)
        evaluate(args.out, args.dest, args.parent, args.checkpoint, args.variant)
    else:
        score(args.out, args.dest, args.variant)
