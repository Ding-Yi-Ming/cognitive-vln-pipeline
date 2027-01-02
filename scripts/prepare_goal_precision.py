"""Derive tight training destinations without changing scoring, maps or auxiliary tasks.

Run 'measure INPUTS HUMAN CACHE --jobs JOBS' in the simulator environment once.
Then run 'prepare INPUTS HUMAN CACHE --out NEW_HUMAN' in the training environment.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import pickle
import shutil
from tempfile import TemporaryDirectory

TRAIN_SUCCESS_M = 0.75


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    s = path.stat()
    return [s.st_size, s.st_mtime_ns]


def scenes(inputs, human):
    info = read(inputs / "graphs.json")
    coverage = read(human / "coverage.json")
    split = info["splits"]
    train = set(split["train"])
    if (not train or train.intersection(split["val_unseen"]) or set(coverage["labels"]) != train
            or "train_success_m" in coverage):
        raise ValueError("Expected original human labels in training buildings only")
    for sc in sorted(train):
        graph = inputs / "data" / f"{sc}.graph"
        labels = human / "labels" / f"{sc}.json"
        if fingerprint(labels) != coverage["labels"][sc] or info["maps"][sc]["split"] != "train":
            raise ValueError(f"Source labels or split changed for {sc}")
        yield sc, info["protocol"], graph, read(labels)


def measure(inputs, human, cache, jobs):
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    cfg = read(inputs / "data/config.json")
    if cfg["navigation"]["success_m"] != 3:
        raise ValueError("Expected the verified 3 m superset")
    cache.mkdir(exist_ok=True)
    for sc, protocol, path, rows in scenes(inputs, human):
        dest = cache / f"{sc}.json"
        if dest.exists():
            continue
        with (jobs / f"{sc}.pkl").open("rb") as file:
            tasks = {e["id"]: e for _, e in pickle.load(file)}
        graph = GeometryGraph.load(cfg, sc)
        surface = Surface(cfg, f"mp3d/{sc}/{sc}.glb")
        distances, paths, cases = {}, {}, {}
        for eid, row in rows.items():
            task = tasks[eid]
            if task["scene"] != sc or task["text"] != row["text"]:
                raise ValueError(f"Wrong target for {eid}")
            start, goal = row["route"][0], tuple(task["goal"])
            if start not in paths:
                visited, stack = {start}, [start]
                while stack:
                    for node in graph.links[stack.pop()]:
                        if node not in visited:
                            visited.add(node)
                            stack.append(node)
                paths[start] = visited
            ds = distances.setdefault(goal, {})
            for u in row["stops"]:
                if u not in ds:
                    ds[u] = surface.distance(graph.xyz[u], goal)
            cases[eid] = dict(source=row["source"], traj=row["trajectory"], start=start,
                              expert=row["route"][-1], stops=row["stops"],
                              distance=[ds[u] for u in row["stops"]],
                              reachable=[u in paths[start] for u in row["stops"]])
        doc = dict(scene=sc, protocol=protocol, graph=fingerprint(path), cases=cases)
        dest.with_suffix(".tmp").write_text(json.dumps(doc, allow_nan=False))
        dest.with_suffix(".tmp").replace(dest)
        print(sc, len(cases), flush=True)


def destinations(row, case):
    """Distance is to the original coordinate on the native surface, never to a snapped label."""
    stops = row["stops"]
    if (case["stops"] != stops or len(set(stops)) != len(stops)
            or case["source"] != row["source"] or case["traj"] != row["trajectory"]
            or case["start"] != row["route"][0] or case["expert"] != row["route"][-1]):
        raise ValueError("Distance record does not match this demonstration")
    result = {}
    for u, d, reachable in zip(stops, case["distance"], case["reachable"], strict=True):
        if not 0 <= d < 3 or type(reachable) is not bool:
            raise ValueError("Invalid physical distance or reachability")
        if reachable and d < TRAIN_SUCCESS_M:
            result[u] = d
    if not result:
        raise ValueError("No reachable tight training destination")
    return result


def align(index, row, valid):
    from keypoint_human_pool import segment

    original = row["route"]
    last = original[-1]
    costs = index.tree(last)[0]
    length, _, target = min((float(costs[index.column[u]]), d, u) for u, d in valid.items())
    if not math.isfinite(length):
        raise ValueError("Cannot finish this demonstration at a verified stop")
    route = list(original)
    for u in index.path(last, target):
        if len(route) >= 2 and u == route[-2]:
            route.pop()
        else:
            route.append(u)
    return segment(index, route, sorted(valid))


def prepare(inputs, human, cache, out):
    from keypoint_paths import PointIndex

    if out.exists():
        raise FileExistsError(out)
    doc = read(human / "coverage.json")
    counts, changes = Counter(), {}
    doc.update(train_success_m=TRAIN_SUCCESS_M, points=0, complete=str(inputs.resolve()), graphs={})
    with TemporaryDirectory(dir=out.parent) as staging:
        tmp = Path(staging)
        (tmp / "labels").mkdir()
        for sc, protocol, graph, rows in scenes(inputs, human):
            table = read(cache / f"{sc}.json")
            doc["graphs"][sc] = fingerprint(graph)
            if (table["scene"] != sc or table["protocol"] != protocol
                    or table["graph"] != fingerprint(graph) or table["cases"].keys() != rows.keys()):
                raise ValueError(f"Stale or incomplete distance table for {sc}")
            index = None
            for eid, row in rows.items():
                case = table["cases"][eid]
                valid = destinations(row, case)
                old = row["route"]
                # Keep approach evidence for independent object tasks. Only stops pay reward.
                row["context_stops"] = row["stops"]
                row["stops"] = sorted(valid)
                if old[-1] not in valid:
                    if index is None:
                        with graph.open("rb") as file:
                            index = PointIndex(pickle.load(file))
                    row.update(align(index, row, valid))
                    changes[eid] = dict(scene=sc, trajectory=row["trajectory"], before=old,
                                        after=row["route"], meters=valid[row["route"][-1]])
                doc["points"] += len(row["labels"])
                counts.update(total=1, old_sites=sum(case["reachable"]), tight_sites=len(valid))
                counts[row["source"]] += 1
            dest = tmp / "labels" / f"{sc}.json"
            dest.write_text(json.dumps(rows, allow_nan=False))
            doc["labels"][sc] = fingerprint(dest)
        if counts["total"] != doc["used"] or any(counts[s] != n for s, n in doc["coverage"].items()):
            raise ValueError("Training episode count changed")
        shutil.copyfile(human / "roster.json", tmp / "roster.json")
        (tmp / "coverage.json").write_text(json.dumps(doc, indent=2))
        (tmp / "precision.json").write_text(json.dumps(dict(counts=counts, changes=changes), indent=2))
        tmp.rename(out)
    print(counts, "realigned", len(changes), "decisions", doc["points"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    tasks = cli.add_subparsers(dest="action", required=True)
    for name, dest in (("measure", "jobs"), ("prepare", "out")):
        parser = tasks.add_parser(name)
        for arg in ("inputs", "human", "cache"):
            parser.add_argument(arg, type=Path)
        parser.add_argument("--" + dest, type=Path, required=True)
    args = vars(cli.parse_args())
    action = args.pop("action")
    {"measure": measure, "prepare": prepare}[action](**args)
