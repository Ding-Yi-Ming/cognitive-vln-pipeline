"""Verify spatial teaching labels from the executed graph, independent of the generator."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from keypoint_paths import PointIndex
from keypoint_wait import exit_if_paused


def check_pair(idx, objects, by_name, p):
    origin, targets = p["start"], p["ends"]
    if len(targets) != 2 or len(set([origin, *p["via"], *targets])) != 3 + len(p["via"]):
        return "repeated_goal"
    if set(p["stops"][0]) & set(p["stops"][1]):
        return "shared_stop"
    xyz = idx.graph.xyz
    if math.dist(xyz[targets[0]], xyz[targets[1]]) < 6.:
        return "overlap"
    rot = Rotation.from_quat(p["rotation"])
    right = rot.apply([1., 0., 0.])
    forward = rot.apply([0., 0., -1.])
    x = np.asarray(xyz[origin])
    a, b = p["texts"]
    if a == b:
        return "identical"
    if p["kind"] != "object":
        last = list(re.finditer(r"\b(left|right)\b", a))
        if not last or last[-1][1] != "left" or a[:last[-1].start()]+"right"+a[last[-1].end():] != b:
            return "words"
    if "objects" in p:
        if p["via"]:
            return "object_via"
        items = [objects[str(k)] for k in p["objects"]]
        if p["kind"] == "object" and a.replace(items[0]["name"], "#") != b.replace(items[1]["name"], "#"):
            return "noun"
        for i, (obj, end, text) in enumerate(zip(items, targets, [a, b])):
            sign = i * 2 - 1
            if obj["name"] not in text or end not in obj["links"]:
                return "missing_link"
            point = np.asarray(obj["xyz"])
            shift = point - x
            length = np.linalg.norm(shift[[0, 2]])
            if np.linalg.norm((point - xyz[end])[[0, 2]]) > 1.651 or length < 4.39:
                return "range"
            if p["kind"] == "object_side":
                if ((np.asarray(xyz[end])-x) @ right * sign < 1.2
                        or shift @ right * sign < .55 * length):
                    return "side"
            # Consider all same-name instances on this floor, even without links.
            for other in by_name[obj["name"]]:
                if other["id"] == obj["id"]:
                    continue
                diff = np.asarray(other["xyz"]) - x
                if not -.3 <= diff[1] <= 2.4:
                    continue
                if p["kind"] == "object_side" and diff @ right * sign < -.15:
                    continue
                if np.linalg.norm(diff[[0, 2]]) < length + .80:
                    return "ambiguous"
    else:
        if p["via"]:
            pivot, = p["via"]
            prefix = a.split(".")[0]
            if "left" in prefix:
                forward, right = -right, forward
            elif "right" in prefix:
                forward, right = right, -forward
            shift = np.asarray(xyz[pivot])-x
            if abs(shift @ forward - 4.) > .5 or abs(shift @ right) > .5:
                return "first_turn"
            route = [origin, *idx.path(origin, pivot)]
            incoming = np.asarray(xyz[pivot]) - xyz[route[-2]]
            if incoming @ forward < .80 * np.linalg.norm(incoming):
                return "arrival_heading"
            x = np.asarray(xyz[pivot])
        distance = 6. if "6 " in a else (5. if "5 " in a else 4.)
        for i, goal in enumerate(targets):
            delta = np.asarray(xyz[goal]) - x
            if abs(delta @ right * (i*2-1) - distance) > .5 or abs(delta @ forward) > .5:
                return "turn"
    for target, allowed in zip(targets, p["stops"]):
        if target not in allowed or origin in allowed or not set(allowed).issubset(idx.column):
            return "invalid_stop"
        moves, u = 0, origin
        for v in [*p["via"], target]:
            path = idx.path(u, v)
            if not path or path[-1] != v:
                return "path"
            moves += len(path)
            u = v
        if moves > 117:
            return "budget"
    return None


def audit(base, folder):
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph

    read = lambda p: json.loads(p.read_text())
    data = read(folder / "spatial.json")["train"]
    objects = read(folder / "objects.json")
    cfg = read(base / "data/config.json")
    split = read(base / "english-original.json")
    if set(data) - set(split["train"]) or set(data) & set(split["unseen"]):
        raise ValueError("Not a training scene")
    rejected = Counter()
    summary = {}
    accepted = {}
    samples = []
    for scene, rows in data.items():
        exit_if_paused(folder)
        idx = PointIndex(GeometryGraph.load(cfg, scene))
        by_name = defaultdict(list)
        for obj in objects[scene].values():
            by_name[obj["name"]].append(obj)
        keep, seen, conflicts = [], {}, set()
        for r in rows:
            error = check_pair(idx, objects[scene], by_name, r)
            if error:
                rejected[error] += 1
                continue
            keys = [(r["start"], tuple(r["rotation"]), text) for text in r["texts"]]
            known = [seen.setdefault(k, set()) for k in keys]
            repeated = any(known)
            for k, labels, end in zip(keys, known, r["ends"]):
                labels.add(end)
                if len(labels) > 1:
                    conflicts.add(k)
            if repeated:
                rejected["conflicting_pose" if any(k in conflicts for k in keys) else "duplicate"] += 1
                continue
            keep.append(r)
        unique = [p for p in keep if not any(
            (p["start"], tuple(p["rotation"]), text) in conflicts for text in p["texts"])]
        rejected["prior_conflict"] += len(keep) - len(unique)
        keep = unique
        samples.extend((scene, r) for r in keep[::173])
        if keep:
            accepted[scene] = keep
        print(scene, len(keep), len(rows), flush=True)
    for group in ("geometry", "objects", "all"):
        cases = [(s, r) for s, rows in accepted.items() for r in rows
                 if group == "all" or ("objects" in r) == (group == "objects")]
        summary[group] = dict(scenes=len({s for s, _ in cases}), pairs=len(cases),
            examples=2*len(cases), starts=len({(s, p["start"]) for s, p in cases}),
            routes=len({(s, p["start"], *p["via"], n) for s, p in cases for n in p["ends"]}),
            strings=len({t for _, p in cases for t in p["texts"]}),
            instances=len({(s, n) for s, p in cases for n in p.get("objects", [])}),
            kinds=Counter(p["kind"] for _,p in cases))
    print(dict(rejected), summary, flush=True)
    (folder / "check-samples.json").write_text(json.dumps(samples, indent=2))
    (folder / "verified.json").write_text(json.dumps(
        dict(train=accepted, summary=summary, rejected=rejected), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("folder", type=Path)
    audit(**vars(parser.parse_args()))
