"""Offline audit of the unchanged Habitat surface, demonstration, and deployed map records."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import keypoint_case_history as hist

GT = {
    "R": Path("data/r2r/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen_gt.json.gz"),
    "X": Path(
        "runs/vln_paper_data/simplevln/official/eval/data/vln_data/eval_data/rxr/val_unseen/val_unseen_guide_gt.json.gz"
    ),
}


def source(c, scene, table, membership):
    import torch

    data = torch.load(
        Path(c["data"]["memory_root"]) / (scene + ".pt"),
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    entry = table["rows"][scene]
    words = [table["texts"][i] for i in entry["text_index"].tolist()]
    if words != data["records"]["texts"] or entry["ids"] != data["node_ids"]:
        raise ValueError("Text index changed")
    if membership is not None:
        # Use exactly graph_evidence's membership links, not a Euclidean room guess.
        nodes = data["node_ids"]
        ptr = data["region_member_ptr"].tolist()
        children = data["region_member_rows"].tolist()
        rooms = defaultdict(list)
        for j, k in enumerate(data["region_rows"].tolist()):
            for child in children[ptr[j] : ptr[j + 1]]:
                rooms[nodes[child]].append(nodes[k])
        membership[scene] = dict(rooms)
    return {
        i: [int(k), pos, t]
        for i, k, pos, t in zip(
            data["node_ids"],
            data["node_kind"].tolist(),
            data["coordinates"].tolist(),
            words,
        )
        if k in (1, 2, 3)
    }


def extract(base, new, out):
    import torch

    registry = hist.read(new / "graphs.json")["maps"]
    for name, p in (("old", base), ("new", new)):
        c = hist.read(p / "data/config.json")
        index = torch.load(
            Path(c["data"]["map_text"]) / "text_index.pt",
            map_location="cpu",
            weights_only=True,
        )
        membership = {} if name == "old" else None
        result = {
            k: source(c, k, index, membership)
            for k, r in registry.items()
            if r["split"] == "val_unseen"
        }
        (out / ("source-" + name + ".json")).write_text(json.dumps(result))
        if membership is not None:
            (out / "membership.json").write_text(json.dumps(membership))


def norm(x):
    return " ".join(re.findall(r"[a-z0-9]+", x.lower()))


def native_data(path, old, new):
    from cognitive_vln.semantic.official_training_map import read_house

    h = read_house(path)
    objects = {}
    for i, obj in h["objects"].items():
        key = f"s{i:05d}"
        raw, coarse = h["categories"].get(obj["category"], ("", ""))
        objects[key] = {
            "name": norm(raw),
            "family": norm(coarse),
            "xyz": obj["center"].tolist(),
            "room": obj["region"],
        }
    for src in [old, new]:
        for k, (kind, point, text) in src.items():
            if kind == 1 and (
                k not in objects or math.dist(objects[k]["xyz"], point) > 1e-4
            ):
                raise ValueError("Raw instance does not match indexed object")
    return objects


def landmark_hits(text, near, objects):
    words = " " + norm(text) + " "
    hits = set()
    for k in near:
        label = objects[k]["name"]
        if len(label) < 3 or label in {
            "unknown",
            "object",
            "objects",
            "other",
            "unlabeled",
            "void",
            "misc",
        }:
            continue
        if " " + label + " " in words or " " + label + "s " in words:
            hits.add(k)
    return sorted(hits)


def follow(points, surface, tree, xyz, radius):
    # Exact distance over mesh for every nearby candidate until one is verified.
    holes = 0
    for p, candidates in zip(points, tree.query_ball_point(points, radius + 1e-5)):
        if not any(surface.distance(xyz[j], p) <= radius for j in candidates):
            holes += 1
    return holes


def check_route(e, gt, surface, probes):
    loc = gt["locations"]
    start, goal = e["start_position"], e["goals"][0]["position"]
    if loc[0] != start or gt["actions"][-1] != 0:
        raise ValueError("Wrong official demonstration")
    connected = math.isfinite(surface.distance(start, goal))
    fail = not (surface.distance(loc[-1], goal) < 3)
    breaks = sum(
        not math.isfinite(surface.distance(a, b)) for a, b in zip(loc, loc[1:])
    )
    return dict(
        connected=connected,
        gt_bad_stop=fail,
        gt_breaks=breaks,
        positions=len(loc),
        gt_last_gap=math.dist(loc[-1], goal),
        **{
            name + "_gaps": follow(loc, surface, tree, xyz, 0.85)
            for name, (tree, xyz) in probes.items()
        },
    )


def audit(base, new, out):
    from scipy.spatial import cKDTree

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    configs = {
        k: hist.read(p / "data/config.json") for k, p in (("old", base), ("new", new))
    }
    old, latest = (hist.read(out / ("source-" + k + ".json")) for k in ("old", "new"))
    attach = hist.read(new / "attachment.json")["entries"]
    grouped = defaultdict(list)
    for s in "RX":
        episodes = hist.raw_episodes(s)
        ref = hist.read(GT[s])
        for ids in {tuple(sorted(v)) for v in hist.grouping(episodes).values()}:
            e = episodes[ids[0]]
            demo = ref[ids[0]]
            if any(
                ref[i]["locations"] != demo["locations"] or ref[i]["actions"][-1] != 0
                for i in ids
            ):
                raise ValueError("Same route has different official reference traces")
            tasks = {i: episodes[i]["instruction"]["instruction_text"] for i in ids}
            grouped[e["scene_id"]].append((s, tasks, e, demo))
    outputs = {"R": {}, "X": {}}
    for asset, group in grouped.items():
        scene = Path(asset).stem
        src = Path(configs["old"]["data"]["scene_root"]) / asset
        obj = native_data(src.with_suffix(".house"), old[scene], latest[scene])
        (out / (scene + "-house.json")).write_text(json.dumps(obj))
        surface = Surface(configs["old"], asset)
        probes = {}
        for k, c in configs.items():
            graph = GeometryGraph.load(c, scene)
            xyz = graph.xyz[list(graph.links)]
            probes[k] = (cKDTree(xyz), xyz)
        for s, tasks, e, demo in group:
            geo = check_route(e, demo, surface, probes)
            goal = e["goals"][0]["position"]
            near = {i for i, a in obj.items() if math.dist(a["xyz"], goal) < 3}
            for i, text in tasks.items():
                truth = attach["val_unseen" if s == "R" else "rxr_en_val_unseen"][i]
                if (
                    truth["scene"] != scene
                    or geo["connected"] != truth["native_connected"]
                ):
                    raise ValueError("Inconsistent official start/goal")
                hits = landmark_hits(text, near, obj)
                outputs[s][i] = dict(
                    scene=scene,
                    **geo,
                    raw=hits,
                    retained_old=[j for j in hits if j in old[scene]],
                    retained_new=[j for j in hits if j in latest[scene]],
                    matched_names=sorted({obj[j]["name"] for j in hits}),
                    workable=truth["reachable"],
                )
        print(scene, len(group), "routes", len(obj), "instances", flush=True)
    for s, records in outputs.items():
        if len(records) != hist.SIZES[s]:
            raise ValueError("Incomplete split")
        print(
            s,
            len(records),
            Counter(
                (r["connected"], r["gt_bad_stop"], bool(r["gt_breaks"]))
                for r in records.values()
            ),
        )
        (out / (s + "-official.json")).write_text(json.dumps(records, allow_nan=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "audit"])
    for k in ("base", "new", "out"):
        ap.add_argument(k, type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (extract if args.step == "extract" else audit)(args.base, args.new, args.out)
