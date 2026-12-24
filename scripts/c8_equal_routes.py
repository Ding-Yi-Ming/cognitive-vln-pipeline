"""Build training-only, dense demonstrations for C8 with the same rules for R2R and RxR EN.

Run in the C8 snapshot. index and trace use Habitat Python, words uses the
recorded frozen text environment. Evaluation inputs never enter the training pool.
"""

import argparse
import gzip
import json
import math
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

C8 = Path("runs/map_point_policy_joint_c8/data")
NAV2 = Path("runs/static_map_spatial_c9/seed_173/neobert")
SOURCES = ("r2r", "rxr")


def read(p):
    return json.loads(p.read_text())


def save_json(p, value):
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False))
    tmp.replace(p)


def load_gz(p):
    with gzip.open(p, "rt") as stream:
        return json.load(stream)


def rxr_english(folder):
    """Supply the same CE episode fields as R2R, preserving full English instructions."""
    from cognitive_vln.map_policy.ce_data import group_episodes

    raw = load_gz(folder / "train_guide.json.gz")["episodes"]
    records = [e for e in raw if e["instruction"]["language"].startswith("en-")]
    keys = {str(e["episode_id"]) for e in records}
    if (
        not keys
        or len(keys) != len(records)
        or any(e["info"]["role"] != "guide" for e in records)
    ):
        raise ValueError("Invalid RxR guide roster")
    n = len(raw)
    del raw
    truth = load_gz(folder / "train_guide_gt.json.gz")
    if len(truth) != n or not keys <= truth.keys():
        raise ValueError("Incomplete RxR reference paths")
    gt = {k: truth[k] for k in keys}
    del truth
    data = group_episodes(records, gt, "train")
    if gt:
        raise ValueError("Unmatched RxR episode")
    for eps in data.values():
        for e in eps:
            e["id"] = "rxr/" + e["id"]
    return data


def index(out):
    from cognitive_vln.map_policy.auxiliary import route_key
    from cognitive_vln.map_policy.ce_data import corpus
    from cognitive_vln.map_policy.replay import dump

    c = read(C8 / "config.json")
    split = read(NAV2 / "split_manifest.json")
    base = corpus(c)
    held = {
        route_key(s, e["start"], e["goal"])
        for s, eps in base["val_seen"].items()
        for e in eps
    }
    train = set(split["train"])
    if (
        len(train) != 61
        or train != set(base["train"])
        or train.intersection(split["val_unseen"] + split["test"])
    ):
        raise ValueError("Map split conflict")
    sources = {
        "r2r": base["train"],
        "rxr": rxr_english(Path(c["training"]["auxiliary"]["rxr_root"])),
    }
    seen = set()
    (out / "jobs").mkdir(exist_ok=True, parents=True)
    stats = {name: Counter() for name in SOURCES}
    for name, groups in sources.items():
        stats[name]["raw_english"] = sum(map(len, groups.values()))
        stats[name]["outside_training"] = sum(
            len(episodes) for s, episodes in groups.items() if s not in train
        )
    for scene in sorted(train):
        job = []
        asset = base["train"][scene][0]["asset"]
        for name in SOURCES:
            for e in sources[name].get(scene, []):
                if e["scene"] != scene or asset != e["asset"] or e["id"] in seen:
                    raise ValueError("Invalid scene or duplicate episode")
                seen.add(e["id"])
                text = e["text"].split()
                if route_key(scene, e["start"], e["goal"]) in held:
                    stats[name]["held_out_pair"] += 1
                elif not text or "<unk>" in text:
                    stats[name]["invalid_text"] += 1
                elif (
                    len(e["anchors"]) < 2
                    or math.dist(e["start"], e["locations"][0]) > 0.01
                    or math.dist(e["start"], e["anchors"][0]) > 1e-3
                    or math.dist(e["goal"], e["anchors"][-1]) > 1e-3
                    or not math.isclose(
                        sum(v * v for v in e["rotation"]), 1.0, abs_tol=1e-4
                    )
                ):
                    stats[name]["bad_alignment"] += 1
                else:
                    job.append((name, e))
                    stats[name]["indexed"] += 1
        if not job:
            raise ValueError("Empty training building")
        dump(out / "jobs" / (scene + ".pkl"), job)
    for row in stats.values():
        if not row["indexed"] or sum(row.values()) != 2 * row["raw_english"]:
            raise ValueError("Unaccounted training instructions")
    save_json(out / "index.json", {"stats": stats, "scenes": sorted(train)})
    print("index", stats, flush=True)


def check_prefix(graph, trace):
    first = trace["first_stop"]
    rows = trace["samples"][: first + 1]
    if len(rows) != first + 1 or first < 1 or len(trace["events"]) < first + 1:
        raise ValueError("Broken demonstration prefix")
    for t, row in enumerate(rows):
        y = row["label"]
        wp = graph.waypoints(row["node"])
        if (
            row["node"] != trace["nodes"][t]
            or trace["events"][t][1] != row["node"]
            or row["t"] != t
            or row["start"] != trace["start"]
            or row["rows"] != list(wp)
            or [graph.ids[j] for j in wp] != row["candidate_ids"]
            or bool(y["stop"]) != (t == first)
            or (y["stop"] and y["positive"])
            or any(i < 0 or i >= len(wp) for i in y["positive"])
        ):
            raise ValueError("Dense supervision is out of sync with graph execution")
    return rows


def scene_job(args):
    """Share identical routes only when every pose, anchor and reference location agrees."""
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
    from cognitive_vln.map_policy.replay import dump, trace_route
    from cognitive_vln.map_policy.route_alignment import Aligner

    out, scene = args
    c = read(C8 / "config.json")
    with (out / "jobs" / (scene + ".pkl")).open("rb") as f:
        jobs = pickle.load(f)
    graph = GeometryGraph.load(c, scene)
    graph.waypoints = lru_cache(maxsize=1200)(graph.waypoints)
    surface = Surface(c, jobs[0][1]["asset"])
    align = Aligner(graph, surface, c["labels"])
    traces = {}
    rows = []
    goals = {}
    stats = {name: Counter() for name in SOURCES}
    errors = {name: Counter() for name in SOURCES}
    for source, e in jobs:
        key = (
            source,
            str(e["trajectory"]),
            tuple(e["rotation"]),
            tuple(e["start"]),
            tuple(e["goal"]),
            tuple(map(tuple, e["anchors"])),
            tuple(map(tuple, e["locations"])),
        )
        if key not in traces:
            traces[key] = trace_route(graph, align, e, c, training=True)
        tr = traces[key]
        if tr["invalid"]:
            errors[source][tr["invalid"]] += 1
            continue
        if tr["first_stop"] > 117:
            errors[source]["EDGE_BUDGET"] += 1
            continue
        prefix = check_prefix(graph, tr)
        end = prefix[-1]["node"]
        if not surface.distance(graph.xyz[end], e["goal"]) < 3:
            raise ValueError("Bad STOP target")
        d = surface.distance(graph.xyz[tr["start"]], e["goal"])
        if not math.isfinite(d):
            errors[source]["DISCONNECTED_START"] += 1
            continue
        # A continue label can be used for STOP even if no equivalent move exists.
        # Never convert a missing movement target into a STOP label.
        positives = sum(bool(x["label"]["positive"]) for x in prefix[:-1])
        if not positives:
            errors[source]["NO_MOVE_TARGET"] += 1
            continue
        if len(prefix) != len(tr["samples"]):
            tr["samples"] = prefix
            tr["events"] = tr["events"][: len(prefix)]
        eligible = d >= 3 and bool(graph.waypoints(tr["start"]))
        rows.append((source, e["id"], e["text"], tr, eligible))
        goals[e["id"]] = [e["asset"], e["goal"]]
        stats[source].update(
            demos=1,
            steps=len(prefix),
            moves=positives,
            stops=1,
            no_move_label=len(prefix) - 1 - positives,
            online=int(eligible),
            long_text=int(len(e["text"].split()) > 200),
        )
    dump(out / "traces" / (scene + ".pkl"), rows)
    return scene, stats, errors, goals


def trace(out, workers):
    index_data = read(out / "index.json")
    scenes = index_data["scenes"]
    if set(scenes) != set(read(NAV2 / "split_manifest.json")["train"]):
        raise ValueError("Non-training building in jobs")
    (out / "traces").mkdir(exist_ok=True)
    counts = {name: Counter() for name in SOURCES}
    failed = {name: Counter() for name in SOURCES}
    per_scene = {}
    goals = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for scene, stats, errors, scene_goals in executor.map(
            scene_job, [(out, s) for s in scenes]
        ):
            goals[scene] = scene_goals
            per_scene[scene] = {"counts": stats, "excluded": errors}
            for name in SOURCES:
                counts[name].update(stats[name])
                failed[name].update(errors[name])
            print(
                "dense", scene, *(stats[name]["demos"] for name in SOURCES), flush=True
            )
    for name, c in counts.items():
        if (
            not c["online"]
            or c["stops"] != c["demos"]
            or c["steps"] != c["moves"] + c["stops"] + c["no_move_label"]
            or c["demos"] + sum(failed[name].values())
            != index_data["stats"][name]["indexed"]
        ):
            raise ValueError("Incomplete route accounting")
    save_json(
        out / "coverage.json",
        {"counts": counts, "excluded": failed, "scenes": per_scene},
    )
    save_json(out / "training_goals.json", goals)
    print("coverage", counts, flush=True)


def words(out):
    """Reuse matching frozen token rows verbatim. Encode newly admitted text only."""
    from unittest.mock import patch

    import torch

    from cognitive_vln.map_policy import language
    from cognitive_vln.static_map.common import file_info, save

    c = read(C8 / "config.json")
    base = C8 / "words"
    aux = C8 / "auxiliary/words"
    meta = read(base / "metadata.json")
    alternate = read(aux / "metadata.json")
    if any(meta[k] != alternate[k] for k in ("repo", "revision", "weights")) or meta[
        "weights"
    ] != file_info(Path(c["data"]["text_root"]) / "model.safetensors"):
        raise ValueError("Frozen text encoder version mismatch")
    coverage = read(out / "coverage.json")
    dest = out / "data/words"
    dest.mkdir(parents=True, exist_ok=True)

    def cached(s):
        old = {}
        for f in (base / f"train-{s}.pt", aux / f"rxr-{s}.pt"):
            if f.exists():
                old.update(
                    torch.load(f, map_location="cpu", mmap=True, weights_only=True)
                )
        return old

    groups = {}
    missing = {}
    for s in coverage["scenes"]:
        with (out / "traces" / (s + ".pkl")).open("rb") as f:
            groups[s] = {eid: text for _, eid, text, _, _ in pickle.load(f)}
        old = cached(s)
        needed = [
            {"id": eid, "text": t}
            for eid, t in groups[s].items()
            if eid not in old or old[eid][0] != t
        ]
        if needed:
            missing[s] = needed
    new = out / "new-text"
    if missing:
        # Only the iterator changes. Preserve the original no-truncation tokenizer and masks.
        with patch.object(language, "corpus", lambda _: {"train": missing}):
            language.cache({**c, "run": str(new)})
        fresh = read(new / "data/words/metadata.json")
        if any(meta[k] != fresh[k] for k in ("repo", "revision", "weights")):
            raise ValueError("New tokens did not use the recorded text snapshot")

    lengths = Counter()
    for s, entries in groups.items():
        old = cached(s)
        if s in missing:
            added = torch.load(
                new / "data/words" / f"train-{s}.pt",
                weights_only=True,
                map_location="cpu",
            )
            if set(added) != {x["id"] for x in missing[s]}:
                raise ValueError("Missing new instructions")
            old.update(added)
        rows = {}
        for eid, text in entries.items():
            original, x = old[eid]
            if (
                x.requires_grad
                or text != original
                or x.shape[1] != 768
                or not len(x)
                or not torch.isfinite(x).all()
            ):
                raise ValueError("Frozen token mismatch")
            rows[eid] = (text, x.clone())
            lengths["count"] += 1
            lengths["max_tokens"] = max(lengths["max_tokens"], len(x))
        save(dest / f"train-{s}.pt", rows)
    if lengths["count"] != sum(v["demos"] for v in coverage["counts"].values()):
        raise ValueError("Incomplete frozen token coverage")
    lengths["newly_encoded"] = sum(map(len, missing.values()))
    save_json(dest / "metadata.json", {**meta, **lengths})
    print("verified frozen text", lengths, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("index", "trace", "words"))
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--scene")
    args = p.parse_args()
    if not args.out.is_absolute():
        p.error("Use an absolute output path")
    if args.mode == "index":
        index(args.out)
    elif args.mode == "words":
        words(args.out)
    elif args.scene:
        if args.scene not in read(args.out / "index.json")["scenes"]:
            p.error("Unknown training scene")
        (args.out / "traces").mkdir(exist_ok=True)
        print(scene_job((args.out, args.scene))[:3])
    else:
        trace(args.out, args.workers)
