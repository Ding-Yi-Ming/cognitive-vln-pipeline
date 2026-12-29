"""Isolate one explicit left/right turn in real language. Never train on edited instructions."""

import argparse
import csv
import json
import pickle
import re
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import keypoint_case_history as hist
import numpy as np

SIDE = re.compile(r"\b(?:left|right)\b", re.IGNORECASE)
TURN = re.compile(
    r"\b(?:turn(?:ing)?(?:\s+to)?(?:\s+the)?|(?:take|make)\s+(?:a|the))\s+(?:(?:sharp|slight|hard|immediate|quick)\s+)?(left|right)\b",
    re.IGNORECASE,
)


def swap_word(s):
    hits = list(SIDE.finditer(s))
    m = TURN.search(s)
    if (
        len(hits) != 1
        or not m
        or m.span(1) != hits[0].span()
        or re.match(r"\s+(?:side|hand|away|now|there)\b", s[m.end() :], re.IGNORECASE)
    ):
        return None
    return (
        s[: m.start(1)]
        + ("right" if m[1].lower() == "left" else "left")
        + s[m.end(1) :]
    )


def contrast_keys(r):
    # Ignore punctuation and capitalization. Keep every other word untouched.
    words = re.findall(r"[a-z0-9]+", r["text"].lower())
    q = tuple(r["rotation"])
    pose = (tuple(r["start"]), min(q, tuple(-x for x in q)))
    for j, t in enumerate(words):
        if t in ("left", "right"):
            yield pose, tuple(words[:j] + ["*"] + words[j + 1 :]), t


def audit_training(prepared, jobs):
    selected = defaultdict(set)
    for b in hist.read(prepared / "plan.json"):
        selected[b["scene"]].update((b["source"], k) for k in b["ids"])
    counts = defaultdict(Counter)
    global_pairs = defaultdict(set)
    local_pairs = defaultdict(set)
    for scene, keys in selected.items():
        with (jobs / (scene + ".pkl")).open("rb") as f:
            rows = pickle.load(f)
        for src, r in rows:
            k = (src, r["id"])
            if k not in keys:
                continue
            keys.remove(k)
            for pose, words, direction in contrast_keys(r):
                global_pairs[words].add(direction)
                local_pairs[scene, pose, words].add(direction)
            s = r["text"].lower()
            counts[src].update(
                n=1,
                any_lr=int(bool(SIDE.search(s))),
                turns=int(bool(TURN.search(s))),
                multiple=int(len(list(TURN.finditer(s))) > 1),
                meters=int(bool(re.search(r"\bmet(?:er|re)s?\b", s))),
                four_meters=int(bool(re.search(r"\b(?:4|four)\s+met(?:er|re)s?\b", s))),
                steps=int(bool(re.search(r"\bsteps?\b", s))),
            )
        if keys:
            raise ValueError("Missing training ID")
    if {k: v["n"] for k, v in counts.items()} != {"r2r": 10176, "rxr": 17231}:
        raise ValueError("Wrong training roster")
    counts["contrast"] = {
        "any_pose": sum(len(v) == 2 for v in global_pairs.values()),
        "same_pose": sum(len(v) == 2 for v in local_pairs.values()),
    }
    return counts


def infer(base, checkpoint, ref, out):
    import keypoint_module_swap as swap
    import torch
    from keypoint_direction_probe import load
    from keypoint_plan import departure

    c, tokenizer, net = load(base, checkpoint)
    t = swap.t
    info = t.read(base / "english.json")
    info["diagnostic"] = {"r2r": [], "rxr": []}
    texts = {}
    for label, rows in t.raw_inputs(c, info, {}, []):
        if label in ("val_unseen", "rxr_en_val_unseen"):
            texts["R" if label == "val_unseen" else "X"] = {
                (scene, i): s for scene, i, s, _ in rows
            }
    for name, scenes in swap.rosters(c, info, {}, None):
        if name not in ("R", "X"):
            continue
        original = hist.unique(hist.rows(ref / (name + ".jsonl.gz")), lambda r: r["id"])
        result = []
        for scene, starts in scenes.items():
            t.exit_if_paused(out)
            g = swap.GeometryGraph.load(c, scene)
            m = swap.GraphInputs(c, scene).memory(g, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                native, local = net.map_encoder(m)
                enc = net.encode(replace(m, native=native, local=local))
            geom = swap.decision_geometry(m.index, m.xyz.device, net.radius)
            batches = [starts[i : i + 32] for i in range(0, len(starts), 32)]
            batches[:1] = [starts[:1], starts[1:32]]
            for batch in batches:
                part = [s for s in batch if s.node is not None]
                raw = [texts[name][scene, s.eid] for s in part]
                edited = [swap_word(s) or s for s in raw]
                test = [
                    i
                    for i, (a, b) in enumerate(zip(raw, edited, strict=True))
                    if a != b
                ]
                if not test:
                    continue
                here, dist, depth, _, mask, rot = departure(
                    m.index, part, "cuda", net.budget, include_words=False
                )
                ans = [
                    {
                        "scene": scene,
                        "id": part[i].eid,
                        "start": part[i].node,
                        "text": raw[i],
                        "edited": edited[i],
                        "variants": {},
                    }
                    for i in test
                ]
                ids = []
                for tag, commands in (("original", raw), ("changed", edited)):
                    tok = tokenizer(commands, padding=True, return_tensors="pt")
                    if not torch.equal(
                        tok.attention_mask.sum(1) - 2, mask.sum(1).cpu()
                    ):
                        raise ValueError("Token lengths changed")
                    ids.append(tok.input_ids)
                    frozen = (here, dist, depth, tok.input_ids.cuda(), mask, rot)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        words = net.instruction_words(frozen)
                        state = net(enc, part, frozen=frozen, words=words)
                        state.geometry = geom
                        trials = list(swap.trial(net, state, geom, part, [net.critic]))
                        prob = state.destination.float().softmax(1).cpu().numpy()
                    for r, i in zip(ans, test, strict=True):
                        # JSON records use lists for the proposal tuples.
                        trials[i]["plans"] = [list(p) for p in trials[i]["plans"]]
                        if tag == "original":
                            prev = original[r["id"]]
                            old = prev["variants"]["original"]
                            if (
                                prev["scene"] != scene
                                or prev["start"] != r["start"]
                                or any(
                                    old[k] != trials[i][k]
                                    for k in ("plans", "choices", "goal")
                                )
                            ):
                                raise ValueError(
                                    "Historical candidate replay differs: " + r["id"]
                                )
                        r["variants"][tag] = trials[i]
                        r[tag + "_dist"] = prob[i]
                if not torch.equal(
                    (ids[0] != ids[1]).sum(1),
                    torch.tensor([int(i in test) for i in range(len(part))]),
                ):
                    raise ValueError("Expected exactly one token intervention")
                result.extend(ans)
            print(name, scene, len(result), flush=True)
        with (out / (name + ".pkl")).open("wb") as f:
            pickle.dump(result, f)


def score(base, out):
    from keypoint_paths import PointIndex
    from keypoint_swap_score import labels

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    c = hist.read(base / "data/config.json")
    if c["navigation"]["success_m"] != 3 or c["policy"]["edge_budget"] != 117:
        raise ValueError("Protocol changed")
    table = []
    for s in ("R", "X"):
        eps = hist.raw_episodes(s)
        with (out / (s + ".pkl")).open("rb") as f:
            raw = pickle.load(f)
        records = []
        scene = None
        for r in raw:
            e = eps[r["id"]]
            if scene != r["scene"]:
                scene = r["scene"]
                graph = GeometryGraph.load(c, scene)
                surface = Surface(c, e["scene_id"])
                index = PointIndex(graph)
            if (
                Path(e["scene_id"]).stem != scene
                or e["instruction"]["instruction_text"].split() != r["text"].split()
            ):
                raise ValueError("Different validation text or scene")
            goal = e["goals"][0]["position"]
            mask = np.array(
                [
                    np.linalg.norm(graph.xyz[u] - goal) < 3
                    and surface.distance(graph.xyz[u], goal) < 3
                    for u in index.rows
                ]
            )
            res = labels(r, {"goal": goal}, index, surface, {})
            a, b = res["original"], res["changed"]
            plans = [
                t["plans"][t["choices"][0]]
                for t in [r["variants"]["original"], r["variants"]["changed"]]
            ]
            same_goal = (
                r["variants"]["original"]["goal"] == r["variants"]["changed"]["goal"]
            )
            pa, pb = (
                float(r[tag + "_dist"][mask].sum()) for tag in ("original", "changed")
            )
            records.append(
                {
                    "scene": scene,
                    "id": r["id"],
                    "text": r["text"],
                    "edited": r["edited"],
                    "original": pa,
                    "changed": pb,
                    "correct": a["hit"],
                    "after": b["hit"],
                    "before_any": a["available"],
                    "after_any": b["available"],
                    "same_end": a["end"] == b["end"],
                    "possible": bool(mask.any()),
                }
            )
            table.append(
                {
                    "验证集": {"R": "R2R", "X": "RxR-en"}[s],
                    "指令编号": r["id"],
                    "场景": scene,
                    "原指令": hist.spreadsheet(r["text"]),
                    "仅改一个方向词": hist.spreadsheet(r["edited"]),
                    "原目标3米内有地图节点": bool(mask.any()),
                    "原指令成功": a["hit"],
                    "改词后仍达到原目标": b["hit"],
                    "原指令在原目标3米内的概率": pa,
                    "改词后在原目标3米内的概率": pb,
                    "首选目标节点相同": same_goal,
                    "最终选择的关键点序列相同": plans[0][0] == plans[1][0],
                    "最终节点相同": a["end"] == b["end"],
                    "原关键点序列": " ".join(graph.ids[n] for n in plans[0][0]),
                    "改词后关键点序列": " ".join(graph.ids[n] for n in plans[1][0]),
                    "原终点": graph.ids[a["end"]],
                    "改词后终点": graph.ids[b["end"]],
                }
            )
        totals = Counter()
        for r in records:
            totals.update(
                n=1,
                possible=int(r["possible"]),
                correct=r["correct"],
                after=r["after"],
                lost=int(r["correct"] > r["after"]),
                won=int(r["correct"] < r["after"]),
                before_any=r["before_any"],
                after_any=r["after_any"],
                same_end=int(r["same_end"]),
                prob_drop=int(r["original"] > r["changed"]),
            )
        print(s, totals)
        (out / (s + "-impact.json")).write_text(json.dumps(records, allow_nan=False))
    with (out / "direction-pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["audit", "predict", "score"])
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--ref", type=Path)
    args = p.parse_args()
    if args.mode == "audit":
        stats = audit_training(
            args.base / "adapt27/preflight", args.base / "c8-equal-data/jobs"
        )
        print(stats)
        (args.out / "training.json").write_text(json.dumps(stats))
    elif args.mode == "predict":
        import torch

        with torch.no_grad():
            infer(args.base, args.checkpoint, args.ref, args.out)
    else:
        score(args.base, args.out)
