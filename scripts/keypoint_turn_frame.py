"""Rotate the initial view for an explicit leading turn. Frozen group 35, diagnostics only."""

import argparse
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import keypoint_case_history as hist
import numpy as np
from scipy.spatial.transform import Rotation

LEAD = re.compile(
    r"^\s*turn (?:to (?:your |the )?)?(left|right)\b"
    r"(?:\s*[,.]\s*(?:(?:and |then )+)?|\s+(?:and |then )+)",
    re.IGNORECASE,
)


def transform(text, rotation, mode):
    m = LEAD.match(text)
    if m is None or not text[m.end() :].strip():
        return None
    if mode == "original":
        return text, rotation
    quarter = (1 if m[1].lower() == "left" else -1) * {
        "turn": 1,
        "inverse": -1,
        "omit": 0,
    }[mode]
    rest = text[m.end() :].strip()
    pose = Rotation.from_quat(rotation) * Rotation.from_euler(
        "y", quarter * 90, degrees=True
    )
    return rest[0].upper() + rest[1:], pose.as_quat().tolist()


def predict(base, directory, checkpoint):
    import keypoint_module_swap as swap
    import torch
    from keypoint_direction_probe import load
    from keypoint_plan import departure

    c, tokenizer, net = load(base, checkpoint)
    info = swap.t.read(base / "english.json")
    info["diagnostic"] = {"r2r": [], "rxr": []}
    texts = {}
    for label, rows in swap.t.raw_inputs(c, info, {}, []):
        if label in ("val_unseen", "rxr_en_val_unseen"):
            texts["R" if label == "val_unseen" else "X"] = {
                (scene, uid): s for scene, uid, s, _ in rows
            }
    records = []
    for split, scenes in swap.rosters(c, info, {}, None):
        if split not in ("R", "X"):
            continue
        for scene, roster in scenes.items():
            swap.t.exit_if_paused(directory)
            starts = [
                s
                for s in roster
                if s.node is not None
                and transform(texts[split][scene, s.eid], s.rotation, "original")
            ]
            if not starts:
                continue
            graph = swap.GeometryGraph.load(c, scene)
            memory = swap.GraphInputs(c, scene).memory(graph, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                native, local = net.map_encoder(memory)
                enc = net.encode(replace(memory, native=native, local=local))
            geom = swap.decision_geometry(memory.index, memory.xyz.device, net.radius)
            for j in range(0, len(starts), 24):
                batch = starts[j : j + 24]
                rows = [
                    {
                        "id": s.eid,
                        "start": s.node,
                        "scene": scene,
                        "split": split,
                        "text": texts[split][scene, s.eid],
                        "rotation": s.rotation,
                        "variants": {},
                    }
                    for s in batch
                ]
                for tag in ("original", "omit", "turn", "inverse"):
                    versions = [transform(r["text"], r["rotation"], tag) for r in rows]
                    tokens = tokenizer(
                        [t for t, q in versions], padding=True, return_tensors="pt"
                    )
                    sizes = (tokens.attention_mask.sum(1) - 2).tolist()
                    if tag == "original" and sizes != [len(s.words) for s in batch]:
                        raise ValueError("Tokenizer changed")
                    part = [
                        replace(s, rotation=q, words=torch.empty(n, 0))
                        for s, (_, q), n in zip(batch, versions, sizes, strict=True)
                    ]
                    x = departure(
                        memory.index, part, "cuda", net.budget, include_words=False
                    )
                    frozen = (*x[:3], tokens.input_ids.cuda(), *x[4:])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        words = net.instruction_words(frozen)
                        part = [
                            replace(s, words=words[i, : sizes[i]])
                            for i, s in enumerate(part)
                        ]
                        state = net(enc, part, frozen=frozen, words=words)
                        state.geometry = geom
                        trials = list(swap.trial(net, state, geom, part, [net.critic]))
                    for r, result in zip(rows, trials, strict=True):
                        r["variants"][tag] = result
                records.extend(rows)
            print(split, scene, len(starts), len(records))
    (directory / "proposals.json").write_text(json.dumps(records, allow_nan=False))


def score(base, directory, reference):
    from keypoint_paths import PointIndex
    from keypoint_swap_score import labels

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    c = hist.read(base / "data/config.json")
    if c["navigation"]["success_m"] != 3 or c["policy"]["edge_budget"] != 117:
        raise ValueError("Scoring settings changed")
    data = hist.read(directory / "proposals.json")
    for split in "RX":
        eps = hist.raw_episodes(split)
        ref = hist.read(reference / f"{split}-scores.json")
        valid = {
            i
            for i, e in eps.items()
            if transform(
                e["instruction"]["instruction_text"], e["start_rotation"], "original"
            )
        }
        seen, results = set(), {}
        last = None
        for r in data:
            if r["split"] != split:
                continue
            uid = r["id"]
            e = eps[uid]
            scene = r["scene"]
            if (
                uid in seen
                or uid not in valid
                or scene != Path(e["scene_id"]).stem
                or e["instruction"]["instruction_text"].split() != r["text"].split()
                or not np.allclose(
                    Rotation.from_quat(r["rotation"]).as_matrix(),
                    Rotation.from_quat(e["start_rotation"]).as_matrix(),
                )
            ):
                raise ValueError("Scene, pose or text mismatch")
            seen.add(uid)
            if last != scene:
                surface = Surface(c, e["scene_id"])
                index = PointIndex(GeometryGraph.load(c, scene))
                last = scene
            row = labels(r, {"goal": e["goals"][0]["position"]}, index, surface, {})
            row["saved"] = ref[uid]["variants"]["original"]
            results[uid] = row
        missing = valid - seen
        if any(ref[i]["attached"] for i in missing):
            raise ValueError("Unexplained missing cases")
        print(split, len(valid), "unattached", len(missing))
        for k in ("saved", "original", "omit", "turn", "inverse"):
            stats = Counter()
            for row in results.values():
                q, b = row[k], row["original"]
                stats.update(
                    hit=q["hit"],
                    available=q["available"],
                    goal=q["goal"],
                    anchor=q["anchor"],
                    changed=int(q["end"] != b["end"]),
                    gain=int(q["hit"] > b["hit"]),
                    loss=int(q["hit"] < b["hit"]),
                )
            print(k, dict(stats))
        (directory / f"{split}.json").write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("predict", "score"))
    for arg in ("base", "directory", "input"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.mode == "predict":
        import torch

        with torch.no_grad():
            predict(args.base, args.directory, args.input)
    else:
        score(args.base, args.directory, args.input)
