"""Counterfactual coordinate systems on the same real, English landmark mentions.

Both the reference trace and an object picked by proximity to that trace are
privileged here. A separate test uses only group 35's own proposed routes.
"""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import keypoint_case_history as hist
import numpy as np
from keypoint_scene_audit import GT
from scipy.spatial.transform import Rotation

# Prefer exact names. A few English noun aliases are explicit to make extraction
# inspectable. Omit structural surfaces which are not localized instances.
EXCLUDE = {
    "wall",
    "ceiling",
    "floor",
    "room",
    "unknown",
    "other",
    "objects",
    "object",
    "void",
    "unlabeled",
    "person",
    "misc",
    "stairs",
    "staircase",
}
ALIASES = {
    "sofa": ("couch", "couches"),
    "television": ("tv",),
    "refrigerator": ("fridge",),
    "bookshelf": ("bookshelves",),
    "shelf": ("shelves",),
    "plant": ("potted plant",),
}


def vocabulary(table):
    terms = defaultdict(set)
    for entries in table.values():
        for kind, _, desc in entries.values():
            name = re.search(r"(?m)^Name: (.+)\.$", desc, re.IGNORECASE)
            if kind != 1 or not name:
                continue
            noun = name[1].lower().strip()
            if noun in EXCLUDE or len(noun) < 3:
                continue
            # Coarse nouns like "chair" can refer to "dining chair", too.
            for word in {noun, noun.split()[-1]}:
                if word in EXCLUDE or len(word) < 3:
                    continue
                for alias in (word, word + "s", *ALIASES.get(word, ())):
                    terms[alias].add(noun)
    return terms


def vocabulary_regex(terms):
    nouns = "|".join(map(re.escape, sorted(terms, key=lambda s: (-len(s), s))))
    return re.compile(
        r"\b(" + nouns + r")\s+(?:on|to)\s+your\s+(left|right)\b", re.IGNORECASE
    )


def instances(table):
    result = defaultdict(list)
    for key, (kind, xyz, description) in table.items():
        m = re.search(r"(?m)^Name: (.+)\.$", description, re.IGNORECASE)
        if m and kind == 1:
            result[m[1].lower().strip()].append((key, xyz))
    return result


def lateral(vector, forward):
    """Habitat, x,z. A rightward turn from -z points toward +x."""
    return float(forward[0] * vector[1] - forward[1] * vector[0])


def measure(path, initial, objects, progress=0.5):
    """Match without knowing the direction word. Use ±1 m of travel for heading."""
    if not objects or len(path) < 2:
        return None
    points = np.asarray(path, float)
    xy = points[:, [0, 2]]
    lengths = np.r_[0.0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
    if lengths[-1] < 1e-4:
        return None
    # Resample the actual walk, preserving bends and ignoring turns in place.
    arc = np.linspace(0, lengths[-1], int(np.ceil(lengths[-1] / 0.1)) + 1)
    trace = np.stack([np.interp(arc, lengths, v) for v in points.T], axis=1)
    ids, positions = zip(*objects)
    offsets = np.asarray(positions)[:, None] - trace
    ranges = np.linalg.norm(offsets[..., [0, 2]], axis=-1)
    ranges[np.abs(offsets[..., 1]) > 2.0] = np.inf
    which, j = np.unravel_index(ranges.argmin(), ranges.shape)
    if ranges[which, j] > 3.0:
        return None
    xz = trace[:, [0, 2]]
    loc = xz[j]
    delta = offsets[which, j, [0, 2]]
    forward = xz[min(j + 10, len(arc) - 1)] - xz[max(j - 10, 0)]
    if np.linalg.norm(forward) < 0.2:
        return None
    forward /= np.linalg.norm(forward)
    closest = ranges.argmin(1)
    distances = ranges.min(1)
    pool = distances <= 3.0
    center = np.asarray(positions)[pool][:, [0, 2]].mean(0)

    def align(fraction):
        # Treat text position as a weak cue. Keep the same physical foot
        # for each instance. Swapping the sentence ends is a negative control.
        phase = arc[closest] - fraction * arc[-1]
        cost = distances**2 + (0.5 * phase) ** 2
        slot = np.where(pool, cost, np.inf).argmin()
        k = closest[slot]
        heading = xz[min(k + 10, len(arc) - 1)] - xz[max(k - 10, 0)]
        if np.linalg.norm(heading) < 0.2:
            return lateral(delta, forward)
        return lateral(offsets[slot, k, [0, 2]], heading / np.linalg.norm(heading))

    return {
        "instance": ids[which],
        "n": int(pool.sum()),
        "meters": float(ranges[which, j]),
        "fraction": float(arc[j] / arc[-1]),
        "yaw_cos": float(forward @ initial),
        "start": lateral(delta + loc - xz[0], initial),
        "moving": lateral(delta, initial),
        "pooled": lateral(center - loc, forward),
        "ordered": align(progress),
        "backward": align(1.0 - progress),
        "tangent": lateral(delta, forward),
    }


def mentions(text, pattern, vocab, items):
    for m in pattern.finditer(text):
        keys = sorted(vocab[m[1].lower()])
        objects = [pair for k in keys for pair in items.get(k, ())]
        progress = (m.start() + m.end()) / (2 * len(text))
        yield m[0], (1 if m[2].lower() == "right" else -1), objects, progress


def reference(table, pattern, vocab, split, episodes, gt):
    indexed = {scene: instances(items) for scene, items in table.items()}
    hits, rows = 0, []
    for uid, e in episodes.items():
        scene = Path(e["scene_id"]).stem
        text = e["instruction"]["instruction_text"]
        for phrase, sign, candidates, progress in mentions(
            text, pattern, vocab, indexed[scene]
        ):
            hits += 1
            path = gt[uid]["locations"]
            if path[0] != e["start_position"] or gt[uid]["actions"][-1] != 0:
                raise ValueError("Mismatched reference demonstration")
            initial = Rotation.from_quat(e["start_rotation"]).apply([0.0, 0.0, -1.0])[
                [0, 2]
            ]
            record = measure(path, initial, candidates, progress)
            if record:
                rows.append(
                    dict(
                        id=uid,
                        split=split,
                        scene=scene,
                        route=e["trajectory_id"],
                        phrase=phrase,
                        sign=sign,
                        **record,
                    )
                )
    return hits, rows


def report(rows):
    result = {
        "total": len(rows),
        "instructions": len({r["id"] for r in rows}),
        "routes": len({(r["scene"], r["route"]) for r in rows}),
        "right": sum(r["sign"] == 1 for r in rows),
    }
    for key in ("start", "moving", "pooled", "tangent", "ordered", "backward"):
        result[key] = sum(r[key] * r["sign"] > 0 for r in rows)
    for a in ("start", "moving", "pooled"):
        result[a + "_gain"] = sum(
            r["sign"] * r[a] <= 0 < r["sign"] * r["tangent"] for r in rows
        )
        result[a + "_loss"] = sum(
            r["sign"] * r[a] > 0 >= r["sign"] * r["tangent"] for r in rows
        )
    return result


def rank(routes, initial, query, baseline):
    """Choose by side evidence alone on the model's proposals. Ties keep the model."""
    names = (
        "start",
        "moving",
        "pooled",
        "tangent",
        "ordered",
        "backward",
        "presence",
        "reversed",
    )
    scores = {k: [] for k in names}
    for path in routes:
        if path is None:
            for key in names:
                scores[key].append(None)
            continue
        row = dict.fromkeys(names, 0)
        for _, sign, objects, progress in query:
            values = measure(path, initial, objects, progress)
            if not values:
                continue
            row["presence"] += 1
            for key in ("start", "moving", "pooled", "tangent", "ordered", "backward"):
                row[key] += int(np.sign(sign * values[key]))
        row["reversed"] = -row["tangent"]
        for key in names:
            scores[key].append(row[key])
    choices = {"original": baseline}
    for key, values in scores.items():
        eligible = [i for i, score in enumerate(values) if score is not None]
        if not eligible or baseline not in eligible:
            choices[key] = baseline
        else:
            best = max(values[i] for i in eligible)
            # Conservative override: only replace a contradiction with a match.
            choices[key] = (
                values.index(best) if values[baseline] < 0 < best else baseline
            )
    return scores, choices


def candidates(base, source, split, vocab, pattern, maps, episodes):
    from keypoint_candidate_sweep import replay
    from keypoint_paths import PointIndex

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    cfg = hist.read(base / "data/config.json")
    if cfg["navigation"]["success_m"] != 3 or cfg["policy"]["edge_budget"] != 117:
        raise ValueError("Unexpected navigation settings")
    reference = hist.read(source / "verdict35" / f"{split}-scores.json")
    observations = []
    last = None
    seen = set()
    with gzip.open(source / "fixed-map35" / f"{split}.jsonl.gz", "rt") as f:
        for line in f:
            raw = json.loads(line)
            scene, uid = raw["scene"], raw["id"]
            e = episodes[uid]
            text = e["instruction"]["instruction_text"]
            if uid in seen or Path(e["scene_id"]).stem != scene:
                raise ValueError("Wrong scene or duplicated row")
            seen.add(uid)
            if not pattern.search(text):
                continue
            if last != scene:
                last = scene
                graph = GeometryGraph.load(cfg, scene)
                surface = Surface(cfg, e["scene_id"])
                index = PointIndex(graph)
                items = {k: instances(m[scene]) for k, m in maps.items()}
            original = raw["variants"]["original"]
            chosen = original["choices"][0]
            plans = original["plans"]
            initial = Rotation.from_quat(e["start_rotation"]).apply([0.0, 0.0, -1.0])[
                [0, 2]
            ]
            routes = []
            for plan, full, end in plans:
                walk = replay(index, raw["start"], plan, full)
                if walk["nodes"][-1] != graph.ids[end]:
                    raise ValueError("Endpoint changed on replay")
                routes.append(walk["path"] if full else None)
            # No ground-truth goal or demonstration is used in this computation.
            ranks = {
                k: rank(
                    routes, initial, list(mentions(text, pattern, vocab, value)), chosen
                )
                for k, value in items.items()
            }
            goal = e["goals"][0]["position"]
            ok = [
                bool(full and surface.distance(graph.xyz[n], goal) < 3)
                for _, full, n in plans
            ]
            check = reference[uid]["variants"]["original"]
            if (ok[chosen], sum(ok), plans[chosen][-1]) != (
                check["hit"],
                check["votes"],
                check["end"],
            ):
                raise ValueError("Mismatched baseline votes or decision " + uid)
            observations.append(
                {
                    "scene": scene,
                    "id": uid,
                    "route": e["trajectory_id"],
                    "correct": ok,
                    "ranks": ranks,
                    "selected": chosen,
                }
            )
    return observations


def evidence(rows, version):
    """One vote per instruction with both a valid hit and a valid miss. Ties get half."""
    scores = defaultdict(list)
    changes = defaultdict(lambda: [0, 0])
    for row in rows:
        outcome = row["correct"]
        baseline = outcome[row["selected"]]
        ranking, choices = row["ranks"][version]
        for k, idx in choices.items():
            changes[k][0] += int(outcome[idx] and not baseline)
            changes[k][1] += int(baseline and not outcome[idx])
        for k, values in ranking.items():
            good = [s for s, ok in zip(values, outcome) if s is not None and ok]
            bad = [s for s, ok in zip(values, outcome) if s is not None and not ok]
            if good and bad:
                scores[k].append(
                    np.mean([0.5 + 0.5 * np.sign(x - y) for x in good for y in bad])
                )
    return {
        "total": len(rows),
        "available": sum(any(r["correct"]) for r in rows),
        "original": sum(r["correct"][r["selected"]] for r in rows),
        "mixed": len(scores["tangent"]),
        "pairs": {k: round(float(np.mean(v)), 4) for k, v in scores.items() if v},
        "changes": dict(changes),
    }


def main():
    parser = argparse.ArgumentParser()
    for arg in ("base", "directory", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--candidates", action="store_true")
    args = parser.parse_args()
    maps = {
        k: hist.read(args.directory / "native35" / f"source-{k}.json")
        for k in ("old", "new")
    }
    vocab = vocabulary(maps["new"])
    for word, names in vocabulary(maps["old"]).items():
        vocab[word].update(names)
    pattern = vocabulary_regex(vocab)
    for split in "RX":
        episodes = hist.raw_episodes(split)
        if args.candidates:
            rows = candidates(
                args.base, args.directory, split, vocab, pattern, maps, episodes
            )
            for version in maps:
                print(split, version, evidence(rows, version))
            (args.out / f"{split}-options.json").write_text(
                json.dumps(rows, allow_nan=False)
            )
            continue
        gt = hist.read(GT[split])
        for version, table in maps.items():
            hits, rows = reference(table, pattern, vocab, split, episodes, gt)
            print(split, version, hits, report(rows))
            print("multiple", report([r for r in rows if r["n"] > 1]))
            output = args.out / f"{split}-{version}.json"
            output.write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
