"""Audit the entire English training pool. Keep missing action labels missing."""

import json
import math
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from c8_equal_routes import C8, load_gz, read, save_json

POOL = Path("runs/v3_research/c8-equal-data")
REFERENCES = POOL.parent / "keypoint-anchor-routes.json"
ENGLISH = {"en-US", "en-IN"}
SEED = 173


def jobs(scene):
    with (POOL / "jobs" / (scene + ".pkl")).open("rb") as f:
        return pickle.load(f)


def english_guides(raw):
    english = {}
    for e in raw:
        instr = e["instruction"]
        if instr["language"] not in ENGLISH:
            continue
        eid = "rxr/" + str(e["episode_id"])
        if eid in english or e["info"]["role"] != "guide":
            raise ValueError("Repeated or non-guide RxR record")
        english[eid] = (
            Path(e["scene_id"]).stem,
            e["trajectory_id"],
            instr["language"],
            instr["instruction_text"],
        )
    return english


def rxr_guides(c, seen, unseen):
    from cognitive_vln.map_policy.auxiliary import route_key
    val = read(Path("runs/v3_research/c8-j2-rxr-en/inputs.json"))
    if set(val) != unseen or sum(map(len, val.values())) != 3669:
        raise ValueError("RxR unseen building split mismatch")
    path = Path(c["training"]["auxiliary"]["rxr_root"]) / "train_guide.json.gz"
    raw = load_gz(path)["episodes"]
    guides = english_guides(raw)
    if len(guides) != 19996:
        raise ValueError("Unexpected English training population")
    removed = {
        "rxr/" + str(e["episode_id"])
        for e in raw
        if e["instruction"]["language"] in ENGLISH
        and route_key(
            Path(e["scene_id"]).stem, e["start_position"], e["goals"][0]["position"]
        )
        in seen
    }
    if len(removed) != 9:
        raise ValueError("Unexpected RxR overlap with held-out routes")
    return {k: v for k, v in guides.items() if k not in removed}, removed


def audit(out, *, r2r_only=False):
    """Reconcile ids, scenes, raw text, languages, validation and action coverage."""
    from cognitive_vln.map_policy.auxiliary import route_key
    from cognitive_vln.map_policy.ce_data import corpus

    c = read(C8 / "config.json")
    data = corpus(c)
    train, val = set(data["train"]), set(data["val_unseen"])
    if (train & val or len(val) != 11 or not set(data["val_seen"]) <= train
            or sum(map(len, data["val_seen"].values())) != 778
            or sum(map(len, data["val_unseen"].values())) != 1839):
        raise ValueError("R2R validation split mismatch")
    seen = {
        route_key(s, e["start"], e["goal"])
        for s, eps in data["val_seen"].items()
        for e in eps
    }
    ref = {
        e["id"]: (s, e["trajectory"], "r2r-en", e["text"])
        for s, eps in data["train"].items()
        for e in eps
    }
    roster = read(POOL / "roster.json")
    removed = set()
    if r2r_only:
        for name in ("dense", "online"):
            roster[name] = [row for row in roster[name] if row[0] == "r2r"]
    else:
        guides, removed = rxr_guides(c, seen, val)
        ref.update(guides)
    dense = {i: (src, s) for src, s, i in roster["dense"]}
    live = {i: (src, s) for src, s, i in roster["online"]}
    if (
        len(dense) != len(roster["dense"])
        or not live.items() <= dense.items()
        or not dense.keys() <= ref.keys()
        or train != set(read(POOL / "index.json")["scenes"])
    ):
        raise ValueError("Invalid demonstration roster")
    counts = defaultdict(Counter)
    routes = defaultdict(list)
    probes = defaultdict(list)
    missing = defaultdict(list)
    rng = random.Random(SEED)
    used = set()
    for s in sorted(train):
        for src, e in jobs(s):
            if r2r_only and src == "rxr":
                continue
            i = e["id"]
            scene, route, lang, text = ref[i]
            if (
                i in used
                or scene != s
                or e["scene"] != s
                or e["text"] != text
                or e["trajectory"] != route
                or src != ("rxr" if i.startswith("rxr/") else "r2r")
                or dense.get(i, (src, s)) != (src, s)
                or route_key(s, e["start"], e["goal"]) in seen
            ):
                raise ValueError("Wrong source, split or episode")
            used.add(i)
            routes[src, s, route].append(i)
            counts[lang].update(instructions=1, demonstrations=int(i in dense))
            if i not in dense:
                missing[s].append({"id": i, "text": text})
            if i in live:
                probes[src].append((s, i))
    if used != ref.keys():
        raise ValueError("Incomplete English data coverage")
    result = {
        "languages": counts,
        "held_out_rxr": sorted(removed),
        "train": sorted(train),
        "unseen": sorted(val),
        "group_sizes": Counter(map(len, routes.values())),
        "diagnostic": {src: rng.sample(rows, 256) for src, rows in probes.items()},
    }
    out.mkdir(exist_ok=True, parents=True)
    save_json(out / "missing.json", missing)
    save_json(out / "english.json", result)
    print(
        "English only",
        dict(counts),
        "held",
        len(removed),
        "group sizes",
        result["group_sizes"],
        flush=True,
    )


def tokens(out):
    """Encode only additional English instructions using the identical frozen encoder."""
    from unittest.mock import patch

    from cognitive_vln.map_policy import language

    c = read(C8 / "config.json")
    with patch.object(
        language, "corpus", lambda _: {"train": read(out / "missing.json")}
    ):
        language.cache({**c, "run": str(out)})
    meta = read(out / "data/words/metadata.json")
    original = read(POOL / "data/words/metadata.json")
    if any(meta[k] != original[k] for k in ("repo", "revision", "weights")):
        raise ValueError("Text snapshot mismatch")
    print("Frozen English text", meta["count"] + original["count"])


def measure(dest, folder, cfg):
    """Apply the same Habitat scorer separately to fixed TRAINING diagnostics."""
    from cognitive_vln.map_policy.geometry_graph import Surface
    from cognitive_vln.map_policy.scoring import score

    probes = read(folder / "english.json")["diagnostic"]
    cfg = read(cfg)
    by_scene = defaultdict(dict)
    for src, ids in probes.items():
        for s, i in ids:
            by_scene[s][i] = src
    results = defaultdict(dict)
    with (dest / "paths.jsonl").open() as f:
        rows = defaultdict(list)
        for r in map(json.loads, f):
            rows[r["scene"]].append(r)
    for s, items in rows.items():
        records = {e["id"]: e for _, e in jobs(s)}
        surface = Surface(cfg, next(iter(records.values()))["asset"])
        for r in items:
            i = r["episode"]
            src = by_scene[s].pop(i)
            if len(r["nodes"]) > 118 or r["status"] not in ("STOP", "MOVE_LIMIT"):
                raise ValueError("Unexpected diagnostic path")
            results[src][i] = score(
                surface, records[i], r, cfg["navigation"]["success_m"]
            )
    stats = {}
    for src, entries in results.items():
        n = len(entries)
        if set(entries) != {i for _, i in probes[src]}:
            raise ValueError("Incomplete diagnostic paths")
        stats[src] = {
            "n": n,
            **{
                k: sum(x[k] for x in entries.values()) / n
                for k in ("success", "spl", "ndtw", "entered", "missed")
            },
        }
    save_json(dest / "metrics.json", results)
    save_json(dest / "result.json", stats)
    print("Train probes", stats, flush=True)


# Only runs selected on complete R2R val_unseen have been backtested for this rule.
R2R_STOPPING = dict(min_epochs=3, patience=3, min_gain_pp=0.5)
RXR_MIN_EPOCHS = 8
RXR_PATIENCE = 5


def phase_rank(row, phase):
    from cognitive_vln.map_policy.series import validation_rank

    if phase in {"r2r", "joint"}:
        return validation_rank(row["r2r"])
    if phase != "rxr":
        raise ValueError("Unknown phase")
    scores = row["rxr"]
    n = scores["n"]
    k = scores["counts"]["success"]
    if (
        n != 3669
        or type(k) is not int
        or not 0 <= k <= n
        or not math.isclose(scores["sr"], k / n)
        or not all(0 <= scores[key] <= 1 for key in ("spl", "ndtw"))
    ):
        raise ValueError("Expected complete English RxR unseen evaluation")
    return k, scores["spl"], scores["ndtw"]


def phase_status(rows, phase):
    """Select by the full rank, but measure R2R progress in successful episodes."""
    history = [row for row in rows if row["phase"] == phase]
    if any(row["tag"] != f"{phase}-{i:02d}" for i, row in enumerate(history, 1)):
        raise ValueError("Duplicate or incomplete epoch history")
    if not history:
        return {"epochs": 0, "best": None, "stale": 0, "stop": False}
    ranks = [phase_rank(row, phase) for row in history]
    peak = ranks.index(max(ranks))
    stale = len(history) - 1 - peak
    n = len(history)
    state = dict(epochs=n, best=history[peak]["tag"], rank=ranks[peak], stale=stale)
    if phase == "rxr":
        return dict(state, stop=n >= RXR_MIN_EPOCHS and stale >= RXR_PATIENCE)

    # At epoch 3 compare the best so far with epoch 1. Later compare two
    # running bests so a temporary dip and rebound cannot reset patience.
    through = max(1, n - R2R_STOPPING["patience"])
    previous = max(ranks[:through])[0]
    gain = ranks[peak][0] - previous
    minimum = math.ceil(history[0]["r2r"]["episodes"] * R2R_STOPPING["min_gain_pp"] / 100)
    ready = n >= R2R_STOPPING["min_epochs"]
    # Do not use two supervised epochs to stop a new reward phase after
    # a single measurement. Preserve the global rank and improvement rule.
    if ready and phase == "joint" and history[-1].get("training", {}).get("rl_batches"):
        ready = ready and bool(history[-2].get("training", {}).get("rl_batches"))
    return dict(state, reference_through=history[through - 1]["tag"],
                reference_successes=previous, gain_successes=gain, min_gain_successes=minimum,
                warning=1 < n and not ready and gain < minimum,
                stop=ready and gain < minimum)


def select(rows):
    """Track the actual transfer checkpoint separately from the last RxR pass."""
    for row in rows:
        for src in ("rxr", "r2r"):
            phase_rank(row, src)
    rxr = [r for r in rows if r["phase"] == "rxr"]
    r2r = [r for r in rows if r["phase"] == "r2r"]
    if not rxr or not r2r or rxr + r2r != rows:
        raise ValueError("Expected one RxR phase followed by one R2R phase")
    prior = max(rxr, key=lambda r: phase_rank(r, "rxr"))
    peak = max(r2r, key=lambda r: phase_rank(r, "r2r"))
    last = r2r[-1]
    return {
        "best_r2r": max(rows, key=lambda r: phase_rank(r, "r2r")),
        "rxr_boundary": prior,
        "rxr_last": rxr[-1],
        "r2r_peak": peak,
        "final": last,
        "rxr_change_during_r2r": last["rxr"]["sr"] - prior["rxr"]["sr"],
        "r2r_change_during_r2r": last["r2r"]["success"] - prior["r2r"]["success"],
        "rxr_change_at_r2r_peak": peak["rxr"]["sr"] - prior["rxr"]["sr"],
        "r2r_change_at_r2r_peak": peak["r2r"]["success"] - prior["r2r"]["success"],
    }


if __name__ == "__main__":
    action, path, *extra = sys.argv[1:]
    if action in {"audit", "audit-r2r"}:
        audit(Path(path), r2r_only=action == "audit-r2r")
    elif action == "tokens":
        tokens(Path(path))
    elif action == "measure":
        measure(Path(path), *map(Path, extra))
    else:
        raise ValueError(action)
