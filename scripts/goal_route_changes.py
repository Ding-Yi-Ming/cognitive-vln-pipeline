"""Compare completed rollouts by episode ID. Never run a policy or change its score."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_bytes())


def outcomes(root, source):
    if source == "rxr":
        dest = root / "after/rxr-en"
        scores = read(dest / "metrics.json")
        paths = sorted(dest.glob("*.jsonl.gz"))
    else:
        if source == "r2r":
            epoch = re.search(r"[0-9]+$", root.name)
            if not epoch:
                raise ValueError("Missing epoch suffix")
            dest = root / f"epoch-{int(epoch[0]):02}"
        else:
            dest = root / "after/val_seen"
        paths = [dest / "trajectories.jsonl.gz"]
    records = {}
    for path in paths:
        with gzip.open(path) as stream:
            for run in map(json.loads, stream):
                i = run["episode"]
                if i in records:
                    raise ValueError("Repeated validation ID")
                metrics = scores[i] if source == "rxr" else run["metrics"]
                records[i] = dict(scene=run["scene"], end=run["nodes"][-1] if run["nodes"] else None,
                                  steps=len(run.get("departure_plan", [])), ok=metrics["success"],
                                  passed=metrics["missed"], ne=metrics["ne"])
    if source == "rxr" and records.keys() != scores.keys():
        raise ValueError("RxR traces and scores disagree")
    return records


def error(record, room, mapping):
    """Disjoint buckets. Passing a valid stop has priority over final room type."""
    if record["ok"]:
        return "success"
    if record["end"] is None:
        return "no_start"
    if record["passed"]:
        return "passed"
    if not room or not room["target"]:
        return "room_unknown"
    scene = record["scene"]
    if room["sc"] != scene:
        raise ValueError("Wrong building in room diagnostics")
    building = mapping[scene]
    region = building["by_id"][record["end"]]
    target = room["target"]
    if not region:
        return "room_unknown"
    if re.sub(r"_f\d+$", "", region) == re.sub(r"_f\d+$", "", target):
        return "target_room"
    types = building["name"]
    if not types.get(target) or not types.get(region):
        return "room_unknown"
    return "other_same_type" if types[target] == types[region] else "different_type"


def transitions(before, after, rooms, mapping, cohort, prior):
    counts = defaultdict(Counter)
    by_id = {}
    if before.keys() != after.keys() or any(old.keys() != after.keys() for old in prior):
        raise ValueError("Unmatched validation splits")
    for key, row in after.items():
        base = before[key]
        if row["scene"] != base["scene"]:
            raise ValueError("Building changed")
        previous = error(base, rooms.get(key), mapping)
        now = error(row, rooms.get(key), mapping)
        status = ("kept" if base["ok"] else "fixed") if row["ok"] else (
            "lost" if base["ok"] else "both_failed")
        history = [x[key]["ok"] for x in prior] + [base["ok"], row["ok"]]
        by_id[key] = dict(status=status, before=previous, now=now, history=history,
                          scene=row["scene"], end=row["end"], was=base["end"])
        tags = ["all", "scene/" + row["scene"], "previous/" + previous]
        if key in cohort:
            features = cohort[key]
            if features["length"] is not None and features["length"] >= 15:
                tags.append("long_15m")
            if features["lr"]:
                tags.append("left_right")
            if features["stairs"]:
                tags.append("stairs")
            if features["hard"]:
                tags.append("historical_hard")
        for tag in tags:
            counter = counts[tag]
            counter["n"] += 1
            counter[status] += 1
            counter["after/" + now] += 1
            if status == "lost":
                counter["new/" + now] += 1
            if status == "fixed":
                counter["fixed/" + previous] += 1
            if status == "both_failed":
                counter["same_wrong_node"] += int(base["end"] == row["end"])
                counter["different_error_type"] += int(previous != now)
            counter["never_solved"] += int(not any(history))
            counter["new_after_always_correct"] += int(all(history[:-1]) and not history[-1])
        counts["transitions"][previous + "->" + now] += 1
    return dict(counts), by_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--prior", type=Path, nargs="*", default=[])
    parser.add_argument("--rooms", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    args = parser.parse_args()
    mapping = read(args.rooms / "val_unseen.json")
    for building in mapping.values():
        building["by_id"] = dict(zip(building["ids"], building["regions"], strict=True))
    result = dict(history=[p.name for p in args.prior + [args.before, args.after]])
    for name, expected in (("r2r", 1839), ("rxr", 3669), ("seen", 778)):
        rooms = {} if name == "seen" else read(args.rooms / f"{name}-val.json")
        cohort = {} if name == "seen" else read(args.cohort / f"{name}-data.json")
        before, after = outcomes(args.before, name), outcomes(args.after, name)
        if len(after) != expected or (cohort and cohort.keys() != after.keys()):
            raise ValueError("Incomplete split")
        prior = [outcomes(p, name) for p in args.prior]
        counts, ids = transitions(before, after, rooms, mapping, cohort, prior)
        result[name] = dict(counts=counts, examples=ids)
        print(name, "versus", args.before.name, counts["all"])
    dest = args.after / ("changes-from-" + args.before.name + ".json")
    dest.write_text(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
