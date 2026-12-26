"""Join completed experiments by validation episode. No training or model imports."""
import gzip
import json
import os
import select
import sys
from collections import Counter
from pathlib import Path

from keypoint_wait import exit_if_paused


SIZES = {"r2r": 1839, "val_seen": 778, "rxr": 3669}
PAIRS = (
    ("A1", "A2"), ("A2", "A3"), ("A3", "A4"), ("A_buildings", "A2"),
    ("A_one", "A_many"), ("A_many", "A3"),
    ("A3", "B2"), ("A3", "B3"), ("A3", "B4"), ("B3", "B4"), ("B2", "B4"),
    ("control", "goal"), ("control", "route"), ("control", "both"),
    ("goal", "both"), ("route", "both"),
    ("08_best", "09_best"), ("control", "09_best"),
)


def read(path):
    return json.loads(path.read_text())


def await_verified(roots, out=None):
    """Sleep on kernel process-exit notifications, never poll training logs."""
    def check_pause():
        if out is not None:
            exit_if_paused(out)
        for root in roots:
            exit_if_paused(root)

    check_pause()
    handles = {}
    poll = select.poll()
    try:
        for root in roots:
            if (root / "runner.exit").exists():
                continue
            pid = int((root / "runner.pid").read_text())
            try:
                fd = os.pidfd_open(pid)
            except ProcessLookupError:
                if (root / "runner.exit").exists():
                    continue
                raise
            handles[fd] = root
            poll.register(fd, select.POLLIN)
        while handles:
            ready = poll.poll(1000)
            check_pause()
            for fd, _ in ready:
                print("Runner exited", handles.pop(fd), flush=True)
                poll.unregister(fd)
                os.close(fd)
    finally:
        for fd in handles:
            os.close(fd)
    for root in roots:
        for name in ("runner.exit", "verify.exit"):
            if int((root / name).read_text()) != 0:
                raise ValueError(f"Unverified dependency {root / name}")
        if not (root / "summary.json").is_file():
            raise ValueError(f"Missing result for {root}")


def cases(dest, split, rxr_dir=None):
    if split == "rxr":
        return {i: m["success"] for i, m in read((rxr_dir or dest / "rxr-en") / "metrics.json").items()}
    with gzip.open(dest / split / "trajectories.jsonl.gz", "rt") as f:
        return {r["episode"]: r["metrics"]["success"] for r in map(json.loads, f)}


def compare(before, after, cohort):
    if before.keys() != after.keys() or before.keys() != cohort.keys():
        raise ValueError("Cannot compare different instruction sets")
    totals, long, buildings = Counter(), Counter(), Counter()
    for i, old in before.items():
        new = after[i]
        scene, bucket = cohort[i]
        delta = int(new) - int(old)
        change = dict(n=1, before=int(old), after=int(new), gained=int(delta > 0), lost=int(delta < 0))
        totals.update(change)
        if bucket == "long":
            long.update(change)
        buildings[scene] += delta
    return dict(all=totals, long=long, building_deltas=buildings)


def combine(base, joint, ab, intent, diagnostic):
    controls = read(ab / "summary.json")
    trial = read(intent / "summary.json")
    old = read(base / "summary.json")
    current = read(joint / "summary.json")
    if not (trial["control_reproduced"] and current["best_replay_verified"]
            and current["rxr_replay_verified"] and old["best_replay_verified"]):
        raise ValueError("Incomplete replay")
    if not Path(read(intent / "protocol.json")["weights"]["path"]).samefile(joint / "r2r-01/weights.pt"):
        raise ValueError("Planning intervention checkpoint changed")
    cohort = {name: {} for name in SIZES}
    with gzip.open(intent / "control/cases.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            cohort[row["split"]][row["id"]] = row["scene"], row["group"]
    folders = {name: intent / name for name in trial["arms"]}
    for name, item in controls["arms"].items():
        if not item["replay_verified"] or item["final"]["tag"] != "r2r-02":
            raise ValueError("Incomplete fixed-budget arm " + name)
        folders[name] = ab / name / "r2r-02"
    folders["08_best"] = base / old["best_r2r"]["tag"]
    folders["09_best"] = joint / current["best_r2r"]["tag"]
    result = {"aliases": controls["alias"], "frozen_diagnosis_only": read(diagnostic / "summary.json"),
              "comparisons": {}, "exposure": {}, "interventions": {},
              "checkpoints": {k: str(v) for k, v in folders.items()}}
    for name in controls["arms"]:
        result["exposure"][name] = read(folders[name] / "exposure.json")
    for name, arm in trial["arms"].items():
        result["interventions"][name] = arm["paired"]
    for split, n in SIZES.items():
        if len(cohort[split]) != n:
            raise ValueError("Incomplete validation cohort")
        scores = {k: cases(d, split, base / "rxr-en" if k == "08_best" else None)
                  for k, d in folders.items()}
        if scores["control"] != cases(joint / "r2r-01", split):
            raise ValueError("Control differs from 09 epoch one")
        for name, arm in trial["arms"].items():
            if sum(scores[name].values()) != arm[split]["counts"]["success"]:
                raise ValueError("Mismatched planning results")
        for name, arm in controls["arms"].items():
            if sum(scores[name].values()) != arm["final"][split]["counts"]["success"]:
                raise ValueError("Mismatched fixed-budget results")
        result["comparisons"][split] = {
            a + "_to_" + b: compare(scores[a], scores[b], cohort[split]) for a, b in PAIRS}
    return result


def main(out, base, joint, ab, intent, diagnostic):
    roots = (base, joint, ab, intent, diagnostic)
    await_verified(roots, out)
    (out / "dependencies.exit").write_text("0\n")
    result = combine(*roots)
    tmp = out / "summary.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(out / "summary.json")
    (out / "verify.exit").write_text("0\n")
    print("Verified paired results across all completed experiments", flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
