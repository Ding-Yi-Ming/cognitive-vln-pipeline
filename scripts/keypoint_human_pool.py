"""Reconcile every R2R and English RxR training ID against the two audited map views."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def partition(info, plan, attachment):
    train = set(info["train"])
    if len(train) != 61 or train.intersection(info["unseen"]):
        raise ValueError("Invalid training buildings")
    demos = {}
    for batch in plan:
        for eid in batch["ids"]:
            if eid in demos:
                raise ValueError("Duplicate demonstration")
            demos[eid] = (batch["scene"], batch["source"])
    held = set(info["held_out_rxr"])
    seen, rejected = set(), []
    counts, missing = Counter(), defaultdict(dict)
    for src in ("r2r", "rxr"):
        for eid, row in attachment[src].items():
            sc = row["scene"]
            if (sc not in train or eid in seen or eid in held or not row["attached"]
                    or eid.startswith("rxr/") != (src == "rxr")):
                raise ValueError("Invalid, held out or duplicate instruction")
            seen.add(eid)
            if not row["native_connected"]:
                if row["reachable"] or eid in demos:
                    raise ValueError("Native connectivity and demonstration disagree")
                rejected.append(eid)
            elif not row["reachable"] or row["stops"] <= 0:
                raise ValueError("Repair graph coverage before training")
            elif eid in demos:
                if demos[eid] != (sc, src):
                    raise ValueError("Shifted scene or dataset")
                counts[src] += 1
            else:
                missing[sc][eid] = src
                counts[src + "_endpoint"] += 1
    if (not demos.keys() <= seen or len(held) != 9 or len(rejected) != 252
            or counts != dict(r2r=10176, rxr=17231, r2r_endpoint=643, rxr_endpoint=2504)):
        raise ValueError(f"Incomplete English training pool {counts}")
    return missing, dict(coverage=counts, used=sum(counts.values()), held_out=sorted(held),
                         disconnected=sorted(rejected))


def confirm_extra_stops(c, sc, eid, stops, expected):
    """Verify positives missed by the attachment audit's Euclidean prefilter."""
    import numpy as np
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
    from rxr_fit_pool import jobs

    task, = [e for _, e in jobs(sc) if e["id"] == eid]
    graph = GeometryGraph.load(c, sc)
    nav = Surface(c, task["asset"])
    goal = task["goal"]
    snap = nav.pf.snap_point(np.asarray(goal, dtype=np.float32))
    extra = [u for u in stops if np.linalg.norm(graph.xyz[u] - snap) > 3.01]
    if (len(stops) - len(extra) != expected
            or any(not nav.distance(graph.xyz[u], goal) < 3. for u in extra)):
        raise ValueError(f"Unexplained label disagreement at {sc}/{eid}")
    return extra


def main(research, out):
    from route_mix_stops import calculate

    complete = research / "diffusion-complete"
    prepared = research / "adapt27/preflight"
    base = Path(read(prepared / "prepared.json")["parent"])
    c = read(complete / "data/config.json")
    info = read(base / "english.json")
    if (c["navigation"]["success_m"] != 3 or c["policy"]["edge_budget"] != 117
            or set(read(complete / "split_manifest.json")["train"]) != set(info["train"])):
        raise ValueError("Changed surface or evaluation settings")
    entries = read(complete / "attachment.json")["entries"]
    missing, report = partition(info, read(prepared / "plan.json"), entries)
    inputs = {src: read(complete / f"data/{name}-episodes.json")
              for src, name in (("r2r", "train"), ("rxr", "rxr_train"))}
    jobs = research / "c8-equal-data/jobs"
    commands, corrected = {}, {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for sc, size, _, _ in pool.map(calculate, [(c, jobs, sc, ids, out) for sc, ids in missing.items()]):
            labels = read(out / f"{sc}.json")
            for eid, stops in labels.items():
                src = missing[sc][eid]
                first = inputs[src][eid]
                diag = entries[src][eid]
                if (first["scene"] != sc or len(stops) < diag["stops"]
                        or (first["start"] in stops) != diag["near"]):
                    raise ValueError(f"Independent physical label disagreement at {sc}/{eid}")
                if len(stops) > diag["stops"]:
                    corrected[eid] = confirm_extra_stops(c, sc, eid, stops, diag["stops"])
                commands[eid] = dict(source=src, scene=sc, node=first["start"], stops=stops)
            print(sc, size, len(commands), flush=True)
    if len(commands) != 3147:
        raise ValueError("Missing additional endpoints")
    report.update(complete=str(complete), prepared=str(prepared), added_stops=corrected,
                  near_start=sum(row["node"] in row["stops"] for row in commands.values()))
    (out / "endpoints.json").write_text(json.dumps(commands))
    (out / "coverage.json").write_text(json.dumps(report, indent=2))
    print(report["coverage"], "valid tasks", report["used"], flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
