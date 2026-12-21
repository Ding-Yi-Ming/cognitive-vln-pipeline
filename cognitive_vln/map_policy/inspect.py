import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .config import SPLITS, config, directory, parser, read, write


def percentiles(x):
    return (
        dict(zip(("p50", "p95"), np.percentile(x, [50, 95]).tolist())) if len(x) else {}
    )


def inspect(c, jobs):
    out = directory(c)
    report = {}
    for split in SPLITS:
        episodes = {}
        counts, ms, endpoints, spacing, lengths = [], [], [], [], []
        failed, branches = Counter(), Counter()
        stops = valid_stops = valid = mapped = 0
        scenes = [s for s, g in jobs.items() if split in g]
        if not scenes:
            continue
        for s in scenes:
            with np.load(out / (s + ".npz")) as d:
                xyz = d["xyz"][d["rows"]]
                spacing.extend(cKDTree(xyz).query(xyz, k=2)[0][:, 1])
                lengths.extend(d["length"])
            with (out / f"{split}-{s}.pkl").open("rb") as f:
                rows = pickle.load(f)
            if [(i, t) for i, t, _ in rows] != [
                (e["id"], e["text"]) for e in jobs[s][split]
            ]:
                raise ValueError(f"Episode mismatch {s}")
            for eid, _, trace in rows:
                xs = trace["samples"]
                if (
                    not xs[-1]["label"]["stop"]
                    or sum(x["label"]["stop"] for x in xs) != 1
                ):
                    raise ValueError("Missing expert STOP")
                if trace["endpoint"] is not None:
                    endpoints.append(trace["endpoint"])
                episodes[eid] = dict(
                    scene=s,
                    states=len(xs),
                    valid=sum(x["label"]["covered"] for x in xs),
                    endpoint_m=trace["endpoint"],
                    alignment=trace["invalid"],
                    max_replay_error_m=trace["error"],
                    anchor_steps=trace["hits"],
                )
                for x in xs:
                    y = x["label"]
                    ms.append(x["candidate_ms"])
                    counts.append(len(x["rows"]))
                    branches[x["branches"]] += 1
                    mapped += int(
                        x["status"] != "NO_ATTACHMENT" and not trace["invalid"]
                    )
                    if y["stop"]:
                        stops += 1
                        valid_stops += int(y["covered"])
                    else:
                        valid += int(y["covered"])
                    if not y["covered"]:
                        failed[y["reason"]] += 1
        n = len(counts)
        summary = dict(
            episodes=len(episodes),
            buildings=len(scenes),
            states=n,
            mapped=mapped / n,
            matched_routes=sum(not x["alignment"] for x in episodes.values())
            / len(episodes),
            nonstop=n - stops,
            valid_nonstop=valid,
            coverage=valid / max(n - stops, 1),
            stop=stops,
            valid_stop=valid_stops,
            failures=dict(failed),
            excluded=(n - valid_stops - valid) / n,
            candidates=percentiles(counts),
            max_candidates=max(counts),
            branches=dict(branches),
            endpoint_error_m=percentiles(endpoints),
            missing_endpoints=len(episodes) - len(endpoints),
            candidate_ms=percentiles(ms),
            nearest_m=percentiles(spacing),
            edge_m=percentiles(lengths),
            static_bytes=sum(
                (Path(c["data"]["memory_root"]) / (s + ".pt")).stat().st_size
                for s in scenes
            ),
        )
        report[split] = summary
        write(out / f"{split}-episodes.json", episodes)
    write(out / "coverage.json", report)
    return report


if __name__ == "__main__":
    c = config(parser().parse_args().config)
    print(inspect(c, read(directory(c) / "jobs.json")))
