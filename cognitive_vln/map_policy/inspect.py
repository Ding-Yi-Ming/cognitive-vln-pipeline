"""Summarize alignment, multi-hop waypoint labels and training-only budget calibration."""

import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from .config import (
    CALIBRATED_EDGES,
    SPLITS,
    action_budget,
    config,
    directory,
    parser,
    read,
    write,
)
from .geometry_graph import GeometryGraph
from .instruction_quality import review_training


def percentiles(x):
    if not len(x):
        return {}
    return dict(
        zip(
            ("min", "p50", "p95", "p99", "max"),
            np.percentile(x, [0, 50, 95, 99, 100]).tolist(),
        )
    )


def inspect(c, jobs):
    out = directory(c)
    report = {}
    for split in SPLITS:
        scenes = [s for s, g in jobs.items() if split in g]
        if not scenes:
            continue
        held = (
            review_training({s: jobs[s][split] for s in scenes})
            if split == "train"
            else {}
        )
        held_states = 0
        episodes = {}
        invalid = Counter()
        repairs = Counter()
        in_transit = 0
        lengths, degrees, steps, counts = [], [], [], []
        stop = move = covered = earlier = multi = 0
        missing = Counter()
        positives = []
        for scene in scenes:
            graph = GeometryGraph.load(c, scene)
            for edges in graph.links.values():
                degrees.append(len(edges))
                lengths.extend(e.length for e in edges.values())
            with (out / f"{split}-{scene}.pkl").open("rb") as f:
                rows = pickle.load(f)
            if [(i, t) for i, t, _ in rows] != [
                (e["id"], e["text"]) for e in jobs[scene][split]
            ]:
                raise ValueError("Episode mismatch")
            checked = set()
            for (eid, _, trace), raw in zip(rows, jobs[scene][split]):
                nodes = trace["nodes"]
                if eid in episodes:
                    raise ValueError("Duplicate episode")
                episodes[eid] = dict(
                    scene=scene,
                    reason=trace["invalid"],
                    start=trace["start"],
                    node_ids=[graph.ids[n] for n in nodes],
                    anchor_steps=trace["indices"],
                    first_stop=trace.get("first_stop"),
                    early_near=trace.get("earlier_near"),
                    length_m=trace.get("length"),
                )
                if trace["invalid"]:
                    invalid[trace["invalid"]] += 1
                    continue
                if eid in held:
                    held_states += len(trace["samples"])
                first = trace["first_stop"]
                if trace["repaired"]:
                    repairs[trace["repaired"]] += 1
                in_transit += len(nodes) - len(trace["samples"])
                times = [x["t"] for x in trace["samples"]]
                if (
                    not (0 < first < len(nodes) == len(trace["events"]))
                    or times != sorted(set(times))
                    or times[0] != 0
                    or times[-1] != len(nodes) - 1
                    or first not in times
                    or len(nodes) - 1 > action_budget(c)
                    or nodes != [row[1] for row in trace["events"]]
                    or first < trace["indices"][-2]
                ):
                    raise ValueError("Invalid terminal phase")
                steps.append(len(nodes) - 1)
                if eid != raw["id"] or trace["start"] != nodes[0]:
                    raise ValueError("Start attachment disagrees with demonstration")
                if id(trace) not in checked:
                    for i, node in enumerate(nodes):
                        if i and node not in graph.links[nodes[i - 1]]:
                            raise ValueError("Non-adjacent history event")
                earlier += trace["earlier_near"]
                multi += int(len(nodes) - first > 1)
                for x in trace["samples"]:
                    i = x["t"]
                    y = x["label"]
                    counts.append(len(x["rows"]))
                    if id(trace) not in checked:
                        options = graph.waypoints(nodes[i])
                        if (
                            x["node"] != nodes[i]
                            or x["start"] != trace["start"]
                            or x["initial_rotation"] != raw["rotation"]
                            or x["rows"] != list(options)
                            or not np.allclose(
                                x["geometry"][:, 7],
                                [w.length for w in options.values()],
                            )
                        ):
                            raise ValueError("Candidate mismatch")
                        if not y["stop"]:
                            destinations = y["destinations"]
                            if not destinations or set(destinations) != {
                                x["rows"][k] for k in y["positive"]
                            }:
                                raise ValueError("Uncertified action")
                            for v, j in destinations.items():
                                if (
                                    j not in times
                                    or j <= i
                                    or options[v].hops != tuple(nodes[i + 1 : j + 1])
                                ):
                                    raise ValueError(
                                        "Policy cannot execute demonstrated movement"
                                    )
                    if y["stop"] != (i >= first):
                        raise ValueError("Invalid STOP target")
                    if y["stop"]:
                        stop += 1
                        if y["positive"]:
                            raise ValueError("Conflicting supervision")
                    else:
                        move += 1
                        pos = y["positive"]
                        if pos != sorted(set(pos)) or any(
                            k < 0 or k >= len(x["rows"]) for k in pos
                        ):
                            raise ValueError("Invalid positive indices")
                        positives.append(len(pos))
                        if pos:
                            covered += 1
                        else:
                            missing[y["reason"]] += 1
                checked.add(id(trace))
        if not stop or not covered or covered + sum(missing.values()) != move:
            raise ValueError("Incomplete supervision")
        report[split] = dict(
            buildings=len(scenes),
            episodes=len(episodes),
            aligned=len(steps),
            failures=dict(invalid),
            realigned=dict(repairs),
            intermediate_events=in_transit,
            route_coverage=len(steps) / len(episodes),
            steps=percentiles(steps),
            multi_stop_episodes=multi,
            move=move,
            covered=covered,
            coverage=covered / move,
            uncovered=dict(missing),
            positives=percentiles(positives),
            multi_positive=sum(n > 1 for n in positives),
            stop=stop,
            stop_fraction=stop / (stop + move),
            earlier_near_continue=earlier,
            degree=percentiles(degrees),
            edge_length_m=percentiles(lengths),
            candidates=percentiles(counts),
            single_candidate=counts.count(1),
            static_bytes=sum(
                (Path(c["data"]["memory_root"]) / (s + ".pt")).stat().st_size
                for s in scenes
            ),
        )
        write(out / f"{split}-episodes.json", episodes)
        if split == "train":
            report[split]["supervised"] = dict(
                routes=len(steps) - len(held), states=stop + move - held_states
            )
            write(out / "train-instruction-review.json", held)
            write(
                out / "budget.json",
                dict(
                    max_train_edges=max(steps),
                    calibrated_train_edges=CALIBRATED_EDGES,
                    recovery_factor=c["navigation"]["recovery_factor"],
                    max_moves=action_budget(c),
                ),
            )
    write(out / "coverage.json", report)
    return report


if __name__ == "__main__":
    c = config(parser().parse_args().config)
    print(inspect(c, read(directory(c) / "jobs.json")))
