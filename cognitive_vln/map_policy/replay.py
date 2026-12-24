"""Build high-level demonstrations from original CE routes, without low-level replay."""

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .candidates import RouteState
from .config import action_budget, directory, read
from .geometry_graph import GeometryGraph, Surface
from .route_alignment import Aligner, AlignmentError, ordered_match
from .targets import (
    ReferenceRoute,
    certify_movement,
    groups,
    label_waypoints,
    route_targets,
    terminal_start,
)


def check_trace(graph, trace, hits, budget):
    nodes = trace["nodes"]
    if (
        len(nodes) - 1 > budget
        or [j for _, j in trace["events"]] != nodes
        or not trace["samples"]
        or trace["samples"][0]["t"] != 0
        or not trace["samples"][-1]["label"]["stop"]
        or nodes[-1] not in hits
    ):
        raise ValueError("Invalid teacher history or endpoint")
    for x in trace["samples"]:
        t = x["t"]
        label = x["label"]
        if (
            x["node"] != nodes[t]
            or label["stop"] != (t >= trace["first_stop"])
            or bool(label["positive"]) == label["stop"]
            or (label["stop"] and nodes[t] not in hits)
        ):
            raise ValueError("Invalid teacher instruction target")
        paths = graph.waypoints(nodes[t])
        if list(paths) != x["rows"] or x["candidate_ids"] != [
            graph.ids[n] for n in paths
        ]:
            raise ValueError("Teacher candidate mismatch")
        for i in label["positive"]:
            n = x["rows"][i]
            end = label["destinations"][n]
            if end <= t or paths[n].hops != tuple(nodes[t + 1 : end + 1]):
                raise ValueError("Teacher move does not execute on demonstration")


def trace_route(graph, aligner, e, c, *, training):
    trace = {
        "start": None,
        "invalid": "",
        "nodes": [],
        "indices": [],
        "events": [],
        "samples": [],
    }
    try:
        start = aligner.attach(e["start"])
        trace["start"] = start
        nodes, indices, choices, repaired = aligner.demonstration(
            e, start, action_budget(c), c["navigation"]["success_m"]
        )
        distances = [aligner.surface.distance(graph.xyz[i], e["goal"]) for i in nodes]
        first = terminal_start(distances, indices, c["navigation"]["success_m"])
        first = next(
            i for i in range(first, len(nodes)) if choices[i] or i == len(nodes) - 1
        )
        route = ReferenceRoute(graph, nodes)
        # Verify the emitted witness independently of the search's bit masks.
        if not ordered_match(
            route.points, e["locations"], aligner.surface, c["labels"]["corridor_m"]
        ):
            raise ValueError("Executed actions left the ordered reference corridor")
        if training:
            waypoints, steps = route_targets(nodes, route.offsets)
        events = []
        samples = []
        state = RouteState(graph, start, e["rotation"])
        for t, u in enumerate(nodes):
            if t:
                state.advance(u)
            events.append(state.event)
            if not choices[t] and t != len(nodes) - 1:
                continue  # Traversed inside a command, never a policy decision.
            x = state.snapshot(t)
            v = nodes[t + 1] if t + 1 < len(nodes) else None
            x["label"] = label_waypoints(
                state, aligner.surface, route, t, t >= first, c["labels"]
            )
            if t < first:
                certify_movement(
                    x, state.waypoints, choices[t], c["labels"]["lookahead_m"]
                )
            if training:
                x["label"].update(
                    route=waypoints,
                    traversed=[i <= t for i in steps],
                )
            x["label"]["tags"] = groups(graph, state, x, v, c["labels"]["turn_deg"])
            samples.append(x)
        trace.update(
            repaired=repaired,
            nodes=nodes,
            indices=indices,
            events=events,
            samples=samples,
            first_stop=first,
            earlier_near=sum(
                d < c["navigation"]["success_m"] for d in distances[:first]
            ),
            length=state.distance,
        )
    except AlignmentError as error:
        trace["invalid"] = str(error)
    return trace


def dump(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as f:
        pickle.dump(value, f, protocol=5)
    temp.replace(path)


def boundary_tags(c, scene, unseen):
    """Historical validation breakdown only. This lookup never enters the graph or policy."""
    folder = "reference_only/val_unseen" if unseen else "train"
    data = read(Path(c["data"]["map_root"]) / folder / scene / "map.json")
    cells = {
        (r["floor"], x, z): key
        for key, r in data["semantic"].get("regions", {}).items()
        for x, z in r["cells"]
    }
    if not cells:
        return set()
    geo = data["geometry"]
    labels = {}
    for raw in geo["edges"].values():
        a, b = raw["from"], raw["to"]
        if a == b or raw["status"] != "geometry_verified":
            continue
        if (a, b) in labels and labels[a, b][0] <= raw["length_m"]:
            continue
        route = raw["cells"]
        names = {
            cells[geo["nodes"][b if i == len(route) - 1 else a]["floor"], x, z]
            for i, (x, z) in enumerate(route)
        }
        labels[a, b] = (raw["length_m"], len(names) > 1)
    return {edge for edge, (_, crossed) in labels.items() if crossed}


def scene_job(c, scene, groups):
    out = directory(c)
    graph = GeometryGraph.build(c, scene, "val_unseen" in groups)
    dump(out / f"{scene}.graph", graph)
    surface = Surface(c, next(iter(groups.values()))[0]["asset"])
    aligner = Aligner(graph, surface, c["labels"])
    summary = {}
    for split, eps in groups.items():
        tags = (
            boundary_tags(c, scene, split == "val_unseen")
            if split.startswith("val_")
            else set()
        )
        traces = {}
        records = []
        for e in eps:
            trajectory = e["trajectory"]
            if trajectory not in traces:
                traces[trajectory] = (
                    e,
                    trace_route(graph, aligner, e, c, training=split == "train"),
                )
                # Attach subgroup labels after all features, labels and paths have been computed.
                traced = traces[trajectory][1]
                for x in traced["samples"][:-1]:
                    u, v = traced["nodes"][x["t"] : x["t"] + 2]
                    if (graph.ids[u], graph.ids[v]) in tags:
                        x["label"]["tags"].append("cross_region")
            original, trace = traces[trajectory]
            if any(
                original[k] != e[k]
                for k in ("start", "rotation", "goal", "anchors", "locations")
            ):
                raise ValueError("Inconsistent trajectory")
            records.append((e["id"], e["text"], trace))
        dump(out / f"{split}-{scene}.pkl", records)
        summary[split] = (len(records), sum(not t["invalid"] for _, _, t in records))
    return scene, summary


def run(c, jobs):
    with ProcessPoolExecutor(max_workers=c["data"]["workers"]) as pool:
        futures = [pool.submit(scene_job, c, s, g) for s, g in jobs.items()]
        for f in as_completed(futures):
            print("aligned", *f.result(), flush=True)


if __name__ == "__main__":
    cfg = read(Path(sys.argv[1]))
    run(cfg, read(directory(cfg) / "jobs.json"))
