"""Build high-level demonstrations from original CE routes, without low-level replay."""

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .candidates import RouteState
from .config import directory, read
from .geometry_graph import GeometryGraph, Surface
from .route_alignment import Aligner, AlignmentError
from .targets import (
    ReferenceRoute,
    groups,
    label_waypoints,
    relative_progress,
    route_targets,
    terminal_start,
)


def trace_route(graph, aligner, e, c, *, training):
    trace = dict(start=None, invalid="", nodes=[], indices=[], events=[], samples=[])
    try:
        start = aligner.attach(e["start"])
        trace["start"] = start
        nodes, indices = aligner.route(e, start)
        distances = [aligner.surface.distance(graph.xyz[i], e["goal"]) for i in nodes]
        first = terminal_start(distances, indices, c["navigation"]["success_m"])
        progress = relative_progress(distances) if training else None
        route = ReferenceRoute(graph, nodes)
        if training:
            waypoints, steps = route_targets(nodes, route.offsets)
        events = []
        samples = []
        state = RouteState(graph, start, e["rotation"])
        for t, u in enumerate(nodes):
            if t:
                state.advance(u)
            events.append(state.event)
            x = state.snapshot(t)
            v = nodes[t + 1] if t + 1 < len(nodes) else None
            x["label"] = label_waypoints(
                state, aligner.surface, route, t, t >= first, c["labels"]
            )
            if training:
                x["label"].update(
                    progress=progress[t],
                    route=waypoints,
                    traversed=[i <= t for i in steps],
                )
            x["label"]["tags"] = groups(graph, state, x, v, c["labels"]["turn_deg"])
            samples.append(x)
        trace.update(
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


def scene_job(c, scene, groups):
    out = directory(c)
    if set(groups) == {"envdrop"}:
        graph = GeometryGraph.load(c, scene)
    else:
        graph = GeometryGraph.build(c, scene, "val_unseen" in groups)
        dump(out / f"{scene}.graph", graph)
    surface = Surface(c, next(iter(groups.values()))[0]["asset"])
    aligner = Aligner(graph, surface, c["labels"])
    summary = {}
    for split, eps in groups.items():
        traces = {}
        records = []
        for e in eps:
            trajectory = e["trajectory"]
            if trajectory not in traces:
                traces[trajectory] = (
                    e,
                    trace_route(
                        graph, aligner, e, c, training=split in {"train", "envdrop"}
                    ),
                )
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
