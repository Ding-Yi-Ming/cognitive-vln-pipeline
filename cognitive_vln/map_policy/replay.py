"""Runs in the Habitat Python environment, with no language model or GPU."""

import math
import pickle
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..habitat import MOVES, Habitat
from .candidates import Observed
from .config import directory, read
from .geometry_graph import GeometryGraph
from .route_alignment import Route, check_anchors
from .targets import label_candidates


def simulator(c, asset):
    return Habitat(
        Path(c["data"]["scene_root"]) / asset,
        c["seed"],
        sensors=dict(pose_only=True, allow_sliding=True, load_official_navmesh=True),
    )


def replay(env, e):
    env.reset(e["start"], e["rotation"])
    positions = [env.steps[0]["position"]]
    for action in e["actions"][:-1]:
        env.step(tuple(MOVES)[action - 1], unpack=False)
        if action == 1:
            positions.append(env.steps[-1]["position"])
    assert len(env.steps) == len(e["actions"])
    error = float(np.linalg.norm(np.subtract(positions, e["locations"]), axis=1).max())
    return env.steps, error


def prepare_trace(c, graph, e):
    env = graph.env
    states, error = replay(env, e)
    route = Route(states)
    obs = Observed(graph)
    rooms = []
    examples = []
    moved = turned = 0
    labels = c["labels"]
    # Gather each prefix before any use of its future, even for misaligned traces.
    for t, state in enumerate(states):
        length, angle, changed = obs.observe(state)
        rooms.append(obs.rooms)
        moved += length
        turned += angle
        turn = abs(math.degrees(turned)) >= c["sampling"]["orientation_deg"] - 0.001
        terminal = t == len(states) - 1
        if (
            t == 0
            or terminal
            or changed
            or turn
            or moved >= c["sampling"]["movement_interval_m"] - 1e-4
        ):
            x, cand = obs.snapshot(state)
            examples.append((x, cand, turn, terminal))
            moved = 0
            if turn:
                turned = 0
    hits = check_anchors(env, route.points, e["anchors"], labels["anchor_error_m"])
    reason = (
        "REPLAY_MISMATCH"
        if error > labels["replay_error_m"]
        else ("ANCHOR_ORDER" if hits is None else "")
    )
    for x, cand, turn, terminal in examples:
        label = label_candidates(
            graph, cand, route, x["t"], terminal, rooms, labels, reason
        )
        if not terminal:
            label["tags"].append("turn" if turn else "straight")
        x["label"] = label
    return dict(
        states=states,
        events=obs.events,
        samples=[x for x, *_ in examples],
        error=error,
        hits=hits,
        invalid=reason,
        endpoint=graph.endpoint_error(states[-1]["position"]),
    )


def scene_job(args):
    c, scene, groups = args
    start = time.monotonic()
    asset = next(iter(groups.values()))[0]["asset"]
    result = {}
    with simulator(c, asset) as env:
        graph = GeometryGraph(c, scene, env)
        for split, eps in groups.items():
            traces = {}
            indices = []
            for e in eps:
                key = e["trajectory"]
                if key not in traces:
                    traces[key] = (e, prepare_trace(c, graph, e))
                original, trace = traces[key]
                if any(
                    original[k] != e[k]
                    for k in ("start", "rotation", "actions", "anchors", "locations")
                ):
                    raise ValueError("Inconsistent demonstrations within trajectory")
                indices.append((e["id"], e["text"], trace))
            out = directory(c) / f"{split}-{scene}.pkl"
            temp = out.with_suffix(".tmp")
            with temp.open("wb") as f:
                pickle.dump(indices, f, protocol=5)
            temp.replace(out)
            samples = [
                s
                for _, _, trace in indices
                for s in trace["samples"]
                if not s["label"]["stop"]
            ]
            result[split] = (
                len(indices),
                len(samples),
                sum(s["label"]["covered"] for s in samples),
            )
    return scene, result, round(time.monotonic() - start, 2)


def run(c):
    jobs = read(directory(c) / "jobs.json")
    with get_context("fork").Pool(c["data"]["workers"], maxtasksperchild=6) as pool:
        for x in pool.imap_unordered(scene_job, [(c, s, g) for s, g in jobs.items()]):
            print("replayed", *x, flush=True)


if __name__ == "__main__":
    run(read(Path(sys.argv[1])))
