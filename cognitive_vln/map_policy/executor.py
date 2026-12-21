"""Habitat side of the rollout. Only the post-episode scorer can see goals."""

import math
import sys
import time
from multiprocessing.connection import Connection

import numpy as np
from scipy.spatial.distance import cdist

from ..habitat import MOVES, signed_turn
from .candidates import Observed
from .geometry_graph import GeometryGraph
from .replay import simulator


def execute(env, goal, c):
    """Hold the predicted subgoal, replan its NavMesh path after every real step."""
    stalled = 0
    start = len(env.steps)
    status = "LOW_LEVEL_LIMIT"
    for _ in range(c["low_level_step_limit"]):
        p = env.steps[-1]["position"]
        d, path = env.path(p, goal)
        if not path:
            status = "EXECUTION_FAILED"
            break
        if d <= c["target_reach_m"]:
            status = "SUBGOAL_REACHED"
            break
        if len(env.steps) - 1 >= c["episode_action_limit"]:
            status = "ACTION_LIMIT"
            break
        target = next((q for q in path if math.dist(p, q) > 0.05), goal)
        turn = signed_turn(env.forward(), np.subtract(target, p))
        if abs(turn) > MOVES["turn_left"] * 0.5:
            movement = "turn_left" if turn > 0 else "turn_right"
        else:
            movement = "move_forward"
        env.step(movement, unpack=False)
        remaining = env.path(env.steps[-1]["position"], goal)[0]
        if remaining <= c["target_reach_m"]:
            status = "SUBGOAL_REACHED"
            break
        if movement == "move_forward":
            stalled = stalled + 1 if remaining >= d - 0.01 else 0
        if stalled >= c["stalled_steps"]:
            status = "EXECUTION_FAILED"
            break
    events = env.steps[start:]
    if events:
        events[-1].update(
            reached=status == "SUBGOAL_REACHED", failed=status != "SUBGOAL_REACHED"
        )
    return events, status


def ndtw(points, reference, radius):
    # VLN-CE keeps distinct executed positions and Euclidean local DTW costs.
    row = np.full(len(reference) + 1, np.inf)
    row[0] = 0.0
    for distances in cdist(points, reference):
        prev = row
        row = np.full_like(prev, np.inf)
        for i, d in enumerate(distances, 1):
            row[i] = d + min(prev[i], prev[i - 1], row[i - 1])
    return math.exp(-row[-1] / (radius * len(reference)))


def score(env, goal, reference, stopped, radius):
    positions = [env.steps[0]["position"]]
    for item in env.steps[1:]:
        if item["position"] != positions[-1]:
            positions.append(item["position"])
    errors = [env.path(p, goal)[0] for p in positions]
    length = sum(math.dist(a, b) for a, b in zip(positions, positions[1:]))
    success = bool(stopped and errors[-1] < radius)
    alignment = ndtw(positions, reference, radius)
    return dict(
        ne=errors[-1] if math.isfinite(errors[-1]) else None,
        success=success,
        spl=errors[0] / max(errors[0], length, 1e-9) if success else 0.0,
        length=length,
        ndtw=alignment,
        sdtw=alignment * success,
        oracle_success=min(errors) < radius,
        missed_stop=min(errors) < radius and not success,
        early_stop=stopped and not success,
        actions=len(env.steps) - 1,
        collisions=sum(x.get("collided", False) for x in env.steps),
    )


def serve(pipe):
    c, scene, asset = pipe.recv()
    with simulator(c, asset) as env:
        graph = GeometryGraph(c, scene, env)
        permitted = {}
        while True:
            request = pipe.recv()
            if request is None:
                return
            op, payload = request
            if op == "finish":
                pipe.send((env.steps, score(env, *payload, c["executor"]["success_m"])))
                continue
            begin = time.perf_counter()
            if op == "start":
                env.reset(*payload)
                obs = Observed(graph)
                events = env.steps
                status = "START"
            elif op == "move":
                if payload not in permitted:
                    raise ValueError("Non-candidate goal")
                events, status = execute(
                    env, graph.xyz[permitted[payload]], c["executor"]
                )
            else:
                raise ValueError("Unknown command")
            count = len(obs.events)
            for state in events:
                obs.observe(state)
            start = time.perf_counter()
            snap, cand = obs.snapshot(env.steps[-1])
            permitted = dict(zip(snap["candidate_ids"], snap["rows"]))
            snap["t"] = len(events) - 1
            pipe.send((snap, obs.events[count:], status, (start - begin) * 1000))


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as pipe:
        serve(pipe)
