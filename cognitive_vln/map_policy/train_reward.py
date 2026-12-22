"""Score sampled training paths on the navigation mesh, outside the policy process."""

import json
import math
import sys
from pathlib import Path

from .ce_data import episodes
from .config import read
from .geometry_graph import Surface


def outcome(distance, shortest, length, stopped, radius):
    """ETP-R1-style terminal reward, with a separate explicit STOP action."""
    success = stopped and distance < radius
    spl = (
        shortest / max(shortest, length, 1e-8)
        if success and math.isfinite(shortest)
        else 0.0
    )
    # Split the success bonus between task success and precise localization.
    bonus = 0.5 * (success + int(stopped and distance < radius / 2))
    penalty = distance / 6 if math.isfinite(distance) else 10.0
    return [bonus + spl - penalty, int(success), spl]


def score_path(surface, goal, radius, start, final, length, stopped, decisions):
    """Score the actual finish and counterfactual stops at legal decisions only."""
    shortest = surface.distance(start, goal)
    result = outcome(surface.distance(final, goal), shortest, length, stopped, radius)
    labels = [
        outcome(surface.distance(pos, goal), shortest, travelled, True, radius)[1:]
        for pos, travelled in decisions
    ]
    return result, labels


def serve(c):
    # Training labels never go to the sampling network. Reuse a mesh for adjacent batches.
    train = episodes(c, "train")
    roster = {(s, e["id"]): e for s, group in train.items() for e in group}
    previous = None
    for line in sys.stdin:
        scene, requests = json.loads(line)
        if scene != previous:
            surface = Surface(c, train[scene][0]["asset"])
            previous = scene
        results = [
            score_path(
                surface, roster[scene, eid]["goal"], c["navigation"]["success_m"], *args
            )
            for eid, *args in requests
        ]
        print(json.dumps(results, allow_nan=False), flush=True)


if __name__ == "__main__":
    serve(read(Path(sys.argv[1])))
