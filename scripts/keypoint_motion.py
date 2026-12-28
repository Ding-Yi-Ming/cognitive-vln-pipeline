"""Geometry commands shared by the offline map verifier and the training worker."""

import math

import numpy as np


def signed(angle):
    return (angle + 180) % 360 - 180


def instruction(legs, variant):
    steps = []
    for turn, length in legs:
        side = "right" if turn > 0 else "left"
        if not turn:
            phrase = "Continue straight" if steps else "Walk forward"
        elif abs(turn) == 180:
            phrase = "Turn around and walk"
        elif variant:
            phrase = f"Turn {abs(turn)} degrees to the {side} and move forward"
        else:
            phrase = f"Turn {side} about {abs(turn)} degrees and walk"
        steps.append(f"{phrase} {length:.1f} meters.")
    return " ".join(steps + ["Stop there."])


def geometry(graph, nodes, heading, *, max_legs=6):
    """Collapse near-straight runs, check that the rounded words retrace them."""
    xyz = graph.xyz
    if np.ptp(xyz[nodes, 1]) > 0.55:
        return None
    points = [xyz[nodes[0]]]
    for a, b in zip(nodes, nodes[1:]):
        points.extend(graph.edge(a, b).path[1:])
    p = np.array(points)[:, [0, 2]]
    origin = p[0].copy()
    angle = heading
    legs, i = [], 0
    while i < len(p) - 1:
        j = i + 1
        while j + 1 < len(p):
            line = p[j + 1] - p[i]
            width = np.linalg.norm(line)
            if width < .01:
                break
            delta = p[i:j + 2] - p[i]
            along = delta @ line / width
            if (np.min(np.diff(along)) < -.01
                    or np.max(np.linalg.norm(delta - along[:, None] * line / width, axis=1)) > .28):
                break
            j += 1
        d = p[j] - p[i]
        length = round(float(np.linalg.norm(d)), 1)
        if length < .5:
            return None
        target = math.degrees(math.atan2(d[0], -d[1]))
        turn = round(signed(target - angle) / 5) * 5
        angle += turn
        rad = math.radians(angle)
        origin += length * np.array([math.sin(rad), -math.cos(rad)])
        if np.linalg.norm(origin - p[j]) > .6:
            return None
        legs.append([turn, length])
        i = j
    return legs if 1 <= len(legs) <= max_legs else None
