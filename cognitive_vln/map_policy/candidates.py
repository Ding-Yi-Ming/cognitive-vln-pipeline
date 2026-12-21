import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class CandidateSet:
    node_rows: list
    xyz: np.ndarray
    geometry: np.ndarray
    paths: list
    branches: int
    status: str
    ms: float


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-6)


def build_candidates(graph, state, observed):
    start = time.perf_counter()
    p = state["position"]
    entries = graph.paths(p, observed.attachments)
    rows = [i for i, _, _ in entries]
    xyz = graph.xyz[rows]
    rot = Rotation.from_quat(state["rotation_xyzw"]).as_matrix()
    rel = (xyz - p) @ rot
    distance = np.linalg.norm(rel, axis=1)
    paths = [path for _, _, path in entries]
    initial = np.array(
        [next((q for q in path if math.dist(q, p) > 0.10), path[-1]) for path in paths]
    ).reshape(-1, 3)
    first = unit((initial - p) @ rot)
    length = [d for _, d, _ in entries]
    visited = [math.log1p(observed.visits[i]) for i in rows]
    features = np.column_stack(
        [rel, distance, unit(rel), length, first, visited]
    ).astype("f")
    # Count separated angular sectors of reachable paths, independent of instruction.
    sectors = set(
        (
            np.rint(np.arctan2(first[:, 0], -first[:, 2]) * 4 / np.pi).astype(int) % 8
        ).tolist()
    )
    status = (
        "OK" if rows else ("NO_CANDIDATE" if observed.attachments else "NO_ATTACHMENT")
    )
    return CandidateSet(
        rows,
        xyz,
        features,
        paths,
        len(sectors),
        status,
        1000 * (time.perf_counter() - start),
    )


class Observed:
    """Update once per physical event, including turns between decisions."""

    def __init__(self, graph):
        self.graph = graph
        self.visits = np.zeros(len(graph.xyz), dtype=int)
        self.counts = np.zeros(len(graph.base), dtype=np.float32)
        self.rooms = []
        self.last = None
        self.last_move = None
        self.attachments = []
        self.events = []

    def observe(self, state):
        p = state["position"]
        rot = Rotation.from_quat(state["rotation_xyzw"]).as_matrix()
        first = self.last is None
        a = state.get("action", "START")
        action = ["START", "move_forward", "turn_left", "turn_right"].index(a)
        diff = np.zeros(3) if first else np.subtract(p, self.last["position"])
        if first or np.any(diff):
            self.attachments = self.graph.attach(p)
        rooms = self.graph.region(self.attachments)
        for r in set(rooms) - set(self.rooms):
            self.counts[r] += 1
        near = self.attachments[0][1] if self.attachments else -1
        if near >= 0 and (first or np.any(diff)):
            self.visits[near] += 1
        turn = 0
        if not first:
            prev = Rotation.from_quat(self.last["rotation_xyzw"]).as_matrix()
            delta = prev.T @ rot
            turn = math.atan2(delta[0, 2], delta[0, 0])
        length = math.dist(diff, [0, 0, 0])
        if length > 0.01:
            self.last_move = diff
        event = np.r_[
            diff @ rot,
            math.sin(turn),
            math.cos(turn),
            np.eye(4)[action],
            state.get("collided", False),
            action == 1 and length < 0.01,
            state.get("reached", False),
            state.get("failed", False),
            rooms != self.rooms,
            np.log1p(self.counts[rooms].sum()),
            len(self.attachments),
            len(self.graph.links[near]),
            self.attachments[0][0] if near >= 0 else 0,
        ]
        self.events.append((event.astype("f"), near))
        self.last = state
        self.rooms = rooms
        return length, turn, bool(event[13])

    def snapshot(self, state):
        cand = build_candidates(self.graph, state, self)
        rotation = Rotation.from_quat(state["rotation_xyzw"]).as_matrix()
        move = self.last_move if self.last_move is not None else -rotation[:, 2]
        return dict(
            t=len(self.events) - 1,
            position=state["position"],
            rotation=state["rotation_xyzw"],
            rooms=self.rooms,
            counts=self.counts.copy(),
            rows=cand.node_rows,
            geometry=cand.geometry,
            candidate_ids=[self.graph.ids[i] for i in cand.node_rows],
            branches=cand.branches,
            status=cand.status,
            candidate_ms=cand.ms,
            continuation=unit(move @ rotation).astype("f"),
        ), cand
