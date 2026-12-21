"""Training-only mixed expert and student trajectories on the directed map."""

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .candidates import RouteState
from .config import directory, read
from .dataset import Segment, collate
from .geometry_graph import GeometryGraph


def distances_to_goals(graph, goals):
    """One reversed shortest-path search per distinct training endpoint."""
    edges = [
        (v, u, e.length) for u, links in graph.links.items() for v, e in links.items()
    ]
    v, u, length = zip(*edges)
    size = len(graph.ids)
    reverse = csr_matrix((length, (v, u)), shape=(size, size))
    nodes = sorted(set(goals))
    rows = dijkstra(reverse, directed=True, indices=nodes)
    return dict(zip(nodes, rows, strict=True))


def correction(state, distances, settings):
    """Prefer progress on a low-detour route at the demonstration step scale."""
    remaining = distances[state.node]
    if not math.isfinite(remaining):
        return None
    if remaining < settings["stop_m"]:
        return dict(stop=True, positive=[])
    options = [
        (i, path.length + distances[v], abs(path.length - settings["step_m"]))
        for i, (v, path) in enumerate(state.waypoints.items())
        if distances[v] < remaining - 1e-4
    ]
    if not options:
        return None
    best = min(total for _, total, _ in options)
    near = [
        (i, gap) for i, total, gap in options if total <= best + settings["detour_m"]
    ]
    tolerance = max(settings["step_tolerance_m"], min(gap for _, gap in near))
    return dict(stop=False, positive=[i for i, gap in near if gap <= tolerance])


@dataclass
class Example:
    eid: str
    words: torch.Tensor
    reference: list


@dataclass
class Lane:
    example: Example
    state: RouteState
    distances: np.ndarray
    events: list
    pending: list
    snapshots: list = field(default_factory=list)
    on_prefix: bool = True

    def advance(self, v):
        self.pending = []
        for node in self.state.waypoints[v].hops:
            t = len(self.events)
            ref = self.example.reference
            self.on_prefix = self.on_prefix and t < len(ref) and node == ref[t]["node"]
            self.pending.append(self.state.advance(node))
            self.events.append(self.state.event)

    def label(self, sample, settings):
        if self.on_prefix:
            expected = self.example.reference[len(self.events) - 1]
            if sample["rows"] != expected["rows"] or sample["node"] != expected["node"]:
                raise ValueError("Reference candidate order changed")
            label = expected["label"]
            return dict(stop=label["stop"], positive=label["positive"])
        return correction(self.state, self.distances, settings)


@torch.no_grad()
def collect(
    net, memory, graph, examples, distances, settings, ratio, limit, rng, stats
):
    """Feed the GRU just the new edges. Store the full executed prefix for training."""
    lanes = []
    for ex in examples:
        start = ex.reference[0]
        state = RouteState(graph, start["node"], start["rotation"])
        cost = distances[ex.reference[-1]["node"]]
        lanes.append(Lane(ex, state, cost, [state.event], [state.event]))
    active = lanes.copy()
    previous = None
    for _ in range(settings["decisions"]):
        if not active:
            break
        segments = [
            Segment(
                memory.scene,
                e.example.eid,
                e.example.words,
                e.pending,
                [e.state.snapshot(len(e.pending) - 1)],
            )
            for e in active
        ]
        x = collate(segments).to(memory.xyz.device).inputs
        output = net(memory, x, previous=previous)
        # Separate Bernoulli STOP and categorical movement, with no padded actions.
        moves = output.move_logits.float().cpu().numpy()
        stop = output.stop_logit.float().sigmoid().cpu().tolist()
        keep = []
        for i, (e, seg) in enumerate(zip(active, segments, strict=True)):
            sample = seg.samples[0]
            label = e.label(sample, settings)
            if label is None:
                stats["no_correction"] += 1
                continue
            sample.update(t=len(e.events) - 1, label=label)
            e.snapshots.append(sample)
            stats["states"] += 1
            stats["stop"] += int(label["stop"])
            stats["covered"] += int(bool(label["positive"]))
            if not e.on_prefix:
                stats["off_prefix"] += 1
                stats["correction_moves"] += int(bool(label["positive"]))
                stats["correction_stops"] += int(label["stop"])
            rows = sample["rows"]
            if (
                not rows
                or len(e.events) - 1 >= limit
                or len(e.snapshots) == settings["decisions"]
            ):
                continue
            if rng.random() < ratio and (label["stop"] or label["positive"]):
                stats["expert_actions"] += 1
                if label["stop"]:
                    continue
                choice = rng.choice(label["positive"])
            else:
                stats["student_actions"] += 1
                if rng.random() < stop[i]:
                    stats["premature_stops"] += int(not label["stop"])
                    continue
                scores = moves[i, : len(rows)]
                weights = np.exp(scores - scores.max())
                choice = rng.choices(range(len(rows)), weights=weights.tolist())[0]
            v = rows[choice]
            if len(e.events) - 1 + len(e.state.waypoints[v].hops) > limit:
                continue
            e.advance(v)
            keep.append(i)
        previous = output.history_state[:, keep, :].contiguous() if keep else None
        active = [active[i] for i in keep]
    for e in lanes:
        # An unreachable state may end a rollout just after the last labelled step.
        end = e.snapshots[-1]["t"] + 1
        yield Segment(
            memory.scene, e.example.eid, e.example.words, e.events[:end], e.snapshots
        )


class Recovery:
    """Rotate paraphrases so a training path contributes one rollout per epoch."""

    def __init__(self, dataset):
        if dataset.split != "train":
            raise ValueError("Recovery is restricted to the training split")
        self.data = dataset
        self.c = dataset.c
        self.settings = self.c["training"]["recovery"]
        self.limit = read(directory(self.c) / "budget.json")["max_moves"]
        self.examples = {}
        for scene, segments in dataset.segments.items():
            by_id = {}
            for s in segments:
                if s.eid not in by_id:
                    by_id[s.eid] = Example(s.eid, s.words, [])
                by_id[s.eid].reference.extend(s.samples)
            by_path = defaultdict(list)
            for ex in by_id.values():
                if not all(t == x["t"] for t, x in enumerate(ex.reference)):
                    raise ValueError("Incomplete training prefix")
                # The replay writer shares a trace only across the same trajectory.
                by_path[id(ex.reference[0])].append(ex)
            self.examples[scene] = list(by_path.values())

    def batch_count(self, epoch):
        size = self.c["training"]["segments_per_batch"]
        return sum(
            math.ceil((len(rows) + (len(self.examples[s]) if epoch > 1 else 0)) / size)
            for s, rows in self.data.segments.items()
        )

    def sample(self, net, epoch):
        if epoch < 2:
            return {}, {}
        cfg = self.settings
        ratio = cfg["expert_ratio"] ** (1 + (epoch - 2) // cfg["decay_epochs"])
        rng = random.Random(self.c["seed"] + epoch)
        stats = Counter()
        extra = {}
        net.eval()
        for scene, groups in self.examples.items():
            graph = GeometryGraph.load(self.c, scene)
            rows = [g[(epoch - 2) % len(g)] for g in groups]
            distances = distances_to_goals(
                graph, (x.reference[-1]["node"] for x in rows)
            )
            rng.shuffle(rows)
            size = cfg["batch_size"]
            segments = []
            for start in range(0, len(rows), size):
                segments.extend(
                    collect(
                        net,
                        self.data.memories[scene],
                        graph,
                        rows[start : start + size],
                        distances,
                        cfg,
                        ratio,
                        self.limit,
                        rng,
                        stats,
                    )
                )
            extra[scene] = segments
            stats["routes"] += len(segments)
        return extra, dict(expert_ratio=ratio, **stats)
