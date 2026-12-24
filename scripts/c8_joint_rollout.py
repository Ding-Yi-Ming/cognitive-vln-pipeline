"""C8 graph execution for joint actions. Only train roll-ins see expert labels."""

import math
import random
from collections import Counter, defaultdict

import numpy as np
import torch
from c8_actions import action_scores, choose
from scipy.sparse.csgraph import dijkstra

from cognitive_vln.map_policy.candidates import RouteState
from cognitive_vln.map_policy.config import directory, read, write
from cognitive_vln.map_policy.corrections import Rollin, reversed_arcs
from cognitive_vln.map_policy.dataset import Segment, collate
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.memory_adapter import MemoryAdapter
from cognitive_vln.map_policy.policy import Timer
from cognitive_vln.map_policy.rollout import (
    ValidationRollout,
    initialize,
    score_runs,
    transition,
)
from cognitive_vln.map_policy.series import validation_rank


@torch.inference_mode()
def navigate(net, m, graph, starts, budget):
    if net.training or graph.ids != m.ids:
        raise ValueError("Invalid deployment model or graph")
    states, runs = zip(*(initialize(graph, e) for e in starts), strict=True)
    active = [i for i, s in enumerate(states) if s is not None]
    pending = {i: [states[i].event] for i in active}
    previous = None
    while active:
        rows = [states[i].snapshot(len(pending[i]) - 1) for i in active]
        timer = Timer(m.xyz.device, True, len(active) == 1)
        segments = [
            Segment(m.scene, starts[i].eid, starts[i].words, pending[i], [r])
            for i, r in zip(active, rows, strict=True)
        ]
        x = collate(segments).to(m.xyz.device).inputs
        timer.mark("transfer")
        output = net(m, x, timer=timer, previous=previous)
        scores = action_scores(output, x["valid"])
        choices = choose(scores).tolist()
        probs = scores.softmax(1)[:, 0].tolist()
        scores = scores.cpu()
        timer.mark("output")
        keep = []
        for j, (i, row) in enumerate(zip(active, rows, strict=True)):
            slot = choices[j]
            target = row["rows"][slot - 1] if slot else None
            cmd = "GO_TO" if slot else "STOP"
            run = runs[i]
            run["decisions"].append(
                {
                    "node": graph.ids[states[i].node],
                    "edge_index": len(run["nodes"]) - 1,
                    "rotation": states[i].rotation,
                    "candidates": row["candidate_ids"],
                    "stop_probability": probs[j],
                    "stop_logit": float(scores[j, 0]),
                    "move_logits": scores[j, 1 : 1 + len(row["rows"])].tolist(),
                    "decision": cmd,
                    "selected": graph.ids[target] if slot else None,
                    "batch_size": len(active),
                    "times": dict(candidate=row["candidate_ms"], **timer.times),
                    "extra_gpu_bytes": timer.extra_bytes,
                }
            )
            pending[i] = transition(graph, states[i], run, cmd, target, budget)
            if run["status"] is None:
                keep.append(j)
        active = [active[j] for j in keep]
        previous = output.history_state[:, keep, :].contiguous() if active else None
    return runs


class Evaluation:
    def __init__(self, c, device, split="val_unseen", subset=None, memories=None):
        self.roster = ValidationRollout(c, split=split)
        if subset is not None:
            if split != "train":
                raise ValueError("Only the training diagnostic may be subsampled")
            self.roster.scenes = {
                s: [e for e in eps if (s, e.eid) in subset]
                for s, eps in self.roster.scenes.items()
            }

        self.memories = {}
        self.graphs = {}
        if self.roster.max_moves != 117 or c["navigation"]["success_m"] != 3:
            raise ValueError("Formal navigation conditions changed")
        for scene in self.roster.scenes:
            self.memories[scene] = (
                MemoryAdapter(c, scene).tensors(device)
                if memories is None
                else memories[scene]
            )
            self.graphs[scene] = GeometryGraph.load(c, scene)

    @torch.no_grad()
    def run(self, net, maps, epoch, dest, limit=None):
        net.eval()
        runs = []
        for s, starts in self.roster.scenes.items():
            m = maps(self.memories[s])
            batch = starts if limit is None else starts[:limit]
            groups = [batch[:1], batch[1:32]] + [
                batch[i : i + 32] for i in range(32, len(batch), 32)
            ]
            for part in groups:
                if not part:
                    continue
                for path in navigate(
                    net, m, self.graphs[s], part, self.roster.max_moves
                ):
                    runs.append({"scene": s, **path})
            print("evaluation", epoch, s, len(runs), flush=True)
            if limit is not None:
                break
        if limit is None:
            expected = {
                (s, start.eid)
                for s, entries in self.roster.scenes.items()
                for start in entries
            }
            actual = {(r["scene"], r["episode"]) for r in runs}
            if actual != expected or len(actual) != len(runs):
                raise ValueError("Incomplete or repeated rollouts")
        split = self.roster.split
        scores = score_runs(self.roster.c, runs, split, dest)
        scores.update(
            epoch=epoch,
            split=split if limit is None else "smoke",
            max_moves=117,
            decision="argmax_stop_here_or_waypoint",
        )
        if limit is None and split == "val_unseen":
            validation_rank(scores)
        write(dest / "rollout.json", scores)
        return scores


def lanes_for_scene(data, scene, segments, route, rng):
    """Sample one wording per route, never more corrections than available batches."""
    cfg = data.c["training"]
    graph = GeometryGraph.load(data.c, scene)
    if graph.ids != data.memories[scene].ids:
        raise ValueError("Training graph mismatch")
    rows = defaultdict(list)
    families = defaultdict(list)
    words = {}
    for seg in segments:
        if not rows[seg.eid]:
            families[route[seg.eid]].append(seg.eid)
        rows[seg.eid].extend(seg.samples)
        words[seg.eid] = seg.words
    count = min(
        len(families),
        cfg["correction_rollouts_per_scene"],
        math.ceil(len(segments) / cfg["segments_per_batch"]),
    )
    selected = [
        rng.choice(options) for options in rng.sample(list(families.values()), count)
    ]
    visited = frozenset(r["node"] for path in rows.values() for r in path)
    nodes = [r["node"] for k in selected for r in rows[k]]
    ids, inverse = np.unique(nodes, return_inverse=True)
    costs = dijkstra(reversed_arcs(graph), directed=True, indices=ids).astype("f")
    lanes = []
    offset = 0
    for k in selected:
        seq = rows[k]
        first = seq[0]
        state = RouteState(graph, first["start"], first["initial_rotation"])
        lanes.append(
            Rollin(
                Segment(scene, k, words[k], [], seq),
                state,
                costs[inverse[offset : offset + len(seq)]],
                visited_by_expert=visited,
            )
        )
        offset += len(seq)
    return lanes


@torch.no_grad()
def corrections(net, maps, data, epoch, only=None):
    if data.split != "train" or not set(data.segments) <= maps.allowed:
        raise ValueError("Training-only correction labels")
    net.eval()
    c = data.c
    settings = c["training"]
    jobs = read(directory(c) / "jobs.json")
    rng = random.Random(c["seed"] + epoch * 117)
    stats = Counter()
    groups = {}
    for s, segments in data.segments.items():
        if only is not None and s not in only:
            continue
        m = maps(data.memories[s])
        route = {e["id"]: e["trajectory"] for e in jobs[s]["train"]}
        lanes = lanes_for_scene(data, s, segments, route, rng)
        stats["rollouts"] += len(lanes)
        live = lanes
        for _ in range(settings["correction_steps"]):
            if not live:
                break
            steps = [
                Segment(
                    s,
                    l.segment.eid,
                    l.segment.words,
                    l.history,
                    [l.state.snapshot(len(l.history) - 1)],
                )
                for l in live
            ]
            x = collate(steps).to(m.xyz.device).inputs
            scores = action_scores(net(m, x), x["valid"])
            actions = choose(scores).tolist()
            # The recovery oracle can override an early STOP to collect a
            # training history. Only roll-ins may make such an intervention.
            moves = (
                scores[:, 1:].argmax(1).tolist()
                if scores.size(1) > 1
                else [0] * len(live)
            )
            following = []
            for lane, seg, a, j in zip(live, steps, actions, moves, strict=True):
                row = seg.samples[0]
                if row["rows"] and lane.advance(
                    row, j, a == 0, rng, stats, 117, settings["probe_probability"]
                ):
                    following.append(lane)
            live = following
        groups[s] = [
            Segment(
                s,
                l.segment.eid,
                l.segment.words,
                l.history[: l.samples[-1]["t"] + 1],
                l.samples,
            )
            for l in lanes
            if l.samples
        ]
    stats["segments"] = sum(map(len, groups.values()))
    if not stats["labels"]:
        raise ValueError("No training corrections")
    return groups, dict(stats)
