"""Collect instruction-following recoveries in the training buildings only."""

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra

from .candidates import RouteState
from .config import directory, read
from .dataset import Segment, collate
from .geometry_graph import GeometryGraph
from .route_supervision import COST_TOLERANCE, alternatives, horizon, reversed_arcs


@dataclass
class Rollin:
    segment: Segment
    state: RouteState
    costs: np.ndarray
    visited_by_expert: frozenset = frozenset()
    lookahead: float = 1.5
    probed: bool = False
    overshot: bool = False
    cursor: int = 0
    correcting: bool = False
    history: list = field(default_factory=list)
    samples: list = field(default_factory=list)

    def __post_init__(self):
        self.history.append(self.state.event)
        self.ref = self.segment.samples
        # Several edges can be consumed by a single command. Only its
        # endpoint is a decision, but the distance includes the whole path.
        self.offsets = np.asarray([row["distance_m"] for row in self.ref])
        self.progress = float(self.offsets[self.cursor])

    def horizon(self):
        """Local endpoint shared by recovery planning and progress recognition."""
        return horizon(
            self.offsets, self.cursor, self.progress, self.state.graph.radius
        )

    def follow(self, waypoint):
        """Advance the ordered demonstration along the actual, directed hops."""
        start = self.cursor
        origin = self.ref[start]
        approved = self.state.node == origin["node"] and any(
            origin["rows"][i] == waypoint.hops[-1] for i in origin["label"]["positive"]
        )
        # A shortcut can rejoin the ordered route before walking its original
        # arc length. Always recognize arrival at the point we sent the agent to.
        # Keep the same bounded window across all hops of this one action.
        end = self.horizon() + 1
        arrival = origin["t"] + len(waypoint.hops)
        if approved:
            for j in range(start + 1, len(self.ref)):
                if self.ref[j]["t"] > arrival:
                    break
                if (
                    self.ref[j]["t"] == arrival
                    and self.ref[j]["node"] == waypoint.hops[-1]
                    and origin["label"].get("destinations", {}).get(waypoint.hops[-1])
                    == arrival
                ):
                    self.history.extend(self.state.advance(n) for n in waypoint.hops)
                    self.cursor = j
                    self.progress = float(self.offsets[j])
                    return
        for node in waypoint.hops:
            self.history.append(self.state.advance(node))
            distances = self.costs[self.cursor : end, node]
            best = int(distances.argmin())
            if distances[best] <= 0.70:
                self.cursor += best
                self.progress = max(self.progress, float(self.offsets[self.cursor]))

        # The demonstration already certified this endpoint against a continuous
        # route prefix. On sparse graphs it can lie between two reference nodes.
        if approved and self.state.node != self.ref[self.cursor]["node"]:
            mark = self.offsets[start] + min(waypoint.length, self.lookahead)
            self.progress = min(self.offsets[-1], max(self.progress, mark))
            self.cursor = int(np.searchsorted(self.offsets, self.progress, "right") - 1)

    def teacher(self, row):
        ref = self.ref[self.cursor]
        label = ref["label"]
        if (
            self.state.node == ref["node"]
            and row["rows"] == ref["rows"]
            and (label["positive"] or label["stop"])
        ):
            return label["stop"], label["positive"]
        if label["stop"] and self.state.node in label["hits"]:
            return True, []
        # Score via a future point of this ordered route. Its remaining suffix
        # is shared by every action. Preserve detours and genuine return visits.
        target = self.horizon()
        remaining = self.costs[target]
        current = remaining[self.state.node]
        if not math.isfinite(current):
            return False, []
        dist = remaining[row["rows"]]
        length = row["geometry"][:, 7]
        score = length + dist + 0.45 * np.abs(length - min(current, self.lookahead))
        valid = (dist < current - 1e-4) & np.isfinite(score)
        if not valid.any():
            return False, []
        return False, np.flatnonzero(
            valid & (score <= score[valid].min() + COST_TOLERANCE)
        ).tolist()

    def detour(self, row, rng):
        # A legal excursion outside the expert paths. Always require a directed
        # route back to the current reference anchor. At most one per rollout.
        options = [
            i
            for i, v in enumerate(row["rows"])
            if v not in self.visited_by_expert
            and not self.state.node_visits[v]
            and 0.35 <= self.costs[self.cursor, v] <= 1.5
        ]
        return rng.choice(options) if options else None

    def advance(self, row, choice, stopped, rng, stats, budget, probe_probability=0.0):
        gap = self.costs[self.cursor, self.state.node]
        stop, positive = self.teacher(row)
        if not stop and not positive:
            stats["no_teacher"] += 1
            return False
        if self.correcting and gap <= 0.45 and not stopped:
            self.correcting = False
            stats["rejoined"] += 1
        early = stopped and not stop
        if early:
            stats["early_stop"] += 1
        if early or gap > 0.9:
            self.correcting = True
        target = self.ref[self.cursor]["label"]
        # Avoid repeating easy states already present in the demonstrations.
        if (
            self.correcting
            or gap > 0.05
            or stop != stopped
            or (not stop and choice not in positive)
        ):
            row["label"] = {
                "stop": stop,
                "positive": positive,
                "correction": True,
                "missed_stop": bool(stop and not stopped),
                "route": target["route"],
                "traversed": target["traversed"],
                "terminal": target["terminal"],
                "hits": target["hits"],
            }
            j = self.horizon()
            alternatives(
                row,
                self.ref[j],
                self.costs[j],
                self.offsets[j] - self.progress,
                on_route=self.state.node == self.ref[self.cursor]["node"],
            )
            if early and row["label"].get("optional_stop"):
                stats["early_stop_inside_terminal_approach"] += 1
            self.samples.append(row)
            stats["labels"] += 1
            if self.visited_by_expert and self.state.node not in self.visited_by_expert:
                stats["novel_labels"] += 1
            if stop and not stopped:
                stats["missed_stop"] += 1
        if stop:
            if stopped or self.overshot or not row["rows"]:
                stats["terminal"] += 1
                return False
            # Follow one real missed STOP and label the resulting state too.
            self.overshot = True
            stats["overshoot_steps"] += 1
        alternate = None
        if (
            not self.probed
            and not self.correcting
            and self.visited_by_expert
            and choice in positive
            and gap <= 0.45
            and rng.random() < probe_probability
        ):
            alternate = self.detour(row, rng)
        if stop:
            self.correcting = True
        elif alternate is not None:
            choice = alternate
            self.probed = True
            self.correcting = True
            stats["detours"] += 1
        elif self.correcting or (choice not in positive and rng.random() < 0.35):
            choice = rng.choice(positive)
            stats["expert_steps"] += 1
        else:
            stats["learner_steps"] += 1
        waypoint = self.state.waypoints[row["rows"][choice]]
        if len(self.history) - 1 + len(waypoint.hops) > budget:
            return False
        self.follow(waypoint)
        if early:
            stats["continued_after_stop"] += 1
        return True


@torch.inference_mode()
def run_batch(net, m, lanes, settings, budget, rng, stats, stop_threshold):
    live = lanes
    for _ in range(settings["correction_steps"]):
        if not live:
            break
        segments = [
            Segment(
                m.scene,
                a.segment.eid,
                a.segment.words,
                a.history,
                [a.state.snapshot(len(a.history) - 1)],
            )
            for a in live
        ]
        batch = collate(segments).to(m.xyz.device)
        with torch.autocast(
            m.xyz.device.type, dtype=torch.bfloat16, enabled=m.xyz.is_cuda
        ):
            output = net(m, batch.inputs)
        logits = output.move_logits.float().cpu().numpy()
        stop = output.stop_logit.float().sigmoid().cpu().numpy()
        following = []
        for i, (lane, seg) in enumerate(zip(live, segments, strict=True)):
            row = seg.samples[0]
            if not row["rows"]:
                continue
            scores = logits[i, : len(row["rows"])]
            if rng.random() < 0.25:
                choice = rng.choices(
                    range(len(scores)), weights=np.exp(scores - scores.max()).tolist()
                )[0]
            else:
                choice = int(scores.argmax())
            if lane.advance(
                row,
                choice,
                bool(stop[i] >= stop_threshold),
                rng,
                stats,
                budget,
                settings["probe_probability"],
            ):
                following.append(lane)
        live = following


def recovery_count(limit, settings, epoch):
    """Increase the fraction of training routes rolled out after imitation."""
    progress = max(0, epoch - settings["correction_start"] + 1)
    ramp = settings["correction_ramp_epochs"]
    return math.ceil(limit * min(progress, ramp) / ramp)


def collect(net, data, epoch, stop_threshold):
    """Use a training policy. Never put a reference node in a policy input."""
    if data.split != "train" or net.training:
        raise ValueError("Correction collection requires eval mode on train only")
    cfg = data.c
    settings = cfg["training"]
    root = directory(cfg)
    budget = read(root / "budget.json")["max_moves"]
    jobs = read(root / "jobs.json")
    rng = random.Random(cfg["seed"] + epoch * 117)
    stats = Counter()
    output = {}
    for scene, segments in data.segments.items():
        graph = GeometryGraph.load(cfg, scene)
        m = data.memories[scene]
        if m.ids != graph.ids:
            raise ValueError("Stale training graph")
        route = {e["id"]: e["trajectory"] for e in jobs[scene]["train"]}
        choices = defaultdict(list)
        rows = defaultdict(list)
        for s in segments:
            if not rows[s.eid]:
                choices[route[s.eid]].append(s.eid)
            rows[s.eid].extend(s.samples)
        visited = frozenset(r["node"] for seq in rows.values() for r in seq)
        count = min(
            len(choices),
            settings["correction_rollouts_per_scene"],
            math.ceil(len(segments) / settings["segments_per_batch"]),
        )
        count = recovery_count(count, settings, epoch)
        selected = [
            rng.choice(options) for options in rng.sample(list(choices.values()), count)
        ]
        words = {s.eid: s.words for s in segments}
        routes = [Segment(scene, eid, words[eid], [], rows[eid]) for eid in selected]
        targets = [r["node"] for seg in routes for r in seg.samples]
        ids, inverse = np.unique(targets, return_inverse=True)
        costs = dijkstra(reversed_arcs(graph), directed=True, indices=ids).astype("f")
        lanes = []
        offset = 0
        for seg in routes:
            first = seg.samples[0]
            state = RouteState(graph, first["start"], first["initial_rotation"])
            lanes.append(
                Rollin(
                    seg,
                    state,
                    costs[inverse[offset : offset + len(seg.samples)]],
                    visited_by_expert=visited,
                    lookahead=cfg["labels"]["lookahead_m"],
                )
            )
            offset += len(seg.samples)
        stats["rollouts"] += len(lanes)
        run_batch(net, m, lanes, settings, budget, rng, stats, stop_threshold)
        output[scene] = [
            Segment(
                scene,
                lane.segment.eid,
                lane.segment.words,
                lane.history[: lane.samples[-1]["t"] + 1],
                lane.samples,
            )
            for lane in lanes
            if lane.samples
        ]
    stats["segments"] = sum(map(len, output.values()))
    if not stats["labels"]:
        raise RuntimeError("No recoveries were collected")
    return output, dict(stats)
