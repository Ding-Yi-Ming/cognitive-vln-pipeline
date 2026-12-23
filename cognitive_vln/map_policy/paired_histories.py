"""Intervene on the instruction while holding the entire physical prefix fixed.

Use only reviewed train routes with exactly the same original pose. A real
arrival can be a certified STOP for A and a certified non-STOP for B. The
crossed history has no demonstrated next action or progress label.
"""

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import torch
from torch.nn import functional as F

from .config import directory, read
from .dataset import Batch, Segment, collate
from .losses import decision_margin, selection_loss


@dataclass
class Arrival:
    scene: str
    samples: list
    events: list
    instructions: list

    @property
    def end(self):
        return self.samples[-1]

    def accepts(self, other):
        return other.end["node"] in self.end["label"]["hits"]


def arrivals(segments, episodes, held):
    """Reassemble the first certified STOP, including prefixes spanning chunks."""
    by_id = defaultdict(list)
    for segment in segments:
        if segment.eid in held:
            raise ValueError("Held instruction in paired training data")
        by_id[segment.eid].append(segment)
    routes = defaultdict(dict)
    for key, parts in by_id.items():
        e = episodes[key]
        pose = tuple(e["start"]), tuple(e["rotation"])
        group = routes[pose]
        route = e["trajectory"]
        if route not in group:
            rows = [r for part in parts for r in part.samples]
            end = next(i for i, r in enumerate(rows) if r["label"]["stop"])
            steps = rows[end]["t"] + 1
            history = parts[-1].events[:steps]
            if (
                not end
                or len(history) != steps
                or rows[0]["t"] != 0
                or tuple(rows[0]["initial_rotation"]) != pose[1]
                or any(history[r["t"]][1] != r["node"] for r in rows[: end + 1])
            ):
                raise ValueError("Invalid demonstration prefix")
            group[route] = Arrival(parts[0].scene, rows[: end + 1], history, [])
        if (
            parts[0].scene != e["scene"]
            or parts[0].samples[0]["start"] != group[route].samples[0]["start"]
            or parts[0].samples[0]["label"]["hits"] != group[route].end["label"]["hits"]
        ):
            raise ValueError("Instruction variants disagree on scene, start or goal")
        group[route].instructions.append((key, parts[0].words))
    return routes


def disjoint_branch(left, right):
    """First conflicting action sets on an identical, still shared edge prefix."""
    for a, b in zip(left.samples[:-1], right.samples[:-1]):
        t = a["t"]
        if t != b["t"] or any(
            u != v
            for (_, u), (_, v) in zip(
                left.events[: t + 1], right.events[: t + 1], strict=True
            )
        ):
            break

        def allowed(row):
            y = row["label"]
            return {row["rows"][i] for i in y["positive"]}.union(
                y.get("neutral_moves", ())
            )

        if allowed(a).isdisjoint(allowed(b)):
            return a, b
    return None


def pair_pool(data):
    if data.split != "train":
        raise ValueError("Paired histories require training buildings")
    jobs = read(directory(data.c) / "jobs.json")
    pool = {}
    for scene, segments in data.segments.items():
        eps = {e["id"]: e for e in jobs[scene]["train"]}
        routes = arrivals(segments, eps, data.held)
        pairs = []
        for group in routes.values():
            for a, b in combinations(group.values(), 2):
                if a.samples[0]["start"] != b.samples[0]["start"]:
                    continue
                if not a.accepts(a) or not b.accepts(b):
                    raise ValueError("Uncertified matched STOP")
                if not a.accepts(b) and not b.accepts(a):
                    pairs.append((a, b, disjoint_branch(a, b)))
        pool[scene] = pairs
    return pool


@dataclass
class Comparison:
    batch: Batch
    goals: torch.Tensor
    branch: bool

    def audit(self, held):
        b = self.batch
        x = b.inputs
        left, right = b.records[0][0], b.records[2][0]
        if (
            left == right
            or {left, right} & set(held)
            or [k for k, _ in b.records] != [left, left, right, right, right, left]
        ):
            raise ValueError("Mismatched paired instructions")
        if (
            set(x) & set(b.targets)
            or b.targets["reliable"].tolist() != [True] * 4 + [False] * 2
        ):
            raise ValueError("Crossed records must not carry demonstration labels")
        # Compare the actual padded tensors before the accelerator transfer.
        for i, j in ((0, 2), (1, 3)):
            if any(
                not torch.equal(x[k][i], x[k][j])
                for k in ("events", "anchors", "lengths")
            ):
                raise ValueError("Crossed episode has a different history")
        for i, j in ((0, 3), (1, 2)):
            if not torch.equal(x["words"][i], x["words"][j]):
                raise ValueError("Instruction features changed")
        for i, j in ((1, 4), (3, 5), (0, 2)):
            if any(
                not torch.equal(x[k][i], x[k][j])
                for k in (
                    "step",
                    "position",
                    "rotation",
                    "geometry",
                    "candidates",
                    "valid",
                )
            ):
                raise ValueError("Decision state changed when switching instruction")
        for i, j in ((1, 3), (3, 1)):
            row = b.records[i][1]
            if (
                not row["label"]["stop"]
                or row["node"] not in row["label"]["hits"]
                or row["node"] in b.records[j][1]["label"]["hits"]
            ):
                raise ValueError("Ambiguous paired STOP")
        if self.branch:
            allowed = b.targets["positive"] | b.targets["neutral"]
            if (allowed[0] & allowed[2]).any() or not b.targets["positive"][[0, 2]].any(
                -1
            ).all():
                raise ValueError("Ambiguous branch")
        return {
            "instructions": [left, right],
            "branch": self.branch,
            "goal_centers": self.goals.sum(-1).tolist(),
        }


def comparison(pair, centers, rng):
    a, b, branch = pair
    x, y = branch or (a.samples[0], b.samples[0])
    # Two genuine episodes (shared decision, arrival), then two interventions
    # at the same arrivals. Recompute the GRU from the start for all four.
    left, right = rng.choice(a.instructions), rng.choice(b.instructions)

    def original(src, text, row):
        return Segment(src.scene, *text, src.events, [row, src.end])

    def crossed(src, text):
        return Segment(
            src.scene,
            *text,
            src.events,
            [{k: v for k, v in src.end.items() if k != "label"}],
        )

    batch = collate(
        [
            original(a, left, x),
            original(b, right, y),
            crossed(a, right),
            crossed(b, left),
        ]
    )
    goals = torch.tensor(
        [[node in h.end["label"]["hits"] for node in centers] for h in (a, b)]
    )
    return Comparison(batch, goals, branch is not None)


class PairSampler:
    """Sample without replacement within a building, independently of the base sampler."""

    def __init__(self, data):
        self.pool = pair_pool(data)
        self.centers = {s: m.centers.cpu().tolist() for s, m in data.memories.items()}
        self.seed = data.c["seed"]
        size = data.c["training"]["segments_per_batch"]
        self.batches = {
            s: math.ceil(len(parts) / size) for s, parts in data.segments.items()
        }
        self.expected = sum(
            min(len(items), self.batches[s]) for s, items in self.pool.items()
        )

    def start_epoch(self, epoch):
        self.rng = random.Random(self.seed + 10007 * epoch)
        # Leave the ordinary batches interleaved throughout the epoch.
        self.queue = {}
        for scene, items in self.pool.items():
            slots = self.batches[scene]
            choices = self.rng.sample(items, min(len(items), slots))
            choices.extend([None] * (slots - len(choices)))
            self.rng.shuffle(choices)
            self.queue[scene] = choices

    def take(self, scene):
        pair = self.queue[scene].pop()
        if pair is None:
            return None
        item = comparison(pair, self.centers[scene], self.rng)
        if item.batch.scene != scene:
            raise ValueError("Paired histories in wrong training building")
        return item


def comparison_losses(out, item, threshold):
    """Teach destination identity and STOP separately from executed motion."""
    margins = decision_margin(out.stop_logit, threshold)
    # AA, BB should stop. AB, BA are outside the other instruction's success set.
    stop = F.binary_cross_entropy_with_logits(
        margins[[1, 3, 4, 5]], margins.new_tensor([1, 1, 0, 0])
    )
    plan = out.diagnostics
    # Each pair of rows is ordered by instruction A, B. Use the same goal
    # before and after travel even when the model has followed a wrong branch.
    logits = torch.cat(
        [plan["prior_logits"][[0, 2], -1], plan["route_logits"][[0, 2, 1, 3, 5, 4], -1]]
    ).float()
    valid = logits.isfinite()
    goals = item.goals.to(logits.device).repeat(4, 1) & valid
    goal = selection_loss(logits, valid, goals, goals.any(-1))
    if goal is None:
        goal = stop.new_zeros(())
    move = stop.new_zeros(())
    if item.branch:
        # Only the two real demonstrations supply actions. The candidate
        # order is identical here, and neither side's alternative is neutral.
        positive = item.batch.targets["positive"][[0, 2]]
        move = selection_loss(
            out.move_logits[[0, 2]],
            positive | positive.flip(0),
            positive,
            positive.any(-1),
        )
    return stop, goal, move
