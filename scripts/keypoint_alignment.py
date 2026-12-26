"""Put matched instructions in the same map read, without repeating any demos."""

import random
from collections import defaultdict
from itertools import combinations, zip_longest

import torch
from torch.nn import functional as F

ALIGN_WEIGHT = 0.15


def start_pose(demo):
    return demo.scene, demo.route[0], tuple(demo.samples[0]["initial_rotation"])


def match_batches(pool, batches, seed):
    """Keep scene order, batch sizes and text groups. Mix goals at each start."""
    rng = random.Random(seed)
    poses = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for eid, d in pool.demos.items():
        poses[d.scene][start_pose(d)][d.route].append(eid)
    ordered = {}
    for scene, starts in sorted(poses.items()):
        blocks = list(starts.values())
        rng.shuffle(blocks)
        ordered[scene] = []
        for block in blocks:
            paths = list(block.values())
            rng.shuffle(paths)
            for path in paths:
                rng.shuffle(path)
            # Interleave different routes before their alternative instructions.
            for row in zip_longest(*paths):
                ordered[scene].extend(i for i in row if i is not None)
    plan = []
    for src, (ids, groups) in batches:
        scene = pool.demos[ids[0]].scene
        if src != "r2r" or any(pool.demos[i].scene != scene for i in ids):
            raise ValueError("Mixed split or scene in matched R2R pass")
        plan.append((src, ([ordered[scene].pop() for _ in ids], groups)))
    if any(ordered.values()):
        raise ValueError("Missing matched instructions")
    return plan


def matches(demos, stops):
    """Separate only unambiguous goals. Never label a shared exit as a negative."""
    same, different = [], []
    for i, j in combinations(range(len(demos)), 2):
        a, b = demos[i], demos[j]
        if start_pose(a) != start_pose(b) or min(len(a.route), len(b.route)) < 2:
            continue
        if a.route == b.route:
            same.append((i, j))
        elif stops[a.eid].isdisjoint(stops[b.eid]):
            different.append((i, j))
    return same, different


def divergence(p, q):
    """Jensen-Shannon divergence, also defined on unreachable points."""
    m = ((p + q) * .5).clamp_min(1.e-30).log()
    return .5 * sum((x * (x.clamp_min(1.e-30).log() - m)).sum(1) for x in (p, q))


def decision_alignment(y, x, base, segments, pool, stops):
    """At the shared start, compare the actual goal and outgoing edge distributions."""
    demos = [pool.demos[s.eid] for s in segments]
    same, different = matches(demos, stops)
    if any(s.samples[0]["t"] != 0 for s in segments):
        raise ValueError("Only comparison at the demonstrated start is valid")
    if not same and not different:
        return y.stop.new_zeros(()), same, different
    starts = torch.tensor([len(s.samples) for s in segments], device=y.goal.device)
    starts = starts.cumsum(0) - starts
    goal = y.goal[starts].float().softmax(1)
    move = y.points[starts].float()
    move = move.masked_fill(~move.isfinite().any(1, keepdim=True), 0).softmax(1)
    branches = torch.zeros_like(move).scatter_add(1, x["departure"][starts], move)
    cost = goal.new_zeros(())
    if same:
        i, j = torch.tensor(same, device=goal.device).T
        cost = .5 * (divergence(goal[i], goal[j]) + divergence(branches[i], branches[j])).mean()
    if different:
        # Compare both instructions against both destinations, including all
        # interchangeable stopping points. No penalty for choosing another
        # legal waypoint along the same exit.
        rows = [(k, base.index.column[u]) for k, d in enumerate(demos) for u in stops[d.eid]]
        mask = torch.zeros_like(goal, dtype=torch.bool)
        row, col = torch.tensor(rows, device=goal.device).T
        mask[row, col] = True
        i, j = torch.tensor(different, device=goal.device).T
        left, right = torch.cat((i, j)), torch.cat((j, i))
        logits = y.goal[starts[left]].float()

        def mass(indices):
            return logits.masked_fill(~mask[indices], -torch.inf).logsumexp(1)

        rank = F.softplus(mass(right) - mass(left))
        first = torch.tensor([base.index.column[d.route[1]] if len(d.route) > 1 else 0
                              for d in demos], device=goal.device)
        correct, other = first[left], first[right]
        # Ranking two exits via their probability masses is invariant to the
        # distribution over distances beyond either exit.
        edges = branches.clamp_min(1.e-30).log()
        edge_rank = F.softplus(edges[left, other] - edges[left, correct])
        cost = cost + (rank + edge_rank.masked_fill(correct == other, 0)).mean()
    return cost, same, different
