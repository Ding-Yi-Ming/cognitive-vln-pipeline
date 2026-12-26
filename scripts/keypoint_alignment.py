"""Put matched instructions in the same map read, without repeating any demos."""

import random
from collections import defaultdict
from itertools import combinations, zip_longest

import torch
from torch.nn import functional as F

ALIGN_WEIGHT = 0.15
FORK_WEIGHT = 0.25


def start_pose(demo):
    return demo.scene, demo.route[0], tuple(demo.samples[0]["initial_rotation"])


def match_batches(pool, batches, seed, *, source="r2r"):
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
        if src != source or any(pool.demos[i].scene != scene for i in ids):
            raise ValueError("Mixed split or scene in matched pass")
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


def shared_forks(demos, stops):
    """Find the last identical pose before two disjoint goals diverge.

    Group across the full training pool so minibatch and memory boundaries
    cannot drop either side. Paraphrases never multiply a decision's weight.
    """
    groups = defaultdict(list)
    for d in demos.values():
        groups[start_pose(d)].append(d)
    forks = defaultdict(set)
    for group in groups.values():
        _, pairs = matches(group, stops)
        for i, j in pairs:
            a, b = group[i], group[j]
            split = next((k for k, (u, v) in enumerate(zip(a.route, b.route))
                          if u != v), None)
            # Starts already have matched supervision. A strict prefix has
            # no pair of outgoing actions at the shorter route's endpoint.
            if split is None or split <= 1:
                continue
            for d in (a, b):
                forks[d.eid].add(split - 1)
    return {i: sorted(times) for i, times in forks.items()}


def fork_prefix(demo, t):
    """Run the causal planner up to a fork, including actual prior decisions."""
    from cognitive_vln.map_policy.dataset import Segment

    if not 0 < t < len(demo.route) - 1:
        raise ValueError("Expected an interior fork")
    positions = [0]
    while positions[-1] != t:
        end = min(t, demo.end[positions[-1]])
        if end <= positions[-1]:
            raise ValueError("Unexecutable shared prefix")
        positions.append(end)
    return Segment(demo.scene, demo.eid, demo.words, demo.events[:t + 1],
                   [demo.samples[k] for k in positions])


def fork_loss(y, x, items, base, demos, stops):
    """At equal histories teach each instruction's endpoint and outgoing edge.

    GO is conditional: do not impose a step size, a STOP label, or a waypoint
    on the main rollout. All other reachable exits compete in the denominator.
    """
    from keypoint_supervision import branch_loss, destination_columns, destination_loss

    last = torch.as_tensor(x["episode_sizes"], device=y.goal.device).cumsum(0) - 1
    columns = destination_columns(items, base, stops)
    goals = destination_loss(y.goal[last], columns)
    next_nodes = [demos[s.eid].route[s.samples[-1]["t"] + 1] for s in items]
    departure = torch.tensor([base.index.column[u] for u in next_nodes],
                             device=y.goal.device)[:, None]
    branches = branch_loss(y.points[last].float().log_softmax(1),
                           x["departure"][last], departure)
    return goals, branches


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
