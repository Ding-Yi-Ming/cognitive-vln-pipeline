"""Flat instruction grounding, causal route previews and joint (waypoint, goal) scoring."""

from dataclasses import dataclass
from itertools import accumulate

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from cognitive_vln.map_policy.language import Language
from keypoint_layers import Block, mlp
from keypoint_tree import ancestry, device_roads


@dataclass
class Encoded:
    memory: object


@dataclass
class PlanMemory:
    goal: torch.Tensor

    def select(self, keep):
        return PlanMemory(self.goal[keep])


@dataclass
class Prediction:
    encoded: Encoded
    points: torch.Tensor
    current: torch.Tensor
    goal: torch.Tensor
    stop: torch.Tensor
    memory: PlanMemory
    route_key: torch.Tensor
    goal_query: torch.Tensor
    distance_weight: torch.Tensor
    prior: torch.Tensor
    remaining: torch.Tensor

    def pair_logp(self, moving, legal, goal):
        """Gather exact supervised cells after inference, never feed targets to the policy."""
        w = legal.clamp_min(0)
        g = goal[moving]
        dist, hops, _ = device_roads(self.encoded.memory.index, w.device)
        left = self.route_key[moving[:, None], w]
        right = self.goal_query[moving, g]
        score = (left * right[:, None]).sum(-1)
        metric = dist[w, g[:, None]]
        score = score + self.distance_weight[moving[:, None], w] * metric.masked_fill(
            ~metric.isfinite(), 0).log1p()
        score = score + self.prior[moving, g, None]
        valid = (legal >= 0) & (hops[w, g[:, None]] <= self.remaining[moving[:, None], w])
        return score.masked_fill(~valid, -torch.inf) - self.points[moving].logsumexp(1, keepdim=True)


def relative(delta, heading):
    """Forward and right in the frame at this particular physical arrival."""
    dx, dz = delta.unbind(-1)
    fx, fz = heading.unbind(-1)
    return torch.stack((dx*fx + dz*fz, dz*fx - dx*fz), -1)


class RouteHistory(nn.Module):
    """An actual prefix and all possible continuations share one causal encoder."""
    def __init__(self, d, h, p, layers, budget):
        super().__init__()
        self.budget = budget
        self.event = mlp(9, d//2, d)
        self.exits = mlp(2, 32, 32)
        self.forks = nn.Linear(32, d)
        self.step = nn.Embedding(budget+1, d)
        self.blocks = nn.ModuleList(Block(d, h, p) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, m, tree, parent, initial, visits):
        _, _, exits = device_roads(m.index, m.rows.device)
        t = tree["valid"].size(1)
        u, v = tree["previous"], tree["nodes"]
        delta = m.xyz[m.rows[v]] - m.xyz[m.rows[u]]
        forward = tree["heading"]
        start = -initial[:, (0, 2), 2]
        forward = torch.where(forward.abs().sum(-1, keepdim=True) > 0, forward, start[:, None])
        before = forward.gather(1, tree["back"][..., None].expand(-1, -1, 2))
        openings = exits[v]
        angles = relative(openings, forward[..., None, :])
        branches = self.exits(angles).masked_fill((openings == 0).all(-1, keepdim=True), 0).sum(-2)
        # Count visits using only events preceding the arrival in question.
        past = v[:, :t]
        seen = (past[:, :, None] == past[:, None, :]).tril(-1).sum(2)
        seen = torch.cat((seen, visits), 1)
        features = torch.cat((
            relative(delta[..., (0, 2)], before), delta[..., 1:2],
            relative(forward, before), tree["lengths"].log1p()[..., None],
            seen.float().log1p()[..., None], forward,
        ), -1)
        x = m.local[m.rows[v]] + self.event(features) + self.forks(branches)
        x = x + self.step(tree["time"].clamp_max(self.budget))
        mask = ancestry(tree, parent, self.budget)
        for layer in self.blocks:
            x = layer(x, visible=mask)
        return self.norm(x), mask[:, t:, t:], forward[:, t:]


class FullReader(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.language = Language(config)
        d, h, p = config["hidden_dim"], config["attention_heads"], config["dropout"]
        self.spatial = mlp(10, d//2, d)
        self.pose = mlp(10, d//2, d)
        self.rounds = nn.ModuleList(nn.ModuleList([Block(d, h, p), Block(d, h, p)])
                                    for _ in range(config["interaction_rounds"]))
        self.norm = nn.LayerNorm(d)

    def forward(self, m, words, valid, history, history_mask, current, pos, rotation,
                distance, visits, budget_left):
        delta = (m.xyz[None] - pos[:, None]) @ rotation
        delta = delta.float().masked_fill(~m.valid[None, :, None], 0)
        r = delta.norm(dim=2, keepdim=True)
        reach = distance.isfinite()
        physical = torch.stack((distance.masked_fill(~reach, 0).log1p(), reach.float(),
                                visits.float().log1p()), -1)
        extras = delta.new_zeros(delta.size(0), delta.size(1), 3)
        extras[:, m.rows] = physical
        space = torch.cat((delta / (1+r), r.log1p(), delta / r.clamp_min(1e-5), extras), -1)
        location = self.spatial(space)
        graph = m.local[None] + location
        native = m.native[None] + location
        pose = self.pose(torch.cat((rotation.flatten(1), budget_left[:, None].float().log1p()), 1))
        state = (pose + m.local[current])[:, None]
        task = torch.cat((state, words), 1)
        visible = F.pad(valid, (1, 0), value=True)
        mask = F.pad(history_mask, (2*len(m.local), 0), value=True)
        for read, ground in self.rounds:
            task = read(task, torch.cat((native, graph, history), 1), mask[:, None])
            graph = ground(graph, torch.cat((task, history), 1),
                           torch.cat((visible, history_mask), 1)[:, None])
        return self.norm(task), visible, self.norm(graph[:, m.rows])


class JointNavigation(nn.Module):
    def __init__(self, d, h, p, budget):
        super().__init__()
        self.budget = budget
        self.arrival = Block(d, h, p)
        self.path = nn.Linear(d, d)
        self.salience = nn.Linear(d, 1)
        self.route = nn.Sequential(nn.LayerNorm(d), mlp(d, d, d, p), nn.LayerNorm(d))
        self.destination = nn.Sequential(nn.LayerNorm(d), mlp(d, d, d, p), nn.LayerNorm(d))
        self.geometry = nn.Linear(d, 3)
        # Start neutral. A random direction multiplied by a 50 m corridor
        # would overwhelm every semantic logit before the first update.
        nn.init.zeros_(self.geometry.weight)
        nn.init.zeros_(self.geometry.bias)
        self.route_score = nn.Linear(d, 1)
        self.goal_score = nn.Linear(d, 1)
        self.key = nn.Linear(d, d)
        self.query = nn.Linear(d, d)
        self.stop = mlp(3*d, d, 1, p)
        self.gate = nn.Linear(d, 1)

    def forward(self, xyz, task, valid, nodes, here, history, events, paths, heading):
        state = task[:, 0]
        row = torch.arange(len(here), device=here.device)
        stop = self.stop(torch.cat((state, nodes[row, here], history), 1)).squeeze(-1)
        # A destination queries the ordered events on each branch. Pool keys
        # of the causally contextualized arrivals before their bilinear product
        # with each goal. No [batch, N, N, width] tensor or region shortlist.
        events = self.arrival(events + nodes, task, valid[:, None])
        weights = self.salience(events).float().sigmoid()
        keys = torch.cat((weights * self.path(events), weights), -1)
        events_sum = torch.bmm(paths.to(events.dtype), keys).float()
        context = events_sum[..., :-1] / events_sum[..., -1:].clamp_min(1e-6)
        route = self.route(events + context)
        goal = self.destination(nodes + state[:, None])
        direction, penalty = self.geometry(route).float().split((2, 1), -1)
        f, r = (direction.tanh() / 5).unbind(2)
        fx, fz = heading.unbind(2)
        look = torch.stack((f*fx - r*fz, f*fz + r*fx), -1)
        # Encode egocentric direction w -> g as two low rank terms.
        pos = xyz[:, (0, 2)] - xyz[:, (0, 2)].mean(0)
        local = self.route_score(route).float() - (look * pos).sum(-1, keepdim=True)
        key = self.key(route).float() / route.size(-1)**.5
        query = self.query(goal).float()
        one = torch.ones_like(local)
        key = torch.cat((key, local, one, look), 2)
        query = torch.cat((query, one, self.goal_score(goal).float(), pos.expand(len(state), -1, -1)), 2)
        return key, query, penalty.squeeze(-1), stop.float(), self.gate(state).float()


def prior_columns(evidence, gate, sizes, memory):
    """Learn how much of the previous complete distribution survives this step."""
    def bias(previous, blend):
        return blend.sigmoid() * (previous * previous.size(1)).log1p()
    if memory is not None:
        if list(sizes) != [1]*len(evidence) or memory.goal.shape != evidence.shape:
            raise ValueError("Wrong number of active trajectories")
        return bias(memory.goal, gate)
    prior = torch.zeros_like(evidence)
    if max(sizes) == 1:
        return prior
    starts = list(accumulate(sizes, initial=0))[:-1]
    for j in range(1, max(sizes)):
        ids = torch.as_tensor([a+j for a, s in zip(starts, sizes, strict=True) if s > j],
                              device=gate.device)
        prev = (evidence[ids-1] + prior[ids-1]).softmax(1)
        prior = prior.index_copy(0, ids, bias(prev, gate[ids]))
    return prior


def score_pairs(key, query, scale, meters, hops, remaining):
    s = torch.bmm(key.float(), query.float().transpose(1, 2))
    s = s + scale[:, :, None] * meters.masked_fill(~meters.isfinite(), 0).log1p()
    valid = hops[None] <= remaining[:, :, None]
    # Finite floor inside reductions prevents NaN derivatives on empty rows.
    return s.masked_fill(~valid, -1.e30)


def marginals(key, query, scale, meters, hops, remaining, gate, sizes, memory):
    # Stream over independent states, never over a subset of allowed targets.
    # Recompute large score tiles on backward, retaining only the 1-D marginals.
    n = key.size(1)
    chunk = max(1, 24_000_000 // (n*n))
    large = len(key)*n*n > 30_000_000
    def reduce(k, q, s, r, prior=None):
        z = score_pairs(k, q, s, meters, hops, r)
        if prior is None:
            return z.logsumexp(1)
        return (z+prior[:, None]).logsumexp(2)
    def tiles(prior=None):
        result = []
        for i in range(0, len(key), chunk):
            sl = slice(i, i+chunk)
            args = key[sl], query[sl], scale[sl], remaining[sl], None if prior is None else prior[sl]
            result.append(checkpoint(reduce, *args, use_reentrant=False) if large and torch.is_grad_enabled()
                          else reduce(*args))
        return torch.cat(result)
    columns = tiles()
    prior = prior_columns(columns, gate, sizes, memory)
    points = tiles(prior)
    goal = columns + prior
    return points.masked_fill(remaining < 0, -torch.inf), goal, prior


class KeypointPolicy(nn.Module):
    def __init__(self, c):
        super().__init__()
        cfg = c["model"]
        d, h, p = cfg["hidden_dim"], cfg["attention_heads"], cfg["dropout"]
        self.initial_goal_share = c["training"]["initial_goal_share"]
        self.compare_routes = c["training"]["compare_routes"]
        budget = c["policy"]["edge_budget"]
        self.history = RouteHistory(d, h, p, c["history"]["num_layers"], budget)
        self.reader = FullReader(cfg)
        self.navigation = JointNavigation(d, h, p, budget)

    def encode(self, m):
        return Encoded(m)

    def groups(self):
        return {"history": (self.history,), "language": (self.reader.language,),
                "map_read": (self.reader.rounds, self.reader.spatial, self.reader.pose, self.reader.norm),
                "segment": (self.navigation.arrival, self.navigation.path, self.navigation.route,
                            self.navigation.salience, self.navigation.key, self.navigation.route_score),
                "destination": (self.navigation.query, self.navigation.goal_score,
                                self.navigation.destination, self.navigation.geometry, self.navigation.gate),
                "stop": (self.navigation.stop,)}

    def parameter_counts(self):
        counts = {name: sum(p.numel() for layer in group for p in layer.parameters())
                  for name, group in self.groups().items()}
        total = sum(counts.values())
        if total != sum(p.numel() for p in self.parameters()):
            raise ValueError("Unaccounted parameter")
        return {"total": total, "modules": counts}

    def features(self, m, x, words, start, end):
        sl = slice(start, end)
        tree = {k: v[sl] if torch.is_tensor(v) else v for k, v in x["tree"].items()}
        parent = x["predecessor"][sl]
        history, paths, heading = self.history(m, tree, parent, x["initial_rotation"][sl], x["visits"][sl])
        prefix = tree["valid"]
        t = prefix.size(1)
        row = torch.arange(end-start, device=m.rows.device)
        here = tree["nodes"][row, tree["prefix"]-1]
        episode = x["episode"][sl]
        task, valid, nodes = self.reader(
            m, words[episode], x["mask"][episode], history[:, :t], prefix,
            m.rows[here], x["position"][sl], x["rotation"][sl],
            x["geodesic"][sl], x["visits"][sl], self.navigation.budget-x["edges"][sl])
        return self.navigation(m.xyz[m.rows], task, valid, nodes, here,
                               history[row, tree["prefix"]-1], history[:, t:], paths, heading)

    def forward(self, encoded, x, memory=None):
        m = encoded.memory
        tree = x["tree"]
        budget = self.navigation.budget
        n = len(m.rows)
        count = len(x["episode"])
        max_rows = max(1, min(60_000//len(m.local), 24_000_000//(n*n)))
        large = count*n*n > 30_000_000 or count*len(m.local) > 60_000
        with torch.autocast(m.xyz.device.type, dtype=torch.bfloat16, enabled=m.xyz.is_cuda):
            words, _ = self.reader.language(x["words"], x["mask"])
            parts = []
            for start in range(0, count, max_rows):
                args = m, x, words, start, min(count, start + max_rows)
                parts.append(checkpoint(self.features, *args, use_reentrant=False)
                             if large and torch.is_grad_enabled() else self.features(*args))
            key, query, scale, stop, gate = (torch.cat(part) for part in zip(*parts, strict=True))
        with torch.autocast(m.xyz.device.type, enabled=False):
            here = tree["nodes"].gather(1, tree["prefix"][:, None]-1)
            remaining = budget - x["edges"][:, None] - tree["depth"]
            remaining = remaining.masked_fill((tree["depth"] == 0) | ~x["accessible"], -1)
            meters, hops, _ = device_roads(m.index, m.rows.device)
            points, goal, prior = marginals(key, query, scale, meters, hops, remaining, gate,
                                             x["episode_sizes"], memory)
            # If no nonempty continuation can return to the current point, it
            # remains a valid destination by stopping here. Never invent a GO.
            terminal = torch.zeros_like(goal, dtype=torch.bool).scatter_(1, here, True)
            goal = torch.where(terminal & (goal < -1.e25), torch.zeros_like(goal), goal)
            goal = goal.masked_fill(goal < -1.e25, -torch.inf)
        return Prediction(encoded, points, m.rows[here[:, 0]], goal, stop, PlanMemory(goal.softmax(1)),
                          key, query, scale, prior, remaining)
