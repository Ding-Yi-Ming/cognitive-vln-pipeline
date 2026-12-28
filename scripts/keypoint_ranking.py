"""Score executed, ordered map routes before departure. No goals at inference."""

from dataclasses import dataclass
from itertools import groupby
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from keypoint_layers import mlp
from keypoint_paths import alignment_cost

# One deterministic anchor plus four stochastic masked completions.
DRAWS = 4
INTERVAL = 8
WARMUP = 300
TRACKING = .5
WEIGHT = .5
EVAL_SEED = 240923


@dataclass(frozen=True)
class Proposal:
    points: tuple
    route: tuple
    complete: bool


def expand(index, start, plan, budget):
    """Follow the real directed shortest paths, respecting the physical edge budget."""
    if plan is None:
        return Proposal((), (start,), False)
    route = [start]
    for u, _ in groupby(plan):
        leg = index.path(route[-1], u)
        left = budget + 1 - len(route)
        route.extend(leg[:left])
        if len(leg) > left:
            return Proposal(plan, tuple(route), False)
    return Proposal(plan, tuple(route), True)


@torch.no_grad()
def propose(net, state, starts, geometry, seed):
    from keypoint_grpo import sample

    if net.training or len(starts) != len(state.here):
        raise ValueError("Expected one start per proposal group with dropout disabled")
    generator = torch.Generator(device=state.here.device)
    generator.manual_seed(EVAL_SEED if seed is None else seed)
    anchor = net.plan(state, geometry=geometry)
    sampled, _, _ = sample(net, state, geometry, generator, shared_noise=seed is None)
    return [[expand(state.index, e.node, seq, net.budget)
             for seq in [anchor[i], *sampled[i*DRAWS:(i+1)*DRAWS]]]
            for i, e in enumerate(starts)]


class RouteCritic(nn.Module):
    """Reuse the denoiser's attention on complete paths including intermediate nodes."""

    def __init__(self, model):
        super().__init__()
        d = model["hidden_dim"]
        self.position = mlp(4, d, d)
        self.norm = nn.LayerNorm(d)
        self.predict = mlp(2*d + 1, d, 2, model["dropout"])

    def forward(self, state, layers, groups, nearby):
        n = len(groups)
        k = len(groups[0])
        if n != len(state.task) or not k or any(len(g) != k for g in groups):
            raise ValueError("Expected equally many paths for each instruction")
        index = state.index
        device = state.here.device
        paths = [q.route for g in groups for q in g]
        # No candidate index, sampling order or reference flag goes to the critic.
        ids = pad_sequence([torch.tensor([index.column[u] for u in path]) for path in paths],
                           batch_first=True, padding_value=-1).to(device, non_blocking=True)
        edge = pad_sequence([torch.tensor([0.] + [index.graph.edge(a, b).length
                             for a, b in zip(path, path[1:])], dtype=torch.float32)
                             for path in paths], batch_first=True).to(device, non_blocking=True)
        valid = ids >= 0
        owner = torch.arange(n, device=device).repeat_interleave(k)
        last = valid.sum(1) - 1
        distance = edge.cumsum(1)
        total = distance[:, -1:]
        frac = distance / total.clamp_min(.001)
        features = torch.stack((frac, distance.log1p(), (total-distance).log1p(), edge.log1p()), -1)
        x = state.nodes[owner[:, None], ids.clamp_min(0)] + self.position(features)
        for attend, ground in layers:
            x = attend(x, visible=valid[:, None])
            x = ground(x, state.task[owner], state.valid[owner, None])
        x = self.norm(x)
        pooled = x.masked_fill(~valid[..., None], 0.).sum(1) / (last[:, None] + 1)
        rows = torch.arange(len(x), device=device)
        end = x[rows, last]
        # Probability mass from the instruction-conditioned map read, never a label.
        coverage = (state.destination.float().softmax(-1)[owner] * nearby[ids[rows, last]]).sum(1)
        joined = torch.cat((pooled, end, coverage.clamp_min(1.e-7).log()[:, None]), -1)
        return self.predict(joined).float().view(n, k, 2)


def utility(logits):
    hit, track = logits.sigmoid().unbind(-1)
    return hit + TRACKING * track


def winners(scores, groups):
    """Exclude plans that cannot finish. Keep the anchor's real failure if none can."""
    feasible = torch.tensor([[r.complete for r in g] for g in groups], device=scores.device)
    if scores.shape != feasible.shape or not torch.isfinite(scores).all():
        raise ValueError("Invalid proposal scores")
    return scores.masked_fill(~feasible, -torch.inf).argmax(-1)


@torch.no_grad()
def choose(net, state, starts):
    from keypoint_plan import decision_geometry
    geom = decision_geometry(state.index, state.here.device, net.radius)
    groups = propose(net, state, starts, geom, None)
    values = utility(net.critic(state, net.navigation.mix, groups, geom[1]))
    selected = winners(values, groups).tolist()
    return [(grp[j].points, dict(chosen=j, scores=row, complete=[q.complete for q in grp],
                                 options=[[state.index.graph.ids[u] for u in q.points] for q in grp]))
            for grp, j, row in zip(groups, selected, values.tolist(), strict=True)]


def targets(index, groups, demos, stops, radius):
    """Supervise hit and trajectory agreement on training graphs only."""
    from scipy.spatial.distance import cdist
    from cognitive_vln.map_policy.scoring import resample

    def trace(nodes):
        p = [index.graph.xyz[nodes[0]]]
        for a, b in zip(nodes, nodes[1:]):
            p.extend(index.graph.edge(a, b).path[1:])
        return resample(p)

    result = []
    for g, d in zip(groups, demos, strict=True):
        if d.route[-1] not in stops[d.eid] or any(q.route[0] != d.route[0] for q in g):
            raise ValueError("Inconsistent training path or terminal set")
        reference = trace(d.route)
        labels = []
        for q in g:
            if not q.complete and not q.points:
                labels.append((0., 0.))
                continue
            cost = alignment_cost(cdist(trace(q.route), reference))
            labels.append((float(q.complete and q.route[-1] in stops[d.eid]),
                           math.exp(-cost/(radius * len(reference)))))
        result.append(labels)
    return result


def ranking_loss(logits, labels):
    """Calibrate each outcome and compare alternatives within the same instruction."""
    if labels.shape != logits.shape or labels.ndim != 3 or labels.shape[2] != 2:
        raise ValueError("Expected grouped outcome and route targets")
    desired = labels[..., 0] + TRACKING*labels[..., 1]
    distribution = (desired / .25).softmax(1)
    ranking = F.kl_div((utility(logits)/.25).log_softmax(1), distribution, reduction="batchmean")
    calibration = F.binary_cross_entropy_with_logits(logits, labels)
    return calibration + ranking


class Ranking:
    def __init__(self):
        self.geometry = {}

    def criterion(self, net, state, base, starts, demos, stops, seed, check):
        from keypoint_plan import decision_geometry
        if (not net.training or state.index is not base.index or any(
                d.scene != base.scene or d.eid != a.eid or d.route[0] != a.node
                for a, d in zip(starts, demos, strict=True))):
            raise ValueError("Expected aligned training-only examples")
        if base.scene not in self.geometry:
            self.geometry[base.scene] = decision_geometry(base.index, state.here.device, net.radius)
        geom = self.geometry[base.scene]
        net.eval()
        try:
            # Do not cache the no-grad parameter casts for the trainable critic.
            with torch.autocast(state.here.device.type, dtype=torch.bfloat16):
                groups = propose(net, state, starts, geom, seed)
        finally:
            net.train()
        # Real generated alternatives + one independently verified positive, never
        # presented to the generator. Scoring is permutation equivariant within a group.
        for g, d in zip(groups, demos, strict=True):
            g.append(Proposal((), tuple(d.route), True))
        with torch.autocast(state.here.device.type, dtype=torch.bfloat16):
            logits = net.critic(state, net.navigation.mix, groups, geom[1])
        labels = torch.tensor(targets(state.index, groups, demos, stops, net.radius),
                              dtype=torch.float32, device=logits.device)
        loss = ranking_loss(logits, labels)
        with torch.no_grad():
            values = utility(logits[:, :-1])
            y = labels[:, :-1, 0]
            eligible = [g[:-1] for g in groups]
            best = winners(values, eligible)
            evidence = {}
            if check:
                evidence = dict(selected=best.tolist(), scores=values.tolist(), labels=labels.tolist(),
                                plans=[[q.points for q in g] for g in eligible],
                                complete=[[q.complete for q in g] for g in eligible],
                                routes=[[q.route for q in g] for g in eligible])
            stats = dict(rank_batches=1, rank_groups=len(demos),
                         rank_available=int(y.amax(1).sum()), rank_anchor=int(y[:, 0].sum()),
                         rank_selected=int(y.gather(1, best[:, None]).sum()),
                         ranking_loss=float(loss.detach()))
        return loss, stats, evidence
