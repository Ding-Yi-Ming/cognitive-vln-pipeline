"""Jointly denoise and compare endpoint-conditioned walks in the navigation policy."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from keypoint_layers import Block
from keypoint_world import DIM, prepare_scene, trace


def endpoints(goal, nearby, limit=5):
    """Modes of the directed stop distribution, with no teacher injection.

    A suppressed node can still support another mode. Only the centres have
    to be distinct. The prior remains differentiable through all support nodes.
    """
    with torch.autocast(goal.device.type, enabled=False):
        mass = goal.float().softmax(1) @ nearby.T
        with torch.no_grad():
            available = goal.isfinite()
            columns, keep = [], []
            for _ in range(limit):
                best = mass.masked_fill(~available, -torch.inf).amax(1, keepdim=True)
                ties = available & (mass == best)
                pick = goal.masked_fill(~ties, -torch.inf).argmax(1)
                keep.append(available.any(1))
                # Duplicate the first legal walk in padding, then hide it from
                # all other routes, the posterior and every loss.
                if columns:
                    pick = torch.where(keep[-1], pick, columns[0])
                columns.append(pick)
                available &= ~(nearby[pick].bool() | nearby.T[pick].bool())
            ids = torch.stack(columns, 1)
            valid = torch.stack(keep, 1)
        log_mass = mass.gather(1, ids).clamp_min(1.e-30).log()
        return ids, valid, log_mass.masked_fill(~valid, -torch.inf)


@torch.no_grad()
def walk(scores, prefix, done, lengths, here, end, paths):
    """Project the parallel draft onto directed, executable legs.

    The current prefix is immutable. At each unknown slot retain only sites
    from which the proposed end is still reachable. Reaching it early ends
    this draft. The loop is over decoder positions, not graph edges.
    """
    reach = paths[..., 3]
    to_goal = reach.T[end] >= 0
    source = here
    size = lengths
    draft = []
    for j in range(scores.size(1)):
        legal = (reach[source] >= 0) & to_goal
        legal.scatter_(1, source[:, None], False)
        logits = scores[:, j].masked_fill(~legal, -torch.inf)
        best, node = logits.max(1)
        node = torch.where((j < size - 1) & best.isfinite(), node, end)
        size = torch.where((j >= done) & (j < size - 1) & (node == end), j+1, size)
        source = torch.where(j >= done, node, source)
        draft.append(torch.where(j < done, prefix[:, j], source))
    return torch.stack(draft, 1), size


@dataclass
class Routes:
    ends: torch.Tensor
    valid: torch.Tensor
    prior: torch.Tensor
    scores: torch.Tensor
    points: torch.Tensor
    lengths: torch.Tensor
    horizon: torch.Tensor
    actions: torch.Tensor

    def select(self, done):
        row = torch.arange(len(done), device=done.device)
        best = self.scores.argmax(1)
        return self.points[row, best, done], self.lengths[row, best], self.ends[row, best]

    def record(self):
        return (self.ends.masked_fill(~self.valid, -1), self.prior, self.scores, self.points)


class JointRoutes(nn.Module):
    """Read the ordered map observations against the command, then across walks.

    Both the initial and revised drafts use the same layers. The first read
    feeds back into the shared diffusion pointer. The second scores precisely
    the revised walks from which the next action will be dispatched.
    """

    def __init__(self, limit=5):
        super().__init__()
        self.limit = limit
        self.align = Block(DIM, 4, 0.)
        self.collect = Block(DIM, 4, 0.)
        self.compare = Block(DIM, 4, 0.)
        self.norm = nn.LayerNorm(DIM)
        self.feedback = nn.Linear(DIM, DIM, bias=False)
        self.support = nn.Linear(DIM, 1, bias=False)
        nn.init.zeros_(self.feedback.weight)
        nn.init.normal_(self.support.weight, std=.001)

    def forward(self, policy, state, owner, d, prefix, done, nearby):
        ends, valid, prior = endpoints(d.goal, nearby, self.limit)
        b, k = ends.shape
        device = ends.device
        row = torch.arange(b*k, device=device)
        who = owner.repeat_interleave(k)
        step = done.repeat_interleave(k)
        stop = ends.flatten()
        here = d.here.repeat_interleave(k)
        nav = policy.navigation
        layer = nav.refine
        m = state.map_memory
        keys = state.keys[owner]
        nodes = state.nodes[owner]
        # Replace the expectation in the task token by this specific proposal.
        # No full map is replicated for each hypothesis.
        mean = torch.bmm(d.goal.softmax(1)[:, None], nodes)
        shift = policy.condition(state.nodes[who, stop].view(b, k, -1) - mean)
        task = (d.task[:, :1] + shift).flatten(0, 1)
        task = torch.cat((task[:, None], d.task[:, 1:].repeat_interleave(k, 0)), 1)
        # Reuse the trained remaining-position projection for each end.
        delta = F.linear(shift, nav.count.weight).float()
        relative = torch.arange(delta.size(2), device=device) - done[:, None]
        delta = delta.gather(2, relative.clamp_min(0)[:, None].expand(-1, k, -1))
        horizon = d.lengths[:, None] + delta
        lengths = horizon.flatten(0, 1).argmax(1) + 1
        width = int(lengths.max())
        pos = torch.arange(width, device=device)
        past = F.pad(prefix[:, :width], (0, max(0, width-prefix.size(1))), value=-1)
        past = past.masked_fill(pos >= done[:, None], -1).repeat_interleave(k, 0)
        tokens = past.scatter(1, lengths[:, None]-1, stop[:, None])
        x, raw = nav(state, tokens, lengths, who, keys=keys, draws=k,
                     conditioned_task=task, return_initial=True)
        words = layer.text(task)
        mask = state.valid[who, None]
        action = layer.action(x) + layer.slot.weight[:width]
        action = layer.read(action, words, mask)
        if not hasattr(m.index, "_route_observations"):
            m.index._route_observations = prepare_scene(m)
        paths = m.index._route_observations[0]

        def inspect(logits):
            draft, sizes = walk(logits, past, step, lengths, here, stop, paths)
            active = pos < sizes[:, None]
            facts = trace(m, state.here[who], state.rotation[who], draft, active)
            # Keep a differentiable connection from the choice of route to
            # the intermediate pointer, in addition to the physical hard walk.
            point = state.nodes[who[:, None], draft]
            if torch.is_grad_enabled():
                middle = (pos >= step[:, None]) & (pos < sizes[:, None]-1)
                reach = paths[..., 3]
                origin = facts.cols[..., 0]
                legal = (reach[origin] >= 0) & (reach.T[stop, None] >= 0)
                legal.scatter_(2, origin[..., None], False)
                prob = logits.masked_fill(~legal, -torch.inf).masked_fill(~middle[..., None], 0.).softmax(-1)
                soft = torch.bmm(prob.view(b, k*width, -1), nodes).reshape(b*k, width, -1)
                point = point + (soft - soft.detach()) * middle[..., None]
            query = action + layer.action(point)
            events = layer.evidence(m, facts, query)
            events = events + layer.unknown + layer.site + query[..., None, :]
            mixed, _ = layer.couple(query, events, active, facts.active)
            # Each ordered step re-reads the words after seeing its own turns
            # and local objects. Padding never participates in the comparison.
            aligned = self.align(mixed, words, mask)
            summary = self.collect(aligned[row, sizes-1][:, None], aligned, active[:, None])
            joint = self.compare(summary.view(b, k, DIM), visible=valid[:, None])
            return self.norm(joint), aligned, facts, draft, sizes

        joint, aligned, facts, _, _ = inspect(raw)
        refined = aligned + self.feedback(joint).reshape(b*k, 1, DIM)
        logits = layer.correct(m, facts, refined, raw, keys, k)
        joint, _, _, points, sizes = inspect(logits)
        scores = prior + self.support(joint).squeeze(-1).float()
        points = points.masked_fill(pos >= sizes[:, None], -1).view(b, k, width)
        allowed = d.possible()[:, None] & (paths[..., 3].T[ends] >= 0)
        actions = logits[row, step].view(b, k, -1).masked_fill(~allowed, -torch.inf)
        return Routes(ends, valid, prior, scores, points, sizes.view(b, k), horizon, actions)


def route_targets(routes, sites, targets, done):
    """Use only actual fine hits. Uncovered rows still train the full-map losses."""
    positive = (routes.ends[..., None] == sites[:, None]).any(2) & routes.valid
    covered = positive.any(1)
    scores = routes.scores
    numerator = scores.masked_fill(~positive, -torch.inf)
    # No logsumexp over an empty set, including in backward.
    nll = scores.logsumexp(1) - torch.where(covered[:, None], numerator, scores).logsumexp(1)
    last = (targets >= 0).sum(1) - 1
    length = -routes.horizon.log_softmax(2).gather(
        2, last[:, None, None].expand(-1, scores.size(1), 1)).squeeze(2)
    following = targets.gather(1, done[:, None]).expand_as(scores)
    moves = positive & (done < last)[:, None] & (routes.lengths > done[:, None]+1)
    # Another accurate stop may be across a one-way edge. Never ask for a
    # demonstrated turn that could no longer reach this particular endpoint.
    moves &= routes.actions.gather(2, following[..., None]).squeeze(2).isfinite()
    logp = routes.actions.masked_fill(~moves[..., None], 0.).log_softmax(2)
    action = -logp.gather(2, following[..., None]).squeeze(2)
    auxiliary = (length.masked_fill(~positive, 0.) + action.masked_fill(~moves, 0.)).sum(1)
    return nll, auxiliary / positive.sum(1).clamp_min(1), positive


def route_supervision(policy, state, reads, chosen, counts, targets, sites, nearby, audit):
    """Sample one real decision per command, alternating departures and arrivals."""
    owner = torch.arange(len(targets), device=targets.device)
    use = torch.where(torch.rand(len(owner), device=owner.device) < .5, owner, chosen)
    # A departure's confirmed prefix is empty. Discard the teacher suffix
    # before calling the decoder, including the demonstrated end and length.
    d = reads.select(use)
    done = counts[use]
    prefix = targets.masked_fill(torch.arange(targets.size(1), device=owner.device) >= done[:, None], -1)
    routes = policy.routes(policy, state, owner, d, prefix, done, nearby)
    nll, aux, positive = route_targets(routes, sites, targets, done)
    covered = positive.any(1)
    denom = covered.sum().clamp_min(1)
    rank = nll.sum() / denom
    route = aux.sum() / denom
    pick = routes.scores.argmax(1)
    stats = dict(joint_rank=rank.detach(), joint_plan=route.detach(),
                 joint_coverage=covered.float().mean(), joint_before=positive[:, 0].float().mean(),
                 joint_after=positive[owner, pick].float().mean())
    proof = {}
    if audit:
        if (not routes.valid[:, 0].all() or not torch.isfinite(rank + route)
                or not torch.isfinite(routes.scores[routes.valid]).all()):
            raise ValueError("Invalid joint route supervision")
        proof = dict(done=done.tolist(), ends=routes.ends.masked_fill(~routes.valid, -1).tolist(),
                     paths=routes.points.tolist(), positive=positive.tolist(), selected=pick.tolist(),
                     nll=nll.detach().tolist())
    return .5 * rank + .25 * route, stats, proof
