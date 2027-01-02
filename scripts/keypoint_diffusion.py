"""Masked diffusion over a scene's walkable nodes, with independent STOP.

The vocabulary is rebuilt from the grounded map on each read. Node numbers
are indices, never regression targets or parameters shared across buildings.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from keypoint_layers import Block
from keypoint_paths import PointIndex


@dataclass
class RouteContext:
    index: PointIndex
    task: torch.Tensor
    valid: torch.Tensor
    nodes: torch.Tensor
    here: torch.Tensor
    depth: torch.Tensor | None
    reachable: torch.Tensor
    remaining: torch.Tensor | None
    stop: torch.Tensor | None


def read_routes(policy, encoded, x):
    """Use the existing map, language, history and STOP parameters, once per decision."""
    m = encoded.memory
    words, _ = policy.reader.language(x["words"], x["mask"])
    task, valid, nodes, here, history, *_ = policy.read_map(
        m, x, words, 0, len(x["episode"]), prefix_only=True,
    )
    stop = policy.navigation.stop_logit(task, nodes, here, history)
    return RouteContext(m.index, task, valid, nodes, here, x["tree"]["depth"],
                        x["accessible"], policy.navigation.budget - x["edges"], stop.float())


@dataclass(frozen=True)
class Route:
    # Graph rows, not compact geometry columns. Edges exclude the initial node.
    points: tuple
    arrivals: tuple


def executable(index, start, columns, remaining):
    """Expand with the deployed, directed shortest-path rule, including its tie breaks."""
    if not columns or start not in index.column:
        return None
    points, arrivals = [], []
    for col in columns:
        if not 0 <= col < len(index.rows):
            return None
        target = int(index.rows[col])
        if target == start:
            return None
        try:
            path = index.path(start, target)
        except ValueError:  # A later leg can be unreachable even if both points were visible.
            return None
        if len(arrivals) + len(path) > remaining:
            return None
        arrivals.extend(path)
        points.append(target)
        start = target
    return Route(tuple(points), tuple(arrivals))


def route_labels(index, segments, device):
    """Suffixes of the sampled legal segmentation. Never fed into read_routes."""
    suffixes = []
    for seg in segments:
        # A history probe can end at a nonterminal state. It has no known
        # suffix and must not turn into a positive STOP example.
        if not seg.samples or seg.samples[-1]["t"] != len(seg.events) - 1:
            raise ValueError("A complete demonstration is required for route labels")
        track = [u for _, u in seg.events]
        for a, b in zip(seg.samples, seg.samples[1:]):
            i, j = a["t"], b["t"]
            if (not 0 <= i < j < len(track) or track[i] != a["node"] or track[j] != b["node"]
                    or list(index.path(a["node"], b["node"])) != track[i+1:j+1]):
                raise ValueError("Keypoints must reproduce the demonstrated path in order")
        points = [index.column[s["node"]] for s in seg.samples]
        suffixes.extend(torch.tensor(points[j+1:], dtype=torch.long) for j in range(len(points)))
    return nn.utils.rnn.pad_sequence(suffixes, batch_first=True, padding_value=-1).to(device)


def corrupt(targets, lengths):
    """Integrate the uniform noise rate by drawing the masked count uniformly.

    For length L, integrating Bernoulli(t) masks with inverse-t loss weight
    gives a uniform k in 1..L, then a uniform k-subset and its mean loss.
    Short sequences thus always get supervision, padding and STOP never do.
    """
    slots = torch.arange(targets.size(1), device=targets.device)
    valid = slots < lengths[:, None]
    k = (torch.rand(len(lengths), device=targets.device) * lengths).long() + 1
    rand = torch.rand(targets.shape, device=targets.device).masked_fill(~valid, 2.)
    hidden = valid & (rand.argsort(1).argsort(1) < k[:, None])
    return targets.masked_fill(hidden, -1), hidden


@dataclass(frozen=True)
class Proposals:
    stop: bool
    routes: tuple


def route_slots(config):
    """Decoder positions count predicted waypoints, never physical path edges."""
    policy = config["policy"]
    if "route_slots" in policy:
        return policy["route_slots"]
    return policy["edge_budget"]


class NodeDiffusion(nn.Module):
    """Denoise all future positions together with a map-dependent pointer head."""

    def __init__(self, config):
        super().__init__()
        cfg = config["model"]
        d, h, p = cfg["hidden_dim"], cfg["attention_heads"], cfg["dropout"]
        slots = route_slots(config)
        self.count = nn.Linear(d, slots)
        self.position = nn.Embedding(slots, d)
        self.to_end = nn.Embedding(slots, d)
        self.mask = nn.Parameter(torch.randn(d) * d**-.5)
        self.mix = nn.ModuleList(nn.ModuleList((Block(d, h, p), Block(d, h, p)))
                                 for _ in range(cfg["interaction_rounds"]))
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.key = nn.Linear(d, d)

    def lengths(self, state):
        # A positive length is conditional on GO. Never use a zero length as STOP.
        counts = self.count(state.task[:, 0]).float()
        if state.remaining is None:
            return counts
        slots = torch.arange(counts.size(1), device=counts.device)
        return counts.masked_fill(slots[None] >= state.remaining[:, None], -torch.inf)

    def forward(self, state, tokens, lengths, owner, *, keys=None, draws=1, conditioned_task=None,
                teaching=None, projected_task=None, output_slot=None, goal=None, return_initial=False):
        """Each row is one noisy route. Several routes may share one map read."""
        slots = torch.arange(tokens.size(1), device=tokens.device)
        left = lengths[:, None] - 1 - slots
        known = state.nodes[owner[:, None], tokens.clamp_min(0)]
        x = torch.where((tokens >= 0)[..., None], known, self.mask)
        if goal is not None:
            # Represent the last slot by the full predicted distribution in
            # node-feature space, never by a target ID or an irrevocable stop.
            expected = torch.bmm(goal.float().softmax(-1)[:, None], state.nodes[owner])
            x = torch.where((left == 0)[..., None], expected, x)
        x = x + self.position(slots) + self.to_end(left.clamp_min(0))
        task = state.task[owner] if conditioned_task is None else conditioned_task
        active = left >= 0
        visible = state.valid[owner, None]
        for i, (attend, ground) in enumerate(self.mix):
            x = attend(x, visible=active[:, None])
            kv = None if projected_task is None else projected_task[i]
            x = ground(x, task, visible, projected=kv)
        # Keep map keys shared across proposals and denoising steps.
        if keys is None:
            keys = self.key(state.nodes[owner[::draws]])
        q = self.query(x).reshape(len(keys), draws * tokens.size(1), -1)
        scores = torch.bmm(q, keys.transpose(1, 2)).float() / q.size(-1)**.5
        scores = scores.reshape(len(tokens), tokens.size(1), -1)
        # Only physical nodes ever have columns. Reachability from the start
        # is necessary for every slot. For the first leg we know exact depths.
        scores = scores.masked_fill(~state.reachable[owner, None], -torch.inf)
        if state.remaining is None:
            scores[:, 0].scatter_(1, state.here[owner, None], -torch.inf)
        else:
            depth = state.depth[owner]
            too_far = depth + lengths[:, None] - 1 > state.remaining[owner, None]
            scores[:, 0].masked_fill_((depth == 0) | too_far, -torch.inf)
        if goal is not None:
            # The hypothetical walk must follow the same goal belief that
            # conditions its intermediate points. Its last slot has no vote.
            scores = torch.where((left == 0)[..., None], goal[:, None], scores)
        if return_initial:
            # A joint read over several ends needs the per-slot queries before
            # map feedback. In this case the caller runs the shared refiner.
            return x, scores
        if hasattr(self, "refine"):
            scores = self.refine(state, x, scores, tokens, active, owner, keys, draws, task, teaching,
                                 output_slot=output_slot)
        elif output_slot is not None:
            scores = scores[:, output_slot:output_slot+1]
        return scores

    def loss(self, state, targets, stop_mask):
        """Per-decision losses. Use the demonstration's existing early-STOP mask."""
        lengths = (targets >= 0).sum(1)
        if lengths.shape != state.stop.shape or stop_mask.shape != lengths.shape:
            raise ValueError("Decision/label mismatch")
        stop = F.binary_cross_entropy_with_logits(state.stop, (lengths == 0).float(),
                                                  reduction="none").masked_fill(~stop_mask, 0.)
        moving = (lengths > 0).nonzero().flatten()
        blank = torch.zeros_like(stop)
        if not moving.numel():
            return stop, blank, blank
        count = lengths[moving]
        length_loss = F.cross_entropy(self.lengths(state)[moving], count-1, reduction="none")
        clean = targets[moving]
        noisy, hidden = corrupt(clean, count)
        scores = self(state, noisy, count, moving)
        ce = F.cross_entropy(scores.transpose(1, 2), clean.masked_fill(~hidden, -1),
                             ignore_index=-1, reduction="none")
        denoise = ce.sum(1) / hidden.sum(1)
        return stop, blank.index_add(0, moving, length_loss), blank.index_add(0, moving, denoise)

    @torch.no_grad()
    def propose(self, state, draws, rounds):
        """One greedy lane plus stochastic alternatives. No labels or target poses."""
        if draws < 1 or rounds < 1:
            raise ValueError("Positive proposal and denoising counts required")
        if self.training:
            raise ValueError("Disable dropout before generating routes")
        stop = state.stop >= 0
        can_move = (state.reachable & (state.depth > 0) &
                    (state.depth <= state.remaining[:, None])).any(1)
        active = (~stop & can_move).nonzero().flatten()
        unique = [{} for _ in range(len(stop))]
        if active.numel():
            owner = active.repeat_interleave(draws)
            keys = self.key(state.nodes[active])
            logits = self.lengths(state)[active]
            lengths = logits.argmax(1, keepdim=True)
            if draws > 1:
                extra = torch.multinomial(logits.softmax(1), draws-1, replacement=True)
                lengths = torch.cat((lengths, extra), 1)
            lengths = lengths.flatten() + 1
            size = int(lengths.max())
            slots = torch.arange(size, device=owner.device)
            tokens = owner.new_full((len(owner), size), -1)
            # Fill the most confident positions first and revisit the remaining
            # masks bidirectionally. The clean sequence may include a return.
            for iteration in range(min(rounds, size)):
                scores = self(state, tokens, lengths, owner, keys=keys, draws=draws)
                probs = scores.softmax(-1)
                choices = scores.argmax(-1)
                if draws > 1:
                    random = torch.arange(len(owner), device=owner.device) % draws != 0
                    flat = probs[random].flatten(0, 1)
                    choices[random] = torch.multinomial(flat, 1).view(-1, size)
                confidence = probs.gather(2, choices[..., None]).squeeze(2)
                pending = (tokens < 0) & (slots < lengths[:, None])
                order = confidence.masked_fill(~pending, -1.).argsort(1, descending=True)
                take = torch.div(lengths + rounds - 1 - iteration, rounds, rounding_mode="floor")
                update = pending & (order.argsort(1) < take[:, None])
                tokens = torch.where(update, choices, tokens)
            starts = state.here.tolist()
            budget = state.remaining.tolist()
            for i, seq, k in zip(owner.tolist(), tokens.tolist(), lengths.tolist(), strict=True):
                route = executable(state.index, int(state.index.rows[starts[i]]), seq[:k], budget[i])
                if route is not None:
                    unique[i].setdefault(route.arrivals, route)
        # A rejected candidate is never treated as a request to stop.
        return [Proposals(s, tuple(rows.values())) for s, rows in zip(stop.tolist(), unique, strict=True)]
