"""A single masked-diffusion plan at departure. No visual or intermediate feedback."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from cognitive_vln.map_policy.policy import Timer
from cognitive_vln.map_policy.rollout import initialize
from keypoint_diffusion import NodeDiffusion, RouteContext, corrupt
from keypoint_layers import Block
from keypoint_policy import Encoded, FullReader
from keypoint_plan_audit import plan_outcomes, verify_plan
from keypoint_rollout import Evaluation, execute


def departure(index, starts, device, budget, *, include_words=True):
    """Build the exact executor depth from each start without generating future histories."""
    current = [e.node for e in starts]
    distance, _, parents = index.routes(current)
    here = np.array([index.column[u] for u in current])
    depth = (np.arange(len(index.rows))[None] != here[:, None]).astype(np.int64)
    for _ in range(budget.bit_length()):
        depth += np.take_along_axis(depth, parents, axis=1)
        parents = np.take_along_axis(parents, parents, axis=1)
    depth[~np.isfinite(distance)] = budget + 1
    sizes = [len(e.words) for e in starts]
    words = pad_sequence([e.words for e in starts], batch_first=True) if include_words else None
    mask = torch.arange(max(sizes)) < torch.tensor(sizes)[:, None]
    rotation = Rotation.from_quat([e.rotation for e in starts]).as_matrix().astype(np.float32)
    return tuple(None if x is None else torch.as_tensor(x).to(device, non_blocking=True)
                 for x in (here, distance, depth, words, mask, rotation))


@lru_cache(maxsize=1)
@torch.inference_mode(False)
def decision_geometry(index, device, radius):
    """Directed distances from each possible stop to each possible destination."""
    # A train-scene probe may populate this cache before GRPO needs to save
    # nearby for its backward pass. Keep cached tensors usable in either order.
    return distance_masks(index.distances()[0], device, radius)


def distance_masks(distances, device, radius):
    reach = torch.as_tensor(np.isfinite(distances), device=device)
    nearby = torch.as_tensor(distances < radius, dtype=torch.float32, device=device)
    return reach, nearby


def destination_choice(logits, nearby):
    """Choose a legal stop covering the most predicted destination probability.

    Equal coverage favours the more likely individual node. This uses only
    graph distances and predictions, never episode goal or evaluation labels.
    """
    with torch.autocast(logits.device.type, enabled=False):
        legal = logits.isfinite()
        # Finished rows with no legal update are ignored by the caller.
        prob = logits.masked_fill(~legal.any(1, keepdim=True), 0.).float().softmax(-1)
        mass = (prob @ nearby.T).masked_fill(~legal, -torch.inf)
        winners = mass == mass.amax(1, keepdim=True)
        return logits.masked_fill(~winners, -torch.inf).argmax(1)


def destination_loss(logits, sites):
    """Likelihood of the full set of stops, before any segment has been chosen."""
    logp = logits.float().log_softmax(-1)
    accepted = logp.gather(1, sites.clamp_min(0)).masked_fill(sites < 0, -torch.inf)
    return -accepted.logsumexp(1)


@dataclass
class PlanContext(RouteContext):
    keys: torch.Tensor
    destination: torch.Tensor


def plan_losses(scores, targets, choices, supervision):
    """Exact sequence likelihood and acceptable-set likelihood for both views.

    The exact term retains the sampled executable sequence as a joint anchor.
    The spatial term averages over supervised turns and the goal separately,
    so a long route cannot dilute goal supervision to one of many slots.
    """
    batch, views, width = supervision.shape
    logp = scores.float().log_softmax(-1).reshape(batch, views, width, -1)
    labels = targets[:, None, :, None].expand(-1, views, -1, -1)
    point = -logp.gather(-1, labels.clamp_min(0)).squeeze(-1)
    exact = point.masked_fill(~supervision, 0.).sum(-1) / supervision.sum(-1).clamp_min(1)
    cols = choices[:, None].expand(-1, views, -1, -1)
    selected = logp.gather(-1, cols.clamp_min(0)).masked_fill(cols < 0, -torch.inf)
    # Padded rows have no eligible nodes. Avoid logsumexp over all -inf,
    # including in backward, even though the result is masked out.
    selected = selected.masked_fill(~supervision[..., None], 0.)
    nll = -selected.logsumexp(-1).masked_fill(~supervision, 0.)
    last = (targets >= 0).sum(1) - 1
    final = torch.arange(width, device=scores.device) == last[:, None, None]
    turns = supervision & ~final
    turn_loss = nll.masked_fill(~turns, 0.).sum(-1) / turns.sum(-1).clamp_min(1)
    goal_loss = nll.masked_fill(~final, 0.).sum(-1)
    groups = turns.any(-1).long() + (supervision & final).any(-1).long()
    spatial = (turn_loss + goal_loss) / groups.clamp_min(1)
    return exact, spatial, goal_loss[:, 0]


def legal_slots(scores, tokens, reach, here):
    """A node must connect to the nearest already fixed points on both sides."""
    n = scores.size(-1)
    slots = torch.arange(tokens.size(1), device=tokens.device)
    known = tokens >= 0
    left = torch.where(known, slots + 1, 0).cummax(1).values
    prev = torch.cat((here[:, None], tokens), 1).gather(1, left)
    right = torch.where(known, slots, tokens.size(1)).flip(1).cummin(1).values.flip(1)
    following = F.pad(tokens, (0, 1), value=-1).gather(1, right)
    valid = reach[prev] & ((following < 0)[..., None] | reach.T[following.clamp_min(0)])
    # Avoid immediate repeats. In a directed cul-de-sac a redundant slot
    # can be unavoidable. Equal consecutive nodes are one physical arrival.
    columns = torch.arange(n, device=tokens.device)
    distinct = valid & (columns != F.pad(tokens[:, :-1], (1, 0), value=-1)[..., None])
    distinct &= columns != F.pad(tokens[:, 1:], (0, 1), value=-1)[..., None]
    usable = (distinct & scores.isfinite()).any(2, keepdim=True)
    return scores.masked_fill(~torch.where(usable, distinct, valid), -torch.inf)


class RoutePolicy(nn.Module):
    """The same flat map and instruction reader, queried only at the start."""

    def __init__(self, config, *, predict_empty=True):
        super().__init__()
        self.reader = FullReader(config["model"])
        self.navigation = NodeDiffusion(config)
        self.budget = config["policy"]["edge_budget"]
        self.radius = config["navigation"]["success_m"]
        m = config["model"]
        d = m["hidden_dim"]
        self.empty = nn.Linear(d, 1) if predict_empty else None
        self.intent = Block(d, m["attention_heads"], m["dropout"])
        self.condition = nn.Linear(d, d, bias=False)

    def encode(self, memory):
        return Encoded(memory)

    def groups(self):
        r = self.reader
        return {"language": (r.language,), "map_read": (r.rounds, r.spatial, r.pose, r.norm),
                "diffusion": (self.navigation,), "empty": () if self.empty is None else (self.empty,),
                "intent": (self.intent,), "condition": (self.condition,)}

    def parameter_counts(self):
        modules = {name: sum(p.numel() for m in layers for p in m.parameters())
                   for name, layers in self.groups().items()}
        if sum(modules.values()) != sum(p.numel() for p in self.parameters()):
            raise ValueError("Missing diffusion parameters")
        return dict(total=sum(modules.values()), modules=modules)

    def forward(self, encoded, starts):
        m = encoded.memory
        return self.read_departure(m, departure(m.index, starts, m.xyz.device, self.budget))

    def read_departure(self, m, inputs):
        return self.departure_context(m, inputs, *self.departure_features(m, inputs))

    def departure_features(self, m, inputs):
        here, distance, depth, text, mask, rotation = inputs
        words, _ = self.reader.language(text, mask)
        # The deployment input contains no history, terminal pose or reference path.
        empty = words[:, :0]
        visits = torch.zeros_like(distance).scatter_(1, here[:, None], 1.)
        current = m.rows[here]
        remaining = torch.full_like(here, self.budget)
        task, valid, nodes = self.reader(
            m, words, mask, empty, mask[:, :0], current, m.xyz[current], rotation,
            distance, visits, remaining)
        intent = self.intent(task[:, :1], task, valid[:, None])
        return task, valid, nodes, remaining, intent

    def departure_context(self, m, inputs, task, valid, nodes, remaining, intent):
        here, distance, depth = inputs[:3]
        # Read the goal before choosing a length. Both denoising views reuse these keys.
        reachable = distance.isfinite()
        keys = self.navigation.key(nodes)
        query = self.navigation.query(intent)
        scores = torch.bmm(query, keys.transpose(1, 2)).squeeze(1).float() / query.size(-1)**.5
        # A segmented route can use fewer edges than the distance-shortest
        # direct leg. Check its edge budget at the movement, not at this read.
        scores = scores.masked_fill(~reachable, -torch.inf)
        expected = torch.bmm(scores.softmax(1)[:, None], nodes)
        # This common map read conditions both route length and denoising.
        task = torch.cat((intent + self.condition(expected), task[:, 1:]), 1)
        stop = self.empty(task[:, 0]).flatten().float() if self.empty is not None else None
        return PlanContext(m.index, task, valid, nodes, here, depth, reachable,
                           remaining, stop, keys, scores)

    def count_logits(self, state):
        # Zero = an empty plan. Positive lengths include the final destination.
        return torch.cat((state.stop[:, None], self.navigation.lengths(state)), 1)

    def supervised_count_logits(self, state):
        return self.count_logits(state)

    def objective(self, state, targets, choices, sites, *, audit=False, destination=None):
        count = (targets >= 0).sum(1)
        if len(count) != len(state.here):
            raise ValueError("Expected one target sequence per departure")
        logits = self.supervised_count_logits(state)
        lengths = F.cross_entropy(logits, count)
        if destination is None:
            destination = destination_loss(state.destination, sites).mean()
        # Both denoising tasks share a single map read. Every instruction is
        # trained from a fully blank route as well as a random mask pattern.
        noisy, hidden = corrupt(targets, count)
        legitimate = targets >= 0
        tokens = torch.stack((torch.full_like(targets, -1), noisy), 1)
        supervision = torch.stack((legitimate, hidden), 1)
        owners = torch.arange(len(count), device=count.device).repeat_interleave(2)
        scores = self.navigation(state, tokens.flatten(0, 1), count[owners], owners,
                                 keys=state.keys, draws=2)
        exact, spatial, goal = plan_losses(scores, targets, choices, supervision)
        losses = .5 * (exact + spatial)
        blank, masked = losses.mean(0).unbind()
        total = lengths + (blank + masked + destination) / 3
        with torch.no_grad():
            guess = scores[::2].argmax(-1)
            predicted = state.destination.argmax(1)
            hits = (sites == predicted[:, None]).any(1)
            stats = torch.stack((total.detach(), lengths.detach(), blank.detach(), masked.detach(),
                                 (logits.argmax(1) == count).sum(), (guess == targets).sum(),
                                 count.sum(), hidden.sum(), exact.mean(), spatial.mean(), goal.mean(),
                                 destination.detach(), hits.sum()))
            evidence = {}
            if audit:
                if not torch.equal(tokens[:, 0], torch.full_like(targets, -1)) or not torch.equal(
                        (tokens[:, 1] < 0) & legitimate, hidden):
                    raise ValueError("Invalid corruption mask")
                if not torch.equal(((choices == targets[..., None]) & (choices >= 0)).any(-1), legitimate):
                    raise ValueError("Reference label missing from waypoint set")
                final = targets.gather(1, count[:, None]-1)
                if not (sites == final).any(1).all():
                    raise ValueError("Reference endpoint missing from departure destinations")
                evidence = dict(masked_tokens=noisy.tolist(), clean=targets.tolist(), here=state.here.tolist(),
                                eligible=[[list(filter(lambda x: x >= 0, group)) for group in groups]
                                          for groups in choices.tolist()],
                                destination_sites=[[u for u in row if u >= 0] for row in sites.tolist()],
                                destination_prediction=predicted.tolist(),
                                length_prediction=logits.argmax(1).tolist(), blank_guess=guess.tolist())
        return total, stats, evidence

    def select(self, state, starts):
        return [(points, None) for points in self.plan(state)]

    @torch.no_grad()
    def plan(self, state):
        """Decode exactly one sequence per start, without sampling or reranking."""
        if self.training:
            raise ValueError("Dropout must be disabled before generating a plan")
        logits = self.count_logits(state)
        can_move = (state.reachable & (state.depth > 0) &
                    (state.depth <= state.remaining[:, None])).any(1)
        lengths = logits.argmax(1).masked_fill(~can_move, 0)
        owners = (lengths > 0).nonzero().flatten()
        results = [() for _ in range(len(lengths))]
        if not owners.numel():
            return results
        count = lengths[owners]
        size = int(count.max())
        slots = torch.arange(size, device=count.device)
        tokens = count.new_full((len(owners), size), -1)
        geometry = getattr(state, "geometry", None)
        reach, nearby = (decision_geometry(state.index, count.device, self.radius)
                         if geometry is None else geometry)
        row = torch.arange(len(count), device=count.device)
        keys = state.keys[owners]
        # Each iteration sees all slots in both directions. Commit only the
        # most confident remaining position, which need not be the first.
        for _ in range(size):
            scores = self.navigation(state, tokens, count, owners, keys=keys)
            scores = legal_slots(scores, tokens, reach, state.here[owners])
            pending = (tokens < 0) & (slots < count[:, None])
            possible = scores.isfinite().any(-1)
            prob, proposal = scores.masked_fill(~possible[..., None], 0.).softmax(-1).max(-1)
            top = prob.masked_fill(~(pending & possible), -1.).argmax(1)
            update = (slots == top[:, None]) & pending & possible
            # Keep the original order of unmasking. Only the final slot
            # represents where to stop. Other slots model exact turns.
            proposal[row, count-1] = destination_choice(scores[row, count-1], nearby)
            tokens = torch.where(update, proposal, tokens)
        for i, k, row in zip(owners.tolist(), count.tolist(), tokens.tolist(), strict=True):
            if min(row[:k]) < 0:
                raise ValueError("Diffusion returned an incomplete route")
            results[i] = tuple(int(state.index.rows[j]) for j in row[:k])
        return results


@torch.inference_mode()
def run_plan(net, encoded, graph, starts, budget, wait=None):
    m = encoded.memory
    # The expansion stores extra semantic-only rows after the physical IDs.
    if (net.training or graph.ids != m.ids[:len(graph.ids)] or budget != net.budget
            or set(graph.links) != m.index.column.keys()):
        raise ValueError("Wrong model, graph or evaluation budget")
    states, runs = zip(*(initialize(graph, s) for s in starts), strict=True)
    active = [i for i, state in enumerate(states) if state is not None]
    if not active:
        return runs
    if wait is not None:
        wait()
    timer = Timer(m.xyz.device, len(active) == 1, len(active) == 1)
    with torch.autocast(m.xyz.device.type, enabled=m.xyz.is_cuda, dtype=torch.bfloat16):
        context = net(encoded, [starts[i] for i in active])
        timer.mark("map_read")
        plans = net.select(context, [starts[i] for i in active])
        timer.mark("denoise")
    for i, (raw, ranking) in zip(active, plans, strict=True):
        state, run = states[i], runs[i]
        if ranking is not None:
            run["ranking"] = ranking
        points = [u for u, _ in groupby(raw)]
        run["departure_plan"] = [graph.ids[u] for u in raw]
        run["policy_calls"] = 1
        for j, target in enumerate([*points, None]):
            before = perf_counter()
            node, rotation = state.node, state.rotation
            edge_index = len(run["nodes"]) - 1
            events, length = execute(graph, m.index, state, run, target, budget)
            suffix = [graph.ids[u] for u in points[j:]]
            run["decisions"].append(dict(
                node=graph.ids[node], edge_index=edge_index, rotation=rotation,
                selected=None if target is None else graph.ids[target],
                decision="STOP" if target is None else "GO_TO",
                plan=suffix, raw_plan=run["departure_plan"] if j == 0 else suffix,
                first_points_scored=len(m.rows) if j == 0 else 0, predicted_at_departure=True,
                planned_m=length, executed_edges=len(events), batch_size=len(active),
                extra_gpu_bytes=timer.extra_bytes if j == 0 else {},
                times=dict(candidate=1000*(perf_counter()-before), **(timer.times if j == 0 else {}))))
            if run["status"] is not None:
                break
    for run in runs:
        verify_plan(run)
    return runs


class PlanEvaluation(Evaluation):
    rollout = staticmethod(run_plan)
    outcomes = staticmethod(plan_outcomes)
    decision = "one_diffusion_plan_from_start_then_follow_to_stop"
