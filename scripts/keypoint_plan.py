"""A single masked-diffusion plan at departure. No visual or intermediate feedback."""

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
from keypoint_policy import Encoded, FullReader
from keypoint_plan_audit import plan_outcomes, verify_plan
from keypoint_rollout import Evaluation, execute


def departure(index, starts, device, budget):
    """Build the exact executor depth from each start without generating future histories."""
    current = [e.node for e in starts]
    distance, _, parents = index.routes(current)
    here = np.array([index.column[u] for u in current])
    depth = (np.arange(len(index.rows))[None] != here[:, None]).astype(np.int64)
    for _ in range(budget.bit_length()):
        depth += np.take_along_axis(depth, parents, axis=1)
        parents = np.take_along_axis(parents, parents, axis=1)
    depth[~np.isfinite(distance)] = budget + 1
    words = pad_sequence([e.words for e in starts], batch_first=True)
    mask = torch.arange(words.size(1)) < torch.tensor([len(e.words) for e in starts])[:, None]
    rotation = Rotation.from_quat([e.rotation for e in starts]).as_matrix().astype(np.float32)
    return tuple(torch.as_tensor(x).to(device, non_blocking=True)
                 for x in (here, distance, depth, words, mask, rotation))


@lru_cache(maxsize=1)
def connected(index, device):
    """Only used while decoding. The static directed graph contains no episode labels."""
    return torch.as_tensor(np.isfinite(index.distances()[0]), device=device)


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

    def __init__(self, config):
        super().__init__()
        self.reader = FullReader(config["model"])
        self.navigation = NodeDiffusion(config)
        self.budget = config["policy"]["edge_budget"]
        self.empty = nn.Linear(config["model"]["hidden_dim"], 1)

    def encode(self, memory):
        return Encoded(memory)

    def groups(self):
        r = self.reader
        return {"language": (r.language,), "map_read": (r.rounds, r.spatial, r.pose, r.norm),
                "diffusion": (self.navigation,), "empty": (self.empty,)}

    def parameter_counts(self):
        modules = {name: sum(p.numel() for m in layers for p in m.parameters())
                   for name, layers in self.groups().items()}
        if sum(modules.values()) != sum(p.numel() for p in self.parameters()):
            raise ValueError("Missing diffusion parameters")
        return dict(total=sum(modules.values()), modules=modules)

    def forward(self, encoded, starts):
        m = encoded.memory
        here, distance, depth, text, mask, rotation = departure(m.index, starts, m.xyz.device, self.budget)
        words, _ = self.reader.language(text, mask)
        # The deployment input contains no history, terminal pose or reference path.
        empty = words[:, :0]
        visits = torch.zeros_like(distance).scatter_(1, here[:, None], 1.)
        current = m.rows[here]
        remaining = torch.full_like(here, self.budget)
        task, valid, nodes = self.reader(
            m, words, mask, empty, mask[:, :0], current, m.xyz[current], rotation,
            distance, visits, remaining)
        return RouteContext(m.index, task, valid, nodes, here, depth, distance.isfinite(),
                            remaining, self.empty(task[:, 0]).flatten().float())

    def count_logits(self, state):
        # Zero = an empty plan. Positive lengths include the final destination.
        return torch.cat((state.stop[:, None], self.navigation.lengths(state)), 1)

    def objective(self, state, targets, *, audit=False):
        count = (targets >= 0).sum(1)
        if len(count) != len(state.here):
            raise ValueError("Expected one target sequence per departure")
        logits = self.count_logits(state)
        lengths = F.cross_entropy(logits, count)
        # Both denoising tasks share a single map read. Every instruction is
        # trained from a fully blank route as well as a random mask pattern.
        noisy, hidden = corrupt(targets, count)
        legitimate = targets >= 0
        tokens = torch.stack((torch.full_like(targets, -1), noisy), 1)
        supervision = torch.stack((legitimate, hidden), 1)
        owners = torch.arange(len(count), device=count.device).repeat_interleave(2)
        scores = self.navigation(state, tokens.flatten(0, 1), count[owners], owners, draws=2)
        labels = targets[:, None].expand_as(tokens).masked_fill(~supervision, -1)
        ce = F.cross_entropy(scores.transpose(1, 2), labels.flatten(0, 1),
                             ignore_index=-1, reduction="none").reshape_as(tokens)
        losses = ce.sum(2) / supervision.sum(2).clamp_min(1)
        blank, masked = losses.mean(0).unbind()
        total = lengths + (blank + masked) * .5
        with torch.no_grad():
            guess = scores[::2].argmax(-1)
            stats = torch.stack((total.detach(), lengths.detach(), blank.detach(), masked.detach(),
                                 (logits.argmax(1) == count).sum(), (guess == targets).sum(),
                                 count.sum(), hidden.sum()))
            evidence = {}
            if audit:
                if not torch.equal(tokens[:, 0], torch.full_like(targets, -1)) or not torch.equal(
                        (tokens[:, 1] < 0) & legitimate, hidden):
                    raise ValueError("Invalid corruption mask")
                evidence = dict(masked_tokens=noisy.tolist(), clean=targets.tolist(), here=state.here.tolist(),
                                length_prediction=logits.argmax(1).tolist(), blank_guess=guess.tolist())
        return total, stats, evidence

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
        reach = connected(state.index, count.device)
        keys = self.navigation.key(state.nodes[owners])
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
        plans = net.plan(context)
        timer.mark("denoise")
    for i, raw in zip(active, plans, strict=True):
        state, run = states[i], runs[i]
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
