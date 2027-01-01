"""Train the first destination choice using outcomes of actual directed routes."""

import numpy as np
import torch

from keypoint_goal_route import route_decision
from keypoint_grpo import MASS_TEMP, point_logits, success_loss
from keypoint_plan import destination_choice, destination_loss
from keypoint_world import prepare_scene

DRAWS = 4
WEIGHT = 0.5
RESCUE = 0.05
# Bound transient gathers of [branches, map nodes, hidden], independently of
# the number of candidates or instructions in a ScaleVLN batch.
NODE_BUDGET = 65536


def _dispatch(model, state, d, owner, draft, lengths, middle, step):
    rows = owner[middle]
    horizon = lengths[middle]
    width = int(horizon.max())
    tokens = (owner.new_full((len(rows), width), -1) if draft is None else
              draft[middle, :width])
    logits = model.navigation(state, tokens, horizon, rows, keys=state.keys[rows],
                              conditioned_task=d.task[middle], goal=d.goal[middle],
                              output_slot=step)[:, 0]
    logits = logits.masked_fill(~d.possible()[middle], -torch.inf)
    if not logits.isfinite().any(1).all():
        raise ValueError("No executable intermediate waypoint")
    return logits.argmax(-1)


def _first(model, state, owner, pick, expected):
    """Intervene only on the departure belief, including its length forecast."""
    # read_departure puts condition(E[node]) into the task AND the denoiser
    # reads the endpoint slot. Both must refer to this draw, not the mean.
    task = state.task[owner]
    task[:, 0] += model.condition(state.nodes[owner, pick] - expected[owner])
    goal = torch.full_like(state.destination[owner], -torch.inf).scatter_(1, pick[:, None], 0.)
    lengths = model.navigation.count(task[:, 0]).float()
    d = route_decision(goal, task, lengths, state.reachable[owner], state.here[owner],
                       torch.zeros_like(owner))
    horizon = d.lengths.argmax(1) + 1
    # A one-leg dispatch goes to the sampled site itself. Do not reapply
    # probability coverage to the one-hot goal, or resample a terminal site.
    first = pick.clone()
    middle = horizon > 1
    if middle.any():
        first[middle] = _dispatch(model, state, d, owner, None, horizon, middle, 0)
    return first, middle


def _continue(model, state, owner, first, nearby):
    """All later decisions use the unmodified policy and the executed prefix."""
    slots = model.navigation.count.out_features
    points = first.new_full((len(first), slots), -1)
    points[:, 0] = first
    ends = first.new_full(first.shape, -1)
    live = torch.arange(len(first), device=first.device)
    for step in range(1, slots):
        rows = owner[live]
        d = model.decision(state, rows, points[live, :step], torch.full_like(rows, step))
        horizon = d.lengths.argmax(1) + 1
        final = horizon == step + 1
        if final.any():
            ends[live[final]] = destination_choice(d.goal[final], nearby)
        if not (~final).any():
            break
        point = _dispatch(model, state, d, rows, points[live], horizon, ~final, step)
        live = live[~final]
        points[live, step] = point
    return ends, points[:, :-1]


@torch.no_grad()
def rollout_goals(model, state, picks, nearby):
    """Execute each sampled departure. Equal deterministic prefixes can share work."""
    if model.training:
        raise ValueError("Disable dropout before branching")
    width = state.destination.size(1)
    chunk = max(1, NODE_BUDGET // width)
    row = torch.arange(len(picks), device=picks.device)
    unique, inverse = torch.unique(row[:, None] * width + picks, return_inverse=True)
    owners = unique // width
    expected = torch.bmm(state.destination.softmax(1)[:, None], state.nodes).squeeze(1)
    dispatches = [_first(model, state, ids // width, ids % width, expected)
                  for ids in unique.split(chunk)]
    first, middle = (torch.cat(xs) for xs in zip(*dispatches))
    ends = first.clone()
    prefixes = first.new_full((len(first), model.navigation.count.out_features - 1), -1)
    if middle.any():
        # After the first arrival, different draws of the same instruction
        # with that same dispatch have exactly the same observation history.
        live, back = torch.unique(owners[middle] * width + first[middle], return_inverse=True)
        branches = [_continue(model, state, ids // width, ids % width, nearby)
                    for ids in live.split(chunk)]
        stops, past = (torch.cat(xs) for xs in zip(*branches))
        ends[middle] = stops[back]
        prefixes[middle] = past[back]
    # Restore multiplicities for the policy gradient, even for duplicate draws.
    return first[inverse], ends[inverse], prefixes[inverse]


def _unique_per_row(points):
    ordered = points.sort(1).values
    return 1 + (ordered[:, 1:] != ordered[:, :-1]).sum(1)


def terminal_loss(scores, nearby, sites, generator, *, audit, draws=DRAWS, rollout=None):
    """Credit the departure action for its actual stop. Endpoint tasks dispatch directly."""
    if draws < 2:
        raise ValueError("A relative comparison needs at least two draws")
    terminal = torch.ones(len(scores), device=scores.device, dtype=torch.bool)
    # A referring expression has an instance-specific set of approach nodes.
    # Pooling probability in a 3 m ball would merge neighbouring objects.
    if nearby is None and rollout is not None:
        raise ValueError("Navigation branches need the directed stop neighbourhood")
    logits = scores.float() if nearby is None else point_logits(scores, terminal, nearby)
    logp = logits.log_softmax(1)
    with torch.no_grad():
        picks = torch.multinomial(logits.softmax(1), draws, replacement=True, generator=generator)
        if rollout is None:
            first = ends = picks
            prefixes = picks.new_empty((*picks.shape, 0))
        else:
            first, ends, prefixes = rollout(picks)
        # Only now consult outcomes. No target, demonstration, rank or
        # trajectory-quality label enters sampling, denoising or continuation.
        initial = (picks[:, :, None] == sites[:, None]).any(-1)
        hits = (ends[:, :, None] == sites[:, None]).any(-1)
        mixed = hits.any(1) & ~hits.all(1)
        legal = scores.isfinite()
        valid = (sites >= 0) & legal.gather(1, sites.clamp_min(0))
        reachable = valid.any(1)
        recover = ~hits.any(1) & reachable
        greedy = scores.argmax(1) if nearby is None else destination_choice(scores, nearby)
        correct = (greedy[:, None] == sites).any(1)
        safe = torch.where(reachable[:, None], sites.masked_fill(~valid, -1), greedy[:, None])

    chosen = logp.gather(1, picks).flatten()[:, None]
    pg, advantage = success_loss(chosen, torch.ones_like(chosen, dtype=torch.bool), hits,
                                 draws=draws)
    # All misses have zero relative advantage. Use only verified executable
    # locations for supervised recovery, never an arbitrary ordering of misses.
    rescue = destination_loss(scores, safe).masked_fill(~recover, 0.).mean()
    loss = WEIGHT * pg + RESCUE * rescue
    proposals = _unique_per_row(picks)
    dispatches = _unique_per_row(first)
    stops = _unique_per_row(ends)
    counters = dict(groups=terminal, mixed=mixed, all_hit=hits.all(1), recover=recover,
                    unreachable=~reachable, greedy_ok=correct, can_reverse=mixed & ~correct,
                    endpoint_only=terminal & (rollout is None),
                    initial_any=initial.any(1), final_any=hits.any(1),
                    initial_mixed=initial.any(1) & ~initial.all(1),
                    all_miss_despite_initial=initial.any(1) & ~hits.any(1),
                    different_goals_same_first=(proposals > 1) & (dispatches == 1),
                    different_first_same_end=(dispatches > 1) & (stops == 1),
                    mixed_penalizes_valid=mixed & (initial & ~hits).any(1),
                    mixed_credits_invalid=mixed & (~initial & hits).any(1),
                    initial_hit_rate=initial.float().mean(1), hit_rate=hits.float().mean(1),
                    revised=(ends != picks).sum(1), lost=(initial & ~hits).sum(1),
                    gained=(~initial & hits).sum(1),
                    unique_picks=proposals, unique_first=dispatches, unique_ends=stops)
    proof = {}
    if audit:
        deriv, = torch.autograd.grad(pg, chosen, retain_graph=True)
        torch.testing.assert_close(deriv.view_as(hits), -advantage / hits.numel())
        if (not legal.gather(1, picks).all() or not legal.gather(1, ends).all()
                or not torch.isfinite(loss) or not (advantage[~mixed] == 0).all()
                or not ((advantage[mixed] > 0) == hits[mixed]).all()):
            raise ValueError("Invalid sampled branch, reward or advantage")
        grad, = torch.autograd.grad(loss, scores, retain_graph=True)
        if not grad.isfinite().all() or grad[~legal].count_nonzero():
            raise ValueError("Invalid departure policy gradient")
        proof = dict(picks=picks.tolist(), greedy=greedy.tolist(), first=first.tolist(),
                     ends=ends.tolist(), initial_hits=initial.tolist(), hits=hits.tolist(),
                     prefixes=[[[x for x in p if x >= 0] for p in row] for row in prefixes.tolist()],
                     logp=chosen.view_as(picks).tolist(), advantage=advantage.tolist(),
                     recover=recover.tolist(), grad=grad.norm(dim=1).tolist(),
                     endpoint_only=rollout is None)
    return loss, {k: v.detach().sum() for k, v in counters.items()}, proof


class DepartureGRPO:
    """Sample fresh branches. Cache only label-free distances within the success radius."""

    def __init__(self, device, seed, draws=DRAWS):
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.draws = draws
        self.coverage = {}
        self.total = {}
        self.by_source = {}

    def _nearby(self, memory, device, radius, endpoint_only):
        # decision_geometry caches one building. Recomputing all-pairs costs
        # for every shuffled batch is expensive. Keep one bit per pair on CPU
        # and expand only the active scene, with the same strict radius test.
        index = memory.index
        key = (index, radius)
        if key not in self.coverage:
            needs_paths = not endpoint_only and not hasattr(index, "_route_observations")
            tables = index.distances(events=needs_paths)
            if needs_paths:
                index._route_observations = prepare_scene(memory, tables=tables)
            self.coverage[key] = np.packbits(tables[0] < radius, axis=1)
        mask = np.unpackbits(self.coverage[key], axis=1, count=len(index.rows))
        return torch.from_numpy(mask).to(device=device, dtype=torch.float32)

    def backward(self, model, memory, starts, sites, weight, encode, *, audit, endpoint_only=False,
                 source=None):
        device = sites.device
        nearby = None if endpoint_only else self._nearby(memory, device, model.radius, False)
        training = model.training
        model.eval()
        try:
            encoded = encode(model, memory)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                state = model(encoded, starts)

            def rollout(picks):
                with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                    return rollout_goals(model, state, picks, nearby)

            loss, counts, proof = terminal_loss(
                state.destination, nearby, sites, self.rng, audit=audit, draws=self.draws,
                rollout=None if endpoint_only else rollout)
            if audit:
                proof.update(here=state.here.tolist(), sites=sites.tolist(),
                             graph_rows=[int(x) for x in memory.index.rows])
                for start, first, prefixes, ends in zip(proof["here"], proof["first"],
                                                       proof["prefixes"], proof["ends"], strict=True):
                    for point, prefix, end in zip(first, prefixes, ends, strict=True):
                        if point != (prefix[0] if prefix else end):
                            raise ValueError("First dispatch inconsistent with rollout")
                        path = [start, *prefix, end]
                        for a, b in zip(path, path[1:]):
                            if a != b:
                                path = memory.index.path(memory.index.rows[a], memory.index.rows[b])
                                if not path or path[-1] != memory.index.rows[b]:
                                    raise ValueError("Incomplete directed leg in a sampled branch")
            (weight * loss).backward()
            accumulators = [self.total]
            if source is not None:
                accumulators.append(self.by_source.setdefault(source, {}))
            for totals in accumulators:
                for k, value in counts.items():
                    totals[k] = totals.get(k, 0) + value
            return proof
        finally:
            model.train(training)
            if hasattr(model, "lower"):
                model.lower.eval()

    def stats(self, source=None):
        totals = self.total if source is None else self.by_source[source]
        values = {k: v.item() for k, v in totals.items()}
        for k in ("hit_rate", "initial_hit_rate", "unique_picks", "unique_first", "unique_ends"):
            if values:
                values[k] /= values["groups"]
        direct = values and values["groups"] == values["endpoint_only"]
        return dict(**values, draws=self.draws, temperature=1. if direct else MASS_TEMP, weight=WEIGHT,
                    recovery_weight=RESCUE)
