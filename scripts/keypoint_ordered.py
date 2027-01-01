"""Plan at departure by rolling a masked route forward on the directed map.

Only the next decision is committed. No proposed destination is fed into
the initial read, a later map query, the route length or the comparator.
"""

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import keypoint_grpo as pg
import keypoint_ranking as ranking
from keypoint_diffusion import RouteContext
from keypoint_language import LanguagePolicy
from keypoint_plan import decision_geometry, plan_losses
from keypoint_policy import relative
from keypoint_world import frame_vector, local_descriptions, prepare_scene
from keypoint_yaw import align_building, body_in_map, relative_frames


@dataclass
class OrderedContext(RouteContext):
    keys: torch.Tensor
    map_memory: object
    joint_words: torch.Tensor
    rotation: torch.Tensor


@torch.inference_mode(False)
@torch.no_grad()
def metric_depth(memory):
    """Pair costs use the same weighted predecessor trees as the executor."""
    index = memory.index
    if not hasattr(index, "_route_observations"):
        index._route_observations = prepare_scene(memory)
    if not hasattr(index, "_metric_edges"):
        index._metric_edges = torch.as_tensor(index.metric_depth, device=memory.rows.device)
    return index._metric_edges


def reachable_sites(memory, here):
    """The metric tree records a predecessor even for paths longer than 255 edges."""
    if not hasattr(memory.index, "_route_observations"):
        memory.index._route_observations = prepare_scene(memory)
    return memory.index._route_observations[0][here, :, 3] >= 0


def poses(memory, here, rotation, prefix, remaining=None):
    """Pose after each confirmed leg. Use the *last edge*, never the chord."""
    if not hasattr(memory.index, "_route_observations"):
        memory.index._route_observations = prepare_scene(memory)
    paths = memory.index._route_observations[0]
    ends = prefix.clamp_min(0)
    sources = torch.cat((here[:, None], ends[:, :-1]), 1)
    before = paths[sources, ends, 3].long()
    valid = (prefix >= 0) & (before >= 0)
    xyz = memory.xyz[memory.rows]
    arrival = (xyz[ends] - xyz[before.clamp_min(0)])[..., :3:2].contiguous().float()
    headings = torch.cat((-rotation[:, None, :3:2, 2].contiguous(), arrival), 1)
    seq = torch.arange(1, prefix.size(1)+1, device=prefix.device)
    moved = valid & (arrival.square().sum(-1) > 1.e-8)
    last = torch.where(moved, seq, 0).cummax(1).values
    dx, dz = F.normalize(headings.gather(1, last[..., None].expand(-1, -1, 2)), dim=-1).unbind(-1)
    zero = torch.zeros_like(dx)
    frame = torch.stack((-dz, zero, -dx, zero, zero+1, zero, dx, zero, -dz), -1)
    if remaining is None:
        return frame, None
    spent = metric_depth(memory)[sources, ends].long().masked_fill(~valid, 0).cumsum(1)
    return frame, remaining[:, None] - spent


def corrupt_suffix(targets, lengths):
    """Clean past, unknown immediate action and last point, noisy intermediate draft."""
    slots = torch.arange(targets.size(1), device=targets.device)
    prefix = (torch.rand_like(lengths, dtype=torch.float) * lengths).long()
    future = slots >= prefix[:, None]
    rate = torch.rand((len(prefix), 1), device=targets.device)
    hidden = (torch.rand(targets.shape, device=targets.device) < rate)
    hidden |= (slots == prefix[:, None]) | (slots == lengths[:, None]-1)
    hidden &= future & (targets >= 0)
    return prefix, targets.masked_fill(hidden, -1), hidden


def conditional_counts(logits, adjustment, done, left):
    """Reconsider STOP at this arrival versus still feasible longer drafts."""
    slots = torch.arange(logits.size(1), device=logits.device)
    stopping = slots == done[:, None]
    logits = logits + torch.where(stopping, adjustment[:, None], 0.)
    valid = (slots >= done[:, None]) & (slots <= (done+left)[:, None])
    return logits.masked_fill(~valid, -torch.inf)


def arrival_motion(m, here, heading):
    """For each candidate distinguish its bearing from the first physical turn."""
    paths = m.index._route_observations[0]
    xyz = m.xyz[m.rows].float()
    start = xyz[here, None]
    first = paths[here, :, 0].long()
    edge = (xyz[first.clamp_min(0)] - start)[..., :3:2].contiguous()
    turn = relative(F.normalize(edge, dim=-1), heading[:, None])
    turn = turn.masked_fill((first < 0)[..., None], 0.)
    member = m.members[m.rows].float()
    known = member.bool().any(-1)
    both = known[here, None] & known[None]
    crossing = both & ((member[here] @ member.T) == 0)
    return torch.cat((turn, frame_vector(xyz[None] - start, heading[:, None]),
                      both[..., None], crossing[..., None]), -1)


def demonstrated_exits(batches, memories):
    """Index observed next points from the same physical origin, for training only."""
    outgoing = defaultdict(lambda: defaultdict(set))
    for b in batches:
        if b.labels is None:
            continue
        index = memories[b.scene].index
        for start, route in zip(b.starts, b.labels.tolist(), strict=True):
            prev = index.column[start.node]
            for dest in route:
                if dest < 0:
                    break
                outgoing[b.scene][prev].add(dest)
                prev = dest
    result = {}
    for scene, exits in outgoing.items():
        m = memories[scene]
        width = max(map(len, exits.values()))
        table = torch.full((len(m.rows), width), -1, dtype=torch.long)
        for start, ends in exits.items():
            table[start, :len(ends)] = torch.tensor(sorted(ends))
        result[id(m.index)] = table.to(m.rows.device)
    return result


def branch_contrast(m, logits, here, left, choices, target, sites, terminal, exits=None):
    """Mine plausible wrong exits. Never oppose another acceptable first edge."""
    row = torch.arange(len(here), device=here.device)
    paths = m.index._route_observations[0]
    first = paths[here, :, 0].long()
    depth = metric_depth(m)[here]
    with torch.no_grad():
        good = torch.zeros_like(first)
        edge = first.gather(1, choices.clamp_min(0))
        good.scatter_add_(1, edge.clamp_min(0), ((choices >= 0) & (edge >= 0)).long())
        wrong = (first >= 0) & (depth > 0) & (depth <= left[:, None])
        wrong &= good.gather(1, first.clamp_min(0)) == 0
        stops = torch.zeros_like(first)
        stops.scatter_add_(1, sites.clamp_min(0), (sites >= 0).long())
        wrong &= ~terminal[:, None] | (stops == 0)
        if exits is not None:
            observed = exits[here]
            allowed = torch.zeros_like(first)
            allowed.scatter_add_(1, observed.clamp_min(0), (observed >= 0).long())
            wrong &= allowed > 0
        # Use detached scene features only for mining. Gradients come from
        # the same action logits used by the sampler, never a second classifier.
        local = F.normalize(m.local[m.rows].float(), dim=-1)
        similarity = local[target] @ local.T
        # A duplicate object name alone does not imply that this is the right exit.
        cue = F.normalize(local_descriptions(m), dim=-1)
        similarity = similarity + cue[target] @ cue.T
        priority = (logits.detach() + similarity).masked_fill(~wrong, -torch.inf)
        value, rival = priority.max(1)
        valid = value.isfinite()
    positive = logits.gather(1, choices.clamp_min(0)).masked_fill(choices < 0, -torch.inf)
    margin = logits[row, rival] - positive.logsumexp(1)
    loss = F.softplus(margin.masked_fill(~valid, -torch.inf))
    return loss.mean(), rival.masked_fill(~valid, -1)


class ArrivalReader:
    """Read confirmed route prefixes in the actual arrival frames."""

    def reread(self, m, task, here, heading, left):
        """Use the existing route reader in the actual arrival frame for every word."""
        layer = self.navigation.refine
        motion = arrival_motion(m, here, heading)
        places = layer.place(m.local[m.rows])[None] + layer.motion(motion)
        # Do not pool distinct local objects or invent objects on geometric maps.
        ids = m.index._route_observations[1][here]
        delta = m.xyz[ids.clamp_min(0)] - m.xyz[m.rows[here], None]
        objects = layer.object(m.native[ids.clamp_min(0)]) + layer.side(
            frame_vector(delta.float(), heading[:, None]))
        memory = torch.cat((places, objects), 1)
        reachable = (reachable_sites(m, here) if left is None else metric_depth(m)[here] <= left[:, None])
        visible = torch.cat((reachable, ids >= 0), 1)
        words = layer.text(task)
        read = layer.read.attend(layer.read.norm(words), memory, visible[:, None])
        return layer.delta(read)

    def progress(self, state, owner, prefix, count):
        """Read language against the ordered arrival history, excluding every draft."""
        task = state.task[owner]
        remaining = None if state.remaining is None else state.remaining[owner]
        if not prefix.size(1):
            return task, remaining, state.here[owner]
        pos = torch.arange(prefix.size(1), device=prefix.device)
        past = pos < count[:, None]
        prefix = prefix.masked_fill(~past, -1)
        frame, budget = poses(state.map_memory, state.here[owner], state.rotation[owner],
                              prefix, remaining)
        relative_pose = relative_frames(state.rotation[owner], frame)
        pose_input = relative_pose
        if budget is not None:
            pose_input = torch.cat((relative_pose, budget.clamp_min(0).float().log1p()[..., None]), -1)
        pose = self.reader.pose(pose_input)
        history = state.nodes[owner[:, None], prefix.clamp_min(0)] + pose + self.navigation.position(pos)
        # Last confirmed arrival queries both the language and the preceding arrivals.
        row = torch.arange(len(count), device=pos.device)
        last = (count-1).clamp_min(0)
        query = task[:, :1] + self.reader.norm(history[row, last])[:, None]
        visible = torch.cat((state.valid[owner], past), 1)
        left = None if budget is None else torch.where(count > 0, budget[row, last], remaining)
        here = torch.where(count > 0, prefix[row, last], state.here[owner])
        evidence = torch.cat((task, history), 1)
        # Each observed landmark keeps the arrival's own frame and order. The
        # current view below supplies the local objects of the latest arrival.
        m = state.map_memory
        ids = m.index._route_observations[1][prefix.clamp_min(0)]
        seen = (ids >= 0) & (pos < count[:, None]-1)[..., None]
        delta = m.xyz[ids.clamp_min(0)] - m.xyz[m.rows[prefix.clamp_min(0)], None]
        delta = (delta @ frame.unflatten(-1, (3, 3))).float().masked_fill(~seen[..., None], 0.)
        r = delta.norm(dim=-1, keepdim=True)
        loc = F.pad(torch.cat((delta / (1+r), r.log1p(), delta / r.clamp_min(1.e-5)), -1), (0, 3))
        objects = m.native[ids.clamp_min(0)] + self.reader.spatial(loc)
        objects = objects + self.navigation.position(pos)[None, :, None]
        evidence = torch.cat((evidence, objects.flatten(1, 2)), 1)
        visible = torch.cat((visible, seen.flatten(1)), 1)
        # Only confirmed arrivals can supply new observations.
        update = self.intent(torch.cat((query, task[:, 1:]), 1), evidence, visible[:, None])
        # X/Z of the final column of a flattened 3x3 rotation (offsets 2, 8).
        heading = -frame[row, last][:, 2:9:6].contiguous()
        args = (state.map_memory, update, here, heading, left)
        # Supervision has two reads. During a rollout the prefix grows by one
        # per decision, so retain only a bounded total of map/query pairs.
        # Neither the active rows nor the BF16 matrix shapes change.
        reads = 2 if self.training else prefix.size(1)
        if torch.is_grad_enabled() and reads * len(owner) * len(m.rows) > 1_500_000:
            spatial = checkpoint(self.reread, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            spatial = self.reread(*args)
        changed = (count > 0)[:, None] & state.valid[owner]
        return torch.where(changed[..., None], update + spatial, task), left, here


class OrderedPolicy(ArrivalReader, LanguagePolicy):
    ordered = True
    _version = 2

    def __init__(self, config):
        super().__init__(config)
        # No projection from a predicted goal into the plan.
        del self.condition
        # The inherited empty-plan logit was only ever trained at departure.
        # Begin at the inherited length hazard and learn its arrival correction.
        self.halt = torch.nn.Linear(config["model"]["hidden_dim"], 1, bias=False)
        torch.nn.init.zeros_(self.halt.weight)
        # Two statistics fitted on training tasks before validation. Restored
        # along with the winning weights, never refitted on replay.
        self.register_buffer("selection_weights", torch.tensor([1., 0.]))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        key = prefix + "selection_weights"
        if local_metadata.get("version", 1) < 2 and key not in state_dict:
            # Earlier ordered rounds used the unmodified STOP score.
            state_dict[key] = self.selection_weights.new_tensor([1., 0.])
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def selection_scores(self, logits):
        scale, greedy = self.selection_weights.unbind()
        is_greedy = torch.arange(logits.size(1), device=logits.device) == 0
        return (scale * logits.float() + greedy * is_greedy).sigmoid()

    def groups(self):
        return {name: (module,) for name, module in self.named_children()}

    # A single building frame for graph features. All physical poses remain distinct.
    prepare_frame = staticmethod(align_building)

    def read_departure(self, m, inputs):
        here, distance, depth, text, mask, rotation = inputs
        rotation = body_in_map(m, rotation)
        words, _ = self.reader.language(text, mask)
        visits = torch.zeros_like(distance).scatter_(1, here[:, None], 1.)
        current = m.rows[here]
        remaining = torch.full_like(here, self.budget)
        task, valid, nodes = self.reader(
            m, words, mask, words[:, :0], mask[:, :0], current, m.xyz[current],
            rotation, distance, visits, remaining)
        intent = self.intent(task[:, :1], task, valid[:, None])
        return OrderedContext(
            m.index, torch.cat((intent, task[:, 1:]), 1), valid, nodes, here, depth,
            distance.isfinite(), remaining, self.empty(intent[:, 0]).flatten().float(),
            self.navigation.key(nodes), m, text, rotation)

    def arrival_evidence(self, state, owner, task):
        """Learned change in STOP preference since departure, before the length prior."""
        change = self.reader.norm(task[:, 0]) - self.reader.norm(state.task[owner, 0])
        return self.halt(change).flatten().float()

    def distribution(self, state, owner, task, count, left, here):
        # The length head supplies a prior over total lengths. A learned STOP
        # residual is evaluated at every arrival, including those off the demo.
        logits = self.count_logits(state)[owner]
        residual = self.arrival_evidence(state, owner, task)
        depth = metric_depth(state.map_memory)[here]
        mobile = ((depth > 0) & (depth <= left[:, None])).any(1)
        return conditional_counts(logits, residual, count, left * mobile), depth

    def objective(self, state, targets, choices, sites, *, audit=False):
        device = targets.device
        valid = targets >= 0
        lengths = valid.sum(1)
        owner = torch.arange(len(lengths), device=device)
        metric_depth(state.map_memory)
        size, noisy, hidden = corrupt_suffix(targets, lengths)
        progress, left, here = self.progress(state, owner, noisy, size)
        partial, _ = self.distribution(state, owner, progress, size, left, here)
        final, budget, end = self.progress(state, owner, targets, lengths)
        stop, _ = self.distribution(state, owner, final, lengths, budget, end)
        # At the final pose all demonstrated points are past observations.
        # This forward supervises STOP only. It never conditions a waypoint.
        count = self.count_logits(state)
        count_loss = (F.cross_entropy(count, lengths) + F.cross_entropy(partial, lengths)
                      + F.cross_entropy(stop, lengths)) / 3
        tokens = torch.stack((torch.full_like(targets, -1), noisy), 1)
        contexts = torch.stack((state.task, progress), 1).flatten(0, 1)
        owners = owner.repeat_interleave(2)
        scores = self.navigation(state, tokens.flatten(0, 1), lengths[owners], owners,
                                 keys=state.keys, draws=2, conditioned_task=contexts)
        masks = torch.stack((valid, hidden), 1)
        exact, acceptable, _ = plan_losses(scores, targets, choices, masks)
        denoise = .5 * (exact + acceptable).mean()
        # The immediate action is the only irreversible part of a draft.
        next_scores = scores[1::2][owner, size]
        next_choice = choices[owner, size]
        logp = next_scores.float().log_softmax(-1)
        selected = logp.gather(1, next_choice.clamp_min(0)).masked_fill(next_choice < 0, -torch.inf)
        action = -.5 * (logp[owner, targets[owner, size]] + selected.logsumexp(1)).mean()
        exits = getattr(self, "training_exits", {}).get(id(state.index))
        contrast, rival = branch_contrast(state.map_memory, next_scores.float(), here, left,
                                          next_choice, targets[owner, size], sites, size+1 == lengths, exits)
        loss = count_loss + .5 * (denoise + action + contrast)
        proof = {}
        if audit:
            if (not torch.equal(((choices == targets[..., None]) & (choices >= 0)).any(-1), valid)
                    or not (sites == end[:, None]).any(1).all()
                    or not (hidden[owner, size] & hidden[owner, lengths-1]).all()
                    or (budget < 0).any() or not torch.isfinite(loss)):
                raise ValueError("Invalid prefix, action, budget or terminal supervision")
            proof = dict(clean=targets.tolist(), here=state.here.tolist(),
                         decision=dict(prefix=size.tolist(), noisy=noisy.tolist(),
                                       current=here.tolist(), remaining=left.tolist(),
                                       next=targets[owner, size].tolist(), stop_at=end.tolist(),
                                       rival=rival.tolist(), contrast=float(contrast.detach()),
                                       demonstrated_exits=exits is not None,
                                       stop_correct=int((stop.argmax(1) == lengths).sum())),
                         count=dict(loss=float(count_loss.detach()), target=lengths.tolist(),
                                    predicted=count.argmax(1).tolist(),
                                    correct=int((count.argmax(1) == lengths).sum())))
        return loss, None, proof

    def denoise(self, state, owners, draws, task, tokens, lengths, slot, depth, left, nearby, temp,
                *, recompute):
        """Refresh the provisional suffix. Only the next point can be committed."""
        # The prefix, task and map are identical in the two denoising calls.
        # No cache survives this decision or an update to the language weights.
        kv = tuple(ground.attend.kv(task) for _, ground in self.navigation.mix)

        def scores(draft, output_slot=None):
            return self.navigation(state, draft, lengths, owners, keys=state.keys,
                                   draws=draws, conditioned_task=task, projected_task=kv,
                                   output_slot=output_slot)

        # One discrete reverse step fills a provisional interior (never the final
        # point). The next reverse step denoises the pending action with that
        # lookahead. Discard the lookahead after moving, including on replans.
        draft = tokens
        # Training on different real forks can mix prefix lengths in one batch.
        variable = torch.is_tensor(slot)
        if variable or tokens.size(1) > slot + 2:
            # Never save a no-grad cast for a later gradient-bearing pass.
            cast = (torch.autocast(tokens.device.type, enabled=tokens.is_cuda,
                                   dtype=torch.bfloat16, cache_enabled=False)
                    if torch.is_grad_enabled() else nullcontext())
            with torch.no_grad(), cast:
                rough = scores(tokens)
                pending = torch.arange(tokens.size(1), device=tokens.device)
                lookahead = (pending > (slot[:, None] if variable else slot)) & (pending < lengths[:, None]-1)
                draft = torch.where(lookahead, rough.argmax(-1), tokens)
        # Only the differentiable pass needs activations at backward. Reuse
        # the integer draft instead of re-running its discrete argmax pass.
        output = None if variable else slot
        if recompute:
            with torch.autocast(tokens.device.type, enabled=tokens.is_cuda,
                                dtype=torch.bfloat16, cache_enabled=False):
                refined = checkpoint(scores, draft, output, use_reentrant=False, preserve_rng_state=False)
        else:
            refined = scores(draft, output)
        next_logits = (refined[torch.arange(len(slot), device=slot.device), slot]
                       if variable else refined[:, 0])
        # A later draft is not a constraint on motion. Only the committed past
        # sets the current position, physical reachability and remaining budget.
        valid = (depth > 0) & (depth <= left[:, None])
        next_logits = next_logits.masked_fill(~valid, -torch.inf)
        safe = next_logits.masked_fill(~next_logits.isfinite().any(1, keepdim=True), 0.)
        return pg.point_logits(safe, lengths == slot+1, nearby, temp)

    def generate(self, state, starts, geometry, seed, *, reinforce=False, likelihood=None):
        """One greedy and four independent routes. No label or goal as input."""
        if self.training or len(starts) != len(state.here):
            raise ValueError("Generation needs one start per instruction and dropout off")
        device = state.here.device
        gen = torch.Generator(device=device).manual_seed(ranking.EVAL_SEED if seed is None else seed)
        draws = ranking.DRAWS + 1
        owners = torch.arange(len(starts), device=device).repeat_interleave(draws)
        row = torch.arange(len(owners), device=device)
        greedy = row % draws == 0
        live = torch.ones_like(row, dtype=torch.bool)
        prefix = row.new_empty((len(row), 0))
        counts = torch.zeros_like(row)
        history, active, evidence = [], [], []
        retained = 0
        temp = pg.EXPLORATION_TEMP if reinforce else pg.MASS_TEMP

        def decide(scores, valid):
            detached = scores.detach()
            probs = detached.softmax(1)
            if seed is None:
                # Fixed quantiles per draw, independent of the other instructions.
                u = torch.rand(draws, device=device, generator=gen).repeat(len(starts))
                cumulative = probs.cumsum(1)
                ceiling = cumulative[:, -1:]
                scaled = torch.minimum(u[:, None]*ceiling, torch.nextafter(ceiling, torch.zeros_like(ceiling)))
                choice = torch.searchsorted(cumulative, scaled, right=True).flatten()
            else:
                choice = torch.multinomial(probs, 1, generator=gen).flatten()
            choice = torch.where(greedy, detached.argmax(1), choice)
            if likelihood is not None:
                # Selected conditional probability at an actual decision.
                # Ignore padded draws made after a particular route stopped.
                evidence.append((detached.log_softmax(1)[row, choice].masked_fill(~valid, 0.), valid))
            if reinforce:
                history.append(scores.log_softmax(1)[row, choice].view(-1, draws)[:, 1:].reshape(-1))
                active.append(valid.view(-1, draws)[:, 1:].reshape(-1))
            return choice

        for k in range(self.budget+1):
            task, left, here = self.progress(state, owners, prefix, counts)
            logits, depths = self.distribution(state, owners, task, counts, left, here)
            length = decide(logits, live)
            live = live & (length > k)
            width = int(length.masked_fill(~live, 0).max())
            if not width:
                break
            tokens = F.pad(prefix, (0, width-k), value=-1)
            lengths = torch.where(live, length, counts.clamp_min(1))
            # Bound saved activations by cumulative slot/node scores and
            # hidden features. A single long proposal need not force the
            # backward pass to re-run the entire batch.
            cost = len(tokens) * width * (state.keys.size(1) + 8 * state.keys.size(2))
            recompute = reinforce and retained + cost > 72_000_000
            if not recompute:
                retained += cost
            # Preserve the original BF16 weight-gradient accumulation groups
            # independently of which activations we now choose to retain.
            cast = (torch.autocast(device.type, enabled=state.here.is_cuda,
                                   dtype=torch.bfloat16, cache_enabled=False)
                    if reinforce and width > 8 else nullcontext())
            with cast:
                step = self.denoise(state, owners, draws, task, tokens, lengths, k, depths,
                                    left, geometry[1], temp, recompute=recompute)
            point = decide(step, live)
            prefix = torch.cat((prefix, point.masked_fill(~live, -1)[:, None]), 1)
            counts = counts + live.long()
        plans = [tuple(int(state.index.rows[p]) for p in seq if p >= 0) for seq in prefix.tolist()]
        groups = [[ranking.expand(state.index, s.node, seq, self.budget)
                   for seq in plans[i*draws:(i+1)*draws]] for i, s in enumerate(starts)]
        if any(not p.complete or any(a == b for a, b in zip(p.points, p.points[1:]))
               for group in groups for p in group):
            raise RuntimeError("An accepted leg exceeded the physical edge budget")
        if likelihood is not None:
            values, mask = zip(*evidence)
            # Length-normalized, so merely having more decisions cannot by
            # itself make a route a low-probability positive.
            mean_logp = torch.stack(values).sum(0) / torch.stack(mask).sum(0).clamp_min(1)
            likelihood.extend(mean_logp.view(-1, draws).tolist())
        if not reinforce:
            return groups
        return groups, torch.stack(history, 1), torch.stack(active, 1)

    @torch.no_grad()
    def plan(self, state):
        """Use the identical rolling decoder for legacy single-proposal probes."""
        from types import SimpleNamespace

        starts = [SimpleNamespace(node=int(state.index.rows[col])) for col in state.here.tolist()]
        geometry = decision_geometry(state.index, state.here.device, self.radius)
        return [group[0].points for group in self.generate(state, starts, geometry, None)]

    @torch.no_grad()
    def select(self, state, starts):
        geom = decision_geometry(state.index, state.here.device, self.radius)
        groups = self.generate(state, starts, geom, None)
        logits = self.critic(*self.critic.inputs(state, groups, geom[1], starts))
        values = self.selection_scores(logits)
        selected = ranking.winners(values, groups).tolist()
        return [(grp[i].points, dict(chosen=i, scores=row, complete=[q.complete for q in grp],
                                     options=[[state.index.graph.ids[u] for u in q.points] for q in grp]))
                for grp, i, row in zip(groups, selected, values.tolist(), strict=True)]
