"""Re-estimate the destination on each arrival and finish at the selected site.

All arrivals below are simulated on the directed execution graph at departure.
Only the selected next leg becomes part of the prefix. A goal distribution is
never turned into a mandatory waypoint for the rest of the route.
"""

from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F

from goal_route_forks import fork_loss, wording_loss
from keypoint_language import LanguagePolicy
from keypoint_ordered import ArrivalReader, reachable_sites
from keypoint_plan import decision_geometry, destination_choice, destination_loss, plan_losses
from keypoint_world import AlongRoute
from keypoint_yaw import align_building, body_in_map
from prepare_goal_precision import TRAIN_SUCCESS_M


@dataclass
class Decision:
    goal: torch.Tensor
    task: torch.Tensor
    lengths: torch.Tensor
    reachable: torch.Tensor
    here: torch.Tensor

    def possible(self):
        return self.reachable & (torch.arange(self.reachable.size(1), device=self.here.device)
                                 != self.here[:, None])


def route_decision(goal, task, lengths, reachable, here, done):
    """Only directed reachability constrains a leg, irrespective of its length."""
    decision = Decision(goal.masked_fill(~reachable, -torch.inf), task, lengths, reachable, here)
    mobile = decision.possible().any(-1)
    slots = torch.arange(lengths.size(1), device=lengths.device)
    feasible = (slots == done[:, None]) | ((slots > done[:, None]) & mobile[:, None])
    decision.lengths = lengths.masked_fill(~feasible, -torch.inf)
    return decision


def update_horizon(head, departure, current, done):
    """Update the original terminal-slot prior in remaining-action coordinates.

    At arrival j, column k of the departure forecast has k-j intermediate
    moves left. All final dispatches therefore train the same evidence row
    (zero moves left), including late decisions on rare long walks. A null
    change preserves the original forecast. route_decision masks past slots.
    """
    prior = head(departure).float()
    change = F.linear(current - departure, head.weight).float()
    remaining = torch.arange(head.out_features, device=done.device)[None] - done[:, None]
    return prior + change.gather(1, remaining.clamp_min(0))


class GoalRoutePolicy(ArrivalReader, LanguagePolicy):
    """Ground once, then condition each decision on the prefix and its goal belief."""

    prepare_frame = staticmethod(align_building)

    def __init__(self, config):
        if "edge_budget" in config["policy"]:
            raise ValueError("Goal routes require decoder slots independent of physical movement")
        super().__init__(config, predict_empty=False)
        self.navigation.refine = AlongRoute(config, "B")
        width = config["model"]["hidden_dim"]
        self.revise = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.revise.weight)
        self.register_buffer("precise_stop", torch.tensor(False))
        self.precise = False

    @property
    def training_radius(self):
        """The teacher compares fine stops. Inference always uses the configured navigation radius."""
        return TRAIN_SUCCESS_M if self.precise else self.radius

    def use_precision(self, enabled=True):
        """Enable strict stop supervision without changing the planner on checkpoint load."""
        self.precise = bool(enabled)
        self.precise_stop.fill_(self.precise)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        # This buffer describes how the checkpoint was trained.
        state_dict.setdefault(prefix + "precise_stop", torch.tensor(False))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)
        self.use_precision(self.precise_stop.item())

    def groups(self):
        return {**super().groups(), "reestimate": (self.revise,)}

    def inherit(self, weights):
        """Import the verified B policy without the separate candidate comparator."""
        inherited = {k: v for k, v in weights.items() if not k.startswith(("critic.", "empty."))}
        expected = set(self.state_dict()) - {"revise.weight"}
        if "precise_stop" not in inherited:
            expected.remove("precise_stop")
        if set(inherited) != expected:
            raise ValueError(f"Unexpected transfer keys: {sorted(expected ^ set(inherited))}")
        inherited["revise.weight"] = torch.zeros_like(self.revise.weight)
        self.load_state_dict(inherited, strict=True)
        return len(expected)

    def read_departure(self, m, inputs):
        rotation = body_in_map(m, inputs[-1])
        state = super().read_departure(m, (*inputs[:-1], rotation))
        state.map_memory = m
        state.rotation = rotation
        return state

    def decision(self, state, owner, prefix, done):
        """The same posterior supplies the next draft and the eventual stopping site."""
        if not prefix.size(1) and not torch.is_grad_enabled():
            # With no arrivals, the revision and its expectation shift are zero.
            # Avoid copying all map keys and values just to multiply them by zero.
            initial = state.task[owner]
            return route_decision(state.destination[owner], initial,
                                  self.navigation.count(initial[:, 0]).float(),
                                  state.reachable[owner], state.here[owner], done)
        m = state.map_memory
        task, _, here = self.progress(state, owner, prefix, done)
        reachable = reachable_sites(m, here)
        initial = state.task[owner]
        prior = state.destination[owner]
        # Score every node again from the complete prefix, without repeatedly
        # adding the same evidence from earlier steps. At the start delta is zero.
        change = self.reader.norm(task[:, 0]) - self.reader.norm(initial[:, 0])
        query = self.revise(change)
        update = torch.bmm(state.keys[owner], query[..., None]).squeeze(-1)
        goal = prior + update.float() / query.size(-1)**.5
        goal = goal.masked_fill(~reachable, -torch.inf)
        # The departure task already contains the initial expected goal. Update
        # it by the change in expectation, so the prior is never counted twice.
        shift = torch.bmm((goal.softmax(-1) - prior.softmax(-1))[:, None], state.nodes[owner])
        offset = self.condition(shift)
        conditioned = torch.cat((task[:, :1] + offset, task[:, 1:]), 1)
        length = update_horizon(self.navigation.count, initial[:, 0], conditioned[:, 0], done)
        return route_decision(goal, conditioned, length, reachable, here, done)

    def count_logits(self, state):
        return self.navigation.lengths(state)

    def teacher_decisions(self, state, targets, valid, count):
        """Read each real dispatch with only its own confirmed prefix.

        Departures occupy the first B entries. Interior arrivals follow in
        episode order. No decision follows the terminal move.
        """
        batch = torch.arange(len(targets), device=targets.device)
        start = route_decision(state.destination, state.task, self.count_logits(state),
                               state.reachable, state.here, torch.zeros_like(batch))
        if targets.size(1) == 1:
            return start, batch, torch.zeros_like(batch), batch
        owner, last = valid[:, 1:].nonzero(as_tuple=True)
        done = last + 1
        past = torch.arange(targets.size(1)-1, device=targets.device) < done[:, None]
        prefix = targets[owner, :-1].masked_fill(~past, -1)
        arrivals = self.decision(state, owner, prefix, done)
        sizes = valid[:, 1:].sum(1)
        offset = len(targets) + sizes.cumsum(0) - sizes
        chosen = torch.where(count > 0, offset + count - 1, batch)
        reads = Decision(*(torch.cat((getattr(start, f.name), getattr(arrivals, f.name)))
                           for f in fields(Decision)))
        return reads, torch.cat((batch, owner)), torch.cat((torch.zeros_like(batch), done)), chosen

    def objective(self, state, targets, choices, sites, *, audit=False, goal_prefix=None, forks=(),
                  paraphrases=(), plans=(), nearby=None):
        """Supervise the goal, the number of points and the path to the goal.

        The model sees only confirmed prefix points. The demonstrated length
        conditions the denoising loss, never goal estimation.
        """
        valid = targets >= 0
        lengths = valid.sum(1)
        owner = torch.arange(len(targets), device=targets.device)
        count = 1 + (torch.rand_like(lengths, dtype=torch.float) * (lengths - 1)).long()
        count = torch.where(lengths > 1, count, 0)
        if forks:
            # Departure already has its own view. For an interior fork, move
            # the second view to the actual dispatch, never past that turn.
            desired = [0] * len(targets)
            for i, fork in forks:
                desired[i] = fork["step"]
            desired = count.new_tensor(desired)
            count = torch.where(desired > 0, desired, count)
        slots = torch.arange(targets.size(1), device=targets.device)
        prefix = targets.masked_fill(slots >= count[:, None], -1)
        reads, who, done, chosen = self.teacher_decisions(state, targets, valid, count)
        current = Decision(*(getattr(reads, f.name)[chosen] for f in fields(Decision)))

        def reduce_states(values):
            # Balance departure, continuation and the last dispatch within
            # each walk. Do not count a one-leg demonstration twice.
            departure = values[:len(targets)]
            row = who[len(targets):]
            at_end = done[len(targets):] == lengths[row] - 1
            divisor = torch.where(at_end, 1, (lengths[row] - 2).clamp_min(1))
            later = values[len(targets):] / divisor
            total = torch.zeros_like(departure).scatter_add(0, row, later)
            return (departure + total) / lengths.clamp_max(3)

        count_values = reduce_states(F.cross_entropy(reads.lengths, lengths[who] - 1, reduction="none"))
        count_loss = wording_loss(count_values, paraphrases)
        end = targets[owner, lengths - 1]

        def localization(scores, ids):
            exact = F.cross_entropy(scores, end[ids], reduction="none")
            return .5 * (exact + destination_loss(scores, sites[ids]))

        goal_values = reduce_states(localization(reads.goal, who))
        competition = None
        if self.precise:
            from goal_route_precision import stop_competition

            if nearby is None:
                nearby = decision_geometry(state.index, targets.device, self.training_radius)[1]
            outcomes, choices_proof = stop_competition(reads.goal, sites[who], nearby, audit=audit)
            competition = reduce_states(outcomes)
        revised = current
        if goal_prefix is not None:
            # A learner state can teach goal localization. Its remaining
            # actions need not coincide with the teacher's at the same index.
            steps = (goal_prefix >= 0).sum(1)
            revised = self.decision(state, owner, goal_prefix, steps)
            goal_values = .5 * (goal_values + localization(revised.goal, owner))
            if self.precise:
                on_policy, _ = stop_competition(revised.goal, sites, nearby, audit=audit)
                competition = .5 * (competition + on_policy)
        goal_loss = wording_loss(goal_values, paraphrases)

        # Sample one confirmed prefix for the larger denoising read.
        tokens = torch.stack((torch.full_like(targets, -1), prefix), 1)
        contexts = torch.stack((state.task, current.task), 1).flatten(0, 1)
        owners = owner.repeat_interleave(2)
        scores = self.navigation(state, tokens.flatten(0, 1), lengths[owners], owners,
                                 keys=state.keys, draws=2, conditioned_task=contexts,
                                 goal=torch.stack((state.destination, current.goal), 1).flatten(0, 1))
        # Only the goal loss supervises the terminal site. The decoder learns
        # the ordered intermediate transitions, including arbitrary detours.
        masks = (slots[None, None] < lengths[:, None, None] - 1) & (tokens < 0)
        exact, accepted, _ = plan_losses(scores, targets, choices, masks)
        route_loss = wording_loss(.5 * (exact + accepted).mean(1), paraphrases)
        aux, proof = self.navigation.refine.supervision(
            self.navigation, state, targets, choices, audit)
        loss = goal_loss + count_loss + route_loss + aux
        if self.precise:
            stop_loss = wording_loss(competition, paraphrases)
            loss = loss + .5 * stop_loss
            if audit:
                proof["precise_choices"] = choices_proof
        if plans:
            from goal_route_evidence import plan_loss
            evidence = plan_loss(scores, state.destination, plans)
            loss = loss + .25 * evidence
            if audit:
                proof["route_evidence"] = [dict(row=i, **p) for i, p in plans]
        if forks:
            contrast = fork_loss(scores, forks, len(targets))
            loss = loss + .5 * contrast
            if audit:
                proof["forks"] = [dict(row=i, **fork) for i, fork in forks]
                proof["fork_loss"] = float(contrast.detach())
        if audit:
            starts = torch.cat((state.here[:, None], targets[:, :-1].clamp_min(0)), 1)
            paths = state.map_memory.index._route_observations[0]
            invalid = paths[starts, targets.clamp_min(0), 3] < 0
            if (not valid[:, 0].all() or not (sites == end[:, None]).any(1).all()
                    or (invalid & valid).any() or not current.goal[owner, end].isfinite().all()
                    or not revised.goal[owner, end].isfinite().all()
                    or not current.lengths[owner, lengths - 1].isfinite().all()
                    or not current.possible()[owner, targets[owner, count]].all()
                    or not torch.isfinite(loss)):
                raise ValueError("Invalid ordered route supervision")
            last = lengths[who] - 1
            forecast = reads.lengths.argmax(1)
            if (not (done <= last).all() or not (forecast >= done).all()
                    or not (done[chosen] == count).all() or not (who[chosen] == owner).all()
                    or not reads.goal[torch.arange(len(who), device=who.device), end[who]].isfinite().all()):
                raise ValueError("Inconsistent confirmed history or unreachable suffix")
            proof.update(progress=dict(row=who.tolist(), done=done.tolist(), here=reads.here.tolist(),
                                       remaining=(last-done).tolist(), predicted=(forecast-done).tolist()),
                         paraphrases=list(paraphrases),
                         prefix=count.tolist(), here=current.here.tolist(), goal=end.tolist(),
                         supervised_points=int(valid.sum()))
            if goal_prefix is not None:
                proof.update(goal_prefix=goal_prefix.tolist(), goal_here=revised.here.tolist())
        stats = dict(goal=goal_loss.detach(), length=count_loss.detach(),
                     route=route_loss.detach(), events=aux.detach())
        if self.precise:
            stats["stop_competition"] = stop_loss.detach()
        if plans:
            stats["route_evidence"] = evidence.detach()
        if forks:
            stats["fork"] = contrast.detach()
        return loss, stats, proof

    @torch.no_grad()
    def plan(self, state, *, trace=False, intermediates_only=False, nearby=None):
        """Run one policy, optionally handing off just before the final action."""
        if self.training:
            raise ValueError("Disable dropout before planning")
        if trace and intermediates_only:
            raise ValueError("A full trace requires the terminal action")
        device = state.here.device
        if not intermediates_only and nearby is None:
            nearby = decision_geometry(state.index, device, self.radius)[1]
        n = len(state.here)
        owner = torch.arange(n, device=device)
        slots = self.navigation.count.out_features
        points = owner.new_full((n, slots), -1)
        if trace:
            horizons = torch.zeros_like(points)
            terminals = owner.new_full((n,), -1)
        for step in range(slots):
            prefix = points[owner, :step]
            d = self.decision(state, owner, prefix, owner.new_full(owner.shape, step))
            length = d.lengths.argmax(-1) + 1
            if hasattr(self, "recorded_decisions"):
                self.recorded_decisions.append((owner, d.here, d.goal, length))
            if trace:
                horizons[owner, step] = length
            final = length == step + 1
            middle = length > step + 1
            if not intermediates_only and final.any():
                # Finishing here is a valid outcome. Forcing a nonzero last
                # leg would turn an already optimal stop into a detour.
                stop = destination_choice(d.goal[final], nearby)
                if trace:
                    terminals[owner[final]] = stop
                go = stop != d.here[final]
                points[owner[final][go], step] = stop[go]
            if middle.any():
                group = owner[middle]
                horizon = length[middle]
                draft = points[group, :int(horizon.max())]
                logits = self.navigation(state, draft, horizon, group, keys=state.keys[group],
                                         conditioned_task=d.task[middle], goal=d.goal[middle],
                                         output_slot=step)[:, 0]
                allowed = d.possible()[middle]
                logits = logits.masked_fill(~allowed, -torch.inf)
                if not logits.isfinite().any(1).all():
                    raise ValueError("No executable intermediate waypoint")
                points[group, step] = logits.argmax(-1)
            # A selected final leg completes that example even if it moves.
            # Only intermediate arrivals need to read the map again.
            owner = owner[middle]
            if not owner.numel():
                break
        if intermediates_only:
            # The last iteration has no intermediate decisions. No stop,
            # including a no-movement stop, belongs in its own context.
            return points[:, :step], (points >= 0).sum(1)
        plans = [tuple(int(state.index.rows[col]) for col in row if col >= 0)
                 for row in points.tolist()]
        if trace:
            # A terminal decision at the current location has no movement.
            # Preserve it separately without adding a fictitious graph edge.
            return plans, [[h for h in row if h] for row in horizons.tolist()], terminals.tolist()
        return plans
