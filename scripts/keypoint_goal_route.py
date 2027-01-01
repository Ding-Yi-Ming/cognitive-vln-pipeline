"""Re-estimate the destination on each arrival and finish at the selected site.

All arrivals below are simulated on the directed execution graph at departure.
Only the selected next leg becomes part of the prefix. A goal distribution is
never turned into a mandatory waypoint for the rest of the route.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from goal_route_forks import fork_loss, stop_ranking
from keypoint_language import LanguagePolicy
from keypoint_ordered import ArrivalReader, reachable_sites
from keypoint_plan import decision_geometry, destination_choice, destination_loss, plan_losses
from keypoint_world import AlongRoute
from keypoint_yaw import align_building, body_in_map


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

    def groups(self):
        return {**super().groups(), "reestimate": (self.revise,)}

    def inherit(self, weights):
        """Import the verified B policy without the separate candidate comparator."""
        inherited = {k: v for k, v in weights.items() if not k.startswith(("critic.", "empty."))}
        expected = set(self.state_dict()) - {"revise.weight"}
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
        # Class k means k intermediate waypoints followed by a terminal site.
        length = self.navigation.count((initial[:, :1] + offset)[:, 0]).float()
        return route_decision(goal, conditioned, length, reachable, here, done)

    def count_logits(self, state):
        return self.navigation.lengths(state)

    def objective(self, state, targets, choices, sites, *, audit=False, goal_prefix=None, forks=()):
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
        current = self.decision(state, owner, prefix, count)
        # The rollout does not request another length after its last leg.
        # A complete teacher trajectory must never train a stop on a prefix.
        count_loss = F.cross_entropy(self.count_logits(state), lengths - 1)
        # The endpoint is a distribution over physical nodes. Unreachable
        # alternatives carry no probability. The demonstrated stop stays valid.
        end = targets[owner, lengths - 1]

        # A prefix generated by the learner is valid evidence about the goal.
        # It must not receive next-turn labels for an unrelated expert position.
        revised = current
        if goal_prefix is not None:
            steps = (goal_prefix >= 0).sum(1)
            revised = self.decision(state, owner, goal_prefix, steps)

        def localization(scores):
            return (F.cross_entropy(scores, end) + destination_loss(scores, sites).mean()) / 2

        goal_loss = (localization(state.destination) + localization(revised.goal)) / 2

        # One static map per batch. Do not retain the logits, the targets
        # or any learned representation across optimizer updates.
        index = state.map_memory.index
        cache = getattr(index, "_stop_masks", None)
        if cache is None or cache[0] != self.radius or cache[1].device != targets.device:
            cache = (self.radius, decision_geometry(index, targets.device, self.radius)[1])
            index._stop_masks = cache
        ranking, comparison = stop_ranking(
            torch.cat((state.destination, revised.goal)), sites.repeat(2, 1), cache[1], audit=audit)

        # Two supervised states of the same demonstration, no sampled candidates.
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
        route_loss = .5 * (exact + accepted).mean()
        aux, proof = self.navigation.refine.supervision(
            self.navigation, state, targets, choices, audit)
        loss = goal_loss + count_loss + route_loss + aux + .5 * ranking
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
            proof.update(stop_comparison=comparison,
                         prefix=count.tolist(), here=current.here.tolist(), goal=end.tolist(),
                         supervised_points=int(valid.sum()))
            if goal_prefix is not None:
                proof.update(goal_prefix=goal_prefix.tolist(), goal_here=revised.here.tolist())
        stats = dict(goal=goal_loss.detach(), ranking=ranking.detach(), length=count_loss.detach(),
                     route=route_loss.detach(), events=aux.detach())
        if forks:
            stats["fork"] = contrast.detach()
        return loss, stats, proof

    @torch.no_grad()
    def plan(self, state, *, trace=False, intermediates_only=False):
        """Run one policy, optionally handing off just before the final action."""
        if self.training:
            raise ValueError("Disable dropout before planning")
        if trace and intermediates_only:
            raise ValueError("A full trace requires the terminal action")
        device = state.here.device
        if not intermediates_only:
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
