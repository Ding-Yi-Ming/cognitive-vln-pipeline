"""One map, a revisable goal distribution and one ordered route.

All arrivals below are simulated on the directed execution graph at departure.
Only the selected next leg becomes part of the prefix. A goal distribution is
never turned into a mandatory waypoint for the rest of the route.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from keypoint_language import LanguagePolicy
from keypoint_ordered import ArrivalReader, conditional_counts, metric_depth
from keypoint_plan import decision_geometry, destination_choice, destination_loss, plan_losses
from keypoint_world import AlongRoute
from keypoint_yaw import align_building, body_in_map


@dataclass
class Decision:
    goal: torch.Tensor
    task: torch.Tensor
    lengths: torch.Tensor
    depth: torch.Tensor
    left: torch.Tensor
    here: torch.Tensor

    def possible(self):
        return (self.depth > 0) & (self.depth <= self.left[:, None])


class GoalRoutePolicy(ArrivalReader, LanguagePolicy):
    """Ground once, then condition each decision on the prefix and its goal belief."""

    prepare_frame = staticmethod(align_building)

    def __init__(self, config):
        super().__init__(config)
        self.navigation.refine = AlongRoute(config, "B")
        d = config["model"]["hidden_dim"]
        # A log-likelihood correction to the original query and a STOP correction.
        # Starting at zero preserves the pretrained distribution on the same frame.
        self.revise = nn.Linear(d, d, bias=False)
        self.halt = nn.Linear(d, 1, bias=False)
        nn.init.zeros_(self.revise.weight)
        nn.init.zeros_(self.halt.weight)

    def inherit(self, weights):
        """Import the verified B policy without the separate candidate comparator."""
        inherited = {k: v for k, v in weights.items() if not k.startswith("critic.")}
        expected = set(self.state_dict()) - {"revise.weight", "halt.weight"}
        if set(inherited) != expected:
            raise ValueError(f"Unexpected transfer keys: {sorted(expected ^ set(inherited))}")
        inherited["revise.weight"] = torch.zeros_like(self.revise.weight)
        inherited["halt.weight"] = torch.zeros_like(self.halt.weight)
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
        depth = metric_depth(m)
        task, left, here = self.progress(state, owner, prefix, done)
        costs = depth[here].long()
        initial = state.task[owner]
        change = self.reader.norm(task[:, 0]) - self.reader.norm(initial[:, 0])
        prior = state.destination[owner]
        query = self.revise(change)
        residual = torch.bmm(state.keys[owner], query[..., None]).squeeze(-1)
        goal = prior + residual.float() / query.size(-1)**.5
        # The graph is directed. Do not keep mass beyond a one-way passage.
        # A goal may take several legs. The exact budget is applied to each move.
        goal = goal.masked_fill(costs == 255, -torch.inf)
        # The departure task already contains the initial expected goal. Update
        # it by the change in expectation, so the prior is never counted twice.
        shift = torch.bmm((goal.softmax(-1) - prior.softmax(-1))[:, None], state.nodes[owner])
        offset = self.condition(shift)
        conditioned = torch.cat((task[:, :1] + offset, task[:, 1:]), 1)
        # Total length is a provisional forecast. Reconsider it after each leg.
        positive = self.navigation.count((initial[:, :1] + offset)[:, 0]).float()
        length = torch.cat((state.stop[owner, None], positive), 1)
        mobile = ((costs > 0) & (costs <= left[:, None])).any(-1)
        length = conditional_counts(length, self.halt(change).flatten().float(), done, left * mobile)
        return Decision(goal, conditioned, length, costs, left, here)

    def objective(self, state, targets, choices, sites, *, audit=False):
        """Supervise departure, an intermediate decision and actual arrival.

        The model sees only confirmed prefix points. The demonstrated length
        conditions the denoising loss, never goal estimation or STOP prediction.
        """
        valid = targets >= 0
        lengths = valid.sum(1)
        owner = torch.arange(len(targets), device=targets.device)
        count = 1 + (torch.rand_like(lengths, dtype=torch.float) * (lengths - 1)).long()
        count = torch.where(lengths > 1, count, 0)
        slots = torch.arange(targets.size(1), device=targets.device)
        prefix = targets.masked_fill(slots >= count[:, None], -1)
        current = self.decision(state, owner, prefix, count)
        arrival = self.decision(state, owner, targets, lengths)
        count_loss = (F.cross_entropy(self.count_logits(state), lengths)
                      + F.cross_entropy(current.lengths, lengths)
                      + F.cross_entropy(arrival.lengths, lengths)) / 3
        # The endpoint is a distribution over physical nodes. Unreachable
        # alternatives carry no probability. The demonstrated stop stays valid.
        end = targets[owner, lengths - 1]

        def localization(scores):
            return (F.cross_entropy(scores, end) + destination_loss(scores, sites).mean()) / 2

        goal_loss = (localization(state.destination) + localization(current.goal)) / 2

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
        loss = goal_loss + count_loss + route_loss + aux
        if audit:
            if (not valid[:, 0].all() or not (arrival.here == end).all()
                    or not (sites == end[:, None]).any(1).all() or (arrival.left < 0).any()
                    or not current.possible()[owner, targets[owner, count]].all()
                    or not torch.isfinite(loss)):
                raise ValueError("Invalid ordered route supervision")
            proof.update(prefix=count.tolist(), here=current.here.tolist(), goal=end.tolist(),
                         supervised_points=int(valid.sum()), remaining=arrival.left.tolist())
        stats = dict(goal=goal_loss.detach(), length=count_loss.detach(),
                     route=route_loss.detach(), events=aux.detach())
        return loss, stats, proof

    @torch.no_grad()
    def plan(self, state):
        """One deterministic trajectory. No repeated map encodings or reranking."""
        if self.training:
            raise ValueError("Disable dropout before planning")
        device = state.here.device
        nearby = decision_geometry(state.index, device, self.radius)[1]
        n = len(state.here)
        owner = torch.arange(n, device=device)
        points = owner.new_full((n, self.budget), -1)
        for step in range(self.budget):
            prefix = points[owner, :step]
            d = self.decision(state, owner, prefix, owner.new_full(owner.shape, step))
            length = d.lengths.argmax(-1)
            moving = length > step
            if not moving.any():
                break
            final = length == step + 1
            middle = length > step + 1
            if final.any():
                # Finishing here is a valid outcome. Forcing a nonzero last
                # leg would turn an already optimal stop into a detour.
                legal = d.depth[final] <= d.left[final, None]
                logits = d.goal[final].masked_fill(~legal, -torch.inf)
                stop = destination_choice(logits, nearby)
                go = stop != d.here[final]
                points[owner[final][go], step] = stop[go]
                moving[final] = go
            if middle.any():
                group = owner[middle]
                horizon = length[middle]
                draft = points[group, :int(horizon.max())]
                logits = self.navigation(state, draft, horizon, group, keys=state.keys[group],
                                         conditioned_task=d.task[middle], goal=d.goal[middle],
                                         output_slot=step)[:, 0]
                allowed = d.possible()[middle]
                # Reserve one edge per future leg while the forecast is feasible.
                room = d.left[middle] - (horizon - step - 1)
                fit = allowed & (d.depth[middle] <= room[:, None])
                allowed = torch.where(fit.any(-1, keepdim=True), fit, allowed)
                logits = logits.masked_fill(~allowed, -torch.inf)
                if not logits.isfinite().any(1).all():
                    raise ValueError("No executable intermediate waypoint")
                points[group, step] = logits.argmax(-1)
            owner = owner[moving]
            if not owner.numel():
                break
        return [tuple(int(state.index.rows[col]) for col in row if col >= 0)
                for row in points.tolist()]
