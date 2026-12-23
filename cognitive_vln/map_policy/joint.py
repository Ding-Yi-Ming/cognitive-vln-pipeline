"""Navigation-trained semantic graph, route grounding and local decisions."""

import math
from dataclasses import replace

import torch
from torch import nn

from .candidates import CANDIDATE_DIM
from .proposals import RouteProposals
from .reader import mlp
from .refinement import MapRefinement
from .region_route import RegionRoute
from .targets import ROUTE_POINTS
from .waypoints import expected_advance, spatial


class SemanticGraph(nn.Module):
    """Encode a building independently of instructions or the agent's path."""

    def __init__(self, d, h, p):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(2 * d + 2), nn.Linear(2 * d + 2, h))
        self.edge = mlp(2 * h + 7, h, h + 1, p)
        self.graph = nn.LayerNorm(h)
        self.regions = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, h))
        self.pool = nn.Linear(h, h)
        self.room = mlp(2 * h, h, h, p)
        self.output = mlp(2 * h, h, d, p)
        self.topology = nn.Linear(h, d)
        self.scale = nn.Parameter(torch.tensor(0.15))

    def forward(self, m, language_adapter):
        # Map and instruction tokens start in the same frozen text feature space.
        words = language_adapter(m.descriptions.float())
        base = self.input(torch.cat([m.local, words, m.flags], -1))
        a, b = m.links
        edge = self.edge(torch.cat([base[a], base[b], m.link_features], -1)).float()
        gate = edge[:, -1:].sigmoid()
        message = edge[:, :-1] * gate
        # Contiguous incoming edges give reproducible sums on the GPU.
        aggregate = torch.segment_reduce(
            torch.cat([message, gate], -1), "sum", lengths=m.link_counts
        )
        pooled, norm = aggregate[:, :-1], aggregate[:, -1:]
        nodes = self.graph(base + pooled / norm.clamp_min(1))
        region = self.regions(torch.cat([m.local[m.regions], m.topology], -1))
        logits = (region @ self.pool(nodes).T).float() / math.sqrt(nodes.shape[1])
        # Empty rooms have no member evidence. Overlapping memberships are allowed.
        weight = logits.masked_fill(~m.members.T.bool(), -1e9).softmax(1) * m.members.T
        rooms = region + self.room(torch.cat([region, weight @ nodes], -1))
        feedback = m.members @ rooms / m.members.sum(1, keepdim=True).clamp_min(1)
        local = self.output(torch.cat([nodes, feedback], -1))
        return replace(
            m,
            local=m.local + self.scale * local,
            topology=m.topology + self.scale * self.topology(rooms),
        ), words


class CenterEncoder(nn.Module):
    """Ground the instruction at each map center and score ordered stages."""

    def __init__(self, d, h, heads, p):
        super().__init__()
        self.scene = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, h))
        self.position = mlp(7, h, h, p)
        self.stage = nn.Parameter(torch.randn(ROUTE_POINTS, h) * 0.02)
        self.encode = nn.Linear(d, h)
        self.clause = nn.MultiheadAttention(h, heads, batch_first=True)
        self.align = nn.MultiheadAttention(h, heads, batch_first=True)
        self.cells = nn.Sequential(
            nn.LayerNorm(3 * h), mlp(3 * h, h, h, p), nn.LayerNorm(h)
        )
        self.route = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h))
        self.strength = nn.Parameter(torch.tensor(0.15))

    def encode_centers(self, m, x, task):
        # Every segment has one instruction and a constant initial pose. Segment
        # order, unlike the number of previous events, carries no information.
        _, words, mask = task
        episode = x["episode"]
        sizes = episode.unique_consecutive(return_counts=True)[1]
        first = sizes.cumsum(0) - sizes
        start = x["start"][first]
        text = self.encode(words[first])
        padding = ~mask[first]
        here = m.travel[start].float()
        geometry = spatial(
            m.xyz[m.centers], m.xyz[start], x["initial_rotation"][first], here
        )
        room = torch.cat([m.local[m.regions], m.topology], -1)
        env = self.scene(torch.cat([m.local[m.centers], m.center_regions @ room], -1))
        keys = env[None] + self.position(geometry)
        grounded = self.align(
            keys, text, text, key_padding_mask=padding, need_weights=False
        )[0]
        cells = self.cells(torch.cat([keys, grounded, keys * grounded], -1))
        return first, start, cells, text, padding

    def score_centers(self, cells, text, padding):
        stage = self.stage[None].expand(len(cells), -1, -1)
        queries = self.clause(
            stage, text, text, key_padding_mask=padding, need_weights=False
        )[0]
        return (
            self.route(queries + stage) @ cells.transpose(1, 2)
        ).float() / math.sqrt(cells.size(-1))


class RouteGrounding(CenterEncoder):
    """Predict the complete ordered route from the start and the instruction."""

    def __init__(self, d, h, heads, p, text_dim):
        super().__init__(d, h, heads, p)
        self.refine = MapRefinement(d, h, heads, p)
        self.proposals = RouteProposals(d, h, heads, p)
        self.region_route = RegionRoute(text_dim, h, heads, p)

    def forward(self, m, x, task, descriptions):
        episode = x["episode"]
        first, start, cells, text, padding = self.encode_centers(m, x, task)
        unimodal = text
        cells, text = self.refine(m, cells, text, padding)
        delta, description_logits = self.region_route(
            m, start, x["initial_rotation"][first], x["words"][episode[first]], padding
        )
        cells = cells + delta
        scores = self.score_centers(cells, text, padding)
        evidence, update, diagnostics = self.proposals(
            m,
            start,
            x["initial_rotation"][first],
            cells,
            text,
            padding,
            unimodal,
            descriptions,
        )
        diagnostics["description_logits"] = description_logits
        diagnostics["proposal_first"] = first
        return (scores + evidence)[episode], (cells + update)[episode], diagnostics


class RouteComparison(nn.Module):
    """Learn how a move compares with other branches and unfinished route stages."""

    def __init__(self, width, dropout):
        super().__init__()
        self.encode = nn.Sequential(
            nn.LayerNorm(5 * width + 2 * ROUTE_POINTS),
            mlp(5 * width + 2 * ROUTE_POINTS, 2 * width, width, dropout),
        )
        self.pool = nn.Linear(width, 1)
        self.rank = mlp(3 * width, width, 1, dropout)
        # Preserve the C3 decision on the very first forward pass.
        nn.init.zeros_(self.rank[-1].weight)
        nn.init.zeros_(self.rank[-1].bias)

    def forward(self, features, gain, pending, valid):
        x = self.encode(torch.cat([features, gain, gain * pending[:, None]], dim=-1))
        logits = self.pool(x).squeeze(-1).float().masked_fill(~valid, -torch.inf)
        logits = logits.masked_fill(~valid.any(-1, keepdim=True), 0)
        weights = logits.softmax(-1).masked_fill(~valid, 0)
        pooled = weights[:, None] @ x
        contrast = torch.cat([x, x - pooled, x * pooled], -1)
        return self.rank(contrast).squeeze(-1).masked_fill(~valid, 0)


class PrefixScorer(nn.Module):
    """Predict success and SPL for stopping now, without observing future moves."""

    def __init__(self, width, dropout):
        super().__init__()
        # Summarize every stage in order, retaining local agreement between the
        # start-of-route prediction and the history-conditioned distribution.
        self.stage = mlp(2 * width + 6, width, width, dropout)
        inputs = (2 + ROUTE_POINTS) * width + 1
        self.context = nn.Sequential(
            nn.LayerNorm(inputs), mlp(inputs, 2 * width, width, dropout)
        )
        self.scores = nn.Linear(width, 2)
        self.delta = nn.Linear(width + 2, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(
        self, state, cells, route, plan, distance, pending, expectation, near, length
    ):
        prior = plan["prior_logits"].float().softmax(-1)
        local = torch.exp(-distance[:, None] / 2)
        evidence = torch.stack(
            [
                pending,
                expectation,
                near,
                (prior * local).sum(-1),
                (route * prior).sum(-1),
                route.amax(-1),
            ],
            -1,
        )
        stages = self.stage(torch.cat([route @ cells, prior @ cells, evidence], -1))
        here = (local @ cells).squeeze(1) / local.sum(-1).clamp_min(1e-6)
        context = self.context(
            torch.cat([state, here, stages.flatten(1), length[:, None]], -1)
        )
        scores = self.scores(context)
        return self.delta(torch.cat([context, scores], -1)).squeeze(-1), scores.float()


class LocalDecisions(nn.Module):
    """Score individual actions using a grounded map and the current plan."""

    def __init__(self, model, graph, ground):
        super().__init__()
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.map = graph
        self.ground = ground
        self.state = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, h))
        self.candidate = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.geometry = mlp(CANDIDATE_DIM + 2 * ROUTE_POINTS, h, h, p)
        self.instruction = nn.MultiheadAttention(
            h, model["attention_heads"], kdim=d, vdim=d, batch_first=True
        )
        self.move = mlp(5 * h, 2 * h, 1, p)
        self.finish = mlp(2 * h + 3 * ROUTE_POINTS, h, 1, p)

    def stop_features(self, m, token, plan, cells, current):
        state = self.state(torch.cat([token[:, 0], m.local[current]], -1))
        route = plan["route_logits"].float().softmax(-1)
        pending = (-plan["traversed_logits"]).sigmoid()
        distance = m.travel[current].float().clamp_max(60)
        expectation = (route * distance[:, None, :].log1p()).sum(-1)
        near = (route * torch.exp(-distance[:, None, :] / 2)).sum(-1)
        end = (route[:, -1:, :] @ cells).squeeze(1)
        stop = self.finish(
            torch.cat([state, end, pending, expectation, near], -1)
        ).squeeze(-1)
        return stop, state, route, pending, distance, expectation, near

    def movement(self, m, x, task, cells, current, state, route, pending):
        ids = x["candidates"].clamp_min(0)
        with torch.autocast(state.device.type, enabled=False):
            gain = expected_advance(m.travel, current, ids, route)
            # Interpolate along traversable routes, including at doors and stairs.
            dist = m.travel[ids].float()
            weights = (-dist).masked_fill(~dist.isfinite(), -1e9).softmax(
                -1
            ) * dist.isfinite()
            vicinity = weights @ cells.float()
        features = self.geometry(
            torch.cat([x["geometry"], gain, gain * pending[:, None]], -1)
        )
        query = self.candidate(m.local[ids]) + features + vicinity
        _, words, mask = task
        text = self.instruction(
            query, words, words, key_padding_mask=~mask, need_weights=False
        )[0]
        h = state[:, None].expand_as(query)
        features = torch.cat([h, query, text, query * text, h * query], -1)
        move = self.move(features).squeeze(-1)
        return move, features, gain


class JointNavigation(LocalDecisions):
    def __init__(self, model):
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        graph = SemanticGraph(d, h, p)
        ground = RouteGrounding(d, h, model["attention_heads"], p, model["text_dim"])
        super().__init__(model, graph, ground)
        self.compare = RouteComparison(h, p)
        self.arrival = PrefixScorer(h, p)

    def forward(self, m, x, token, task, plan, cells):
        current = x["anchors"][x["episode"], x["step"]]
        stop, state, route, pending, distance, expectation, near = self.stop_features(
            m, token, plan, cells, current
        )
        length = x["events"][x["episode"], x["step"], 7]
        delta, plan["prefix_scores"] = self.arrival(
            state, cells, route, plan, distance, pending, expectation, near, length
        )
        stop = stop.float() + delta.float()
        if x["candidates"].size(1) == 0:
            return x["geometry"].new_empty(x["candidates"].shape), stop.float()
        move, features, gain = self.movement(
            m, x, task, cells, current, state, route, pending
        )
        comparison = self.compare(features, gain, pending, x["valid"])
        return move.float() + comparison.float(), stop.float()
