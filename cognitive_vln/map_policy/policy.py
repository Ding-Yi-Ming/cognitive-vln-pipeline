from dataclasses import dataclass, replace
from time import perf_counter

import torch
from torch import nn

from .candidates import CANDIDATE_DIM
from .history import History
from .memory_adapter import SceneMemory
from .proposals import RouteMemory
from .reader import MapAdapters, Reader, SemanticGraph, mlp
from .targets import ROUTE_POINTS
from .teacher import EncoderLayer, RouteLanguage, apply_layer
from .waypoints import RouteUpdate, expected_advance


@dataclass(frozen=True)
class EpisodeContext:
    """Static scene and instruction evidence shared by one rollout batch."""

    memory: SceneMemory
    columns: torch.Tensor
    words: torch.Tensor
    summary: torch.Tensor
    anchored: torch.Tensor
    cells: torch.Tensor
    prior: torch.Tensor
    proposal: torch.Tensor
    first: torch.Tensor

    def survivors(self, keep):
        # navigate supplies a single decision per live instruction, in order.
        if len(keep) == len(self.words):
            return self
        return replace(
            self,
            words=self.words[keep],
            summary=self.summary[keep],
            anchored=self.anchored[keep],
            cells=self.cells[keep],
            prior=self.prior[keep],
            proposal=self.proposal[keep],
            first=torch.arange(len(keep), device=self.first.device),
        )

    def restore_columns(self, diagnostics, original, start):
        # Labels and diagnostic tools use building-wide indices. Keep their
        # order intact, with an impossible score for every omitted reference.
        if len(self.columns) != len(original.centers):
            for key in ("prior_logits", "route_logits", "proposal_logits"):
                values = diagnostics[key]
                expanded = values.new_full(
                    (*values.shape[:-1], len(original.centers)), -torch.inf
                )
                diagnostics[key] = expanded.index_copy(-1, self.columns, values)
        diagnostics["proposal_paths"] = original.paths[start[self.first]]


@dataclass
class PolicyOutput:
    map_token: torch.Tensor
    move_logits: torch.Tensor
    stop_logit: torch.Tensor
    history_state: torch.Tensor
    diagnostics: dict
    context: EpisodeContext


class Timer:
    def __init__(self, device, enabled, profile_memory=False):
        self.enabled = enabled
        self.device = device
        self.times = {}
        self.last = self.clock()
        self.profile = profile_memory and enabled and device.type == "cuda"
        self.extra_bytes = {}
        if self.profile:
            self.reset_peak()

    def reset_peak(self):
        torch.cuda.reset_peak_memory_stats(self.device)
        self.baseline = torch.cuda.memory_allocated(self.device)

    def clock(self):
        if self.enabled and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return perf_counter()

    def mark(self, name):
        if self.enabled:
            now = self.clock()
            self.times[name] = (now - self.last) * 1000
            self.last = now
            if self.profile:
                self.extra_bytes[name] = (
                    torch.cuda.max_memory_allocated(self.device) - self.baseline
                )
                self.reset_peak()


class StepDecision(nn.Module):
    """Compare all live destinations and the current location at every step."""

    def __init__(self, model, teacher, features):
        super().__init__()
        width = model["text_dim"]
        self.context = nn.Linear(model["hidden_dim"], width)
        self.locations = nn.Sequential(
            nn.LayerNorm(features), nn.Linear(features, width)
        )
        self.layers = nn.ModuleList(
            EncoderLayer(width, teacher["heads"], teacher["hidden"]) for _ in range(8)
        )
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.output = nn.Linear(width, features, bias=False)

    def forward(self, state, words, mask, places, valid, phase):
        # The state already incorporates pose, history and the updated route.
        context = self.context(torch.cat((state[:, None], words), 1))
        x = torch.cat((context, self.locations(places)), 1)
        # Both the state and the current location remain visible at dead ends.
        allowed = torch.cat((nn.functional.pad(mask, (1, 1), value=True), valid), 1)[
            :, None, None
        ]
        # Words have positions. All places share one phase so neither padding
        # nor the arbitrary ordering of graph neighbors can encode a choice.
        rotary = torch.cat(
            (phase[: context.size(1)], phase[:1].expand(places.size(1), -1))
        )
        for layer in self.layers:
            x = apply_layer(layer, x, allowed, rotary)
        return self.output(self.norm(x[:, context.size(1) :]))


class Places(nn.Module):
    """One representation and the same two predictions at every location.

    Column zero is the current node. Others are legal graph destinations. The
    STOP sigmoid is independent of the number of available movement actions.
    """

    def __init__(self, model, teacher):
        super().__init__()
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.position = mlp(CANDIDATE_DIM, 256, d, 0.0)
        self.relative = nn.Linear(4 * d, 512)
        self.intent = nn.Linear(d, 256)
        self.state = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, h))
        self.candidate = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.geometry = mlp(CANDIDATE_DIM + 2 * ROUTE_POINTS, h, h, p)
        self.instruction = nn.MultiheadAttention(
            h, model["attention_heads"], kdim=d, vdim=d, batch_first=True
        )
        self.options = nn.Sequential(
            nn.LayerNorm(5 * h + 2 * ROUTE_POINTS),
            mlp(5 * h + 2 * ROUTE_POINTS, 2 * h, h, p),
        )
        self.pool = nn.Linear(h, 1)
        self.stage = mlp(2 * h + 6, h, h, p)
        n = (2 + ROUTE_POINTS) * h + 1
        self.progress = nn.Sequential(nn.LayerNorm(n), mlp(n, 2 * h, h, p))
        self.preference = nn.Linear(d, ROUTE_POINTS)
        # Dense, trainable across all features, including cross terms that start at zero.
        self.mix = nn.Linear(
            512 + 8 * h + 256 + 2 * h + 3 * ROUTE_POINTS, 256 + 3 * h + 128 + h
        )
        self.score = nn.Linear(self.mix.out_features + h + 1, 2)
        self.decision = StepDecision(model, teacher, self.score.in_features)

    def forward(self, m, x, token, task, plan, cells, phase):
        current = x["anchors"][x["episode"], x["step"]]
        ids = torch.cat([current[:, None], x["candidates"].clamp_min(0)], 1)
        valid = nn.functional.pad(x["valid"], (1, 0), value=False)
        geometry = nn.functional.pad(x["geometry"], (0, 0, 1, 0))
        z = token[:, 0]
        state = self.state(torch.cat([z, m.local[current]], -1))
        route = plan["route_logits"].float().softmax(-1)
        prior = plan["prior_logits"].float().softmax(-1)
        pending = (-plan["traversed_logits"]).sigmoid()
        with torch.autocast(z.device.type, enabled=False):
            travel = m.travel[ids].float()
            vicinity = (-travel).masked_fill(~travel.isfinite(), -1e9).softmax(
                -1
            ) * travel.isfinite()
            distance = travel.clamp_max(60)
            gain = expected_advance(m.travel, current, ids, route)
            weight = self.preference(z.float()).softmax(-1) * pending
            advance = (gain * weight[:, None]).sum(-1, keepdim=True)
            expected = distance.log1p() @ route.transpose(1, 2)
            local = torch.exp(-distance / 2)
            near = local @ route.transpose(1, 2)
            here = (local[:, :1] @ cells.float()).squeeze(1) / local[:, 0].sum(
                -1, keepdim=True
            ).clamp_min(1e-6)
            neighborhood = vicinity @ cells.float()
        evidence = torch.stack(
            [
                pending,
                expected[:, 0],
                near[:, 0],
                (prior * local[:, :1]).sum(-1),
                (route * prior).sum(-1),
                route.amax(-1),
            ],
            -1,
        )
        stages = self.stage(torch.cat([route @ cells, prior @ cells, evidence], -1))
        length = x["events"][x["episode"], x["step"], 7]
        progress = self.progress(
            torch.cat([state, here, stages.flatten(1), length[:, None]], -1)
        )
        key = (
            self.candidate(m.local[ids])
            + self.geometry(torch.cat([geometry, gain, gain * pending[:, None]], -1))
            + neighborhood
        )
        _, words, mask = task
        word, _ = self.instruction(
            key, words, words, key_padding_mask=~mask, need_weights=False
        )
        features = torch.cat(
            [
                state[:, None].expand_as(key),
                key,
                word,
                key * word,
                state[:, None] * key,
            ],
            -1,
        )
        options = self.options(torch.cat([features, gain, gain * pending[:, None]], -1))
        weights = (
            self.pool(options).squeeze(-1).float().masked_fill(~valid, -1e9).softmax(-1)
            * valid
        )
        pooled = weights[:, None] @ options
        compare = torch.cat([options, options - pooled, options * pooled], -1)
        end = (route[:, -1:] @ cells).squeeze(1)
        global_state = torch.cat([state, end, pending], -1)
        with torch.autocast(z.device.type, enabled=False):
            pose = self.position(geometry.float())
            ref = z.float()[:, None].expand_as(pose)
            relative = nn.functional.gelu(
                self.relative(
                    torch.cat([ref, pose, ref * pose, (ref - pose).abs()], -1)
                )
            )
            intent = nn.functional.gelu(self.intent(z.float()))
            common = torch.cat([intent, global_state.float()], -1)[:, None].expand(
                -1, ids.size(1), -1
            )
            places = torch.cat(
                [relative, features.float(), compare.float(), common, expected, near],
                -1,
            )
            hidden = nn.functional.gelu(self.mix(places))
            shared = progress.float()[:, None].expand(-1, ids.size(1), -1)
            inputs = torch.cat([hidden, shared, advance], -1)
        delta = self.decision(z, words, mask, inputs, x["valid"], phase)
        with torch.autocast(z.device.type, enabled=False):
            values = self.score(inputs + delta.float())
        moves = values[:, 1:, 0].masked_fill(~x["valid"], -torch.inf)
        return moves, values[:, :, 1]


class Policy(nn.Module):
    def __init__(self, c):
        super().__init__()
        m = c["model"]
        d, h, p = m["hidden_dim"], m["action_dim"], m["dropout"]
        self.maps = MapAdapters(d, p)
        self.graph = SemanticGraph(d, h, p)
        self.reader = Reader(m, c["candidates"].get("radius_m", 3.0))
        self.routes = RouteMemory(d, h, m["attention_heads"], p)
        self.history = History(m, c["history"])
        self.plan = RouteUpdate(m)
        self.places = Places(m, c["teacher"])
        self.teacher = RouteLanguage(m, c["teacher"])
        self.deployment_maps = None

    def parameter_counts(self):
        modules = {
            name: sum(p.numel() for p in module.parameters() if p.requires_grad)
            for name, module in self.named_children()
        }
        # Map preparation, the command pass and the initial plan are cached.
        per_step = sum(modules[k] for k in ("reader", "history", "plan", "places"))
        per_step -= sum(
            p.numel() for p in self.reader.language.parameters() if p.requires_grad
        )
        return {
            "total": sum(modules.values()),
            "modules": modules,
            "per_step": per_step,
            "frozen_neobert": sum(
                p.numel() for p in self.teacher.parameters() if not p.requires_grad
            ),
        }

    def prepare(self, m, x, timer):
        if self.deployment_maps is not None:
            m = self.deployment_maps(m)
        m, descriptions = self.graph(self.maps(m), self.reader.language.adapter)
        # Do not score other islands just because they share a building ID.
        start = m.travel[x["start"]].isfinite()
        columns = torch.where(start.any(0))[0]
        if len(columns) != len(m.centers):
            m = replace(
                m,
                centers=m.centers[columns],
                center_regions=m.center_regions[columns],
                travel=m.travel.index_select(1, columns),
                paths=m.paths.index_select(1, columns),
            )
            start = start[:, columns]
        sizes = x["episode"].unique_consecutive(return_counts=True)[1]
        first = sizes.cumsum(0) - sizes
        routes, valid = self.teacher.route_tokens(
            m, x["start"][first], x["initial_rotation"][first]
        )
        command, evidence = self.teacher(x["words"], x["mask"], routes, valid)
        words, summary = self.reader.language(command.bfloat16(), x["mask"])
        timer.mark("map_adapt")
        anchored, cells, diagnostics = self.routes(
            m, x, words, x["mask"], descriptions, first, evidence
        )
        # History and arrival use the original confidence. Only the route
        # update needs to scale it relative to the live observation.
        prior = anchored.masked_fill(
            ~start[diagnostics["proposal_first"]][:, None], -torch.inf
        )
        timer.mark("route")
        return EpisodeContext(
            m,
            columns,
            words,
            summary,
            anchored,
            cells,
            prior,
            diagnostics["proposal_logits"],
            diagnostics["proposal_first"],
        )

    def forward(self, original, x, timer=None, previous=None, context=None):
        timer = timer or Timer(original.xyz.device, False)
        if context is None:
            context = self.prepare(original, x, timer)
        elif (
            self.training or original.scene != context.memory.scene or previous is None
        ):
            raise ValueError("Cached routes require a continuation of the same rollout")
        m = context.memory
        episode = x["episode"]
        prefix, state = self.history(x, m, context.cells, context.prior, previous)
        h = prefix[episode, x["step"]]
        pose = self.reader.pose(x["rotation"].flatten(1))
        query = self.reader.query(torch.cat([context.summary[episode], h, pose], -1))
        words = context.words[:, : x["mask"].size(1)]
        task = query, words[episode], x["mask"][episode]
        timer.mark("history")
        z = self.reader(m, task, x)
        token, logits, passed = self.plan(
            m, x, z, task, context.anchored[episode] * self.routes.strength
        )
        diagnostics = {
            "proposal_logits": context.proposal,
            "proposal_first": context.first,
            "prior_logits": context.prior[episode],
            "route_logits": logits,
            "traversed_logits": passed,
        }
        timer.mark("map_read")
        move, arrival = self.places(
            m, x, token, task, diagnostics, context.cells[episode], self.teacher.phase
        )
        context.restore_columns(diagnostics, original, x["start"])
        diagnostics["outcome"] = arrival
        timer.mark("score")
        return PolicyOutput(token, move, arrival[:, 0], state, diagnostics, context)


def action(rows, move_logits, stop_probability, threshold):
    if stop_probability >= threshold:
        return "STOP", None
    if not rows:
        return "NO_WAYPOINT", None
    return "GO_TO", rows[int(move_logits[: len(rows)].argmax())]
