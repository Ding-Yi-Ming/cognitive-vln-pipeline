from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn

from .candidates import CANDIDATE_DIM
from .history import History
from .language import Language
from .proposals import Routes
from .reader import SemanticGraph, mlp


@dataclass
class PolicyOutput:
    map_token: torch.Tensor
    move_logits: torch.Tensor
    stop_logit: torch.Tensor
    history_state: torch.Tensor
    diagnostics: dict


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


def marginal_actions(path_logp, scores, valid):
    """p(a | move) = sum_r p(r) p(a | r). Keep even padded gradients finite."""
    if not scores.size(-1):
        return scores.new_empty(valid.shape, dtype=torch.float32)
    conditional = scores.float().masked_fill(~valid[:, None], -1e9).log_softmax(-1)
    marginal = (path_logp[:, :, None] + conditional).logsumexp(1)
    return marginal.masked_fill(~valid, -torch.inf)


class Decisions(nn.Module):
    def __init__(self, model):
        super().__init__()
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.candidate = nn.Sequential(mlp(d + CANDIDATE_DIM, d, h, p), nn.LayerNorm(h))
        self.query = nn.Linear(h, h)
        self.match = nn.Sequential(nn.Linear(6, 16), nn.GELU(), nn.Linear(16, 1))
        self.present = nn.Linear(d, h)
        self.outcome = mlp(3 * h, h, 1, p)
        self.stop = mlp(d + 2 * h + 2, d, 1, p)

    def forward(self, m, x, current, context, route, plan):
        ids = x["candidates"].clamp_min(0)
        actions = self.candidate(torch.cat([m.local[ids], x["geometry"]], -1))
        # Compare each action against the next via point and the final destination
        # on the same directed graph as the executor. Losing access is explicit.
        via = plan["via"]
        after = m.travel[ids].float().transpose(1, 2)
        here = m.travel[current].float()
        origin = here.gather(1, via)
        next_cost = after.gather(1, via[..., None].expand(-1, -1, ids.size(1)))
        gain = (origin.nan_to_num(posinf=0)[..., None] - next_cost).clamp(-3, 3)
        finish = (
            (here.nan_to_num(posinf=0)[..., None] - after).clamp(-3, 3).repeat(1, 2, 1)
        )
        length = x["geometry"][:, None, :, 7].expand_as(gain)
        start = m.xyz[plan["paths"][:, :, 0]] - x["position"][:, None]
        heading = nn.functional.normalize(start @ x["rotation"], dim=-1)
        cosine = heading @ x["geometry"][:, :, 4:7].transpose(1, 2)
        pair = torch.stack(
            [gain, finish, length, length - gain, cosine, next_cost.isfinite()], -1
        )
        scores = (self.query(route) @ actions.transpose(1, 2)) / route.size(-1) ** 0.5
        scores = scores.float() + self.match(pair).squeeze(-1).float()
        move = marginal_actions(plan["path_logp"], scores, x["valid"])
        belief = (plan["path_logp"].exp()[:, None] @ route).squeeze(1)
        # Predict whether stopping at each location would succeed. This and the
        # phase-aware decision to stop are different supervised quantities.
        places = torch.cat([self.present(m.local[current])[:, None], actions], 1)
        ref = belief[:, None].expand_as(places)
        outcome = (
            self.outcome(torch.cat([places, ref, places * ref], -1)).squeeze(-1).float()
        )
        plan["outcome"] = outcome
        expected = move.exp()[:, None] @ torch.cat(
            [actions, outcome[:, 1:, None].sigmoid()], -1
        )
        features = torch.cat(
            [context, belief, outcome[:, :1].sigmoid(), expected.squeeze(1)], -1
        )
        return move, self.stop(features).squeeze(-1).float()


class Policy(nn.Module):
    def __init__(self, c):
        super().__init__()
        model = c["model"]
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.language = Language(model)
        self.maps = SemanticGraph(d, h, p)
        self.history = History(model, c["history"])
        self.context = nn.Sequential(mlp(4 * d + 6, 2 * d, d, p), nn.LayerNorm(d))
        self.routes = Routes(model)
        self.decisions = Decisions(model)

    def groups(self):
        return {k: (v,) for k, v in self.named_children()}

    def parameter_counts(self):
        modules = {
            name: sum(p.numel() for p in module.parameters() if p.requires_grad)
            for name, module in self.named_children()
        }
        return {"total": sum(modules.values()), "modules": modules}

    def forward(self, m, x, timer=None, previous=None):
        timer = timer or Timer(m.xyz.device, False)
        words, summary = self.language(x["words"], x["mask"])
        m = self.maps(m, self.language.adapter)
        timer.mark("map_adapt")
        prefix, state = self.history(x, m, words, x["mask"], previous)
        idx = x["episode"], x["step"]
        current = x["anchors"][idx]
        offset = x["position"] - m.xyz[x["start"]]
        delta = (offset[:, None] @ x["initial_rotation"]).squeeze(1)
        pose = torch.cat(
            [
                delta / (1 + delta.norm(dim=1, keepdim=True)),
                (x["initial_rotation"].transpose(1, 2) @ x["rotation"])[:, :, 2],
            ],
            1,
        )
        context = self.context(
            torch.cat(
                [
                    prefix[idx],
                    m.local[current],
                    m.local[x["start"]],
                    summary[x["episode"]],
                    pose,
                ],
                1,
            )
        )
        timer.mark("history")
        route, plan = self.routes(
            m, x, current, context, words[x["episode"]], x["mask"][x["episode"]]
        )
        timer.mark("routes")
        move, stop = self.decisions(m, x, current, context, route, plan)
        timer.mark("score")
        return PolicyOutput(context[:, None], move, stop, state, plan)


def action(rows, move_logits, stop_probability, threshold):
    if stop_probability >= threshold:
        return "STOP", None
    if not rows:
        return "NO_WAYPOINT", None
    return "GO_TO", rows[int(move_logits[: len(rows)].argmax())]
