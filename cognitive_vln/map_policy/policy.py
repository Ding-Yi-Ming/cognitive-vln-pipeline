from dataclasses import dataclass, replace
from time import perf_counter

import torch
from torch import nn

from .history import History
from .reader import Reader, mlp


@dataclass
class PolicyOutput:
    map_token: torch.Tensor
    logits: torch.Tensor
    history_state: torch.Tensor
    diagnostics: dict


class Timer:
    def __init__(self, device, enabled):
        self.enabled = enabled
        self.device = device
        self.times = {}
        self.last = self.clock()

    def clock(self):
        if self.enabled and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return perf_counter()

    def mark(self, name):
        if self.enabled:
            now = self.clock()
            self.times[name] = (now - self.last) * 1000
            self.last = now


class PointHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.candidate = mlp(12, d, d, 0.0)
        self.score = mlp(3 * d, d, 1, 0.0)
        self.stop = mlp(d, d, 1, 0.0)

    def forward(self, z, geometry, valid):
        with torch.autocast(z.device.type, enabled=False):
            z = z.float()
            e = self.candidate(geometry.float())
            scores = self.score(torch.cat([z.expand_as(e), e, z * e], -1)).squeeze(-1)
            return torch.cat(
                [scores.masked_fill(~valid, -torch.inf), self.stop(z[:, 0])], -1
            )


def without_semantics(m):
    return replace(
        m,
        local=torch.zeros_like(m.local),
        content=torch.zeros_like(m.content),
        topology=torch.zeros_like(m.topology),
    )


class Policy(nn.Module):
    def __init__(self, c, semantic=True):
        super().__init__()
        self.semantic = semantic
        m = c["model"]
        self.history = History(m["hidden_dim"])
        self.reader = Reader(m)
        self.head = PointHead(m["hidden_dim"])

    def decide(self, m, x, h, timer):
        q = self.reader.ask(h, x["rotation"], x["words"], x["mask"], x["episode"])
        timer.mark("language_query")
        z, diagnostics = self.reader(
            m, q, x["position"], x["rotation"], x["current"], x["visits"]
        )
        timer.mark("map_read")
        scores = self.head(z, x["geometry"], x["valid"])
        timer.mark("score")
        return PolicyOutput(z, scores, h, diagnostics)

    def forward(self, m, x, timer=None, previous=None):
        timer = timer or Timer(m.xyz.device, False)
        if not self.semantic:
            m = without_semantics(m)
        prefix, _ = self.history.observe(x["events"], x["anchors"], m, previous)
        h = prefix[x["episode"], x["step"]]
        timer.mark("history")
        return self.decide(m, x, h, timer)


def action(ids, xyz, scores):
    if not ids:
        return dict(status="NO_CANDIDATE")
    i = int(scores.argmax())
    if i >= len(ids) and i != len(scores) - 1:
        raise ValueError("Predicted a padded candidate")
    if i == len(scores) - 1:
        return dict(action="STOP", node_id=None, position=None)
    return dict(action="GO_TO", node_id=ids[i], position=xyz[i].tolist())
