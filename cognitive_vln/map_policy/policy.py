from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn

from .candidates import CANDIDATE_DIM
from .history import History
from .reader import Reader, mlp


@dataclass
class PolicyOutput:
    map_token: torch.Tensor
    move_logits: torch.Tensor
    stop_logit: torch.Tensor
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
        self.candidate = mlp(CANDIDATE_DIM, d, d, 0.0)
        self.score = mlp(3 * d, d, 1, 0.0)
        self.stop = mlp(d, d, 1, 0.0)

    def forward(self, z, geometry, valid):
        with torch.autocast(z.device.type, enabled=False):
            z = z.float()
            e = self.candidate(geometry.float())
            scores = self.score(torch.cat([z.expand_as(e), e, z * e], -1)).squeeze(-1)
            return scores.masked_fill(~valid, -torch.inf), self.stop(z[:, 0]).squeeze(
                -1
            )


class Policy(nn.Module):
    def __init__(self, c):
        super().__init__()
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
        scores, stop = self.head(z, x["geometry"], x["valid"])
        timer.mark("score")
        return PolicyOutput(z, scores, stop, h, diagnostics)

    def forward(self, m, x, timer=None, previous=None):
        timer = timer or Timer(m.xyz.device, False)
        prefix, _ = self.history.observe(
            x["events"], x["anchors"], x["passages"], m, previous
        )
        h = prefix[x["episode"], x["step"]]
        timer.mark("history")
        return self.decide(m, x, h, timer)


def action(rows, move_logits, stop_probability, threshold):
    if stop_probability >= threshold:
        return "STOP", None
    if not rows:
        return "NO_NEIGHBOR", None
    return "GO_TO", rows[int(move_logits[: len(rows)].argmax())]
