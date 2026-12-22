from dataclasses import dataclass, replace
from time import perf_counter

import torch
from torch import nn

from .candidates import CANDIDATE_DIM
from ..static_map.overview import RegionOverview
from .history import History
from .reader import MapAdapters, Reader, mlp
from .waypoints import WaypointPlan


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


class PointHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.candidate = mlp(CANDIDATE_DIM, 256, d, 0.0)
        self.score = nn.Sequential(
            nn.Linear(4 * d, 512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        self.stop = nn.Sequential(
            nn.Linear(d, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, z, geometry, valid):
        with torch.autocast(z.device.type, enabled=False):
            z = z.float()
            e = self.candidate(geometry.float())
            scores = self.score(
                torch.cat([z.expand_as(e), e, z * e, (z - e).abs()], -1)
            ).squeeze(-1)
            return scores.masked_fill(~valid, -torch.inf), self.stop(z[:, 0]).squeeze(
                -1
            )


class Policy(nn.Module):
    def __init__(self, c):
        super().__init__()
        m = c["model"]
        self.maps = MapAdapters(m["hidden_dim"], m["dropout"])
        self.history = History(m, c["history"])
        self.reader = Reader(m)
        self.head = PointHead(m["hidden_dim"])
        self.plan = WaypointPlan(m)
        self.overview = RegionOverview(
            m["hidden_dim"], m["overview_tokens"], m["dropout"]
        )

    def groups(self):
        """Disjoint groups used for both gradient and parameter accounting."""
        r = self.reader
        return {
            "region_overview": (self.overview,),
            "language": (r.language,),
            "map_adapters": (self.maps,),
            "history_input": (self.history.events, self.history.fusion),
            "gru": (self.history.gru,),
            "pose_query": (r.pose, r.query),
            "map_features": (
                r.kind_embedding,
                r.approach,
            ),
            **{f"round_{i}": (layer,) for i, layer in enumerate(r.rounds, 1)},
            "fusion": (r.fuse, r.norm),
            "move_head": (self.head.candidate, self.head.score),
            "waypoints": (self.plan,),
            "stop_head": (self.head.stop,),
        }

    def parameter_counts(self):
        counts = {
            name: sum(p.numel() for module in group for p in module.parameters())
            for name, group in self.groups().items()
        }
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if sum(counts.values()) != total:
            raise RuntimeError(
                "Online parameter groups must cover the whole trainable policy"
            )
        return dict(total=total, modules=counts)

    def encode_map(self, m):
        """Training recomputes this per update. Evaluation caches it per scene."""
        if m.overview is not None:
            raise ValueError("Expected the unencoded map")
        m = self.maps(m)
        tokens = self.overview(m)
        # The ordinary reader uses one pooled row. Route queries see all tokens.
        local = m.local.index_copy(0, m.regions, tokens.mean(1).to(m.local.dtype))
        return replace(m, local=local, overview=tokens)

    def forward(self, m, x, timer=None, previous=None):
        timer = timer or Timer(m.xyz.device, False)
        if m.overview is None:
            m = self.encode_map(m)
        elif self.training or torch.is_grad_enabled():
            raise ValueError("A cached overview is inference-only")
        timer.mark("map_adapt")
        prefix, state = self.history(x, m, previous)
        h = prefix[x["episode"], x["step"]]
        timer.mark("history")
        task = self.reader.ask(h, x["rotation"], x["words"], x["mask"], x["episode"])
        timer.mark("language_query")
        z, diagnostics = self.reader(m, task, x["position"], x["rotation"])
        timer.mark("map_read")
        z, bias, plan = self.plan(m, x, z, task)
        diagnostics.update(plan)
        timer.mark("waypoints")
        scores, stop = self.head(z, x["geometry"], x["valid"])
        timer.mark("score")
        scores = scores + bias
        return PolicyOutput(z, scores, stop, state, diagnostics)


def action(rows, move_logits, stop_probability, threshold):
    if stop_probability >= threshold:
        return "STOP", None
    if not rows:
        return "NO_WAYPOINT", None
    return "GO_TO", rows[int(move_logits[: len(rows)].argmax())]
