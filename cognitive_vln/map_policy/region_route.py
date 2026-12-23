"""Read the sequence of region descriptions on each candidate path."""

import torch
from torch import nn
from torch.nn import functional as F

from .proposals import path_geometry
from .reader import mlp
from .targets import ROUTE_POINTS
from .waypoints import distribution_kl


class RegionRoute(nn.Module):
    """Shared text space, ordered path samples and comparison across destinations."""

    def __init__(self, text_dim, width, heads, dropout):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.geometry = mlp(9, width, width, dropout)
        self.order = nn.Parameter(torch.randn(ROUTE_POINTS, width) * 0.02)
        self.read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.match = nn.Sequential(
            nn.LayerNorm(5 * width), mlp(5 * width, width, width, dropout)
        )
        self.path = nn.Linear(ROUTE_POINTS * width, width)
        self.compare = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout, "gelu", batch_first=True, norm_first=True
        )
        self.norm = nn.LayerNorm(width)
        self.stages = nn.Linear(width, ROUTE_POINTS)
        self.update = nn.Linear(width + ROUTE_POINTS, width, bias=False)
        # A zero residual preserves the complete C8 policy before optimization.
        nn.init.zeros_(self.update.weight)

    def forward(self, m, start, rotation, words, padding):
        paths = m.paths[start]
        lengths = m.travel[start].float()
        valid = lengths.isfinite()
        with torch.autocast(words.device.type, enabled=False):
            geometry = path_geometry(
                m.xyz[paths].float(), m.xyz[start].float(), rotation.float(), lengths
            )
        rooms = self.text(m.descriptions[m.regions].float())
        # Overlapping regions share mass. At the last point use direct membership
        # as in the route supervision, even when the path passes a boundary.
        members = m.members / m.members.sum(-1, keepdim=True).clamp_min(1)
        along = (members @ rooms)[paths[:, :, :-1]]
        last = (m.center_regions @ rooms)[None, :, None].expand(len(start), -1, 1, -1)
        place = torch.cat([along, last], dim=2)
        pose = self.geometry(geometry) + self.order
        language = self.text(words.float())
        query = (place + pose).flatten(1, 2)
        aligned = self.read(
            query, language, language, key_padding_mask=padding, need_weights=False
        )[0].reshape_as(pose)
        steps = self.match(
            torch.cat([pose, place, aligned, aligned * pose, aligned * place], -1)
        )
        routes = self.path(steps.flatten(2))
        routes = self.norm(self.compare(routes, src_key_padding_mask=~valid))
        logits = self.stages(routes)
        delta = self.update(torch.cat([routes, logits], -1))
        return delta.masked_fill(~valid[..., None], 0), logits.transpose(
            1, 2
        ).float().masked_fill(~valid[:, None], -torch.inf)


def region_objective(diagnostics, travel, records):
    """Learn the four stage distributions at point and region resolution.

    Each path description is read once per segment. Supervise that readout once
    per instruction at t=0. Supervise the fused plan at every visited position.
    """
    fused = diagnostics["route_logits"]
    target = torch.tensor(
        [r["label"]["route"] for _, r in records], device=fused.device
    )
    distance = travel[target].float()
    heat = (
        (-0.5 * distance.square())
        .masked_fill(~fused.isfinite(), -torch.inf)
        .softmax(-1)
    )
    plan = distribution_kl(fused, heat).mean()
    first = diagnostics["proposal_first"]
    selected = torch.tensor([r["t"] == 0 for _, r in records], device=fused.device)[
        first
    ]
    scores = diagnostics["description_logits"][selected]
    gold = heat[first][selected]
    if len(scores) == 0:
        return plan, plan.new_zeros(()), plan.new_zeros(())
    point = distribution_kl(scores, gold).mean()
    weights = diagnostics["center_regions"]
    # Include unassigned centers in one extra bin so each marginal sums to 1.
    missing = (~weights.any(-1, keepdim=True)).float()
    weights = torch.cat([weights, missing], -1)
    predicted = scores.softmax(-1) @ weights
    expected = gold @ weights
    region = (
        F.kl_div(predicted.clamp_min(1e-12).log(), expected, reduction="none")
        .sum(-1)
        .mean()
    )
    return plan, point, region
