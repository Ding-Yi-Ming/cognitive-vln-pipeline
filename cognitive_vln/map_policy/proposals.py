"""Directed route hypotheses built before issuing the next action."""

import torch
from torch import nn
from torch.nn import functional as F

from .reader import mlp
from .targets import ROUTE_POINTS


def path_geometry(xyz, origin, rotation, lengths):
    # Relative positions and segment displacements in the initial body frame.
    offset = (xyz - origin[:, None, None]) @ rotation[:, None]
    steps = torch.diff(offset, dim=2, prepend=torch.zeros_like(offset[:, :, :1]))
    distance = offset.norm(dim=-1, keepdim=True)
    step = steps.norm(dim=-1, keepdim=True)
    total = lengths.masked_fill(~lengths.isfinite(), 0).log1p()
    return torch.cat(
        [
            offset / (1 + distance),
            distance.log1p(),
            steps / (1 + step),
            step.log1p(),
            total[:, :, None, None].expand_as(step),
        ],
        -1,
    )


def hypotheses(m, current):
    """One reverse-tree path and at most one distinct two-leg walk per endpoint.

    Choose the via center using geometry only. Favor a lateral deviation near
    the middle under a detour budget. Both legs must exist in the forward graph.
    """
    direct = m.travel[current].float()
    shortest = m.paths[current].long()
    first = direct[:, :, None]
    second = m.travel[m.centers].float()[None]
    length = first + second
    excess = length - direct[:, None, :]
    middle = m.xyz[shortest[:, :, 1]]
    lateral = (m.xyz[m.centers][None, :, None] - middle[:, None]).norm(dim=-1)
    feasible = (
        length.isfinite()
        & (first >= 1.0)
        & (second >= 1.0)
        & (excess > 0.35)
        & (excess < 1.0 + 0.4 * direct[:, None, :])
        & (torch.minimum(first, second) >= 0.3 * length)
        & (lateral > 0.75)
    )
    rank = lateral - (first - second).abs() * 0.5 - excess * 0.25
    value, via = rank.masked_fill(~feasible, -torch.inf).max(1)
    destination = torch.arange(len(m.centers), device=current.device)
    left = shortest.gather(1, via[..., None].expand(-1, -1, ROUTE_POINTS))
    right = m.paths[m.centers[via], destination].long()
    alternate = torch.stack(
        (left[:, :, 1], left[:, :, 3], right[:, :, 1], right[:, :, 3]), -1
    )
    valid = value.isfinite() & (alternate != shortest).any(-1)
    valid &= (left != m.centers[None, :, None]).all(-1) & (
        right != current[:, None, None]
    ).all(-1)
    other = length.gather(1, via[:, None, :]).squeeze(1).masked_fill(~valid, torch.inf)
    return (
        torch.cat((shortest, alternate), 1),
        torch.cat((direct, other), 1),
        torch.cat((destination.expand_as(via), via), 1),
    )


def route_log_probs(score, lengths):
    # Two equally good paths to one endpoint should not double its prior mass.
    active = lengths.isfinite()
    count = active.view(len(active), 2, -1).sum(1).clamp_min(1)
    score = score.float() - count.log().repeat(1, 2)
    return F.log_softmax(score.masked_fill(~active, -torch.inf), dim=-1)


class Routes(nn.Module):
    def __init__(self, model):
        super().__init__()
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.node = nn.Linear(d, h)
        self.geometry = mlp(9, h, h, p)
        self.order = nn.Parameter(torch.randn(ROUTE_POINTS, h) * 0.02)
        self.context = nn.Linear(d, h)
        self.norm = nn.LayerNorm(h)
        self.align = nn.MultiheadAttention(
            h, model["attention_heads"], kdim=d, vdim=d, batch_first=True
        )
        self.match = mlp(3 * h, 2 * h, h, p)
        self.encode = nn.Sequential(
            nn.LayerNorm(ROUTE_POINTS * h),
            mlp(ROUTE_POINTS * h, 4 * h, h, p),
            nn.LayerNorm(h),
        )
        self.score = mlp(h, h, 1, p)

    def forward(self, m, x, current, context, words, mask):
        paths, lengths, via = hypotheses(m, current)
        geometry = path_geometry(m.xyz[paths], x["position"], x["rotation"], lengths)
        points = self.node(m.local)[paths] + self.geometry(geometry)
        query = self.norm(points + self.order + self.context(context)[:, None, None])
        flat = query.flatten(1, 2)
        aligned, _ = self.align(
            flat, words, words, key_padding_mask=~mask, need_weights=False
        )
        match = flat + self.match(torch.cat((flat, aligned, flat * aligned), -1))
        route = self.encode(match.view(*lengths.shape, -1))
        logp = route_log_probs(self.score(route).squeeze(-1), lengths)
        return route, {
            "path_logp": logp,
            "paths": paths,
            "lengths": lengths,
            "via": via,
        }
