"""Language-conditioned pooling of map neighborhoods, adapted from FLAIR (CVPR 2025)."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .alignment import unit
from .targets import ROUTE_POINTS


def landmark_geometry(xyz, paths, objects, rotation, geometry):
    # Keep offsets in the starting body frame and along/across this segment.
    # Repeated samples have no defined segment direction, so both terms vanish.
    offset = xyz[objects] - xyz[paths][..., None, :]
    offset = offset.float() @ rotation.float()[:, None, None]
    distance = offset.norm(dim=-1, keepdim=True)
    relative = offset / (1 + distance)
    dx, dz = F.normalize(geometry[..., [4, 6]], dim=-1, eps=1e-5).unbind(-1)
    x, _, z = relative.unbind(-1)
    along = dx[..., None] * x + dz[..., None] * z
    across = dx[..., None] * z - dz[..., None] * x
    return torch.cat(
        [relative, distance.log1p(), along[..., None], across[..., None]], -1
    )


class LandmarkReader(nn.Module):
    def __init__(self, d, h, heads):
        super().__init__()
        self.stages = nn.Parameter(torch.randn(ROUTE_POINTS, h) * 0.02)
        self.clause = nn.MultiheadAttention(h, heads, batch_first=True)
        self.content = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, h))
        self.location = nn.Linear(9, h)
        self.relative = nn.Sequential(nn.Linear(6, h), nn.GELU(), nn.Linear(h, h))
        self.room = nn.Linear(d, h)
        self.norm_q = nn.LayerNorm(h)
        self.norm_k = nn.LayerNorm(h)
        self.norm_v = nn.LayerNorm(h)
        self.pool = nn.MultiheadAttention(
            h, heads, batch_first=True, add_zero_attn=True
        )
        self.global_view = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.bias = nn.Parameter(torch.zeros(2))
        # The inherited policy stays intact until the first optimizer update.
        self.gain = nn.Parameter(torch.zeros(ROUTE_POINTS))
        self.update = nn.Linear(2 * h, h, bias=False)
        nn.init.zeros_(self.update.weight)

    def forward(self, m, paths, rotation, geometry, words, padding, descriptions):
        batch, count, steps = paths.shape
        stages = self.stages.expand(batch, -1, -1)
        query = (
            stages
            + self.clause(
                stages, words, words, key_padding_mask=padding, need_weights=False
            )[0]
        )
        query = query[:, None].expand(-1, count, -1, -1)
        content = self.content(torch.cat([m.local, descriptions], -1))
        # All overlapping room memberships contribute. No room is a masked token.
        weights = m.members / m.members.sum(-1, keepdim=True).clamp_min(1)
        room = weights @ (content[m.regions] + self.room(m.topology))
        neighbors = m.nearby[paths]
        objects = neighbors.clamp_min(0)
        with torch.autocast(words.device.type, enabled=False):
            rel = landmark_geometry(m.xyz, paths, objects, rotation, geometry)
        tokens = torch.cat(
            [
                content[paths].unsqueeze(-2),
                room[paths].unsqueeze(-2),
                content[objects] + self.relative(rel),
            ],
            dim=-2,
        )
        tokens = tokens + self.location(geometry).unsqueeze(-2)
        missing = ~m.members.any(-1)[paths]
        mask = torch.cat(
            [torch.stack([torch.zeros_like(missing), missing], -1), neighbors < 0],
            dim=-1,
        )
        # All candidates see exactly the same language query at a given stage.
        # No query residual in either map view, preventing text-only shortcuts.
        local = tokens.flatten(0, 2)
        pooled = self.pool(
            self.norm_q(query.flatten(0, 2)[:, None]),
            self.norm_k(local),
            self.norm_v(local),
            key_padding_mask=mask.flatten(0, 2),
            need_weights=False,
        )[0].reshape(batch, count, steps, -1)
        mean = tokens.masked_fill(mask[..., None], 0).sum(-2) / (~mask).sum(
            -1, keepdim=True
        )
        views = torch.stack([unit(pooled), unit(self.global_view(mean))], -2)
        similarity = (views * unit(query).unsqueeze(-2)).sum(-1)
        scores = self.log_scale.clamp(max=math.log(100)).exp() * similarity + self.bias
        adjustment = (self.gain * scores.mean(-1)).mean(-1)
        return adjustment, self.update(views.flatten(-2)), scores


def landmark_loss(diagnostics, m, target):
    """Contrast multiple close matches with distant stages on reachable routes."""
    paths = diagnostics["proposal_paths"]
    valid = diagnostics["proposal_logits"].isfinite()[..., None]
    scores = diagnostics["landmark_scores"]
    distance = (m.xyz[paths] - m.xyz[target][:, None]).float().norm(dim=-1)

    # Skip the ambiguous annulus. Normalize positives and negatives independently
    # so many distant candidates cannot overwhelm the few matching locations.
    def reduce(mask, sign):
        count = mask.sum(1)
        loss = F.softplus(sign * scores).mean(-1).masked_fill(~mask, 0)
        return loss.sum(1) / count.clamp_min(1), count > 0

    positive, pos = reduce(valid & (distance < 1.5), -1)
    negative, neg = reduce(valid & (distance >= 3), 1)
    return (positive + negative).sum() / (pos.int().sum() + neg.int().sum()).clamp_min(
        1
    )
