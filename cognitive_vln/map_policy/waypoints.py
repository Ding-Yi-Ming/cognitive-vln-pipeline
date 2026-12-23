"""Language-conditioned path distributions over the known physical graph."""

import torch
from torch import nn

from .reader import mlp
from .targets import ROUTE_POINTS


def spatial(centers, position, rotation, travel):
    delta = (centers[None] - position[:, None]) @ rotation
    delta = delta.float()
    direct = delta.norm(dim=-1, keepdim=True)
    reachable = travel.isfinite()
    path = travel.masked_fill(~reachable, 0)
    return torch.cat(
        [
            delta / (1 + direct),
            direct.log1p(),
            path.log1p().unsqueeze(-1),
            (-travel).exp().unsqueeze(-1),
            reachable.unsqueeze(-1),
        ],
        -1,
    )


def expected_advance(travel, current, candidates, probabilities):
    """Expected change in directed path length for each candidate and route point."""
    origin = travel[current].float()[:, None, :]
    after = travel[candidates.clamp_min(0)].float()
    # Losing access is a penalty. A destination already inaccessible carries no vote.
    delta = (origin.masked_fill(~origin.isfinite(), 0) - after).clamp(-3, 3)
    delta = delta.masked_fill(~origin.isfinite(), 0)
    return torch.bmm(delta, probabilities.transpose(1, 2))


class RouteUpdate(nn.Module):
    def __init__(self, model):
        super().__init__()
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.semantic = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.space = mlp(14, h, h, p)
        self.state = nn.Linear(d, h)
        self.norm = nn.LayerNorm(h)
        self.words = nn.MultiheadAttention(
            h, model["attention_heads"], kdim=d, vdim=d, batch_first=True
        )
        self.match = mlp(3 * h, 2 * h, h, p)
        self.location = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, ROUTE_POINTS))
        self.traversal = mlp(d + ROUTE_POINTS * h, h, ROUTE_POINTS, p)
        self.update = mlp(ROUTE_POINTS * (h + 2), h, d, p)
        self.gate = nn.Linear(d, 1)
        self.region = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, h))
        self.region_gate = nn.Linear(d, ROUTE_POINTS)
        nn.init.constant_(self.region_gate.bias, -1)

    def forward(self, m, x, z, task, prior):
        start = x["start"]
        current = x["anchors"][x["episode"], x["step"]]
        centers = m.centers
        origin = m.travel[start].float()
        here = m.travel[current].float()
        space = torch.cat(
            [
                spatial(m.xyz[centers], m.xyz[start], x["initial_rotation"], origin),
                spatial(m.xyz[centers], x["position"], x["rotation"], here),
            ],
            -1,
        )
        # A region sees the geometry of its reachable centers. Empty regions still
        # participate in the global reader, but cannot vote for a destination.
        membership = m.center_regions
        reachable = origin.isfinite()
        weights = membership.T[None] * reachable[:, None]
        count = weights.sum(-1, keepdim=True)
        region_space = (weights / count.clamp_min(1e-8)) @ space
        region = self.region(torch.cat([m.local[m.regions], m.topology], -1))
        features = torch.cat([self.semantic(m.local[centers]), region], 0)
        geometry = torch.cat([space, region_space], 1)
        query = self.norm(features[None] + self.space(geometry) + self.state(z))
        _, words, mask = task
        text, _ = self.words(
            query, words, words, key_padding_mask=~mask, need_weights=False
        )
        cells = query + self.match(torch.cat([query, text, query * text], -1))
        local, regional = (
            self.location(cells)
            .transpose(1, 2)
            .float()
            .split([len(centers), len(m.regions)], dim=-1)
        )
        cells = cells[:, : len(centers)]
        # Past route points can be behind one-way edges. Mask from the start.
        local = local.masked_fill(~reachable[:, None], -torch.inf)
        active = count.transpose(1, 2) > 0
        # Center the region evidence so unassigned points receive a neutral vote.
        mean = regional.masked_fill(~active, 0).sum(-1, keepdim=True) / active.sum(
            -1, keepdim=True
        ).clamp_min(1)
        evidence = (regional - mean).masked_fill(~active, 0) @ membership.T
        gate = self.region_gate(z[:, 0]).sigmoid().unsqueeze(-1)
        logits = local + gate * evidence + prior
        probabilities = logits.softmax(-1)
        pooled = torch.bmm(probabilities, cells).flatten(1)
        passed = self.traversal(torch.cat([z[:, 0], pooled], -1)).float()
        pending = (-passed).sigmoid()
        distance = (probabilities * here.clamp_max(60).log1p()[:, None, :]).sum(-1)
        summary = self.update(torch.cat([pooled, pending, distance], -1))
        token = z + self.gate(z).sigmoid() * summary[:, None]
        return token, logits, passed
