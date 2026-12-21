"""Language-conditioned path distributions over the known physical graph."""

import torch
from torch import nn
from torch.nn import functional as F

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


class WaypointPlan(nn.Module):
    def __init__(self, model):
        super().__init__()
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.semantic = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, h))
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
        self.preference = nn.Linear(d, ROUTE_POINTS)
        self.hypothesis = nn.Linear(h, h)
        self.confidence = nn.Linear(d, 1)

    def forward(self, m, x, z, task, paths):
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
        region = m.membership[centers] @ torch.cat([m.content, m.topology], -1)
        objects = self.semantic(torch.cat([m.local[centers], region], -1))
        vectors, prior = paths
        path = self.hypothesis(vectors)[x["episode"]]
        query = self.norm(objects[None] + self.space(space) + self.state(z) + path)
        _, words, mask = task
        text, _ = self.words(
            query, words, words, key_padding_mask=~mask, need_weights=False
        )
        cells = query + self.match(torch.cat([query, text, query * text], -1))
        logits = self.location(cells).transpose(1, 2).float()
        # Only the endpoint gets a direct vote from the start-only ranking.
        # Remove -inf before multiplying by a learned gate, then reinstate the mask.
        ranking = prior[x["episode"]]
        vote = (
            ranking.masked_fill(~ranking.isfinite(), 0)
            * self.confidence(z[:, 0]).float().sigmoid()
        )
        logits = torch.cat([logits[:, :-1], logits[:, -1:] + vote[:, None]], 1)
        # Past route points can be behind one-way edges. Mask from the start.
        logits = logits.masked_fill(~origin[:, None, :].isfinite(), -torch.inf)
        probabilities = logits.softmax(-1)
        pooled = torch.bmm(probabilities, cells).flatten(1)
        passed = self.traversal(torch.cat([z[:, 0], pooled], -1)).float()
        pending = (-passed).sigmoid()
        distance = (probabilities * here.clamp_max(60).log1p()[:, None, :]).sum(-1)
        summary = self.update(torch.cat([pooled, pending, distance], -1))
        token = z + self.gate(z).sigmoid() * summary[:, None]
        with torch.autocast(z.device.type, enabled=False):
            advance = expected_advance(
                m.travel, current, x["candidates"], probabilities
            )
            weight = self.preference(token[:, 0].float()).softmax(-1) * pending
            bias = (advance * weight[:, None]).sum(-1)
        return (
            token,
            bias,
            dict(route_logits=logits, traversed_logits=passed, path_logits=ranking),
        )


def path_losses(diagnostics, travel, records):
    """Use only supervision records. No waypoint targets enter a policy forward."""
    scores = diagnostics["route_logits"]
    target = torch.tensor(
        [s["label"]["route"] for _, s in records], device=scores.device
    )
    passed = scores.new_tensor([s["label"]["traversed"] for _, s in records])
    # Discrete Gaussian with one meter standard deviation along legal edges.
    dist = travel[target].float()
    heat = (
        (-0.5 * dist.square()).masked_fill(~scores.isfinite(), -torch.inf).softmax(-1)
    )
    logp = scores.log_softmax(-1).masked_fill(~scores.isfinite(), 0)
    location = F.kl_div(logp, heat, reduction="none").sum(-1).mean()
    coverage = F.binary_cross_entropy_with_logits(
        diagnostics["traversed_logits"], passed
    )
    prior = diagnostics["path_logits"]
    log_prior = prior.log_softmax(-1).masked_fill(~prior.isfinite(), 0)
    ranking = F.kl_div(log_prior, heat[:, -1], reduction="batchmean")
    return location, coverage, ranking
