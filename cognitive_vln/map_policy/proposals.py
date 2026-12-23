"""Rank graph routes before choosing a move. Adapted from GTRS-Dense (2025).

Our proposals are directed graph paths anchored at the episode start. The
four ordered samples query language and the complete map. Only the loss
reads demonstrations, after the policy has produced a distribution.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .alignment import RouteTextAlignment
from .landmarks import LandmarkReader
from .reader import mlp
from .targets import ROUTE_POINTS
from .waypoints import distribution_kl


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


def stage_votes(logits, paths, travel):
    """Marginalize route hypotheses without committing to the most likely one."""
    prob = logits.softmax(-1)
    # The last sample is already a center. For earlier stages, map the sampled
    # vertex to nearby centers using the same directed kernel as route labels.
    dist = travel[paths[:, :, :-1]].float()
    kernel = (-0.5 * dist.square()).softmax(-1)
    early = torch.einsum("bk,bkpc->bpc", prob, kernel)
    return torch.cat([early, prob[:, None]], dim=1).clamp_min(1e-6).log()


class RouteProposals(nn.Module):
    def __init__(self, d, h, heads, dropout):
        super().__init__()
        self.node = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.pose = mlp(9, h, h, dropout)
        self.order = nn.Parameter(torch.randn(ROUTE_POINTS, h) * 0.02)
        self.words = nn.MultiheadAttention(h, heads, batch_first=True)
        self.encode = nn.Sequential(
            nn.LayerNorm(ROUTE_POINTS * 2 * h),
            mlp(ROUTE_POINTS * 2 * h, 2 * h, h, dropout),
        )
        self.compare = nn.TransformerDecoderLayer(
            h, heads, 4 * h, dropout, "gelu", batch_first=True, norm_first=True
        )
        self.alignment = RouteTextAlignment(h, heads, dropout)
        self.landmarks = LandmarkReader(d, h, heads)
        self.score = nn.Sequential(nn.LayerNorm(h), mlp(h, h, 3, dropout))
        # Both connections start at zero so the initial policy exactly matches C5.
        self.gain = nn.Parameter(torch.zeros(ROUTE_POINTS))
        self.feedback = nn.Linear(h, h)
        nn.init.zeros_(self.feedback.weight)
        nn.init.zeros_(self.feedback.bias)

    def forward(self, m, start, rotation, cells, text, padding, unimodal, descriptions):
        paths = m.paths[start]
        lengths = m.travel[start].float()
        valid = lengths.isfinite()
        with torch.autocast(cells.device.type, enabled=False):
            geometry = path_geometry(
                m.xyz[paths].float(), m.xyz[start].float(), rotation.float(), lengths
            )
        nodes = self.node(m.local)[paths] + self.pose(geometry) + self.order
        bias, context, aligned = self.alignment(nodes, unimodal, padding)
        adjustment, detail, scores = self.landmarks(
            m, paths, rotation, geometry, unimodal, padding, descriptions
        )
        nodes = nodes + detail
        words = self.words(
            nodes.flatten(1, 2),
            text,
            text,
            key_padding_mask=padding,
            need_weights=False,
        )[0].reshape_as(nodes)
        features = self.encode(torch.cat([nodes, words], -1).flatten(2))
        features = self.compare(
            features + cells,
            cells,
            tgt_key_padding_mask=~valid,
            memory_key_padding_mask=~valid,
        )
        features = features + context
        raw = self.score(features).float()
        # Joint likelihood of imitation, reaching the goal and agreement in order.
        logits = raw[..., 0] + F.logsigmoid(raw[..., 1:]).sum(-1)
        logits = (logits + bias + adjustment).masked_fill(~valid, -torch.inf)
        with torch.autocast(cells.device.type, enabled=False):
            evidence = stage_votes(logits, paths, m.travel)
        update = self.feedback(features).masked_fill(~valid[..., None], 0)
        return (
            evidence * self.gain[None, :, None],
            update,
            {
                **aligned,
                "landmark_scores": scores,
                "proposal_logits": logits,
                "proposal_scores": raw,
                "proposal_paths": paths,
            },
        )


def proposal_loss(diagnostics, m, records, radius, sigma):
    """One ordered path target per segment, including correction histories."""
    paths = diagnostics["proposal_paths"]
    scores = diagnostics["proposal_scores"]
    logits = diagnostics["proposal_logits"]
    first = diagnostics["proposal_first"].tolist()
    target = torch.tensor(
        [records[i][1]["label"]["route"] for i in first], device=paths.device
    )
    error = (m.xyz[paths] - m.xyz[target][:, None]).float().norm(dim=-1).mean(-1)
    hit = (m.travel[target[:, -1]].float() < radius).float()
    match = (-error / 2).exp()
    valid = logits.isfinite()
    # Sample a second vocabulary for the imitation objective. Keep a reachable
    # option even on directed dead ends. The policy always sees the full set.
    reduced = valid & (torch.rand_like(logits) < 0.5)
    reduced = torch.where(reduced.any(-1, keepdim=True), reduced, valid)

    def imitation(mask):
        distribution = (-error / sigma).masked_fill(~mask, -torch.inf).softmax(-1)
        return distribution_kl(
            logits.masked_fill(~mask, -torch.inf), distribution
        ).mean()

    quality = F.binary_cross_entropy_with_logits(
        scores[..., 1:], torch.stack([hit, match], -1), reduction="none"
    ).mean(-1)
    quality = ((quality * valid).sum(-1) / valid.sum(-1).clamp_min(1)).mean()
    loss = 0.5 * (imitation(valid) + imitation(reduced)) + quality
    return loss, (-error / sigma).masked_fill(~valid, -torch.inf).softmax(-1), target
