"""Rank graph routes before choosing a move. Adapted from GTRS-Dense (2025).

Our proposals are directed graph paths anchored at the episode start. The
four ordered samples query language and the complete map. Only the loss
reads demonstrations, after the policy has produced a distribution.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .alignment import RouteTextAlignment
from .landmarks import LandmarkReader
from .reader import mlp
from .refinement import MapRefinement
from .targets import ROUTE_POINTS
from .waypoints import spatial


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


class PathEncoder(nn.Module):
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
        self.gain = nn.Parameter(torch.full((ROUTE_POINTS,), 0.1))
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
        bias, context = self.alignment(nodes, unimodal, padding)
        adjustment, detail = self.landmarks(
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
                "proposal_logits": logits,
                "proposal_paths": paths,
            },
        )


class RouteMemory(nn.Module):
    """Predict the complete ordered route from the start and the instruction."""

    def __init__(self, d, h, heads, p):
        super().__init__()
        self.scene = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, h))
        self.position = mlp(7, h, h, p)
        self.stage = nn.Parameter(torch.randn(ROUTE_POINTS, h) * 0.02)
        self.encode = nn.Linear(d, h)
        self.clause = nn.MultiheadAttention(h, heads, batch_first=True)
        self.align = nn.MultiheadAttention(h, heads, batch_first=True)
        self.cells = nn.Sequential(
            nn.LayerNorm(3 * h), mlp(3 * h, h, h, p), nn.LayerNorm(h)
        )
        self.route = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h))
        self.strength = nn.Parameter(torch.tensor(0.15))
        self.refine = MapRefinement(d, h, heads, p)
        self.proposals = PathEncoder(d, h, heads, p)

    def forward(self, m, x, words, mask, descriptions):
        # A segment shares the same start and language regardless of progress.
        episode = x["episode"]
        sizes = episode.unique_consecutive(return_counts=True)[1]
        first = sizes.cumsum(0) - sizes
        start = x["start"][first]
        text = self.encode(words)
        padding = ~mask
        here = m.travel[start].float()
        geometry = spatial(
            m.xyz[m.centers], m.xyz[start], x["initial_rotation"][first], here
        )
        room = torch.cat([m.local[m.regions], m.topology], -1)
        env = self.scene(torch.cat([m.local[m.centers], m.center_regions @ room], -1))
        keys = env[None] + self.position(geometry)
        stage = self.stage[None].expand(len(start), -1, -1)
        grounded = self.align(
            keys, text, text, key_padding_mask=padding, need_weights=False
        )[0]
        cells = self.cells(torch.cat([keys, grounded, keys * grounded], -1))
        unimodal = text
        cells, text = self.refine(m, cells, text, padding, here.isfinite())
        queries = self.clause(
            stage, text, text, key_padding_mask=padding, need_weights=False
        )[0]
        scores = (
            self.route(queries + stage) @ cells.transpose(1, 2)
        ).float() / math.sqrt(keys.size(-1))
        evidence, update, diagnostics = self.proposals(
            m,
            start,
            x["initial_rotation"][first],
            cells,
            text,
            padding,
            unimodal,
            descriptions,
        )
        diagnostics["proposal_first"] = first
        return scores + evidence, cells + update, diagnostics
