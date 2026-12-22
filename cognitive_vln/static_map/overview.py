"""Query-based room summaries. The map encoder never sees a route or instruction."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import KINDS


class RegionOverview(nn.Module):
    """Pool associations with shared learned queries, independent of node order.

    Adapted from CAIRN room pooling. A sparse membership list supports shared
    boundaries. One topology input per room also covers rooms with no members.
    All output channels are learned, including the ones carrying geometry.
    """

    def __init__(self, dim, count, dropout):
        super().__init__()
        self.queries = nn.Embedding(count, dim)
        self.kind = nn.Embedding(len(KINDS), dim)
        self.spatial = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, dim))
        self.norm = nn.LayerNorm(dim)
        self.keys = nn.Linear(dim, dim, bias=False)
        self.output = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.dropout = dropout

    def forward(self, m):
        rows, owners = m.members
        rooms = len(m.regions)
        # The last group contains unassigned rows. It never votes for a room.
        # Include a sentinel so those rows need no CPU/GPU synchronization.
        origin = torch.cat([m.regions, m.regions.new_zeros(1)])[owners]
        valid = m.valid[rows] & m.valid[origin]
        delta = m.xyz[rows] - m.xyz[origin]
        horizontal = delta[:, ::2].norm(dim=-1)
        geometry = torch.stack([horizontal.log1p(), delta[:, 1].asinh()], dim=-1)
        features = torch.cat(
            [geometry * valid[:, None], valid[:, None], m.decision_flags[rows]], -1
        )
        member = m.local[rows] + self.kind(m.kind[rows]) + self.spatial(features)
        x = self.norm(torch.cat([member, m.topology], 0))
        owners = torch.cat([owners, torch.arange(rooms, device=owners.device)])
        scores = (self.keys(x) @ self.queries.weight.T).float() / math.sqrt(x.size(-1))
        index = owners[:, None].expand_as(scores)
        peak = scores.new_full((rooms + 1, scores.size(1)), -torch.inf)
        peak.scatter_reduce_(0, index, scores.detach(), reduce="amax")
        weights = (scores - peak[owners]).exp()
        mass = torch.zeros_like(peak).index_add_(0, owners, weights)
        weights = F.dropout(weights / mass[owners], self.dropout, self.training)
        # Chunk the width of the reduction by query to bound training memory.
        pooled = torch.stack(
            [
                x.new_zeros(rooms + 1, x.size(1), dtype=torch.float32).index_add_(
                    0, owners, w[:, None] * x.float()
                )[:rooms]
                for w in weights.unbind(1)
            ],
            dim=1,
        )
        return self.output(pooled).float()
