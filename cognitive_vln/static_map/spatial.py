"""Within-room attention adapted from CrossOver and Gated Attention.

See docs/static_map.md and docs/static_map_notices.txt for sources and licenses.
"""

import torch
from torch import nn
from torch_geometric.utils import softmax


def room_pairs(owner, rooms):
    """All ordered pairs including self, for a CSR-ordered membership list."""
    counts = torch.bincount(owner, minlength=rooms)
    size = counts[owner]
    q = torch.repeat_interleave(size)
    start = counts.cumsum(0) - counts
    offset = torch.arange(len(q), device=q.device) - (size.cumsum(0) - size)[q]
    return q, start[owner[q]] + offset


def pair_features(xyz, valid, owner, rooms, q, k):
    """Habitat is Y-up. Missing locations contribute no spatial prior."""
    known = valid[q] & valid[k]
    delta = (xyz[q] - xyz[k]).masked_fill(~known[:, None], 0).float()
    length = delta.norm(dim=-1)
    horizontal = delta[:, [0, 2]].norm(dim=-1)
    room = owner[q]
    diameter = length.new_zeros(rooms).scatter_reduce(0, room, length, "amax")
    safe = length.clamp_min(1e-6)
    planar = horizontal.clamp_min(1e-6)
    return torch.stack(
        [
            length / diameter[room].clamp_min(1e-6),
            delta[:, 1] / safe,
            horizontal / safe,
            delta[:, 0] / planar,
            delta[:, 2] / planar,
        ],
        1,
    ), known


class SpatialBlock(nn.Module):
    """Conditional geometric bias, then elementwise gating before output projection."""

    def __init__(self, cfg):
        super().__init__()
        d, f, p = cfg["hidden_dim"], cfg["ffn_dim"], cfg["dropout"]
        self.heads = cfg["heads"]
        self.width = d // self.heads
        self.q_gate = nn.Linear(d, 2 * d)
        self.kv = nn.Linear(d, 2 * d)
        self.condition = nn.Linear(d, self.heads * 6)
        self.output = nn.Linear(d, d)
        self.dropout = nn.Dropout(p)
        self.norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, f), nn.GELU(), nn.Dropout(p), nn.Linear(f, d)
        )
        self.final = nn.LayerNorm(d)

    def forward(self, x, xyz, valid, owner, rooms):
        if not len(x):
            return x
        q, k = room_pairs(owner, rooms)
        loc, known = pair_features(xyz, valid, owner, rooms, q, k)
        cond = self.condition(x).float().view(len(x), self.heads, 6)[q]
        bias = cond[:, :, 0] + (cond[:, :, 1:] * loc[:, None]).sum(-1)
        prior = bias.sigmoid().clamp_min(1e-6).log().masked_fill(~known[:, None], 0)
        shape = (len(x), self.heads, 2 * self.width)
        query, gate = self.q_gate(x).view(shape).chunk(2, -1)
        key, value = self.kv(x).view(shape).chunk(2, -1)
        logits = (query[q] * key[k]).float().sum(-1) / self.width**0.5
        weights = softmax(logits + prior, q, num_nodes=len(x))
        update = weights.new_zeros(value.shape).index_add(
            0, q, self.dropout(weights)[:, :, None] * value[k]
        )
        attended = (update * gate.sigmoid()).flatten(1)
        x = self.norm(x + self.dropout(self.output(attended)))
        return self.final(x + self.dropout(self.ffn(x)))
