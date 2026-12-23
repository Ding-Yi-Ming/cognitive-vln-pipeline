"""Differentiable room-local regression for category-conditioned spatial recall.

See the linear-regression limit of Local Linear Attention (ICLR 2026, §2.1).
We fit one residual per room, using all members together. There is no causal
ordering and there are no attention outputs or side tables at deployment.
"""

import torch
from torch import nn
from torch.nn import functional as F


def position_basis():
    generator = torch.Generator().manual_seed(175)
    return nn.init.orthogonal_(torch.empty(4, 3), generator=generator)


def occurrence(room, cls, delta, classes):
    """Give repeated instances distinct keys, independently of input row order."""
    group = room * classes + cls
    order = torch.arange(len(room), device=room.device)
    for key in (*delta.unbind(1), group):
        order = order[key[order].argsort(stable=True)]
    sorted_group = group[order]
    rank = torch.arange(len(room), device=room.device) - torch.searchsorted(
        sorted_group, sorted_group
    )
    return rank[order.argsort()]


class SpatialKeys(nn.Module):
    """Generate dense queries from category evidence and an occurrence index."""

    def __init__(self, classes, dim):
        super().__init__()
        rng = torch.Generator().manual_seed(174)
        self.weight = nn.Parameter(torch.randn(classes, dim, generator=rng))
        self.register_buffer("frequency", torch.rand(4, dim, generator=rng) * torch.pi)
        self.register_buffer(
            "phase", torch.rand(4, dim, generator=rng) * (2 * torch.pi)
        )

    def forward(self, category, rank):
        code = category @ self.weight if category.ndim == 2 else self.weight[category]
        wave = (rank[:, None, None] * self.frequency + self.phase).cos()
        return F.normalize(wave * code[:, None], dim=-1)


def write_positions(base, projection, room, keys, values, ridge):
    """Fit values to key @ (base + projection @ update) in the smaller dual system."""
    if not len(room):
        return base
    groups, inverse, counts = room.unique(
        sorted=True, return_inverse=True, return_counts=True
    )
    width = int(counts.max())
    # Ragged groups become padded linear systems. Zero rows have zero residual.
    order = inverse.argsort(stable=True)
    offset = (
        torch.arange(len(room), device=room.device)
        - (counts.cumsum(0) - counts)[inverse[order]]
    )[order.argsort()]
    slot = width * inverse + offset
    dim = base.size(1)
    residual = values - (keys * base[room, None]).sum(-1)
    a = keys @ projection.weight
    slots = len(groups) * width
    a = (
        a.new_zeros((slots, *a.shape[1:]))
        .index_copy(0, slot, a)
        .reshape(len(groups), -1, dim)
    )
    b = (
        residual.new_zeros((slots, residual.size(1)))
        .index_copy(0, slot, residual)
        .reshape(len(groups), -1, 1)
    )
    gram = a @ a.transpose(1, 2)
    gram = gram + ridge * torch.eye(gram.size(1), device=gram.device)
    alpha = torch.linalg.solve(gram, b)
    correction = (a.transpose(1, 2) @ alpha).squeeze(-1)
    return base.index_add(0, groups, projection(correction))
