"""Structured residuals derived solely from visible positions and graph edges."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import FIELDS, KINDS, RELATIONS
from .directory import memberships
from .map_index import DIRECT, DERIVED

NUMERIC = len(FIELDS)


def approach_capacity(free):
    # Retain a learned context even in small synthetic test configurations.
    return min(24, max(0, (free - NUMERIC - 33) // 2))


def approach_positions(view, index, slots):
    """Farthest-point samples of room-relative XZ. No bins or question inputs."""
    regions = index["region_rows"]
    rows, owner = memberships(index)
    origin = regions[owner]
    valid = view.numeric_valid[:, 0] & view.numeric_valid[:, 2]
    use = (
        (view.kind[rows] == KINDS.index("approach"))
        & ((index["region_member_source"] & (DIRECT | DERIVED)) != 0)
        & valid[rows]
        & valid[origin]
    )
    points = (view.coordinates[rows[use]] - view.coordinates[origin[use]])[
        :, ::2
    ].float()
    group = owner[use]
    n = len(regions)
    packed = points.new_zeros(n, slots, 2)
    if not len(points):
        return points.new_zeros(n, 1 + 2 * slots)
    # Canonical tie breaking, independent of the order of the nodes and edges.
    order = points[:, 1].argsort(stable=True)
    order = order[points[order, 0].argsort(stable=True)]
    points, group = points[order], group[order]
    ids = torch.arange(len(points), device=points.device)
    distances = points.square().sum(-1)
    best = -distances
    sizes = points.new_zeros(n)
    for j in range(slots):
        maxima = best.new_full((n,), -torch.inf).scatter_reduce_(
            0, group, best, reduce="amax"
        )
        chosen = torch.where(best == maxima[group], ids, len(points))
        selected = ids.new_full((n,), len(points)).scatter_reduce_(
            0, group, chosen, reduce="amin"
        )
        available = maxima.isfinite() if not j else maxima > 0
        sample = points[selected.clamp_max(len(points) - 1)]
        packed[:, j] = sample * available[:, None]
        sizes += available
        d = (points - sample[group]).square().sum(-1)
        best = d if not j else torch.minimum(best, d)
    return torch.cat([sizes[:, None] / slots, packed.asinh().flatten(1)], 1)


class SpatialSketch(nn.Module):
    """Random Fourier features of positions, aggregated over directed typed edges."""

    def __init__(self, schema, width):
        super().__init__()
        self.width = width
        rng = torch.Generator().manual_seed(402)
        # The positional bandwidth is in metres, before training-set normalization.
        scale = torch.tensor(schema["x"]["std"][:3], dtype=torch.float32)
        self.register_buffer("scale", scale)
        self.register_buffer("omega", torch.randn(3, width, generator=rng))
        self.register_buffer("phase", 2 * math.pi * torch.rand(width, generator=rng))
        self.register_buffer(
            "signs",
            torch.randint(2, (len(RELATIONS), width), generator=rng).float() * 2 - 1,
        )
        self.register_buffer(
            "local",
            torch.tensor(
                [
                    k not in {"region_anchor", "region_parent", "connected_passage"}
                    for k in RELATIONS
                ]
            ),
        )

    def features(self, xyz, bandwidth):
        return math.sqrt(2.0) * torch.cos(
            (xyz * (self.scale / bandwidth)) @ self.omega + self.phase
        )

    def neighborhood(self, v):
        # Encode only the edges already present in the input, not synthetic reverse edges.
        keep = v.edge_relation < len(RELATIONS)
        a, b = v.edge_index[:, keep]
        phi = self.features(v.numeric[:, :3], 0.07)
        typed = phi[b] * self.signs[v.edge_relation[keep]]
        degree = phi.new_zeros(len(phi)).index_add_(0, a, phi.new_ones(len(a)))
        sums = torch.zeros_like(phi).index_add_(0, a, typed)
        return sums / degree.clamp_min(1).sqrt()[:, None]

    def similarity(self, z, endpoints, relations, start):
        a, b = endpoints
        phi = self.features(z[b, :3].clamp(-8, 8).sinh(), 0.07)
        aggregates = z[a, start : start + self.width]
        affinity = (aggregates * phi * self.signs[relations]).mean(-1)
        return affinity * self.local[relations]

    def diffusion(self, v, regions, width):
        """Symmetric region message passing at three scales, including portal links."""
        count = len(regions)
        if not count:
            return v.numeric.new_zeros(0, 4 * width)
        local_id = torch.full_like(v.kind, -1)
        local_id[regions] = torch.arange(count, device=regions.device)
        a, b = v.edge_index
        direct = v.edge_relation == RELATIONS.index("connected_passage")
        u, w = local_id[a[direct]], local_id[b[direct]]
        adj = v.numeric.new_zeros(count, count, dtype=torch.float32)
        adj[u, w] = 1
        adj = adj + adj.T
        portals = (v.kind == KINDS.index("portal")).nonzero().flatten()
        if len(portals):
            link = v.edge_relation == RELATIONS.index("portal_region")
            via = adj.new_zeros(len(portals), count)
            via[torch.searchsorted(portals, a[link]), local_id[b[link]]] = 1
            adj = adj + via.T @ via
        adj = adj.clamp_max(1).fill_diagonal_(0)
        # Whiten correlated spatial keys without assigning node IDs to dimensions.
        key = self.features(v.numeric[regions, :3], 0.4)[:, :width]
        key = key / key.norm().clamp_min(1e-6)
        for _ in range(14):
            key = 1.5 * key - 0.5 * ((key @ key.T) @ key)
        first = F.normalize(adj @ key, dim=1)
        second = F.normalize(adj @ first, dim=1)
        walk = F.normalize(adj.fill_diagonal_(1), p=1, dim=1)
        coarse = key
        for _ in range(12):
            coarse = walk @ coarse
        return torch.cat(
            [key, first, second, F.normalize(coarse, dim=1)], 1
        ) * math.sqrt(width)


def correlations(t, pairs, width):
    rows = F.normalize(t[:, : 4 * width].reshape(len(t), 4, width), dim=-1)
    left, right = rows[pairs[0]], rows[pairs[1]]
    similarity = left @ right.transpose(1, 2)
    return (similarity + similarity.transpose(1, 2)).flatten(1)
