import torch
from torch import nn
from torch_geometric.utils import softmax
from .data import KINDS

from .map_index import DIRECT


class CountContext(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))
        self.project = nn.Linear(h, h, bias=False)

    def forward(self, x, owner=None, size=1):
        x = self.phi(x)
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            s = (
                x.sum(0, keepdim=True)
                if owner is None
                else x.new_zeros((size, x.size(1))).index_add(0, owner, x)
            )
            return self.project(s.sign() * s.abs().log1p())


def memberships(i):
    return i["region_member_rows"], torch.repeat_interleave(
        i["region_member_ptr"].diff(), output_size=len(i["region_member_rows"])
    )


class TypedAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)
        self.empty = nn.Parameter(torch.zeros(d))

    def forward(self, x, owners, r):
        valid = torch.zeros(r, dtype=torch.bool, device=x.device)
        valid[owners] = True
        pooled = x.new_zeros(r, x.size(-1)).float()
        if len(x):
            weights = softmax(self.score(x).float(), owners, num_nodes=r)
            pooled = pooled.index_add(0, owners, x.float() * weights)
        return torch.where(valid[:, None], pooled, self.empty), valid


class RegionContentEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.groups = nn.ModuleList(TypedAttention(d) for _ in range(3))
        self.count = CountContext(d)
        self.anchors = TypedAttention(d)
        self.fuse = nn.Sequential(nn.Linear(6 * d + 3, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, h, self_state, kinds, i, decision_flags):
        rows, owner = memberships(i)
        types = kinds[rows]
        obj = (types == KINDS.index("object")) & (
            (i["region_member_source"] & DIRECT) != 0
        )
        geo = (types == KINDS.index("geometry")) | (types == KINDS.index("approach"))
        boundary = types == KINDS.index("portal")
        r = len(self_state)
        groups, flags = zip(
            *(
                pool(h[rows[m]], owner[m], r)
                for pool, m in zip(self.groups, (obj, geo, boundary))
            )
        )
        valid = torch.stack(flags, 1)
        important = decision_flags[rows].any(1) & (
            (i["region_member_source"] & DIRECT) != 0
        )
        anchors, _ = self.anchors(h[rows[important]], owner[important], r)
        summed = self.count(h[rows[obj]], owner[obj], r)
        return self.fuse(
            torch.cat([self_state, *groups, summed, anchors, valid.float()], 1)
        ), valid


class RegionToLocalFusion(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.context = nn.Linear(2 * d, d)
        self.gate = nn.Linear(2 * d, d)
        self.update = nn.Linear(2 * d, d)

    def forward(self, x, c, t, i):
        rows, owners = memberships(i)
        if not len(rows):
            return x
        context = self.context(torch.cat([c, t], 1)).float()
        background = x.new_zeros(x.shape, dtype=torch.float32).index_add(
            0, rows, context[owners]
        )
        n = i["node_region_ptr"].diff()[:, None]
        both = torch.cat([x, background / n.clamp_min(1)], 1)
        return x + (n > 0) * self.gate(both).sigmoid() * self.update(both)
