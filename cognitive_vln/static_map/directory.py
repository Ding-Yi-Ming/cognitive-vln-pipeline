import torch
from torch import nn
from torch_geometric.utils import softmax
from .data import KINDS

from .map_index import DIRECT


def memberships(i):
    return i["region_member_rows"], torch.repeat_interleave(
        i["region_member_ptr"].diff(), output_size=len(i["region_member_rows"])
    )


class RegionContentEncoder(nn.Module):
    """A room query attends to all its members with a shared competition per head."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg["hidden_dim"]
        self.heads = cfg["heads"]
        self.width = d // self.heads
        self.query_gate = nn.Linear(d, 2 * d)
        self.key_value = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d))
        self.output = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, cfg["ffn_dim"]),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(cfg["ffn_dim"], d),
        )
        self.final = nn.LayerNorm(d)

    def forward(self, h, self_state, kinds, i):
        rows, owner = memberships(i)
        r = len(self_state)
        # These flags are required by the index contract. They never route attention.
        types = kinds[rows]
        masks = (
            (types == KINDS.index("object"))
            & ((i["region_member_source"] & DIRECT) != 0),
            (types == KINDS.index("geometry")) | (types == KINDS.index("approach")),
            types == KINDS.index("portal"),
        )
        valid = torch.zeros((r, 3), dtype=torch.bool, device=h.device)
        for j, mask in enumerate(masks):
            valid[owner[mask], j] = True
        shape = (self.heads, 2 * self.width)
        q, gate = self.query_gate(self_state).view(r, *shape).chunk(2, -1)
        k, v = self.key_value(h[rows]).view(len(rows), *shape).chunk(2, -1)
        logits = (q[owner] * k).float().sum(-1) / self.width**0.5
        weights = softmax(logits, owner, num_nodes=r)
        pooled = weights.new_zeros(q.shape).index_add(0, owner, weights[:, :, None] * v)
        update = self.output((pooled * gate.sigmoid()).flatten(1))
        x = self.norm(self_state + update)
        return self.final(x + self.ffn(x)), valid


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
