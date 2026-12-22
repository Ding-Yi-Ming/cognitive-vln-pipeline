"""Full-building self-attention with a learned 3D rotary position basis."""

import torch
from torch import nn
from torch.nn import functional as F


class RotaryXYZ(nn.Module):
    """Learn directions in metric space. No sequence index or building ID."""

    def __init__(self, width):
        super().__init__()
        if width % 2:
            raise ValueError("Rotary attention needs even head width")
        self.frequency = nn.Linear(3, width // 2, bias=False)

    def forward(self, xyz, valid):
        with torch.autocast(xyz.device.type, enabled=False):
            phase = self.frequency(xyz.float().masked_fill(~valid, 0))
            return phase.cos(), phase.sin()


def rotate(x, position):
    cos, sin = position
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1).to(x.dtype)


class GlobalBlock(nn.Module):
    """Every node attends to all nodes of this building in one softmax per head."""

    def __init__(self, cfg):
        super().__init__()
        d, f = cfg["hidden_dim"], cfg["ffn_dim"]
        self.heads = cfg["heads"]
        self.width = d // self.heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.q_norm = nn.LayerNorm(self.width)
        self.k_norm = nn.LayerNorm(self.width)
        self.out = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg["dropout"])
        self.ffn = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, f),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(f, d),
            nn.Dropout(cfg["dropout"]),
        )
        self.attn_scale = nn.Parameter(torch.full((d,), cfg["global_init_scale"]))
        self.ffn_scale = nn.Parameter(torch.full((d,), cfg["global_init_scale"]))

    def forward(self, x, position):
        qkv = self.qkv(self.norm(x)).view(len(x), 3, self.heads, self.width)
        q, k, v = qkv.permute(1, 2, 0, 3).unbind(0)
        q = rotate(self.q_norm(q), position).to(v.dtype)
        k = rotate(self.k_norm(k), position).to(v.dtype)
        # Explicit batch axis enables fused attention without an N x N mask.
        values = F.scaled_dot_product_attention(q[None], k[None], v[None])
        update = values[0].transpose(0, 1).reshape_as(x)
        x = x + self.attn_scale * self.dropout(self.out(update))
        return x + self.ffn_scale * self.ffn(x)
