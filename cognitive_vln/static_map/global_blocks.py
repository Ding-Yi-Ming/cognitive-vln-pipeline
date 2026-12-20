"""Single-map pooling and feedback through the exported bottleneck."""

import torch
from torch import nn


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


class GlobalPool(nn.Module):
    def __init__(self, h, heads, drop, cfg):
        super().__init__()
        self.count = CountContext(h)
        self.unassigned = nn.Parameter(torch.randn(1, h) * 0.02)
        mid = h * cfg['ffn_multiplier']
        self.ffn = nn.Sequential(
            nn.LayerNorm(h),
            nn.Linear(h, mid),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mid, h),
            nn.Dropout(drop),
        )
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(drop)
        self.attention = cfg['pool'] == 'attention_with_sum'
        if self.attention:
            self.queries = nn.Parameter(torch.randn(cfg['num_tokens'], h) * 0.02)
            self.read = nn.MultiheadAttention(h, heads, dropout=drop, batch_first=True)

    def forward(self, regions, unassigned):
        if len(unassigned):
            extra = unassigned.float().mean(0, keepdim=True) + self.unassigned
            regions = torch.cat((regions, extra), 0)
        if not len(regions):
            raise ValueError('Global has no valid inputs')
        keys = self.norm(regions)
        count = self.count(regions)
        if self.attention:
            read, _ = self.read(self.queries, keys, keys, need_weights=False)
            pooled = self.queries + self.drop(read)
        else:
            pooled = keys.mean(0, keepdim=True)
        x = pooled + count
        return x + self.ffn(x), count.detach().norm(), len(regions)


class GlobalToRegion(nn.Module):
    def __init__(self, h, d, drop, cfg):
        super().__init__()
        self.v = nn.Linear(d, h)
        if cfg['num_tokens'] > 1:
            self.q = nn.Linear(h, h)
            self.k = nn.Linear(d, h)
        self.gate = nn.Linear(2 * h, h)
        nn.init.constant_(self.gate.bias, cfg['feedback_gate_bias'])
        self.update = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, h), nn.Dropout(drop))

    def forward(self, regions, memory):
        values = self.v(memory)
        if len(memory) == 1:
            context = values.expand(len(regions), -1)
        else:
            q, k = self.q(regions), self.k(memory)
            with torch.autocast(q.device.type, enabled=False):
                weights = (q.float() @ k.float().T * q.shape[-1] ** -0.5).softmax(-1)
                context = weights @ values.float()
        joint = torch.cat((regions, context.to(regions.dtype)), -1)
        gate = self.gate(joint).sigmoid()
        return gate * self.update(joint), gate.detach()
