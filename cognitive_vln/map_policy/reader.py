"""Navigation readout of the frozen map and its original semantic directory."""

import math
from dataclasses import replace

import torch
from torch import nn


def mlp(a, d, out, drop):
    return nn.Sequential(
        nn.Linear(a, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, out)
    )


class SemanticGraph(nn.Module):
    """Encode a building independently of instructions or the agent's path."""

    def __init__(self, d, h, p):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(2 * d + 2), nn.Linear(2 * d + 2, h))
        self.edge = mlp(2 * h + 7, h, h + 1, p)
        self.graph = nn.LayerNorm(h)
        self.regions = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, h))
        self.pool = nn.Linear(h, h)
        self.room = mlp(2 * h, h, h, p)
        self.output = nn.Sequential(
            nn.LayerNorm(2 * h + 2 * d), mlp(2 * h + 2 * d, d, d, p), nn.LayerNorm(d)
        )

    def forward(self, m, language_adapter):
        # Map and instruction tokens start in the same frozen text feature space.
        words = language_adapter(m.descriptions.float())
        base = self.input(torch.cat([m.local.float(), words, m.flags], -1))
        a, b = m.links
        edge = self.edge(torch.cat([base[a], base[b], m.link_features], -1)).float()
        gate = edge[:, -1:].sigmoid()
        message = edge[:, :-1] * gate
        # Contiguous incoming edges give reproducible sums on the GPU.
        aggregate = torch.segment_reduce(
            torch.cat([message, gate], -1), "sum", lengths=m.link_counts
        )
        pooled, norm = aggregate[:, :-1], aggregate[:, -1:]
        nodes = self.graph(base + pooled / norm.clamp_min(1))
        region = self.regions(
            torch.cat([m.local[m.regions], m.topology, words[m.regions]], -1)
        )
        logits = (region @ self.pool(nodes).T).float() / math.sqrt(nodes.shape[1])
        # Empty rooms have no member evidence. Overlapping memberships are allowed.
        weight = logits.masked_fill(~m.members.T.bool(), -1e9).softmax(1) * m.members.T
        rooms = region + self.room(torch.cat([region, weight @ nodes], -1))
        feedback = m.members @ rooms / m.members.sum(1, keepdim=True).clamp_min(1)
        local = self.output(torch.cat([m.local.float(), words, nodes, feedback], -1))
        return replace(m, local=local)
