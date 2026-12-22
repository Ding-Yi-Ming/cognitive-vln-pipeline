"""Candidate-level language and whole-map evidence on the known directed map."""

import torch
from torch import nn

from .candidates import CANDIDATE_DIM
from .reader import mlp


class GroundedActions(nn.Module):
    """Blend global and local scores on exactly the same legal action support."""

    def __init__(self, model):
        super().__init__()
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.map_norm = nn.LayerNorm(d)
        self.map_attention = nn.MultiheadAttention(
            h, model["attention_heads"], kdim=d, vdim=d, batch_first=True
        )
        self.node = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.spatial = mlp(CANDIDATE_DIM + 1, h, h, p)
        self.state = nn.Linear(d, h)
        self.query_norm = nn.LayerNorm(h)
        self.words = nn.MultiheadAttention(
            h, model["attention_heads"], kdim=d, vdim=d, batch_first=True
        )
        self.fuse = nn.Sequential(nn.LayerNorm(h * 4), mlp(h * 4, 2 * h, h, p))
        self.score = nn.Sequential(nn.LayerNorm(h), mlp(h, h, 1, p))
        self.gate = mlp(d + h, h, 1, p)

    def map_context(self, nodes, query):
        # A batch contains only one building. Each candidate sees all nodes.
        # Flatten the queries so the shared K/V table is projected only once.
        table = self.map_norm(nodes)[None]
        context, _ = self.map_attention(
            query.flatten(0, 1)[None], table, table, need_weights=False
        )
        return context.reshape_as(query)

    def forward(self, m, x, z, task, global_scores):
        rows = x["candidates"].clamp_min(0)
        if not rows.size(1):
            return global_scores
        valid = x["valid"]
        spatial = self.spatial(
            torch.cat([x["geometry"], m.approach[rows, None].float()], dim=-1)
        )
        endpoint = self.node(m.local)[rows] + spatial
        query = self.query_norm(endpoint + self.state(z))
        context = self.map_context(m.local, query)
        _, words, mask = task
        text, _ = self.words(
            query + context, words, words, key_padding_mask=~mask, need_weights=False
        )
        local = query + self.fuse(
            torch.cat([query, context, text, (endpoint + context) * text], dim=-1)
        )
        scores = self.score(local).squeeze(-1).float()
        summary = (local * valid[..., None]).sum(1) / valid.sum(
            1, keepdim=True
        ).clamp_min(1)
        weight = self.gate(torch.cat([z[:, 0], summary], dim=-1)).float().sigmoid()
        # Keep padded -inf out of the gate derivative.
        blended = torch.lerp(global_scores.masked_fill(~valid, 0), scores, weight)
        return blended.masked_fill(~valid, -torch.inf)
