"""Candidate-level language and landmark evidence on the known directed map."""

import torch
from torch import nn
from torch.nn import functional as F

from .candidates import CANDIDATE_DIM
from .reader import mlp


class GroundedActions(nn.Module):
    """Blend global and local scores on exactly the same legal action support."""

    def __init__(self, model):
        super().__init__()
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.landmark = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.offset = mlp(4, h, h, p)
        self.room = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, h))
        self.node = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.spatial = mlp(CANDIDATE_DIM + 4, h, h, p)
        self.state = nn.Linear(d, h)
        self.query_norm = nn.LayerNorm(h)
        self.words = nn.MultiheadAttention(
            h, model["attention_heads"], kdim=d, vdim=d, batch_first=True
        )
        self.fuse = nn.Sequential(nn.LayerNorm(h * 4), mlp(h * 4, 2 * h, h, p))
        self.score = nn.Sequential(nn.LayerNorm(h), mlp(h, h, 1, p))
        self.gate = mlp(d + h, h, 1, p)

    def object_context(self, m, rows, query, rotation):
        # An additional zero-valued option permits ignoring all landmarks.
        landmarks = m.landmarks[rows]
        indices = landmarks.clamp_min(0)
        delta = m.xyz[indices] - m.xyz[rows].unsqueeze(2)
        relative = torch.einsum("bnki,bij->bnkj", delta, rotation)
        distance = relative.norm(dim=-1, keepdim=True)
        location = torch.cat([relative / (1 + distance), distance.log1p()], dim=-1)
        values = self.landmark(m.local)[indices] + self.offset(location)
        logits = (query.unsqueeze(2) * values).sum(-1).float() / query.size(-1) ** 0.5
        logits = logits.masked_fill(landmarks < 0, -torch.inf)
        weights = F.pad(logits, (0, 1), value=0.0).softmax(-1)[..., :-1]
        return (weights.to(values.dtype).unsqueeze(-1) * values).sum(2)

    def forward(self, m, x, z, task, global_scores):
        rows = x["candidates"].clamp_min(0)
        if not rows.size(1):
            return global_scores
        valid = x["valid"]
        membership = m.membership[rows]
        room = self.room(torch.cat([m.content, m.topology], dim=-1))
        features = torch.stack(
            [
                (membership * x["current"][:, None]).sum(-1),
                (membership * x["visits"][:, None].log1p()).sum(-1),
                m.passage[rows].float(),
                m.approach[rows].float(),
            ],
            dim=-1,
        )
        spatial = self.spatial(torch.cat([x["geometry"], features], dim=-1))
        endpoint = self.node(m.local)[rows] + membership @ room + spatial
        query = self.query_norm(endpoint + self.state(z))
        context = self.object_context(m, rows, query, x["rotation"])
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
