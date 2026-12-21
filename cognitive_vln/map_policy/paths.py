"""Rank start-to-center hypotheses on a known map, conditioned only on the instruction and start."""

import torch
from torch import nn
from torch.nn import functional as F

from .reader import mlp


def directed_features(m, start, rotation):
    """Represent a directed path in the starting frame, including turns and elevation."""
    middle = m.paths[start].long()
    first = start[:, None, None].expand(-1, len(m.centers), 1)
    last = m.centers[None, :, None].expand(len(start), -1, 1)
    nodes = torch.cat([first, middle, last], -1)
    accessible = m.travel[start].isfinite()
    nodes = torch.where(accessible[..., None], nodes, first)
    delta = (m.xyz[nodes].diff(dim=2) @ rotation[:, None]).float()
    length = delta.norm(dim=-1, keepdim=True)
    direction = F.normalize(delta, dim=-1, eps=1.0e-6)
    horizontal = F.normalize(delta[..., ::2], dim=-1, eps=1.0e-6)
    # Local forward is -Z. Signed sine and cosine are continuous at the yaw wrap.
    initial = horizontal.new_tensor([0.0, -1.0]).expand(*horizontal.shape[:2], 1, 2)
    prev = torch.cat([initial, horizontal[:, :, :-1]], dim=2)
    sine = prev[..., 0] * horizontal[..., 1] - prev[..., 1] * horizontal[..., 0]
    cosine = (prev * horizontal).sum(-1)
    columns = torch.arange(len(m.centers), device=start.device)
    remaining = (
        m.travel[nodes, columns[:, None]].float().masked_fill(~accessible[..., None], 0)
    )
    arc = (remaining[:, :, :1] - remaining[:, :, 1:]).clamp_min(0)
    geometry = torch.cat(
        [
            direction,
            length.log1p(),
            sine[..., None],
            cosine[..., None],
            (-remaining.diff(dim=2)).clamp_min(0).log1p()[..., None],
            arc.log1p()[..., None],
            m.passage[nodes[:, :, 1:]][..., None],
            m.approach[nodes[:, :, 1:]][..., None],
        ],
        dim=-1,
    )
    return nodes, geometry, accessible


class MatchLayer(nn.Module):
    """Causal path attention, then cross-attention with shared per-instruction keys."""

    def __init__(self, h, heads, p):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(h, heads, p, batch_first=True)
        self.text = nn.MultiheadAttention(h, heads, p, batch_first=True)
        self.norm_path = nn.LayerNorm(h)
        self.norm_query = nn.LayerNorm(h)
        self.ffn = nn.Sequential(nn.LayerNorm(h), mlp(h, 4 * h, h, p))
        self.dropout = nn.Dropout(p)

    def forward(self, x, words, mask, causal):
        b, k, t, h = x.shape
        q = self.norm_path(x).reshape(b * k, t, h)
        history, _ = self.self_attn(q, q, q, attn_mask=causal, need_weights=False)
        x = x + self.dropout(history.view(b, k, t, h))
        # Paths do not attend to one another here. Flatten only query positions.
        align, _ = self.text(
            self.norm_query(x).flatten(1, 2),
            words,
            words,
            key_padding_mask=~mask,
            need_weights=False,
        )
        x = x + self.dropout(align.view(b, k, t, h))
        return x + self.dropout(self.ffn(x))


class PathRanker(nn.Module):
    """Adapt PRET's directed edge matching and candidate comparison to static map tokens."""

    def __init__(self, model):
        super().__init__()
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        heads = model["attention_heads"]
        steps = model["path_segments"]
        self.local = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.rooms = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, h))
        self.angle = mlp(10, h, h, p)
        self.types = nn.Embedding(4, h)
        self.orientation = nn.ModuleList(
            nn.TransformerDecoderLayer(
                h, heads, 4 * h, p, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(2)
        )
        self.start = nn.Parameter(torch.zeros(1, 1, 1, h))
        self.position = nn.Embedding(steps + 1, h)
        self.language = nn.Linear(d, h)
        self.match = nn.ModuleList(
            MatchLayer(h, heads, p) for _ in range(model["path_layers"])
        )
        self.register_buffer(
            "mask",
            torch.ones(steps + 1, steps + 1, dtype=torch.bool).triu(1),
            persistent=False,
        )
        self.compare = nn.TransformerEncoderLayer(
            h, heads, 4 * h, p, activation="gelu", batch_first=True, norm_first=True
        )
        self.norm = nn.LayerNorm(h)
        self.score = mlp(h, h, 1, p)

    def forward(self, m, x, task):
        row = x["segment_row"]
        nodes, geometry, valid = directed_features(
            m, x["start"][row], x["initial_rotation"][row]
        )
        b, k, t, _ = geometry.shape
        local = self.local(m.local)[nodes]
        rooms = (m.membership @ self.rooms(torch.cat([m.content, m.topology], -1)))[
            nodes
        ]
        evidence = torch.stack(
            [local[:, :, :-1], local[:, :, 1:], rooms[:, :, :-1], rooms[:, :, 1:]],
            dim=-2,
        )
        evidence = evidence.flatten(0, 2) + self.types.weight
        edges = self.angle(geometry).flatten(0, 2).unsqueeze(1)
        for layer in self.orientation:
            edges = layer(edges, evidence)
        begin = self.start.expand(b, k, 1, -1)
        path = torch.cat([begin, edges.view(b, k, t, -1)], dim=2) + self.position.weight
        _, words, mask = task
        text = self.language(words[row])
        for layer in self.match:
            path = layer(path, text, mask[row], self.mask)
        # The final token summarizes the ordered path. Mask unreachable keys before comparison.
        vector = self.norm(self.compare(path[:, :, -1], src_key_padding_mask=~valid))
        score = self.score(vector).squeeze(-1).float()
        return vector.masked_fill(~valid[..., None], 0), score.masked_fill(
            ~valid, -torch.inf
        )
