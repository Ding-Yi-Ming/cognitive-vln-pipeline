"""Route and instruction alignment, adapted from COSMOS (CVPR 2025).

The student reads one command. Supervised training also evaluates a moving
average teacher on another human wording of that same demonstration.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .reader import mlp
from .targets import ROUTE_POINTS


def unit(x):
    return F.normalize(x.float(), dim=-1)


class RouteTextAlignment(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.path = nn.Sequential(
            nn.LayerNorm(ROUTE_POINTS * width),
            mlp(ROUTE_POINTS * width, 2 * width, width, dropout),
            nn.LayerNorm(width),
        )
        self.text = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.read_words = nn.MultiheadAttention(width, heads, batch_first=True)
        self.read_path = nn.MultiheadAttention(width, heads, batch_first=True)
        self.gain = nn.Parameter(torch.zeros(()))
        self.update = nn.Linear(2 * width, width)
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.update.bias)

    def forward(self, nodes, words, padding):
        batch, count, _, width = nodes.shape
        path = self.path(nodes.flatten(2))
        tokens = self.text(words)
        text = tokens.masked_fill(padding[..., None], 0).sum(1) / (~padding).sum(
            -1, keepdim=True
        ).clamp_min(1)
        grounded_path = (
            path
            + self.read_words(
                path, tokens, tokens, key_padding_mask=padding, need_weights=False
            )[0]
        )
        stages = nodes.flatten(0, 1)
        queries = text[:, None].expand(-1, count, -1)
        context = self.read_path(
            queries.reshape(batch * count, 1, width), stages, stages, need_weights=False
        )[0]
        grounded_text = queries + context.reshape(batch, count, width)
        path, text, grounded_path, grounded_text = map(
            unit, (path, text, grounded_path, grounded_text)
        )
        affinity = (
            (path * text[:, None]).sum(-1) + (grounded_path * grounded_text).sum(-1)
        ) / (2 * 0.07)
        return (
            self.gain * affinity,
            self.update(torch.cat([grounded_path, grounded_text], -1)),
            {
                "path_view": path,
                "word_view": text,
                "grounded_path": grounded_path,
                "grounded_text": grounded_text,
                "affinity": affinity,
            },
        )
