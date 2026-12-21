import torch
from torch import nn

from .candidates import EVENT_DIM


class History(nn.Module):
    """One START or arrival per GRU update. Padded suffixes are never read."""

    def __init__(self, d):
        super().__init__()
        self.local = nn.Linear(256, 32, bias=False)
        self.gru = nn.GRU(EVENT_DIM + 32, d, batch_first=True)

    def observe(self, events, anchors, passages, memory, state=None):
        local = memory.local[anchors.clamp_min(0)]
        # Emphasize recent regions along this recorded edge, including intermediate ones.
        weight = (passages >= 0) * torch.arange(
            1, passages.size(-1) + 1, device=events.device
        )
        rooms = memory.content[passages.clamp_min(0)]
        route = (rooms * weight[..., None]).sum(-2) / weight.sum(
            -1, keepdim=True
        ).clamp_min(1)
        context = self.local(local + route).masked_fill((anchors < 0).unsqueeze(-1), 0)
        return self.gru(torch.cat([events, context], -1), state)
