import torch
from torch import nn


class History(nn.Module):
    """observe consumes exactly the supplied real events. decide never mutates state."""

    def __init__(self, d):
        super().__init__()
        self.local = nn.Linear(256, 32, bias=False)
        self.gru = nn.GRU(18 + 32, d, batch_first=True)

    def observe(self, events, anchors, memory, state=None):
        context = self.local(memory.local[anchors.clamp_min(0)])
        context = context.masked_fill((anchors < 0).unsqueeze(-1), 0)
        return self.gru(torch.cat([events, context], -1), state)
