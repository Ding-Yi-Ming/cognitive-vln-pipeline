import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .candidates import EVENT_DIM


class History(nn.Module):
    """Consume one START or arrival per valid timestep, keeping both layers."""

    def __init__(self, model, history):
        super().__init__()
        d = model["hidden_dim"]
        event_dim = history["event_embed_dim"]
        self.events = nn.Sequential(
            nn.Linear(EVENT_DIM, 128), nn.GELU(), nn.Linear(128, event_dim)
        )
        self.fusion = nn.Linear(event_dim + d, d)
        self.gru = nn.GRU(
            d,
            d,
            num_layers=history["num_layers"],
            batch_first=True,
            dropout=model["dropout"],
            bidirectional=history["bidirectional"],
        )

    def forward(self, x, memory, state=None):
        anchors, passages = x["anchors"], x["passages"]
        local = memory.local[anchors.clamp_min(0)]
        # Preserve the order-weighted room context, including intermediate rooms.
        weight = (passages >= 0) * torch.arange(
            1, passages.size(-1) + 1, device=anchors.device
        )
        rooms = memory.content[passages.clamp_min(0)]
        route = (rooms * weight[..., None]).sum(-2) / weight.sum(
            -1, keepdim=True
        ).clamp_min(1)
        events = self.events(x["events"])
        inputs = self.fusion(torch.cat([events, local + route], -1))
        # A single arrival per live lane needs no sorting or packing.
        with torch.autocast(inputs.device.type, enabled=False):
            if inputs.size(1) == 1:
                return self.gru(inputs.float(), state)
            packed = pack_padded_sequence(
                inputs.float(), x["lengths"], batch_first=True, enforce_sorted=False
            )
            outputs, final = self.gru(packed, state)
            return pad_packed_sequence(outputs, batch_first=True)[0], final
