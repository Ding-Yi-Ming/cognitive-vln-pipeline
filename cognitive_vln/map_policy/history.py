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
        self.attend = nn.MultiheadAttention(
            d, model["attention_heads"], batch_first=True
        )
        self.fusion = nn.Sequential(nn.Linear(event_dim + 2 * d, d), nn.LayerNorm(d))
        self.gru = nn.GRU(
            d,
            d,
            num_layers=history["num_layers"],
            batch_first=True,
            dropout=model["dropout"],
            bidirectional=history["bidirectional"],
        )

    def forward(self, x, memory, words, mask, state=None):
        local = memory.local[x["anchors"].clamp_min(0)]
        events = self.events(x["events"])
        # Each arrival can read the instruction, never a later arrival.
        aligned, _ = self.attend(
            local, words, words, key_padding_mask=~mask, need_weights=False
        )
        inputs = self.fusion(torch.cat([events, local, aligned], -1))
        # A single arrival per live lane needs no sorting or packing.
        with torch.autocast(inputs.device.type, enabled=False):
            if inputs.size(1) == 1:
                return self.gru(inputs.float(), state)
            packed = pack_padded_sequence(
                inputs.float(), x["lengths"], batch_first=True, enforce_sorted=False
            )
            outputs, final = self.gru(packed, state)
            return pad_packed_sequence(outputs, batch_first=True)[0], final
