import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .candidates import EVENT_DIM
from .targets import ROUTE_POINTS


class History(nn.Module):
    """Consume one START or arrival per valid timestep, keeping both layers."""

    def __init__(self, model, history):
        super().__init__()
        d = model["hidden_dim"]
        event_dim = history["event_embed_dim"]
        self.events = nn.Sequential(
            nn.Linear(EVENT_DIM, 128), nn.GELU(), nn.Linear(128, event_dim)
        )
        self.fusion = nn.Linear(event_dim + d + model["action_dim"] + ROUTE_POINTS, d)
        self.gru = nn.GRU(
            d,
            d,
            num_layers=history["num_layers"],
            batch_first=True,
            dropout=model["dropout"],
            bidirectional=history["bidirectional"],
        )

    def forward(self, x, memory, cells, prior, state=None):
        local = memory.local[x["anchors"].clamp_min(0)]
        events = self.events(x["events"])
        # The same GRU receives each arrival and its match to the anchored route.
        costs = memory.travel[x["anchors"].clamp_min(0)].float()
        reachable = costs.isfinite()
        weights = (-costs).masked_fill(~reachable, -1e9).softmax(-1) * reachable
        along = weights @ cells
        support = weights @ prior.softmax(-1).transpose(1, 2)
        inputs = self.fusion(torch.cat([events, local, along, support], -1))
        # A single arrival per live lane needs no sorting or packing.
        with torch.autocast(inputs.device.type, enabled=False):
            if inputs.size(1) == 1:
                return self.gru(inputs.float(), state)
            packed = pack_padded_sequence(
                inputs.float(), x["lengths"], batch_first=True, enforce_sorted=False
            )
            outputs, final = self.gru(packed, state)
            return pad_packed_sequence(outputs, batch_first=True)[0], final
