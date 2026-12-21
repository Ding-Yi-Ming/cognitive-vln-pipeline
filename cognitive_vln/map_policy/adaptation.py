"""Opt-in P2. Only frozen raw graph inputs are cached between updates."""

from pathlib import Path

import torch

from ..static_map.common import load


class Adaptation:
    def __init__(self, c, device, state=None):
        from ..static_map.inference import open_encoder

        self.device = device
        self.root = Path(c["data"]["prepared_root"])
        self.encoder = open_encoder(
            Path(c["data"]["memory_root"]).parent / "encoder_only.pt", device
        )
        self.model = self.encoder.model.requires_grad_(False)
        if state is not None:
            self.model.load_state_dict(state)
        for name in (
            "local_output",
            "content_output",
            "topology_output",
            "region_content_encoder",
            "region_topology_encoder",
        ):
            getattr(self.model, name).requires_grad_(True)
        self.lookup = load(self.root / "text_index.pt")["rows"]
        text = load(self.root / "neobert.pt")
        if text["metadata"] != self.encoder.text:
            raise ValueError("Static text backbone mismatch")
        self.vectors = text["vectors"]
        self.cache = {}

    def __call__(self, m):
        from ..static_map.map_index import build_index
        from ..static_map.targets import to_device
        from ..static_map.views import clean_view, inputs

        if m.scene not in self.cache:
            raw = load(self.root / "graphs" / (m.scene + ".pt"))
            entry = self.lookup[m.scene]
            if raw["ids"] != m.ids or m.ids != entry["ids"]:
                raise ValueError("Graph rows do not align")
            data = inputs(
                raw, self.encoder.schema, self.vectors[entry["text_index"]].float()
            )
            view = clean_view(to_device(data, self.device))
            self.cache[m.scene] = (view, to_device(build_index(data), self.device))
        encoded = m.encoded(self.model(*self.cache[m.scene]))
        keep = (
            sum(
                torch.nn.functional.mse_loss(getattr(encoded, k), getattr(m, k))
                for k in ("local", "content", "topology")
            )
            / 3
        )
        return encoded, keep
