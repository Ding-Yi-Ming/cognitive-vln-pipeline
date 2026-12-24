from pathlib import Path

import torch

from .common import load
from .config import VERSION, identity, validate
from .evaluation import precision
from .map_index import build_index
from .memory import export_memory
from .memory import load_memory as load_memory
from .model import IndexedMapEncoder
from .targets import to_device
from .views import clean_view, inputs


def open_encoder(path, device="cpu", *, trainable=False):
    state = load(Path(path))
    return StaticMapEncoder(state, device, trainable=trainable)


class StaticMapEncoder:
    def __init__(self, state, device="cpu", *, trainable=False):
        if isinstance(state, (str, Path)):
            state = load(Path(state))
        if (
            state.get("version") != VERSION
            or "encoder" not in state
            or "optimizer" in state
        ):
            raise ValueError("expected indexed encoder_only.pt")
        self.device = torch.device(device)
        self.cfg = validate(state["config"])
        self.schema, self.text, self.meta = (
            state["schema"],
            state["text"],
            state["metadata"],
        )
        self.model = IndexedMapEncoder(
            self.schema, self.text["dimension"], self.cfg["architecture"]
        )
        self.model.load_state_dict(state["encoder"])
        # Keep the architecture's native gradient flags for fine-tuning. In
        # particular, unused TransformerConv skip projections stay disabled.
        if not trainable:
            self.model.requires_grad_(False)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def encode_graph(self, raw, vectors, text_metadata, node_ids, texts, map_version):
        # These two observations depend on the corpus, not the encoder.
        measured = {"max_tokens_observed", "padding_test_cosine"}
        if (
            {k: v for k, v in text_metadata.items() if k not in measured}
            != {k: v for k, v in self.text.items() if k not in measured}
            or text_metadata.keys() != self.text.keys()
            or (
                "padding_test_cosine" in text_metadata
                and not text_metadata["padding_test_cosine"] >= 0.9999
            )
            or raw["ids"] != node_ids
            or raw["texts"] != texts
            or len(set(node_ids)) != len(node_ids)
        ):
            raise ValueError("text contract / row mismatch")
        g = inputs(raw, self.schema, vectors.detach().cpu().float())
        idx = build_index(g)
        view = clean_view(to_device(g, self.device))
        with precision(self.device, self.cfg["training"]["precision"]):
            m = self.model(view, to_device(idx, self.device))
        return export_memory(
            m,
            raw,
            idx,
            dict(
                **self.meta,
                scene=raw["source"]["scene"],
                map_hash=identity(map_version),
                map_version=map_version,
                memory_dim=self.cfg["architecture"]["memory_dim"],
            ),
        )
