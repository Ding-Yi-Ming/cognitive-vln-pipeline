"""Navigation-supervised region encoding on training maps only."""

from dataclasses import replace
from pathlib import Path

import torch

from ..static_map.common import load, read
from .config import static_source


def align_memory(memory, features, mapping):
    """Three fixed, train-building-only projections into the C8 feature space."""

    def project(x, key):
        weight, bias = mapping[key]
        return x.float() @ weight + bias

    local = project(features.node_embeddings, "local")
    content = project(features.region_content, "region_content")
    return replace(
        memory,
        local=local.index_copy(0, memory.regions, content),
        topology=project(features.region_topology, "region_topology"),
    )


class MapTraining:
    def __init__(self, c, device):
        from ..static_map.inference import open_encoder

        self.device = torch.device(device)
        self.root = Path(c["data"]["memory_root"]).parent
        split = read(self.root / "split_manifest.json")
        self.allowed = set(split["train"])
        self.valid = set(split["val_unseen"])
        self.align = load(Path(c["training"]["alignment"]), self.device)
        reader = open_encoder(self.root / "encoder_only.pt", self.device)
        if (
            any(
                reader.meta[k] != v
                for k, v in static_source(c).items()
                if k != "memory_dim"
            )
            or self.align["source"] != reader.meta["run_id"]
            or sorted(self.align["scenes"]) != sorted(self.allowed)
            or self.allowed & (self.valid | set(split["test"]))
        ):
            raise ValueError("Map encoder, split or alignment mismatch")
        self.model = reader.model
        self.model.eval().requires_grad_(False)
        for layer in (
            self.model.region_content_encoder,
            self.model.region_to_local,
            self.model.content_output,
        ):
            layer.requires_grad_(True)
        self.precision = reader.cfg["training"]["precision"]
        self.inputs = {}
        self.cache = {}

    def encode(self, m):
        from ..static_map.evaluation import precision
        from ..static_map.scoring import reproducible_encoding
        from ..static_map.targets import to_device
        from ..static_map.views import clean_view

        scene = m.scene
        if scene not in self.allowed and (
            torch.is_grad_enabled() or scene not in self.valid
        ):
            raise ValueError("Gradients are restricted to training buildings")
        if scene not in self.inputs:
            item = load(self.root / "prepared" / (scene + ".pt"))
            if (
                item["scene"] != scene
                or item["ids"] != m.ids
                or not torch.equal(item["index"]["region_rows"], m.regions.cpu())
            ):
                raise ValueError("Static graph and policy node order differ")
            # Only the clean encoder inputs and structural directory go to the model.
            self.inputs[scene] = (
                clean_view(to_device(item["inputs"], self.device)),
                to_device(item["index"], self.device),
            )
        with reproducible_encoding(), precision(self.device, self.precision):
            result = self.model(*self.inputs[scene])
        return align_memory(m, result, self.align["mapping"])

    @torch.no_grad()
    def refresh(self, data):
        allowed = self.allowed if data.split == "train" else self.valid
        if (
            data.split not in ("train", "val_unseen")
            or not set(data.memories) <= allowed
        ):
            raise ValueError("Unexpected map split")
        for key, original in data.memories.items():
            m = self.encode(original)
            if (
                not torch.isfinite(m.local).all()
                or not torch.isfinite(m.topology).all()
            ):
                raise ValueError(f"Nonfinite navigation map: {key}")
            data.memories[key] = m
            self.cache[key] = (m.ids, m.regions.cpu(), m.local.cpu(), m.topology.cpu())

    def snapshot(self):
        return {
            "source": self.align["source"],
            "encoder": self.model.state_dict(),
            "alignment": self.align,
            "scenes": self.cache,
        }


class DeploymentMaps:
    """Read one version-matched, precomputed feature table per scene."""

    def __init__(self, scenes):
        self.scenes = scenes
        self.current = None

    def __call__(self, m):
        if self.current is None or self.current[0] is not m:
            ids, regions, local, topology = self.scenes[m.scene]
            if (
                ids != m.ids
                or not torch.equal(regions, m.regions.cpu())
                or local.shape != m.local.shape
                or topology.shape != m.topology.shape
            ):
                raise ValueError("Incompatible deployment map")
            self.current = (
                m,
                replace(
                    m, local=local.to(m.xyz.device), topology=topology.to(m.xyz.device)
                ),
            )
        return self.current[1]
