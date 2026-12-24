"""Start navigation from scratch, then carry the selected policy into expansion."""

from pathlib import Path

import torch

from ..static_map.common import file_info, load
from .config import CORE_RUN, VERSION, protocol
from .series import validation_rank


@torch.no_grad()
def initialize(net, c, maps):
    t = c["training"]
    if not t["freeze_text_backbone"] or t["freeze_map_backbone"]:
        raise ValueError("Expected frozen NeoBERT and trainable Nav2")
    # MapTraining has already loaded the original trainable Nav2 encoder.
    # Only NeoBERT is transferred into the freshly constructed policy.
    language = net.teacher.initialize(c["data"]["text_root"])
    info = {
        "command_encoder": language,
        "source": None,
        "epoch": 0,
        "inherited_tensors": 0,
        "map_source": maps.source,
        "decision_layers": len(net.places.decision.layers),
        "decision_initialization": "random",
        "parameters": net.parameter_counts(),
        "threshold": c["policy"]["stop_threshold"],
        "optimizer": "fresh",
        "initial_rank": None,
    }
    if not t["scale_parts"]:
        if t["initialize"] is not None or t["retention_weight"] != 0:
            raise ValueError("Scratch training cannot inherit a navigation policy")
        return info

    path = Path(t["initialize"])
    checkpoint = load(path)
    parent = checkpoint["config"]
    graph = checkpoint["maps"]
    if (
        checkpoint["format"] != VERSION
        or parent["name"] != CORE_RUN
        or parent["training"]["initialize"] is not None
        or not parent["training"]["freeze_text_backbone"]
        or checkpoint["epoch"] < 1
        or checkpoint["protocol"] != protocol(c)
        or parent["teacher"] != c["teacher"]
        or parent["policy"] != c["policy"]
        or graph["source"] != maps.source
        or set(graph["scenes"]) != maps.allowed | maps.valid
    ):
        raise ValueError("Incompatible first-stage checkpoint")
    rank = validation_rank(checkpoint["closed_loop"])
    for key, param in net.teacher.named_parameters():
        if not param.requires_grad and not torch.equal(
            param, checkpoint["policy"]["teacher." + key]
        ):
            raise ValueError(f"First stage changed frozen NeoBERT tensor: {key}")
    net.load_state_dict(checkpoint["policy"], strict=True)
    maps.model.load_state_dict(graph["encoder"], strict=True)
    info.update(
        source=str(path),
        weights=file_info(path),
        epoch=checkpoint["epoch"],
        inherited_tensors=len(checkpoint["policy"]),
        decision_initialization="selected",
        initial_rank=list(rank),
    )
    return info
