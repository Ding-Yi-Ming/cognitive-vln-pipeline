"""Start expanded training from the complete first-epoch T1 policy and map encoder."""

from pathlib import Path

import torch

from ..static_map.common import file_info, load
from .config import VERSION, protocol
from .series import validation_rank


@torch.no_grad()
def initialize(net, c, maps):
    alignment = maps.align
    t = c["training"]
    path = Path(t["initialize"])
    checkpoint = load(path)
    old = checkpoint["protocol"]
    current = protocol(c)
    parent = checkpoint["config"]
    graph = checkpoint["maps"]
    rank = validation_rank(checkpoint["closed_loop"])
    if (
        checkpoint["format"] != VERSION
        or checkpoint["epoch"] != 1
        or parent["name"] != "map_point_policy_t1"
        or old != current
        or parent["teacher"] != c["teacher"]
        or parent["policy"] != c["policy"]
        or graph["source"] != alignment["source"]
        or set(graph["scenes"]) != maps.allowed | maps.valid
        or any(
            not torch.equal(a, b.cpu())
            for key, pair in alignment["mapping"].items()
            for a, b in zip(graph["alignment"]["mapping"][key], pair, strict=True)
        )
    ):
        raise ValueError("Incompatible T1 first-epoch checkpoint")
    net.load_state_dict(checkpoint["policy"], strict=True)
    maps.model.load_state_dict(graph["encoder"], strict=True)
    return {
        "source": str(path),
        "weights": file_info(path),
        "epoch": checkpoint["epoch"],
        "inherited_tensors": len(checkpoint["policy"]),
        "map_tensors": len(graph["encoder"]),
        "parameters": net.parameter_counts(),
        "threshold": parent["policy"]["stop_threshold"],
        "optimizer": "fresh",
        "initial_rank": list(rank),
    }
