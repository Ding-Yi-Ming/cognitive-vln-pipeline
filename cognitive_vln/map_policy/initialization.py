"""Enlarge T1 at its original starting point, then continue the selected policy."""

from pathlib import Path

import torch

from ..static_map.common import file_info, load
from .config import VERSION, protocol, read
from .series import validation_rank


@torch.no_grad()
def transfer_policy(net, weights):
    """Retain every T1 tensor and seed independent per-step attention layers."""
    decision = net.places.decision
    extra = {"places.decision." + k: v for k, v in decision.state_dict().items()}
    if extra.keys() & weights.keys():
        raise ValueError("Expected the original T1 policy")
    net.load_state_dict({**weights, **extra}, strict=True)
    source = net.teacher.transformer_encoder[-len(decision.layers) :]
    decision.layers.load_state_dict(source.state_dict(), strict=True)
    decision.output.weight.zero_()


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
    expand = bool(t["scale_parts"])
    if (
        checkpoint["format"] != (VERSION if expand else "UnifiedRouteTeacher-v1")
        or parent["name"]
        != ("map_point_policy_t1_large" if expand else "map_point_policy_t1")
        or (not expand and checkpoint["epoch"] != 0)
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
        raise ValueError("Incompatible T1 parent checkpoint")
    if expand:
        rank = validation_rank(checkpoint["closed_loop"])
        net.load_state_dict(checkpoint["policy"], strict=True)
    else:
        rank = validation_rank(read(Path(parent["run"]) / "control/rollout.json"))
        transfer_policy(net, checkpoint["policy"])
    maps.model.load_state_dict(graph["encoder"], strict=True)
    return {
        "source": str(path),
        "weights": file_info(path),
        "epoch": checkpoint["epoch"],
        "inherited_tensors": len(checkpoint["policy"]),
        "decision_layers": len(net.places.decision.layers),
        "decision_initialization": "selected" if expand else "copied_route_layers",
        "map_tensors": len(graph["encoder"]),
        "parameters": net.parameter_counts(),
        "threshold": parent["policy"]["stop_threshold"],
        "optimizer": "fresh",
        "initial_rank": list(rank),
    }
