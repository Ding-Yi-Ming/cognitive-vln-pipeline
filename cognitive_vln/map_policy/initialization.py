"""Transfer C8 parameters once. No legacy policy executes at training or deployment."""

from pathlib import Path

import torch

from ..static_map.common import file_info, load
from .config import protocol


@torch.no_grad()
def initialize(net, c, alignment):
    t = c["training"]
    path = Path(t["initialize"])
    checkpoint = load(path)
    old = checkpoint["protocol"]
    current = protocol(c)
    if (
        checkpoint["format"] != "MapPointPolicy-Joint-GRU-v24"
        or checkpoint["epoch"] != 6
        or checkpoint["config"]["policy"] != c["policy"]
        or alignment["parent"] != old["static_source"]["run_id"]
        or alignment["source"] != current["static_source"]["run_id"]
        or {
            **old["data"],
            **{k: current["data"][k] for k in ("memory_root", "map_root", "map_text")},
        }
        != c["data"]
        or any(
            old[k] != current[k]
            for k in ("model", "history", "labels", "candidates", "navigation", "seed")
        )
    ):
        raise ValueError("C8 and Nav2 transfer contract mismatch")
    source = checkpoint["policy"].copy()
    target = net.state_dict()
    rename = {
        "graph": "joint.map",
        "routes": "joint.ground",
        "places.position": "head.candidate",
        "places.relative": "head.score.0",
        "places.intent": "head.stop.0",
        "places.options": "joint.compare.encode",
        "places.pool": "joint.compare.pool",
        "places.progress": "joint.arrival.context",
        "places.stage": "joint.arrival.stage",
        "places.preference": "plan.preference",
    }
    for k, v in target.items():
        if k.startswith(("places.mix.", "places.score.", "teacher.")):
            continue
        name = k
        for new, pre in rename.items():
            if k.startswith(new + "."):
                name = pre + k[len(new) :]
                break
        else:
            if name.startswith("places."):
                name = "joint." + name[len("places.") :]
        value = source.pop(name)
        if k == "history.fusion.weight":
            # Extra route-conditioned inputs start neutral and can learn immediately.
            value = torch.nn.functional.pad(value, (0, v.size(1) - value.size(1)))
        if value.shape != v.shape:
            raise ValueError(f"Unexpected transfer dimensions for {k}")
        v.copy_(value)
    # All five old hidden projections use GELU. Place them in one unrestricted
    # dense layer. No masks, group freezing or fixed subspaces after this step.
    hidden = [
        "head.score.2",
        "joint.move.0",
        "joint.compare.rank.0",
        "head.stop.2",
        "joint.finish.0",
    ]
    target["places.mix.weight"].copy_(
        torch.block_diag(*(source.pop(k + ".weight") for k in hidden))
    )
    target["places.mix.bias"].copy_(
        torch.cat([source.pop(k + ".bias") for k in hidden])
    )
    move = ["head.score.4", "joint.move.3", "joint.compare.rank.3"]
    stop = ["head.stop.4", "joint.finish.3"]
    w = target["places.score.weight"].zero_()
    b = target["places.score.bias"].zero_()
    col = 0
    for row, parts in enumerate([move, stop]):
        for k in parts:
            value = source.pop(k + ".weight").flatten()
            w[row, col : col + len(value)] = value
            b[row] += source.pop(k + ".bias").squeeze()
            col += len(value)
    # The arrival readout contained two consecutive affine maps. Collapse them.
    coeff = source.pop("joint.arrival.delta.weight")[0]
    w[1, col:-1] = coeff[:-2] + coeff[-2:] @ source.pop("joint.arrival.scores.weight")
    b[1] += source.pop("joint.arrival.delta.bias").squeeze() + coeff[-2:] @ source.pop(
        "joint.arrival.scores.bias"
    )
    w[0, -1] = 1.0
    if source:
        raise ValueError(f"Unaccounted parameters: {sorted(source)}")
    net.load_state_dict(target, strict=True)
    language = net.teacher.initialize(c["data"]["text_root"])
    return {
        "command_encoder": language,
        "source": str(path),
        "weights": file_info(path),
        "epoch": checkpoint["epoch"],
        "inherited_tensors": len(checkpoint["policy"]),
        "parameters": net.parameter_counts(),
        "threshold": c["policy"]["stop_threshold"],
    }
