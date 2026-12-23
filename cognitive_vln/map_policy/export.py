from copy import deepcopy
from pathlib import Path

from ..static_map.common import load, save
from .config import VERSION, config, directory, parser, protocol, read
from .maps import DeploymentMaps
from .policy import Policy


def bundle(net, c, epoch, metrics, maps, closed_loop=None):
    resolved = deepcopy(c)
    resolved["policy"]["stop_threshold"] = metrics["threshold"]
    resolved["navigation"]["max_moves"] = read(directory(c) / "budget.json")[
        "max_moves"
    ]
    return {
        "format": VERSION,
        "config": resolved,
        "protocol": protocol(c),
        "epoch": epoch,
        "metrics": metrics,
        "closed_loop": closed_loop,
        "policy": net.state_dict(),
        "maps": maps,
    }


def restore(path, c, device):
    state = load(Path(path))
    if state.get("format") != VERSION or state["protocol"] != protocol(c):
        raise ValueError("Incompatible graph, history or model protocol")
    net = Policy(c)
    maps = state["maps"]
    if (
        maps["source"] != state["protocol"]["static_source"]["run_id"]
        or maps["source"] != maps["alignment"]["source"]
        or not maps["scenes"]
        or not maps["encoder"]
    ):
        raise ValueError("Missing or inconsistent map checkpoint")
    net.load_state_dict(state["policy"])
    net.deployment_maps = DeploymentMaps(maps["scenes"])
    return net.to(device).eval(), state["config"]


if __name__ == "__main__":
    p = parser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    net, resolved = restore(args.checkpoint, config(args.config), "cpu")
    state = load(args.checkpoint)
    save(args.out, dict(state, policy=net.state_dict()))
