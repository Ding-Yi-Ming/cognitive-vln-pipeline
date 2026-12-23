from copy import deepcopy
from pathlib import Path

from ..static_map.common import load, save
from .config import VERSION, config, directory, parser, protocol, read
from .joint_map import DeploymentMaps
from .policy import Policy


def bundle(net, c, epoch, metrics, closed_loop=None, *, maps=None):
    resolved = deepcopy(c)
    resolved["policy"]["stop_threshold"] = metrics["threshold"]
    resolved["navigation"]["max_moves"] = read(directory(c) / "budget.json")[
        "max_moves"
    ]
    return dict(
        format=VERSION,
        config=resolved,
        protocol=protocol(c),
        epoch=epoch,
        metrics=metrics,
        closed_loop=closed_loop,
        policy=net.state_dict(),
        maps=maps,
    )


def restore(path, c, device):
    state = load(Path(path))
    if state.get("format") != VERSION or state["protocol"] != protocol(c):
        raise ValueError("Incompatible graph, history or model protocol")
    net = Policy(c)
    net.load_state_dict(state["policy"])
    maps = state["maps"]
    if maps is not None:
        if (
            maps["frozen"] != c["training"]["freeze_map_backbone"]
            or maps["alignment"]["source"]
            != state["protocol"]["static_source"]["run_id"]
        ):
            raise ValueError("Wrong map training arm or feature source")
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
