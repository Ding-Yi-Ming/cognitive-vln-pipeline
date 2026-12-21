"""High-level policy bundle. External data consist of word features and the indexed map."""

from pathlib import Path

from ..static_map.common import load, save
from .config import parser, protocol
from .policy import Policy


def bundle(net, c, epoch, metrics, adapt=None):
    return dict(
        format="MapPointPolicy-v1",
        config=c,
        epoch=epoch,
        metrics=metrics,
        semantic=net.semantic,
        policy=net.state_dict(),
        map_encoder=adapt.model.state_dict() if adapt else None,
    )


def restore(path, c, device):
    state = load(Path(path))
    if state["format"] != "MapPointPolicy-v1" or protocol(c) != protocol(
        state["config"]
    ):
        raise ValueError("Policy protocol mismatch")
    net = Policy(c, state["semantic"])
    net.load_state_dict(state["policy"])
    adapt = None
    if state["map_encoder"] is not None:
        from .adaptation import Adaptation

        adapt = Adaptation(c, device, state["map_encoder"])
    return net.to(device).eval(), adapt


if __name__ == "__main__":
    from .config import config

    p = parser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    c = config(args.config)
    net, adapt = restore(args.checkpoint, c, "cpu")
    state = load(args.checkpoint)
    save(args.out, bundle(net, c, state["epoch"], state["metrics"], adapt))
