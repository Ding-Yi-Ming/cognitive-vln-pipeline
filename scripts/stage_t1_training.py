"""Prepare the two enlarged T1 runs using already verified training data.

Run `--stage core` before the R2R/RxR comparison. After control, training and
replay, run `--stage scale` to pin its selected policy and add external data.
Use the printed config path with cognitive_vln.map_policy.train.
"""

from pathlib import Path

from cognitive_vln.map_policy.config import (
    config,
    expanded_config,
    parser,
    protocol,
    read,
    write,
)
from cognitive_vln.map_policy.series import validation_rank


def selected_parent(root):
    selection = read(root / "selection.json")
    before = validation_rank(read(root / "control/rollout.json"))
    replay = read(root / "rollouts/val_unseen/best_rollout/rollout.json")
    trained = validation_rank(replay)
    winner = "best_rollout.pt" if trained > before else "baseline.pt"
    if (
        selection["control"] != list(before)
        or selection["trained"] != list(trained)
        or selection["epoch"] != replay["epoch"]
        or selection["recommended"] != winner
    ):
        raise ValueError("First-stage selection disagrees with full replay")
    return root / winner


def prepare(base, stage):
    first = Path(base["run"])
    if stage == "core":
        cfg = base
        source = first.parent / "map_point_policy_t1"
        weights = None
    else:
        cfg = expanded_config(base)
        source = first.parent / "map_point_policy_t1_expanded"
        weights = selected_parent(first)
    root = Path(cfg["run"])
    data = root / "data"
    if (root / "epochs.jsonl").exists() or (root / "control").exists():
        raise FileExistsError("Cannot restage an active or completed run")
    if read(source / "data/ready.json") != protocol(cfg):
        raise ValueError("Prepared data protocol differs from the T1 comparison")
    initial = root / "initial.pt"
    if weights is None:
        if (
            cfg["training"]["initialize"] is not None
            or initial.exists()
            or initial.is_symlink()
        ):
            raise ValueError("Scratch training cannot use a navigation checkpoint")
    elif Path(cfg["training"]["initialize"]) != initial or not weights.is_file():
        raise ValueError("Missing or misplaced T1 initialization")
    data.mkdir(parents=True, exist_ok=True)
    for item in (source / "data").iterdir():
        if item.name == "config.json" or (stage == "core" and item.name == "scale"):
            continue
        target = data / item.name
        if not target.exists():
            target.symlink_to(item.absolute())
        elif not target.samefile(item):
            raise FileExistsError(target)
    resolved = dict(cfg, run=str(root.resolve()))
    path = data / "config.json"
    if not path.exists():
        write(path, resolved)
    if config(path) != resolved:
        raise ValueError("Conflicting run configuration")
    if weights is not None:
        if not initial.exists():
            initial.hardlink_to(weights)
        elif not initial.samefile(weights):
            raise FileExistsError(initial)
    return path


if __name__ == "__main__":
    p = parser()
    p.add_argument("--stage", choices=["core", "scale"], required=True)
    args = p.parse_args()
    print(prepare(config(args.config), args.stage))
