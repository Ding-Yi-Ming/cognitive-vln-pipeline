"""Reuse C8 supervision only after checking exact physical graphs and episode protocols."""

import argparse
from pathlib import Path
import yaml

from cognitive_vln.map_policy.config import config, directory, protocol, read, write
from cognitive_vln.map_policy.joint_map import check_parent
from cognitive_vln.static_map.common import load
from cognitive_vln.static_map.memory import same


def prepare(path):
    settings = config(path)
    src = Path(settings["training"]["initialize"]).resolve().parent / "data"
    previous = read(src / "config.json")
    if (
        protocol(previous) != read(src / "ready.json")
        or previous["training"]["auxiliary"] != settings["training"]["auxiliary"]
    ):
        raise ValueError("Stale parent data")
    new = Path(settings["data"]["memory_root"])
    old = Path(previous["data"]["memory_root"])
    split = read(new.parent / "split_manifest.json")
    if split != read(old.parent / "split_manifest.json"):
        raise ValueError("Building split changed")
    check_parent(
        settings,
        protocol(previous),
        load(Path(settings["training"]["alignment"])),
        split,
    )
    for scene in split["train"] + split["val_unseen"]:
        a, b = (load(f / (scene + ".pt")) for f in (old, new))
        embeddings = {
            "metadata",
            "node_embeddings",
            "region_content",
            "region_topology",
        }
        if a.keys() != b.keys() or any(
            not same(a[k], b[k]) for k in a.keys() - embeddings
        ):
            raise ValueError(f"Physical graph changed in {scene}")
    for frozen in (False, True):
        arm = {
            **settings,
            "training": {**settings["training"], "freeze_map_backbone": frozen},
        }
        if frozen:
            for key in ("run", "name"):
                arm[key] += "_frozen"
        out = directory(arm)
        out.mkdir(exist_ok=True, parents=True)
        if (out.parent / "training.json").exists() or (
            out.parent / "runner.pid"
        ).exists():
            raise FileExistsError(f"Run already started in {out.parent}")
        for item in src.iterdir():
            if item.name in ("config.json", "ready.json"):
                continue
            link = out / item.name
            if not link.is_symlink():
                link.symlink_to(item)
            if link.resolve(strict=True) != item.resolve(strict=True):
                raise ValueError(f"Wrong link {link}")
        (out.parent / "experiment.yaml").write_text(
            yaml.safe_dump(arm, sort_keys=False)
        )
        write(out / "config.json", arm)
        write(out / "ready.json", protocol(arm))
        print(out, "frozen", frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/map_point_policy_large_gru.yaml")
    prepare(parser.parse_args().config)
