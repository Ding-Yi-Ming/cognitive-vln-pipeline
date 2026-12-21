import argparse
import json
from pathlib import Path

SPLITS = ("train", "val_unseen", "val_seen")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/map_point_policy_v1.yaml")
    return p


def config(path):
    import yaml

    c = yaml.safe_load(Path(path).read_text())
    m, a = c["model"], c["candidate"]
    if m["hidden_dim"] % m["attention_heads"] or m["chunk"] < 1:
        raise ValueError("Invalid attention sizes")
    if not 0 < c["executor"]["target_reach_m"] < a["min_move_m"] < a["radius_m"]:
        raise ValueError("Inconsistent motion limits")
    if not 0 < a["attach_max_distance_m"] <= a["radius_m"]:
        raise ValueError("Invalid attachment range")
    return c


def directory(c):
    return Path(c["run"]) / "data"


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2))
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def protocol(c):
    return {
        k: c[k] for k in ("data", "candidate", "labels", "sampling", "model", "seed")
    }
