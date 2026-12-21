import argparse
import json
from pathlib import Path

SPLITS = ("train", "val_unseen", "val_seen")
VERSION = "MapPointPolicy-ideal-hop-v2"


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/map_point_policy_hop.yaml")
    return p


def config(path):
    import yaml

    c = yaml.safe_load(Path(path).read_text())
    fixed = {
        "navigation": dict(
            transition="ideal_graph_edge",
            use_rgb=False,
            use_low_level_executor=False,
            success_m=3.0,
        ),
        "candidates": dict(
            mode="all_passage_neighbors",
            top_k=None,
            radius_m=None,
            min_move_m=None,
            allow_revisit=True,
        ),
        "history": dict(mode="high_level_route", execution_events=False),
        "policy": dict(separate_stop_head=True, shared_candidate_scorer=True),
        "labels": dict(
            move="next_adjacent_reference_node",
            stop="terminal_phase_and_goal_condition",
        ),
        "training": dict(freeze_map_encoder=True, freeze_text_backbone=True),
    }
    for group, fields in fixed.items():
        for key, value in fields.items():
            if c[group][key] != value:
                raise ValueError(f"Unsupported protocol: {group}.{key}")
    m = c["model"]
    if m["hidden_dim"] % m["attention_heads"] or m["chunk"] < 1:
        raise ValueError("Invalid attention sizes")
    if not c["policy"]["threshold_grid"] or not all(
        0 < x < 1 for x in c["policy"]["threshold_grid"]
    ):
        raise ValueError("Invalid STOP thresholds")
    if c["navigation"]["recovery_factor"] <= 1 or c["training"]["rollout_interval"] < 1:
        raise ValueError("Invalid rollout settings")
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
    return dict(
        version=VERSION,
        **{
            k: c[k]
            for k in (
                "data",
                "candidates",
                "labels",
                "navigation",
                "history",
                "model",
                "seed",
            )
        },
    )
