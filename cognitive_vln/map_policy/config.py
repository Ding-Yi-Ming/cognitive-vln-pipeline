import argparse
import json
from pathlib import Path

SPLITS = ("train", "val_unseen", "val_seen")
VERSION = "UnifiedRouteTeacher-v3"
CORE_RUN = "map_point_policy_t1_large_scratch"
DATA_VERSION = "UnifiedRouteTraining-v3"
# Freeze the calibration from the original training set. Re-exporting the
# geometry must not buy extra actions or reduce the evaluation budget.
CALIBRATED_EDGES = 78


def action_budget(c):
    import math

    return math.ceil(CALIBRATED_EDGES * c["navigation"]["recovery_factor"])


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/map_point_policy_large_gru.yaml")
    return p


def config(path):
    import yaml

    # PyYAML parses JSON exponents such as 2e-06 as strings.
    path = Path(path)
    c = read(path) if path.suffix == ".json" else yaml.safe_load(path.read_text())
    fixed = {
        "model": {
            "hidden_dim": 512,
            "interaction_rounds": 3,
            "ffn_dim": 2048,
            "output_ffn_dim": 1024,
            "chunk": 1024,
            "language_layers": 1,
            "language_ffn_dim": 2048,
            "attention_heads": 8,
            "text_dim": 768,
            "dropout": 0.1,
            "action_dim": 128,
            "route_centers": 192,
        },
        "navigation": {
            "transition": "ideal_graph_shortest_path",
            "use_rgb": False,
            "use_low_level_executor": False,
            "success_m": 3.0,
        },
        "candidates": {
            "mode": "bounded_directed_paths",
            "top_k": None,
            "radius_m": 3.0,
            "min_move_m": 0.30,
            "allow_revisit": True,
        },
        "history": {
            "mode": "high_level_route",
            "execution_events": False,
            "type": "gru",
            "event_embed_dim": 256,
            "num_layers": 2,
            "bidirectional": False,
        },
        "policy": {"separate_stop_head": True, "shared_candidate_scorer": True},
        "labels": {
            "move": "equivalent_lookahead_waypoints",
            "stop": "terminal_phase_and_goal_condition",
            "lookahead_m": 1.5,
            "equivalent_distance_m": 0.55,
            "route_corridor_m": 0.60,
            "sample_m": 0.25,
        },
        "teacher": {
            "vocab": 30522,
            "layers": 28,
            "join": 14,
            "hidden": 2048,
            "heads": 12,
        },
        "training": {"freeze_text_backbone": True},
    }
    for group, fields in fixed.items():
        for key, value in fields.items():
            if c[group][key] != value:
                raise ValueError(f"Unsupported protocol: {group}.{key}")
    t = c["training"]
    if (
        t["freeze_map_backbone"] is not False
        or t["freeze_text_backbone"] is not True
        or (t["initialize"] is not None) != bool(t["scale_parts"])
        or (not t["scale_parts"] and t["retention_weight"] != 0)
        or (t["scale_parts"] and not 0 < t["retention_weight"])
        or not (1 <= t["rxr_start"] <= t["min_epochs"])
        or not (0 <= t["scale_parts"] < t["min_epochs"] and t["scale_batch_size"] > 0)
        or t["rxr_parts"] < 1
        or t["rxr_batch_size"] < 1
        or t["rxr_start"] + t["rxr_parts"] > t["min_epochs"]
        or not 0 < t["map_lr"] <= t["lr"]
        or not 0 < t["history_pair_weight"] <= 1
        or not 1 <= t["min_epochs"] <= t["max_epochs"]
        or t["precision"] != "bf16"
        or c["navigation"]["recovery_factor"] <= 1
        or not 0 < c["policy"]["stop_threshold"] < 1
        or not 0 < t["repeat_stop_weight"] <= 1
        or not 0 < t["correction_weight"] <= 1
        or not 0 <= t["probe_probability"] <= 1
        or not 1 <= t["correction_start"] <= t["max_epochs"]
        or not 1
        <= t["correction_ramp_epochs"]
        <= t["max_epochs"] - t["correction_start"] + 1
        or min(
            t[k]
            for k in (
                "correction_steps",
                "correction_rollouts_per_scene",
                "lr",
                "path_weight",
                "progress_weight",
                "outcome_weight",
                "patience",
                "segments_per_batch",
                "segment_steps",
            )
        )
        <= 0
    ):
        raise ValueError("Invalid directed route training protocol")
    aux = t["auxiliary"]
    if not (
        aux["max_per_text"] >= 1
        and aux["batch_size"] > 0
        and 0 < aux["envdrop_weight"] <= aux["rxr_weight"] <= 1
        and len(aux["epoch_parts"]) > 0
        and all(isinstance(v, int) and v > 0 for v in aux["epoch_parts"])
    ):
        raise ValueError("Invalid auxiliary schedule")
    return c


def expanded_config(base):
    """Continue the selected enlarged policy on the audited mixed curriculum."""
    from copy import deepcopy

    if base["training"]["scale_parts"] or base["name"] != CORE_RUN:
        raise ValueError("Expected the R2R/RxR stage")
    c = deepcopy(base)
    c["name"] += "_scale"
    c["run"] = str(Path(c["run"]).with_name(c["name"]))
    c["training"].update(
        initialize=str(Path(c["run"]) / "initial.pt"),
        rxr_start=1,
        scale_parts=6,
        lr=1.0e-5,
        retention_weight=1.0,
        correction_start=1,
        correction_ramp_epochs=1,
        min_epochs=7,
        max_epochs=10,
        patience=4,
    )
    return c


def directory(c):
    return Path(c["run"]) / "data"


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2))
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def static_source(c):
    from ..static_map.config import MEMORY

    manifest = read(Path(c["data"]["memory_root"]).parent / "export_manifest.json")
    if (
        manifest.get("memory_format") != MEMORY
        or manifest.get("memory_dim") != c["model"]["hidden_dim"]
    ):
        raise ValueError("Expected newly encoded StaticMap-512 memory")
    return {
        k: manifest[k]
        for k in ("run_id", "epoch", "checkpoint_hash", "config_hash", "memory_dim")
    }


def protocol(c):
    return dict(
        version=DATA_VERSION,
        static_source=static_source(c),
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
