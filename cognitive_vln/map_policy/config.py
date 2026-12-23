import argparse
import json
from pathlib import Path

SPLITS = ("train", "val_unseen", "val_seen")
VERSION = "MapPointPolicy-Joint-GRU-v24"
DATA_VERSION = "MapPointPolicy-Joint-GRU-v19"


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/map_point_policy_large_gru.yaml")
    return p


def config(path):
    import yaml

    c = yaml.safe_load(Path(path).read_text())
    fixed = {
        "model": dict(
            hidden_dim=512,
            language_layers=1,
            language_ffn_dim=2048,
            interaction_rounds=3,
            ffn_dim=2048,
            output_ffn_dim=1024,
            attention_heads=8,
            text_dim=768,
            dropout=0.1,
            action_dim=128,
            route_centers=192,
        ),
        "navigation": dict(
            transition="ideal_graph_shortest_path",
            use_rgb=False,
            use_low_level_executor=False,
            success_m=3.0,
        ),
        "candidates": dict(
            mode="bounded_directed_paths",
            top_k=None,
            radius_m=3.0,
            min_move_m=0.30,
            allow_revisit=True,
        ),
        "history": dict(
            mode="high_level_route",
            execution_events=False,
            type="gru",
            event_embed_dim=256,
            num_layers=2,
            bidirectional=False,
        ),
        "policy": dict(separate_stop_head=True, shared_candidate_scorer=True),
        "labels": dict(
            move="equivalent_lookahead_waypoints",
            stop="terminal_phase_and_goal_condition",
            lookahead_m=1.5,
            equivalent_distance_m=0.55,
            route_corridor_m=0.60,
            sample_m=0.25,
        ),
        "training": dict(freeze_map_backbone=True, freeze_text_backbone=True),
    }
    for group, fields in fixed.items():
        for key, value in fields.items():
            if c[group][key] != value:
                raise ValueError(f"Unsupported protocol: {group}.{key}")
    m = c["model"]
    if m["hidden_dim"] % m["attention_heads"] or m["chunk"] < 1:
        raise ValueError("Invalid attention sizes")
    if c["navigation"]["recovery_factor"] <= 1:
        raise ValueError("Invalid rollout settings")
    if (
        min(
            c["training"][k]
            for k in ("waypoint_weight", "traversal_weight", "start_goal_weight")
        )
        <= 0
    ):
        raise ValueError("Invalid waypoint supervision weights")
    t = c["training"]
    if not (
        0 < t["repeat_stop_weight"] <= 1
        and 0 < t["backbone_lr"] <= t["lr"]
        and 0 < t["correction_weight"] <= 1
        and 0 < t["feature_dropout"] < 1
        and 0 < t["move_smoothing"] < 0.5
        and 0 < t["probe_probability"] < 1
        and t["correction_stop_weight"] >= 1
        and t["route_prior_weight"] > 0
        and t["first_move_weight"] > 0
        and 1 <= t["correction_start"] <= t["max_epochs"]
        and min(
            t["correction_interval"],
            t["correction_steps"],
            t["correction_rollouts_per_scene"],
        )
        >= 1
    ):
        raise ValueError("Invalid joint training schedule")
    online = t["online"]
    if not (
        online["group_size"] >= 2
        and 0 < online["clip"] < 1
        and online["kl"] > 0
        and 0 < online["lr"] <= online["landmark_lr"]
        and all(online[k] > 0 for k in ("stop_weight", "score_weight", "rank_weight"))
        and online["temperature"] >= 1
        and all(
            type(online[k]) is int and online[k] > 0
            for k in (
                "group_size",
                "updates",
                "instructions_per_scene",
                "batch_size",
                "max_decisions",
            )
        )
    ):
        raise ValueError("Invalid online training settings")
    aux = t["auxiliary"]
    if not (
        0 < t["lr"] <= t["landmark_lr"]
        and t["proposal_weight"] > 0
        and t["proposal_sigma"] > 0
        and t["landmark_weight"] > 0
        and t["alignment_weight"] > 0
        and t["distillation_weight"] > 0
        and 0 < t["teacher_momentum"] < 1
        and aux["max_per_text"] >= 1
        and aux["batch_size"] > 0
        and 0 < aux["envdrop_weight"] <= aux["rxr_weight"] <= 1
        and 0
        < len(aux["epoch_parts"])
        < t["min_epochs_before_early_stop"]
        <= t["max_epochs"]
        and all(isinstance(v, int) and v > 0 for v in aux["epoch_parts"])
    ):
        raise ValueError("Invalid auxiliary schedule")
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
