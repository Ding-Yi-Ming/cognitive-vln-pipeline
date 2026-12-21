import argparse
import json
from pathlib import Path

SPLITS = ("train", "val_unseen", "val_seen")
VERSION = "MapPointPolicy-Recovery-GRU-v6"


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
            near_m=3.0,
            dropout=0.1,
            action_dim=128,
            landmarks=6,
            landmark_radius_m=4.0,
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
    r = c["training"]["recovery"]
    if (
        not 0 < r["expert_ratio"] < 1
        or any(
            type(r[k]) is not int or r[k] < 1
            for k in ("batch_size", "decisions", "decay_epochs")
        )
        or not 0 < r["stop_m"] <= c["navigation"]["success_m"]
        or not 0 < r["step_m"] <= c["candidates"]["radius_m"]
        or min(r["step_tolerance_m"], r["detour_m"]) < 0
    ):
        raise ValueError("Invalid recovery settings")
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
        version=VERSION,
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
