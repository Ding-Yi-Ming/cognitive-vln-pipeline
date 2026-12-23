"""Versioned single-run contract independent of the H3 experiments."""

from pathlib import Path
import math
from .common import read
import json
from uuid import NAMESPACE_URL, uuid5


def identity(value):
    """Stable identity for structured protocols / normalized strings, never file checksums."""
    return str(
        uuid5(
            NAMESPACE_URL,
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            ),
        )
    )


VERSION = "StaticMap-512-Nav2"
INDEX = "static-map-index-v1"
MEMORY = "static-map-indexed-memory-512-v3"
TARGETS = "static-map-indexed-targets-v3"
ARCH = dict(
    name="static_map_indexed",
    hidden_dim=512,
    memory_dim=512,
    heads=8,
    edge_dim=256,
    ffn_dim=2048,
    dropout=0.1,
    local_layers=4,
    region_layers=4,
    local_refine_layers=1,
    region_content=dict(
        pool="learned_spatial_regression",
        ridge=0.003,
        prototypes_per_class=4,
        decision_layers=1,
        object_sum_branch=True,
        target_scope="direct_recorded_members",
    ),
    region_topology=dict(
        separate_from_content=True, walk_steps=8, walk_width=96, walk_layers=2
    ),
    region_feedback=dict(mode="gated_residual"),
)
DEFAULT = dict(
    config_version=VERSION,
    index_contract_version=INDEX,
    target_protocol=TARGETS,
    architecture=ARCH,
    training=dict(
        seed=173,
        epochs=24,
        learning_rate=0.00035,
        transfer_lr=0.000006,
        branch_weight=0.12,
        spatial_lr=0.0025,
        pair_lr=0.0001,
        weight_decay=0.0001,
        warmup_fraction=0.05,
        clip_norm=1.0,
        precision="bf16",
        train_text_encoder=False,
        clean_weight=1.0,
        masked_weight=0.0,
        pair_budget=1024,
        region_pair_budget=256,
        optimizer="AdamW",
        schedule="linear_warmup_cosine",
        text_model="neobert",
    ),
    loss_weights=dict(
        category=1.0,
        semantic=2.0,
        numeric=1.0,
        validity=0.1,
        attributes=0.25,
        kind=0.1,
        edge_type=0.1,
        relative=1.0,
        link=1.0,
        region_presence=1.0,
        region_count=0.25,
        region_facts=0.5,
        region_pair=0.25,
        object_approach=0.1,
    ),
    evaluation=dict(
        protocol="static_map_indexed_clean_v3",
        score_dtype="float32",
        export_predictions=True,
    ),
    selection=dict(
        protocol="clean_preservation_v1",
        primary="validation_clean_loss",
        direction="minimize",
    ),
    export=dict(memory_format=MEMORY, dtype="float32", include_exact_geometry=True),
)


def validate(cfg):
    identity(cfg)
    for group in DEFAULT:
        value = cfg[group]
        if isinstance(value, dict) and value.keys() != DEFAULT[group].keys():
            raise ValueError(group)
        if (
            group not in ("architecture", "training", "loss_weights")
            and value != DEFAULT[group]
        ):
            raise ValueError(group)
    if cfg.keys() != DEFAULT.keys():
        raise ValueError("invalid fields")
    a, t = cfg["architecture"], cfg["training"]
    if a != ARCH:
        raise ValueError("architecture")
    for key in (
        "clean_weight",
        "masked_weight",
        "optimizer",
        "schedule",
        "text_model",
        "train_text_encoder",
    ):
        if t[key] != DEFAULT["training"][key]:
            raise ValueError(key)
    for x in (
        a["hidden_dim"],
        a["memory_dim"],
        t["epochs"],
        t["pair_budget"],
        t["region_pair_budget"],
    ):
        if type(x) is not int or x < 1:
            raise ValueError("positive integer required")
    if (
        t["precision"] not in ("fp32", "bf16")
        or not 0 < t["warmup_fraction"] < 1
        or min(t["clip_norm"], t["learning_rate"]) <= 0
        or min(t["transfer_lr"], t["spatial_lr"], t["pair_lr"]) <= 0
        or t["branch_weight"] < 0
        or t["weight_decay"] < 0
        or any(w < 0 or not math.isfinite(w) for w in cfg["loss_weights"].values())
    ):
        raise ValueError("training")
    return cfg


def read_config(path):
    return validate(read(Path(path)))
