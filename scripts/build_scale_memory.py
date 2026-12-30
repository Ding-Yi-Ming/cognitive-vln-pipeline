"""Prepare training maps independently of the accepted navigation trajectories."""

import argparse
from pathlib import Path

from cognitive_vln.map_policy.config import directory, read
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.scale_memory import descriptors, make_map
from cognitive_vln.map_policy.scale_navigation import ROOMS
from cognitive_vln.static_map.common import load, save
from cognitive_vln.static_map.text import encode


def vocabulary(c, device="cuda"):
    import torch

    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.065)
    root = Path(c["run"]) / "source"
    scenes = read(root / "index.json")["scenes"]
    names = sorted(
        {
            tag.strip().lower()
            for s in scenes
            for tag, _ in read(root / s / "map.json")["labels"].values()
            if tag.strip()
        }
    )
    texts = descriptors(names, sorted(ROOMS))
    table, meta = encode("neobert", texts, Path(c["data"]["text_root"]).parent, device)
    save(
        directory(c) / "scale/text.pt",
        {"texts": texts, "vectors": table, "metadata": meta},
    )
    print(len(texts), table.shape, meta["padding_test_cosine"])


def prepare(c, pilot, geometry=False):
    root = directory(c) / "scale"
    meta = read(root / ("extra.json" if geometry else "pilot.json" if pilot else "replay.json"))
    cache = load(root / "text.pt")
    vectors = dict(zip(cache["texts"], cache["vectors"], strict=True))
    schema = load(Path(c["data"]["memory_root"]).parent / "encoder_only.pt")["schema"]
    for rec in meta["scenes"]:
        if not rec.get("routes"):
            continue
        s = rec["scene"]
        g = GeometryGraph.load(c, s)
        layout = read(root / s / "layout.json")
        if geometry and (layout["objects"] or layout["votes"] or layout["anchors"]):
            raise ValueError("Unexpected semantics in geometry-only data")
        data = make_map(s, g, layout, schema, vectors, None if geometry else c["model"]["route_centers"])
        save(root / s / "map.pt", data)
        print(
            s,
            len(data["ids"]),
            len(data["memory"].get("centers", ())),
            len(data["memory"]["regions"]),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("stage", choices=["vocabulary", "prepare", "pilot", "geometry"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = parser.parse_args()
    c = read(a.config)
    if a.stage == "vocabulary":
        vocabulary(c, a.device)
    else:
        prepare(c, a.stage == "pilot", a.stage == "geometry")
