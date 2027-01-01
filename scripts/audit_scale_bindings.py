"""Withhold HM3DSem during binding, then compare to its walls, surfaces and rendered IDs."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from export_scale_maps import (
    TAR,
    ObservedGround,
    annotated_scene,
    bind,
    ground_for,
    manual_items,
    observer_level,
    physical,
    regions,
    scan_walls,
    topology,
)
from scale_landmark_confidence import predict, raw
from scale_map_sources import read, save
from scale_mask_audit import collect, metrics
from scipy.spatial import cKDTree

from cognitive_vln.semantic.official_training_map import wall_clear_contacts


def audit(out, dest):
    v = out.parent
    test = v / "scale47-independent"
    cal = read(v / "scale47-reliability/model.json")
    observations = raw(test / "hypotheses", test / "observations")
    if len(observations) != 8 or set(observations) & set(cal["training"]):
        raise ValueError("Calibration/test overlap")
    scores = {
        k: dict(zip(items, predict(list(items.values()), cal))) for k, items in observations.items()
    }
    old = read(v / "scale47-reliability/predictions.json")
    for k, rows in scores.items():
        if rows.keys() != old[k].keys() or any(
            abs(p - old[k][mask]) > 1.0e-6 for mask, p in rows.items()
        ):
            raise ValueError("Changed calibration")
    labels, visible = collect(
        test / "hypotheses", test / "observations", test / "label", v / "scale47-recover/source"
    )
    cache = Path((out / "cache").read_text().strip())
    inputs = read(out / "buildings.json")
    cfg = read(v / "scale-full/config.json")
    for k in sorted(scores):
        if (out / "user-paused.json").exists():
            raise RuntimeError("Paused")
        geo = read(out / "maps/manual" / k / "geometry.json")
        graph = physical(geo, cfg)
        geom, _ = topology(geo, graph)
        regions(geom, graph, [], {})
        ground = ground_for(inputs[k]["mesh"], cfg)
        objs = read(test / "hypotheses" / (k + ".json"))["objects"]
        cameras = {c["id"]: c for c in read(test / "rgbd" / k / "cameras.json")}
        items = {
            r["mask"]: (
                {
                    "name": r["category"],
                    "position": r["position"],
                    "evidence_refs": r["evidence"],
                    "reference_y": observer_level(r, cameras),
                    "localization_quality": "approximate",
                },
                np.asarray([r["position"]]),
            )
            for r in objs
        }
        approx = scan_walls(test / "assets/train" / k / (k[6:] + ".basis.glb"))
        entities, proof, missing = bind(geom, items, ground, approx, "auto")
        # Reference semantics only enter after freezing the scan-based associations.
        vertices, truth = annotated_scene(
            cache / TAR, read(out / "semantic-offsets.json"), k, read(Path(inputs[k]["source"]))
        )
        manual, _, _ = manual_items(read(Path(inputs[k]["source"])), vertices)
        by_mask = {r["mask"]: r for r in labels if r["scene"] == k}
        if by_mask.keys() != items.keys():
            raise ValueError("Missing detector instance")
        for mask, r in by_mask.items():
            eid = "object/" + mask
            r.update(
                reliability=scores[k][mask],
                bound=eid in entities,
                links=0,
                wall_hits=0,
                wall_before_last_10cm=0,
                off_floor=0,
                assessed_links=0,
                reason=missing.get(eid, {}).get("reason"),
            )
            if eid not in entities:
                continue
            x = entities[eid]
            starts = np.array([geom["nodes"][t["node"]]["position"] for t in x["targets"]])
            end = np.asarray(proof[eid]["contacts"])[:, ::2]
            delta = starts[:, ::2] - end
            shorter = end + delta * np.minimum(
                1.0, 0.1 / np.maximum(1.0e-6, np.linalg.norm(delta, axis=1, keepdims=True))
            )
            r["links"] = len(starts)
            r["wall_hits"] = int((~wall_clear_contacts(starts, end, truth)).sum())
            r["wall_before_last_10cm"] = int((~wall_clear_contacts(starts, shorter, truth)).sum())
            if r["placed"]:
                p = vertices[str(r["visible"])]
                ref = manual[str(r["visible"])][0]
                reference = ObservedGround(ref["reference_y"]) if "reference_y" in ref else ground
                support = reference.support(p, cKDTree(p[:, ::2]), truth)
                if support is not None:
                    r["assessed_links"] = len(starts)
                    r["off_floor"] = int(
                        (
                            (starts[:, 1] < support[1] - 1.0e-8)
                            | (starts[:, 1] > support[2] + 1.0e-8)
                        ).sum()
                    )
        print(k, len(items), len(entities), flush=True)
    selections = {
        "all": labels,
        "calibrated": [r for r in labels if r["reliability"] >= 0.8],
        "multi": [r for r in labels if r["support"] >= 2],
        "calibrated_multi": [r for r in labels if r["support"] >= 2 and r["reliability"] >= 0.8],
        "multi_raw": [r for r in labels if r["support"] >= 2 and r["score"] >= 0.6],
    }
    summary = {}
    for name, rows in selections.items():
        bound = [r for r in rows if r["bound"]]
        stats = metrics(rows, visible)
        stats.update(
            bound=metrics(bound, visible),
            reasons=Counter(r["reason"] for r in rows if not r["bound"]),
        )
        for key in ("links", "wall_hits", "wall_before_last_10cm", "assessed_links", "off_floor"):
            stats[key] = sum(r[key] for r in rows)
        summary[name] = stats
        print(name, {k: v for k, v in stats.items() if isinstance(v, int)}, flush=True)
    save(dest / "scores.json", summary)
    save(dest / "bindings.json", labels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    audit(args.out, args.dest)
