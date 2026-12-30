"""Blind audit of provisional anchors against held-out HM3DSem surface annotations."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from cognitive_vln.habitat import camera_points
from prepare_hm3dsem_geometry import vertices
from scale_provisional_objects import canonical


def scene_index(archive, key, ref):
    stem = f"{key}/{key[6:]}.semantic."
    with archive.extractfile(stem+"txt") as f:
        lines = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
        if next(lines) != ["HM3D Semantic Annotations"]:
            raise ValueError("Missing semantic header")
        labels = {int(i): (color, text, int(r)) for i, color, text, r in lines}
    if {str(i): [tag, r] for i, (_, tag, r) in labels.items()} != ref["labels"]:
        raise ValueError("Official table disagrees with annotation")
    counts = Counter(rgb for rgb, _, _ in labels.values())
    palette = {int(c, 16): i for i, (c, _, _) in labels.items()
               if len(c) == 6 and int(c, 16) != 0 and counts[c] == 1}
    grid = np.full(2**24, -1, dtype=np.int32)
    grid[list(palette)] = list(palette.values())
    item = archive.getmember(stem+"glb")
    points, ids = [], []
    with archive.extractfile(item) as f:
        for xyz, rgb in vertices(f, item.size):
            points.append(np.stack((xyz[:, 0], xyz[:, 2], -xyz[:, 1]), axis=1))
            ids.append(grid[rgb])
    return cKDTree(np.vstack(points)), np.concatenate(ids)


def nearest(tree, ids, xyz):
    d, i = tree.query(xyz)
    return np.where(d <= .15, ids[i], -1), d


def visible_instances(tree, ids, images):
    # Use an independent, evenly spaced grid of rays, without detector masks.
    supported, pixels, near = set(), 0, 0
    for camera in json.loads((images/"cameras.json").read_text()):
        depth = np.asarray(Image.open(images/(camera["id"]+".png")), dtype=float)/1000.
        v, u = np.mgrid[4:depth.shape[0]:8, 4:depth.shape[1]:8]
        dist = depth[v, u]
        ok = (dist > .15) & (dist < 6.)
        pts = camera_points(u[ok], v[ok], dist[ok], camera)
        labels, d = nearest(tree, ids, pts)
        pixels += len(labels)
        near += int((d <= .15).sum())
        supported.update(int(k) for k, n in Counter(labels).items() if k >= 0 and n >= 8)
    return supported, pixels, near


def evaluate(objects, ref, images, tree, ids):
    names = {int(i): (tag, region) for i, (tag, region) in ref["labels"].items()}
    visible, pixels, near = visible_instances(tree, ids, images)
    eligible = {k for k in visible if canonical(names[k][0]) is not None}
    rows = []
    for o in objects:
        label, distance = nearest(tree, ids, o["position"])
        oid = int(label)
        tag, region = names.get(oid, (None, None))
        room = ref["rooms"].get(str(region))
        p = o["room"] or {}
        footprint = ref["boxes"].get(str(oid))
        rows.append(dict(name=o["category"], score=o["score"], sites=len(o["sites"]), view=o["evidence"][0],
                         official=tag, oid=oid, visible=oid in eligible, distance=float(distance),
                         center=float(np.linalg.norm(np.subtract(o["position"], footprint[:3]))) if footprint else None,
                         match=bool(tag and o["category"] == canonical(tag)),
                         predicted_room=p.get("name"), margin=p.get("margin"), room=room))
    return dict(pixels=pixels, near=near, visible=len(visible), eligible=len(eligible), rows=rows)


def summary(scenes, select):
    rows = [row for scene in scenes.values() for row in scene["rows"] if select(row)]
    good = [r for r in rows if r["match"]]
    unique = {(k, r["oid"]) for k, scene in scenes.items() for r in scene["rows"] if select(r) and r["match"]}
    covered = {(k, r["oid"]) for k, scene in scenes.items() for r in scene["rows"]
               if select(r) and r["match"] and r["visible"]}
    rooms = [r for r in good if r["room"] and r["predicted_room"]]
    offsets = [r["center"] for r in good if r["center"] is not None]
    return dict(proposed=len(rows), aligned=sum(r["distance"] <= .15 for r in rows),
                matched=len(good), unique=len(unique), visible_covered=len(covered),
                room_assessed=len(rooms), room_correct=sum(r["predicted_room"] == r["room"] for r in rooms),
                median_offset=float(np.median(offsets)) if offsets else None,
                categories={tag: [sum(r["name"] == tag for r in good), sum(r["name"] == tag for r in rows)]
                            for tag in sorted({r["name"] for r in rows})})


def audit(hypotheses, images, reference, semantic, out):
    scenes = {}
    training = set(json.loads((hypotheses/"room-model.json").read_text())["buildings"])
    with tarfile.open(semantic, "r:") as archive:
        for p in sorted(hypotheses.glob("0*.json")):
            if (out/"user-paused.json").exists():
                raise RuntimeError("Paused")
            key = p.stem
            if key in training:
                raise ValueError("Audit scene affected room model")
            label = reference/key/"map.json"
            if not label.is_file():
                continue
            ref = json.loads(label.read_text())
            objects = json.loads(p.read_text())["objects"]
            tree, ids = scene_index(archive, key, ref)
            scenes[key] = evaluate(objects, ref, images/key, tree, ids)
            del tree, ids
            print(key, scenes[key]["near"], scenes[key]["pixels"], scenes[key]["eligible"], flush=True)
    if not scenes:
        raise ValueError("No reference scenes")
    result = {k: sum(r[k] for r in scenes.values()) for k in ("pixels","near","visible","eligible")}
    for name, select in (("all", lambda r: True), ("high", lambda r: r["score"] >= .60),
                         ("multi", lambda r: r["sites"] >= 2)):
        result[name] = summary(scenes, select)
        print(name, {k: v for k, v in result[name].items() if k != "categories"}, flush=True)
    (out/"metrics.json").write_text(json.dumps(result, indent=2))
    (out/"checks.json").write_text(json.dumps(scenes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("hypotheses", "images", "reference", "semantic", "out"):
        parser.add_argument(field, type=Path)
    audit(**vars(parser.parse_args()))
