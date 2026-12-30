"""Restore the HM3DSem training intersection without treating missing labels as truth."""
import argparse
import csv
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import numpy as np

from index_scale_routes import index
from prepare_hm3dsem_geometry import bounds, official, vertices
from scale_view_sample import viewpoints


def read_instances(data, key, reference):
    stem = f"{key}/{key[6:]}.semantic."
    with data.extractfile(stem+"txt") as f:
        reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
        if next(reader) != ["HM3D Semantic Annotations"]:
            raise ValueError("Unknown label format")
        labels = {}
        for i, color, category, region in reader:
            if int(i) in labels:
                raise ValueError("Duplicate semantic instance")
            labels[int(i)] = int(color, 16) if len(color) == 6 else 0, category, int(region)
        if {i: val[1:] for i, val in labels.items()} != reference:
            raise ValueError("Semantic ID disagreement")
    item = data.getmember(stem+"glb")
    with data.extractfile(item) as f:
        boxes, counts = bounds(vertices(f, item.size), labels)
    return boxes, counts


def restore(config, original, annotations, meshes, reference, routes, out):
    config = json.loads(config.read_text())
    config["run"] = str(out.resolve())
    (out/"config.json").write_text(json.dumps(config, indent=2))
    instances = official(reference)
    previous = json.loads((original/"index.json").read_text())["scenes"]
    if not previous.keys() <= instances.keys():
        raise ValueError("Previous release is not from this set of training buildings")
    missing = sorted(instances.keys() - previous.keys())
    recovered = {}
    with tarfile.open(annotations, "r:") as sem, ZipFile(routes) as archive:
        for key in missing:
            if (out/"user-paused.json").exists():
                raise RuntimeError("Paused")
            if not (meshes/key/(key[6:]+".basis.navmesh")).is_file():
                raise ValueError(f"Surface unavailable for {key}")
            boxes, meta = read_instances(sem, key, instances[key])
            rows = json.loads(archive.read(f"r2r_preprocess_data/connectivity/{key}_connectivity.json"))
            xyz = viewpoints(rows, len(rows))
            floors = np.asarray([b for i, b in boxes.items() if instances[key][i][0] == "floor"])
            if not len(floors):
                raise ValueError(f"No annotated floor in {key}")
            delta = np.abs(xyz[:, None, :]-floors[None, :, :3])-floors[None, :, 3:]/2
            hit = (delta <= [.25, .35, .25]).all(2).any(1)
            recovered[key] = dict(boxes=boxes, instances=len(instances[key]), points=len(xyz),
                                  floor_hits=int(hit.sum()), **meta)
            print(key, len(xyz), hit.sum(), len(boxes), flush=True)
    metadata = out/"bounds.json"
    metadata.write_text(json.dumps(dict(scenes=recovered), allow_nan=False))
    source = out/"source"
    source.mkdir(exist_ok=True)
    (out/"data/scale").mkdir(parents=True, exist_ok=True)
    index(config, source, routes, reference, metadata, meshes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "original", "annotations", "meshes", "reference", "routes", "out"):
        parser.add_argument(name, type=Path)
    restore(**vars(parser.parse_args()))
