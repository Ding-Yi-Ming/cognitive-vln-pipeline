"""Audit HM3DSem v0.2 against the official region tables and read instance bounds.

Only structured labels and vertex buffers are read. No unpacking, texture
decoding, Blender execution or assumptions about navmesh region numbering.
"""

import argparse
import csv
import io
import json
import struct
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def srgb_lut():
    f = np.arange(65536, dtype=np.float64) / 65535
    return np.rint(
        255 * np.where(f <= 0.0031308, 12.92 * f, 1.055 * f ** (1 / 2.4) - 0.055)
    ).astype(np.int32)


RGB = srgb_lut()


def vertices(f, length):
    header = struct.unpack("<5I", f.read(20))
    magic, ver, size, n, chunk = header
    if (magic, ver, size, chunk) != (
        0x46546C67,
        2,
        length,
        0x4E4F534A,
    ) or not 0 < n <= length - 28:
        raise ValueError("Invalid glTF header")
    doc = json.loads(f.read(n))
    size, kind = struct.unpack("<2I", f.read(8))
    if kind != 0x004E4942 or size != length - n - 28:
        raise ValueError("Unexpected GLB data")
    meshes = [x for x in doc["nodes"] if "mesh" in x]
    if (
        any(x.keys() - {"name", "mesh"} for x in meshes)
        or sorted(x["mesh"] for x in meshes) != list(range(len(doc["meshes"])))
        or any("children" in x for x in doc["nodes"])
    ):
        raise ValueError("Unexpected HM3DSem transform")
    data = memoryview(f.read(size))
    if len(data) != size:
        raise ValueError("Truncated GLB")

    def get(i, dtype, width, component):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        if (
            a["type"] != f"VEC{width}"
            or a["componentType"] != component
            or a.get("normalized", False) != (width == 4)
            or v["buffer"] != 0
            or "sparse" in a
            or "byteStride" in v
            or a.get("byteOffset", 0) != 0
            or v["byteLength"] != a["count"] * width * np.dtype(dtype).itemsize
        ):
            raise ValueError("Invalid semantic vertex layout")
        return np.frombuffer(
            data, dtype, a["count"] * width, v.get("byteOffset", 0)
        ).reshape(-1, width)

    for m in doc["meshes"]:
        for p in m["primitives"]:
            a = p["attributes"]
            xyz = get(a["POSITION"], "<f4", 3, 5126)
            color = get(a["COLOR_0"], "<u2", 4, 5123)
            if len(color) != len(xyz) or not np.isfinite(xyz).all():
                raise ValueError("Invalid semantic vertex")
            yield xyz, RGB[color[:, :3]] @ np.array([65536, 256, 1], dtype=np.int32)


def bounds(chunks, labels):
    colors = Counter(c for c, _, _ in labels.values())
    unique = {rgb: i for i, (rgb, _, _) in labels.items() if rgb and colors[rgb] == 1}
    palette = np.array(sorted(unique), dtype=np.int32)
    codes = np.append(palette, 1 << 24)
    n = len(codes)
    low = np.full((n, 3), np.inf, dtype=np.float32)
    high = -low.copy()
    counts = np.zeros(n, dtype=np.int64)
    for xyz, rgb in chunks:
        group = np.searchsorted(codes, rgb)
        group[codes[group] != rgb] = n - 1
        counts += np.bincount(group, minlength=n)
        for j in range(3):
            np.minimum.at(low[:, j], group, xyz[:, j])
            np.maximum.at(high[:, j], group, xyz[:, j])
    # The HM3DSem stage is Z up. Habitat coordinates are right handed and Y up.
    center = (low[:-1][counts[:-1] > 0] + high[:-1][counts[:-1] > 0]) / 2
    delta = high[:-1][counts[:-1] > 0] - low[:-1][counts[:-1] > 0]
    box = np.column_stack(
        (
            center[:, 0],
            center[:, 2],
            -center[:, 1],
            delta[:, 0],
            delta[:, 2],
            delta[:, 1],
        )
    )
    boxes = {unique[int(c)]: b.tolist() for c, b in zip(palette[counts[:-1] > 0], box)}
    ambiguous = len(labels) - len(unique)
    return boxes, {
        "ambiguous": ambiguous,
        "missing": len(unique) - len(boxes),
        "vertices": int(counts.sum()),
        "localized": len(boxes),
    }


def official(root):
    with (root / "metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        split = {r["scene"]: r["split"] for r in csv.DictReader(f)}
    result = defaultdict(dict)
    with (
        ZipFile(root / "statistics" / "HM3DSem-v0.2.zip") as z,
        z.open("Per_Scene_Region_Neighborhoods.csv") as f,
    ):
        for r in csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            if not r or split.get(r[0]) != "train":
                continue
            for item in r[4].split(":"):
                tag, _, i = item.rpartition("_")
                if int(i) in result[r[0]]:
                    raise ValueError("Duplicate official instance")
                result[r[0]][int(i)] = (tag, int(r[1]))
    return result


def align(scene, boxes, labels, graphs):
    floors = [b for i, b in boxes.items() if labels[i][1] == "floor"]
    if not floors:
        return [0, 0]
    b = np.asarray(floors)
    p = np.load(graphs / (scene + ".npz"), allow_pickle=False)["xyz"]
    delta = np.abs(p[:, None, :] - b[None, :, :3]) - b[None, :, 3:] / 2
    hit = (delta <= [0.25, 0.35, 0.25]).all(2).any(1)
    return [int(hit.sum()), len(p)]


def extract(source, root, graphs, output):
    ref = official(root)
    with tarfile.open(source / "hm3d-train-semantic-configs-v0.2.tar", "r:") as t:
        config = json.load(
            t.extractfile("hm3d_annotated_train_basis.scene_dataset_config.json")
        )
        names = [x.split("/")[0] for x in config["stages"]["paths"][".glb"]]
    if len(names) != 145 or set(names) != ref.keys():
        raise ValueError("Training scene list mismatch")
    scale = set(json.loads((graphs / "manifest.json").read_text())["scenes"])
    result = {}
    totals = Counter()
    with tarfile.open(source / "hm3d-train-semantic-annots-v0.2.tar", "r:") as t:
        files = [m.name for m in t if not m.isdir()]
        expected = {
            f"{s}/{s.split('-')[1]}.semantic.{suffix}"
            for s in names
            for suffix in ("txt", "glb")
        }
        if (
            set(files) != expected
            or len(files) != len(expected)
            or any(not m.isfile() and not m.isdir() for m in t)
        ):
            raise ValueError("Mismatched HM3DSem file pairs")
        for scene in sorted(names):
            stem = f"{scene}/{scene.split('-')[1]}.semantic."
            rows = csv.reader(
                io.TextIOWrapper(t.extractfile(stem + "txt"), encoding="utf-8-sig")
            )
            if next(rows) != ["HM3D Semantic Annotations"]:
                raise ValueError("Missing semantic annotations")
            labels = {}
            for i, color, tag, room in rows:
                if int(i) in labels:
                    raise ValueError("Invalid semantic record")
                # Some releases contain an incomplete RGB field. Keep the
                # official semantic record, never guess the missing color.
                rgb = int(color, 16) if len(color) == 6 else 0
                labels[int(i)] = (rgb, tag, int(room))
            if {i: (tag, r) for i, (_, tag, r) in labels.items()} != ref[scene]:
                raise ValueError(f"Official instance mismatch in {scene}")
            m = t.getmember(stem + "glb")
            with t.extractfile(m) as f:
                boxes, stats = bounds(vertices(f, m.size), labels)
            stats.update(
                instances=len(labels), regions=len({v[2] for v in labels.values()})
            )
            totals.update(stats)
            if scene in scale:
                hit, n = align(scene, boxes, labels, graphs)
                result[scene] = dict(boxes=boxes, floor_hits=hit, points=n, **stats)
            print(scene, stats, flush=True)
    summary = dict(scenes=len(ref), matched=len(result), **totals)
    print(summary, flush=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps({"summary": summary, "scenes": result}, allow_nan=False))
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "official", "graphs", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    a = parser.parse_args()
    extract(a.source, a.official, a.graphs, a.out)
