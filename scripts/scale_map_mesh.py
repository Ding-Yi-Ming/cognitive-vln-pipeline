"""HM3D triangle and instance evidence. The scan-only wall mask is approximate."""

import csv
import io
import json
import struct
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from prepare_hm3dsem_geometry import RGB
from scipy.ndimage import maximum_filter, maximum_filter1d, uniform_filter1d

from cognitive_vln.semantic.official_training_map import background_surface
from cognitive_vln.semantic.official_walls import WallIndex


def semantic_index(archive, scenes):
    """Locate the HM3DSem train meshes without extracting an archive."""
    expected = {f"{k}/{k[6:]}.semantic.{ext}" for k in scenes for ext in ("txt", "glb")}
    index = {}
    with tarfile.open(archive, "r:") as tf:
        for item in tf:
            if item.isfile() and item.name.endswith((".semantic.txt", ".semantic.glb")):
                if item.name in index:
                    raise ValueError("Duplicate semantic asset")
                index[item.name] = [item.offset_data, item.size]
    if set(index) != expected:
        raise ValueError("Semantic archive and train split disagree")
    return index


def triangles(f, length, semantic):
    magic, version, size, n, kind = struct.unpack("<5I", f.read(20))
    if (magic, version, size, kind) != (
        0x46546C67,
        2,
        length,
        0x4E4F534A,
    ) or not 0 < n < length - 28:
        raise ValueError("Invalid training mesh")
    doc = json.loads(f.read(n))
    size, kind = struct.unpack("<2I", f.read(8))
    if (size, kind) != (length - n - 28, 0x004E4942):
        raise ValueError("Invalid GLB buffer")
    if sorted(row["mesh"] for row in doc["nodes"] if "mesh" in row) != list(
        range(len(doc["meshes"]))
    ) or any(
        "children" in row or ("mesh" in row and row.keys() - {"mesh", "name"})
        for row in doc["nodes"]
    ):
        raise ValueError("Unhandled mesh transforms")
    data = memoryview(f.read(size))
    if len(data) != size:
        raise ValueError("Short read")

    def get(i, name, width, types):
        attr = doc["accessors"][i]
        view = doc["bufferViews"][attr["bufferView"]]
        dtype = np.dtype(types[attr["componentType"]])
        stride = width * dtype.itemsize
        offset = attr.get("byteOffset", 0)
        if (
            attr["type"] != name
            or view["buffer"] != 0
            or "sparse" in attr
            or view.get("byteStride", stride) != stride
            or offset + attr["count"] * stride > view["byteLength"]
        ):
            raise ValueError("Unsupported mesh attribute")
        return np.frombuffer(
            data, dtype, attr["count"] * width, view.get("byteOffset", 0) + offset
        ).reshape(-1, width)

    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            if p.get("mode", 4) != 4:
                raise ValueError("Not triangles")
            a = p["attributes"]
            points = get(a["POSITION"], "VEC3", 3, {5126: "<f4"})
            xyz = points[:, [0, 2, 1]].copy()
            xyz[:, 2] *= -1
            faces = get(p["indices"], "SCALAR", 1, {5123: "<u2", 5125: "<u4"}).reshape(-1, 3)
            if faces.max(initial=0) >= len(xyz) or not np.isfinite(xyz).all():
                raise ValueError("Invalid triangle")
            colors = None
            if semantic:
                rgba = get(a["COLOR_0"], "VEC4", 4, {5123: "<u2"})
                if len(rgba) != len(xyz):
                    raise ValueError("Missing instance IDs")
                colors = RGB[rgba[:, :3]] @ np.array([65536, 256, 1], dtype=np.int32)
            yield xyz, faces, colors


def annotated_scene(tar, offsets, key, source):
    name = f"{key}/{key[6:]}.semantic."
    with Path(tar).open("rb") as f:
        at, n = offsets[name + "txt"]
        f.seek(at)
        rows = csv.reader(io.StringIO(f.read(n).decode("utf-8-sig")))
        if next(rows) != ["HM3D Semantic Annotations"]:
            raise ValueError("Unexpected annotation format")
        labels = {}
        for i, rgb, tag, room in rows:
            if i in labels or source["labels"][i] != [tag, int(room)]:
                raise ValueError(f"{key}: changed category or room")
            labels[i] = int(rgb, 16) if len(rgb) == 6 else 0
        if labels.keys() != source["labels"].keys():
            raise ValueError("Lost annotated instances")
        counts = Counter(labels.values())
        ids = {code: i for i, code in labels.items() if code and counts[code] == 1}
        wall = [
            code
            for code, i in ids.items()
            if background_surface(source["labels"][i][0], "") == "wall"
        ]
        wall_rgb = np.array(wall, dtype=np.int32)
        at, n = offsets[name + "glb"]
        f.seek(at)
        vertices, codes, faces = [], [], []
        for xyz, idx, color in triangles(f, n, True):
            vertices.append(xyz)
            codes.append(color)
            # Use majority semantic class at mixed triangle boundaries.
            iswall = np.isin(color, wall_rgb)
            mask = iswall[idx].sum(1) >= 2
            if mask.any():
                faces.append(xyz[idx[mask]])
    points = np.concatenate(vertices)
    rgb = np.concatenate(codes)
    order = np.argsort(rgb)
    colors, starts = np.unique(rgb[order], return_index=True)
    surfaces = {}
    for code, lo, hi in zip(colors, starts, [*starts[1:], len(order)]):
        if code not in ids:
            continue
        i = ids[code]
        p = points[order[lo:hi]]
        lower, upper = p.min(0), p.max(0)
        if not np.allclose(
            np.r_[(upper + lower) / 2, upper - lower], source["boxes"][i], atol=1.0e-5, rtol=0
        ):
            raise ValueError(f"{key}/{i}: changed frame, color or instance bounds")
        surfaces[i] = p
    if surfaces.keys() != source["boxes"].keys():
        raise ValueError(f"{key}: missing instance vertices")
    return surfaces, WallIndex(np.concatenate(faces) if faces else [])


def vertical_barriers(vertical):
    """Select scan triangles belonging to tall, near-vertical surface patches.

    A local 12 cm XZ grid allows small wall irregularities. Look for sustained
    support in at least 8 of 10 consecutive 20 cm height bins. Return the real
    faces, never solid boxes over a doorway, and never use the floor as a wall.
    """
    if not len(vertical):
        return np.empty((0, 3, 3), dtype=np.float32)
    centers = vertical.mean(1)
    ijk = np.floor((centers - centers.min(0)) / [0.12, 0.2, 0.12]).astype(np.int32)
    shape = ijk.max(0) + 1
    if np.prod(shape, dtype=float) > 50_000_000:
        raise ValueError("Implausible building volume")
    grid = np.zeros(shape, dtype=np.uint8)
    grid[tuple(ijk.T)] = 1
    local = maximum_filter(grid, size=(3, 1, 3), mode="constant")
    full = uniform_filter1d(local, 10, axis=1, mode="constant", output=np.float32) >= 0.799
    supported = maximum_filter1d(full, 11, axis=1, mode="constant")
    return vertical[supported[tuple(ijk.T)]]


def scan_walls(path):
    pieces = []
    with path.open("rb") as f:
        for xyz, idx, _ in triangles(f, path.stat().st_size, False):
            t = xyz[idx]
            normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            area = np.linalg.norm(normal, axis=1)
            keep = (area > 1.0e-8) & (np.abs(normal[:, 1]) < 0.40 * area)
            if keep.any():
                pieces.append(t[keep])
    if not pieces:
        raise ValueError("No wall evidence")
    return WallIndex(vertical_barriers(np.concatenate(pieces)))
