"""Instance surfaces and structural barriers from the offline MP3D mesh."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def wall_label(raw, group):
    name = raw.lower().split("/")[0].strip()
    return group == "wall" or name == "wall" or name.endswith(" wall")


def semantic_mesh(path):
    """Map the official face-to-instance table without copying the whole mesh."""
    path = Path(path)
    with path.open("rb") as stream:
        lines = []
        for _ in range(64):
            line = stream.readline(256).strip()
            if not line or line == b"end_header":
                break
            if not line.startswith(b"comment "):
                lines.append(line)
        offset = stream.tell()
    if (line != b"end_header" or len(lines) != 12
            or lines[:2] != [b"ply", b"format binary_little_endian 1.0"]
            or not lines[2].startswith(b"element vertex ")
            or lines[3:9] != [b"property float x", b"property float y", b"property float z",
                              b"property uchar red", b"property uchar green", b"property uchar blue"]
            or not lines[9].startswith(b"element face ")
            or lines[10:] != [b"property list uchar int vertex_indices", b"property int object_id"]):
        raise ValueError(f"Unexpected MP3D semantic mesh header in {path}")
    nv, nf = int(lines[2].split()[-1]), int(lines[9].split()[-1])
    vertex = np.dtype([("xyz", "<f4", 3), ("color", "u1", 3)])
    face = np.dtype([("n", "u1"), ("v", "<i4", 3), ("instance", "<i4")])
    start = offset + nv * vertex.itemsize
    if min(nv, nf) <= 0 or start + nf * face.itemsize != path.stat().st_size:
        raise ValueError(f"Invalid MP3D mesh size in {path}")
    vertices = np.memmap(path, mode="r", dtype=vertex, offset=offset, shape=nv)
    faces = np.memmap(path, mode="r", dtype=face, offset=start, shape=nf)
    if not np.all(faces["n"] == 3):
        raise ValueError(f"Expected triangular semantic mesh in {path}")
    return vertices, faces


def _positions(vertices, indices, path):
    if indices.min() < 0 or indices.max() >= len(vertices):
        raise ValueError(f"Invalid vertex indices in {path}")
    xyz = vertices["xyz"][indices]
    xyz[..., 1] *= -1
    if not np.isfinite(xyz).all():
        raise ValueError(f"Non-finite geometry in {path}")
    return xyz[..., [0, 2, 1]]


def instance_surfaces(path, labels):
    """Yield measured Habitat XYZ vertices belonging to each annotated object."""
    vertices, faces = semantic_mesh(path)
    selected = faces[np.isin(faces["instance"], list(labels))]
    order = np.argsort(selected["instance"], kind="stable")
    ids, starts = np.unique(selected["instance"][order], return_index=True)
    for label, first, stop in zip(ids, starts, [*starts[1:], len(order)]):
        indices = np.unique(selected["v"][order[first:stop]])
        yield int(label), _positions(vertices, indices, path)


def wall_faces(path, labels):
    """Use actual faces. A wall OBB may fill an entire doorway."""
    vertices, faces = semantic_mesh(path)
    selected = faces[np.isin(faces["instance"], list(labels))]
    if set(np.unique(selected["instance"])) != set(labels):
        raise ValueError(f"Missing wall geometry in {path}")
    return _positions(vertices, selected["v"], path)


class WallIndex:
    """Intersect a horizontal association with structural wall footprints only."""

    def __init__(self, triangles):
        self.faces = np.asarray(triangles, dtype=np.float32).reshape(-1, 3, 3)
        if len(self.faces):
            lo, hi = self.faces.min(axis=1), self.faces.max(axis=1)
            self.bottom, self.top = lo[:, 1], hi[:, 1]
            self.tree = cKDTree((lo[:, ::2] + hi[:, ::2]) * .5, leafsize=64,
                                balanced_tree=False, compact_nodes=False)
            self.radius = .5 * np.linalg.norm(hi[:, ::2] - lo[:, ::2], axis=1).max()

    @classmethod
    def from_house(cls, house):
        labels = [i for i, obj in house["objects"].items()
                  if wall_label(*house["categories"].get(obj["category"], ("", "")))]
        return cls(wall_faces(house["wall_mesh"], labels) if labels else [])

    def crosses(self, position, contact):
        """Test the open segment up to the nearest footprint, never beyond it."""
        p = np.asarray(position, dtype=float)
        start, end = p[::2], np.asarray(contact, dtype=float)
        delta = end - start
        length = np.linalg.norm(delta)
        if not len(self.faces) or length <= 1e-6:
            return False
        # A distant fallback may be on the other side of a whole building.
        # Query short pieces from the object outwards, but intersect with
        # the original segment so tile boundaries never create a gap.
        count = int(np.ceil(length))
        step = delta / count
        radius = length / count * .5 + self.radius + 1e-5
        for j in range(count):
            indices = self.tree.query_ball_point(end - (j + .5) * step, radius)
            if indices and self._intersects(np.asarray(indices, dtype=int), p, end, delta, length):
                return True
        return False

    def _intersects(self, idx, p, end, delta, length):
        start = p[::2]
        # Only walls in the robot's vertical band. A lintel above a doorway
        # or the same footprint on the floor above cannot close a passage.
        idx = idx[(self.top[idx] > p[1] + .1) & (self.bottom[idx] < p[1] + 1.5)]
        if not len(idx):
            return False
        triangles = self.faces[idx, :, ::2].astype(float)
        # Separating axes of the segment and each projected triangle. This
        # also works for perfectly vertical wall faces projected to lines.
        end = end - delta * (1e-6 / length)
        rel = triangles - start
        side = rel[..., 0] * delta[1] - rel[..., 1] * delta[0]
        # Mesh coordinates are float32, including at shared wall edges.
        overlap = (side.min(axis=1) <= length * 1e-6) & (side.max(axis=1) >= -length * 1e-6)
        along = rel @ delta
        overlap &= (along.max(axis=1) >= 0) & (along.min(axis=1) <= (end - start) @ delta)
        if not overlap.any():
            return False
        rel = rel[overlap]
        edges = np.roll(rel, -1, axis=1) - rel
        normals = np.stack([-edges[..., 1], edges[..., 0]], axis=-1)
        projected = rel @ normals.transpose(0, 2, 1)
        last = normals @ (end - start)
        tol = np.linalg.norm(normals, axis=2) * 1e-6
        separated = ((projected.max(axis=1) < np.minimum(0., last) - tol)
                     | (projected.min(axis=1) > np.maximum(0., last) + tol))
        return bool((~separated.any(axis=1)).any())
