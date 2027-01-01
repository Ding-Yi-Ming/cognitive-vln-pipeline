"""Accelerate the same horizontal, open-segment test used by WallIndex."""
import numpy as np
from numba import njit


@njit(cache=True)
def _intersects(tri, x, z, dx, dz, length):
    # Separating axes of the horizontal segment and a projected wall face.
    eps = 1e-6
    min_side = min_along = np.inf
    max_side = max_along = -np.inf
    end = 1. - eps / length
    for i in range(3):
        a, b = tri[i, 0] - x, tri[i, 2] - z
        side, along = a*dz - b*dx, a*dx + b*dz
        min_side, max_side = min(min_side, side), max(max_side, side)
        min_along, max_along = min(min_along, along), max(max_along, along)
    if (min_side > length*eps or max_side < -length*eps or max_along < 0.
            or min_along > (dx*dx + dz*dz)*end):
        return False
    for i in range(3):
        a, b = tri[i, 0] - x, tri[i, 2] - z
        nx = b - (tri[(i+1)%3, 2] - z)
        nz = (tri[(i+1)%3, 0] - x) - a
        c = a*nx + b*nz
        d = (tri[i-1, 0]-x)*nx + (tri[i-1, 2]-z)*nz
        tol = np.sqrt(nx*nx+nz*nz)*eps
        stop = nx*(dx*end) + nz*(dz*end)
        if max(c, d) < min(0., stop)-tol or min(c, d) > max(0., stop)+tol:
            return False
    return True


@njit(cache=True)
def _clear(origins, contacts, boxes, spans, faces, indices, bottom, top):
    # A bounding box rejected here skips the entire contiguous subtree.
    clear = np.ones(len(contacts), dtype=np.bool_)
    for j, (cx, cz) in enumerate(contacts):
        x, y, z = origins[0 if len(origins) == 1 else j]
        dx, dz = cx-x, cz-z
        length = np.sqrt(dx*dx+dz*dz)
        if length <= 1e-6:
            continue
        lo_x, hi_x = min(x, cx)-1e-6, max(x, cx)+1e-6
        lo_z, hi_z = min(z, cz)-1e-6, max(z, cz)+1e-6
        i = 0
        while i < len(boxes):
            ax, ay, az, bx, by, bz = boxes[i]
            skip, start, stop = spans[i]
            if (ax > hi_x or bx < lo_x or az > hi_z or bz < lo_z
                    or ay >= y+1.5 or by <= y+.1):
                i = skip
                continue
            # Reject boxes entirely to one side of the ray.
            a, b, c, d = (ax-x)*dz, (bx-x)*dz, (az-z)*dx, (bz-z)*dx
            if min(a, b)-max(c, d) > length*1e-6 or max(a, b)-min(c, d) < -length*1e-6:
                i = skip
                continue
            i += 1
            for k in range(start, stop):
                f = indices[k]
                if top[f] > y+.1 and bottom[f] < y+1.5 and _intersects(faces[f], x, z, dx, dz, length):
                    clear[j] = False
                    break
            if not clear[j]:
                break
    return clear


def _bounds(walls):
    """Reuse the existing KD-tree. Store the actual extents, not just face centers."""
    indices = walls.tree.indices
    boxes = np.empty((walls.tree.size, 6))
    spans = np.empty((walls.tree.size, 3), dtype=np.int64)

    def visit(node, i):
        if node.split_dim == -1:
            start, stop = node.start_idx, node.end_idx
            xyz = walls.faces[indices[start:stop]].reshape(-1, 3)
            boxes[i, :3], boxes[i, 3:] = xyz.min(0), xyz.max(0)
            spans[i] = i+1, start, stop
            return i+1
        right = visit(node.lesser, i+1)
        end = visit(node.greater, right)
        boxes[i, :3] = np.minimum(boxes[i+1, :3], boxes[right, :3])
        boxes[i, 3:] = np.maximum(boxes[i+1, 3:], boxes[right, 3:])
        spans[i] = end, 0, 0
        return end

    visit(walls.tree.tree, 0)
    return boxes, spans


def check_batch(origins, contacts, walls):
    """Test many contacts from one position or from corresponding ground samples."""
    if not hasattr(walls, 'contact_bounds'):
        walls.contact_bounds = _bounds(walls)
    return _clear(origins, contacts, *walls.contact_bounds, walls.faces, walls.tree.indices,
                  walls.bottom, walls.top)
