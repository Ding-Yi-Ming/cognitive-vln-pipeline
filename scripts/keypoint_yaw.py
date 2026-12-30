"""Change the map's coordinate basis without changing the physical task."""

from dataclasses import replace

import torch


def principal_axes(positions):
    """A proper horizontal basis for a whole building.

    Use only walkable coordinates. For nearly isotropic layouts use the
    first noncentral site in fixed graph order as a directed anchor.
    A single vertical column has no measurable yaw.
    """
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise ValueError("Expected nonempty 3-D site coordinates")
    horizontal = positions[:, :3:2].contiguous().double()
    centered = horizontal - horizontal.mean(0)
    x, z = centered.unbind(-1)
    xx, xz, zz = x @ x, x @ z, z @ z
    gap = torch.hypot(xx - zz, 2 * xz)
    axis = torch.atan2(2 * xz, xx - zz) * .5
    radius2 = x.square() + z.square()
    usable = (radius2 > radius2.amax() * 1e-6).long()
    ref = usable.argmax().reshape(1)
    anchor = torch.atan2(z.index_select(0, ref), x.index_select(0, ref)).squeeze(0)
    angle = torch.where(gap > 1e-6 * (xx + zz), axis, anchor)
    c, s = angle.cos(), angle.sin()
    # Resolve the eigenvector sign with a physical site, not the nearest
    # world axis. Both maps then present the same ordered scalar inputs
    # even to operations outside of the quarter-turn pool.
    projection = x * c + z * s
    stable = projection.abs() > projection.abs().amax() * 1e-3
    first = projection.index_select(0, stable.long().argmax().reshape(1)).squeeze(0)
    sign = torch.where(first < 0, -1., 1.)
    c, s = c * sign, s * sign
    zero = torch.zeros_like(c)
    return torch.stack((c, zero, -s, zero, zero + 1, zero, s, zero, c)).view(3, 3)


def align_building(memory):
    """Transform points and displacement vectors, preserving the executor's IDs."""
    axes = principal_axes(memory.xyz[memory.rows])
    links = memory.link_features
    points = (memory.xyz.double() @ axes).float()
    vectors = (links[:, :3].double() @ axes).to(links.dtype)
    return replace(memory, xyz=points, link_features=torch.cat((vectors, links[:, 3:]), -1),
                   native=None, local=None), axes


def body_in_map(memory, rotation):
    """Map body axes into exactly the frame used by the point and edge tables."""
    axes = getattr(memory, "axes", None)
    if axes is None:
        return rotation
    return (axes.T @ rotation.double()).to(memory.xyz.dtype).contiguous()


def turn(x, quarter):
    """Rotate vectors about world Y using only exact permutations and signs."""
    if quarter == 0:
        return x
    a, b, c = x.unbind(-1)
    if quarter == 1:
        return torch.stack((c, b, -a), -1)
    if quarter == 2:
        return torch.stack((-a, b, -c), -1)
    if quarter == 3:
        return torch.stack((-c, b, a), -1)
    raise ValueError("Expected 0, 1, 2 or 3 quarter turns")


def map_view(memory, quarter):
    """Leave the executor's graph, physical IDs and all distances untouched."""
    if quarter == 0:
        return memory
    links = memory.link_features
    return replace(
        memory,
        xyz=turn(memory.xyz, quarter),
        link_features=torch.cat((turn(links[:, :3], quarter), links[:, 3:]), -1),
    )


def pose_view(rotation, quarter):
    # The columns map body axes into world coordinates. Rotate every column.
    if quarter == 0:
        return rotation
    return turn(rotation.transpose(-1, -2), quarter).transpose(-1, -2).contiguous()


def quarter_mean(values):
    """Pool corresponding features in a cyclically symmetric reduction order."""
    a, b, c, d = values
    # Pair opposites first. A quarter turn then only exchanges the operands
    # of individual adds, including on a BF16 map.
    return ((a.float() + c.float()) + (b.float() + d.float())).mul_(.25).to(a.dtype)


def pooled_map(encoder, memory):
    """The caller has already verified and encoded the first physical view.

    Only the learned features are pooled. The robot, the coordinate table,
    approach links, shortest paths and all node IDs stay in the input frame.
    This runs once per building at inference, before any instructions arrive.
    """
    device = memory.xyz.device.type
    # The graph's structure cache can retain its input. Do not let any
    # cached orientation hold an earlier step's activations or graph.
    raw = replace(memory, native=None, local=None)
    with torch.autocast(device, enabled=device == "cuda", dtype=torch.bfloat16):
        views = [(memory.native, memory.local)]
        for k in (1, 2, 3):
            views.append(encoder(map_view(raw, k)))
    native, local = (quarter_mean(xs) for xs in zip(*views, strict=True))
    return replace(memory, native=native, local=local)


def pooled_pose(project, inputs):
    """Remove the world-axis choice from the absolute pose embedding only."""
    frame = inputs[..., :9].unflatten(-1, (3, 3))
    # Match the single-view projection shapes even for short BF16 batches.
    # The actual heading is still used for all relative bearings.
    return quarter_mean(project(torch.cat((pose_view(frame, k).flatten(-2),
                                           inputs[..., 9:]), -1)) for k in range(4))


def relative_frames(start, arrivals):
    """Express body-to-world arrival frames in the departure frame.

    A common change of world axes Q cancels in (Q R0)^T (Q Rt).
    Never average over independent rotations of a physical turn. The
    original arrival frame still locates observed objects in body axes.
    """
    with torch.autocast(arrivals.device.type, enabled=False):
        origin = start.float().transpose(-1, -2)[:, None]
        current = arrivals.float().unflatten(-1, (3, 3))
        return (origin @ current).flatten(-2)


def check_view(base, view, here, rotation, rotated, quarter):
    """Check the actual inputs, including object rows, on audited minibatches."""
    if view.index is not base.index or view.rows is not base.rows:
        raise ValueError("Changing coordinates must preserve the physical graph")
    inv = (-quarter) % 4
    axes = getattr(view, "axes", None)
    xyz, vectors = view.xyz, view.link_features[:, :3]
    if axes is not None:
        # Inspect the actual inputs, including both signed link directions
        # and the rotation used by the reader. A reflection swaps left/right.
        if not torch.isclose(axes.det(), axes.new_tensor(1.), atol=1e-8, rtol=0):
            raise ValueError("Improper map rotation")
        xyz = (xyz.double() @ axes.T).to(base.xyz.dtype)
        vectors = (vectors.double() @ axes.T).to(base.link_features.dtype)
        rotated = body_in_map(view, rotated)
    plain = rotated if axes is None else (axes @ rotated.double()).to(rotation.dtype)
    def same(actual, expected, tolerance):
        if axes is None:
            return torch.equal(actual, expected)
        return torch.allclose(actual, expected, atol=tolerance, rtol=0)

    if not (
        same(turn(xyz, inv), base.xyz, 2e-5)
        and same(turn(vectors, inv), base.link_features[:, :3], 2e-5)
        and torch.equal(view.link_features[:, 3:], base.link_features[:, 3:])
        and same(pose_view(plain, inv), rotation, 1e-6)
    ):
        raise ValueError("Inconsistent map or body rotation")
    with torch.autocast(base.xyz.device.type, enabled=False):
        def body(x, r):
            return (x[None] - x[base.rows[here], None]) @ r

        error = (body(base.xyz, rotation) - body(view.xyz, rotated)).abs().amax()
        if not error.isfinite() or error > 2e-5:
            raise ValueError("Relative coordinates changed under world rotation")
    return {"turns": quarter, "body_max_error_m": float(error)}


def average_stops(logits, legal):
    """Mix normalized probabilities over the same executable physical IDs."""
    if len(logits) != 4:
        raise ValueError("Missing a map orientation")
    prob = torch.stack([
        x.float().masked_fill(~legal, -torch.inf).softmax(-1) for x in logits
    ]).mean(0)
    return prob.clamp_min(1e-38).log().masked_fill(~legal, -torch.inf)
