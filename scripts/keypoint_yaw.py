"""Change the map's coordinate basis without changing the physical task."""

from dataclasses import replace

import torch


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


def check_view(base, view, here, rotation, rotated, quarter):
    """Check the actual inputs, including object rows, on audited minibatches."""
    if view.index is not base.index or view.rows is not base.rows:
        raise ValueError("Changing coordinates must preserve the physical graph")
    inv = (-quarter) % 4
    if not (
        torch.equal(turn(view.xyz, inv), base.xyz)
        and torch.equal(turn(view.link_features[:, :3], inv), base.link_features[:, :3])
        and torch.equal(view.link_features[:, 3:], base.link_features[:, 3:])
        and torch.equal(pose_view(rotated, inv), rotation)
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
