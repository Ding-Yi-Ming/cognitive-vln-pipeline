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
