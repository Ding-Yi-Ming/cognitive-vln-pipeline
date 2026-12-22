"""Training-only perturbations of the explicit map frame and frozen features."""

from dataclasses import replace
import torch
from torch.nn import functional as F


def augmented_view(memory, inputs, turns, drop):
    """Change world axes consistently for one building, retaining all local actions."""
    # Row vectors multiply by R.T. The agent's rotation maps body to world.
    c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[turns]
    rot = memory.xyz.new_tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    xz = memory.xyz.new_tensor([[c, s], [-s, c]])
    links = memory.link_features
    events = inputs["events"]
    # All visits to a node use one perturbed embedding in this forward pass.
    view = replace(
        memory,
        xyz=memory.xyz @ rot.T,
        link_features=torch.cat([links[:, :3] @ rot.T, links[:, 3:]], dim=-1),
        local=F.dropout(memory.local, p=drop, training=True),
        topology=F.dropout(memory.topology, p=drop, training=True),
    )
    batch = dict(
        inputs,
        position=inputs["position"] @ rot.T,
        rotation=rot @ inputs["rotation"],
        initial_rotation=rot @ inputs["initial_rotation"],
        events=torch.cat([events[..., :-2], events[..., -2:] @ xz.T], dim=-1),
    )
    return view, batch
