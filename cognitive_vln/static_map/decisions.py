"""Read the mapping system's published decision graph without changing physical edges."""

import math

import torch


def decision_inputs(data, index, xyz):
    graph = data["decision_graph"]
    geometry = data["geometry"]
    nodes = set(graph["nodes"])
    flags = torch.zeros(len(index), 2, dtype=torch.bool)
    base, objects = set(graph["base_nodes"]), set(graph["object_nodes"])
    if (
        len(nodes) != len(graph["nodes"])
        or nodes != base | objects
        or not nodes <= geometry["nodes"].keys()
    ):
        raise ValueError("Invalid decision graph node inventory")
    for col, group in enumerate((base, objects)):
        flags[[index[node] for node in group], col] = True
    links, features = [], []
    for edge in graph["edges"].values():
        a, b = edge["from"], edge["to"]
        if a not in nodes or b not in nodes or not edge["geometry_edges"]:
            raise ValueError("Invalid decision edge endpoints")
        cursor, length = a, 0.0
        for key in edge["geometry_edges"]:
            arc = geometry["edges"][key]
            if arc["from"] != cursor or arc["status"] != "geometry_verified":
                raise ValueError("Disconnected decision edge")
            cursor = arc["to"]
            length += arc["length_m"]
        if (
            cursor != b
            or not math.isfinite(length)
            or not math.isclose(length, edge["length_m"], abs_tol=1e-4)
        ):
            raise ValueError("Inconsistent decision edge length or destination")
        links.append((index[a], index[b]))
        features.append(
            [
                math.log1p(length),
                math.log1p(len(edge["geometry_edges"])),
                float(bool(edge["events"])),
            ]
        )
    edges = torch.tensor(links, dtype=torch.long).reshape(-1, 2).T.contiguous()
    records = torch.tensor(features, dtype=torch.float32).reshape(-1, 3)
    delta = xyz[edges[1]] - xyz[edges[0]]
    # Canonical layout order is independent of tensor row order.
    names = sorted(
        data["semantic"]["entities"],
        key=lambda key: (
            tuple(data["semantic"]["entities"][key].get("position") or ()),
            key,
        ),
    )
    order = torch.full((len(index),), -1, dtype=torch.long)
    order[[index[node] for node in names]] = torch.arange(len(names))
    return dict(
        decision_flags=flags,
        decision_edges=edges,
        decision_features=torch.cat(
            [delta / (1 + delta.norm(dim=-1, keepdim=True)), records], 1
        ),
        object_order=order,
    )
