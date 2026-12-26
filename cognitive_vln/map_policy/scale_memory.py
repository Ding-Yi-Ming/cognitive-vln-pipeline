"""Map-only adaptation of ScaleVLN viewpoints and official HM3DSem instances."""

import torch

from ..static_map.data import DISCRETE, EDGE_FIELDS, FIELDS, KINDS, RELATIONS, text_of
from ..static_map.map_index import build_index
from ..static_map.views import check, clean_view, inputs
from .memory_adapter import (
    SceneMemory,
    assemble_evidence,
    center_membership,
    nearby_objects,
    route_index,
)

ROLES = ["transit"]


def descriptors(names, rooms):
    return (
        [
            text_of("geometry", {"roles": ROLES}),
            text_of("region", {"label": "area"}),
            text_of(
                "approach",
                {
                    "kind": "near_landmark",
                    "approach_role": "primary",
                    "approach_quality": "near",
                },
            ),
        ]
        + [text_of("object", {"name": v, "category": v}) for v in names]
        + [text_of("region", {"category": v, "label": v}) for v in rooms]
    )


def make_map(scene, graph, layout, schema, vectors, centers):
    objects = layout["objects"]
    rooms = layout["rooms"]
    owners = layout["owners"]
    anchors = {int(i): j for i, j in layout["anchors"].items()}
    n = len(graph.xyz)
    ids = graph.ids.copy()
    ids.extend("object/" + obj[0] for obj in objects)
    ids.extend("approach/" + objects[i][0] for i in anchors)
    offset = len(ids)
    ids.extend(f"region/{k}" for k in rooms)
    room = {k: offset + i for i, k in enumerate(rooms)}
    size = len(ids)
    if len(set(ids)) != size or len(owners) != n:
        raise ValueError("Map rows")
    x = torch.zeros(size, len(FIELDS))
    valid = torch.zeros_like(x, dtype=torch.bool)
    x[:n, :3] = torch.as_tensor(graph.xyz)
    valid[:, :3] = True
    begin, end = n, n + len(objects)
    # Unlabelled training buildings have no object or approach rows.
    box = torch.tensor([o[3] for o in objects], dtype=torch.float32).reshape(-1, 6)
    x[begin:end, :6] = box
    x[begin:end, 6:9] = box[:, :3] - box[:, 3:] / 2
    x[begin:end, 9:12] = box[:, :3] + box[:, 3:] / 2
    valid[begin:end, :12] = True
    x[end:offset, :3] = x[list(anchors.values()), :3]
    kind = torch.full((size,), KINDS.index("geometry"), dtype=torch.long)
    kind[begin:end] = KINDS.index("object")
    kind[end:offset] = KINDS.index("approach")
    kind[offset:] = KINDS.index("region")
    geo, area, approach = descriptors([], [])
    texts = (
        [geo] * n
        + descriptors([o[1] for o in objects], [])[3:]
        + [approach] * len(anchors)
    )
    members = {r: [] for r in rooms}
    for i, r in enumerate(owners):
        if r >= 0:
            members[r].append(i)
    for i, (_, _, r, _) in enumerate(objects):
        members[r].append(n + i)
    for r in rooms:
        label = layout["votes"].get(str(r))
        texts.append(descriptors([], [label])[-1] if label else area)
        x[room[r], :3] = x[members[r], :3].mean(0)
    rows = [
        (i, j, "geometry", e.length)
        for i, adj in graph.links.items()
        for j, e in adj.items()
    ]
    g_edges = len(rows)
    # A region connection requires an observed crossing of a real traversable edge.
    crossings = sorted(
        {
            tuple(sorted((owners[i], owners[j])))
            for i, j, _, _ in rows
            if min(owners[i], owners[j]) >= 0 and owners[i] != owners[j]
        }
    )
    rows.extend((room[a], room[b], "connected_passage", 0) for a, b in crossings)
    rows.extend(
        (i, room[r], "membership", 0) for r, group in members.items() for i in group
    )
    for p, (i, j) in enumerate(anchors.items(), start=end):
        if owners[j] != objects[i][2]:
            raise ValueError("Landmark across room")
        rows.extend([(n + i, p, "object_approach", 0), (p, j, "approach_geometry", 0)])
    edge = torch.tensor([(i, j) for i, j, _, _ in rows]).T.contiguous()
    rel = torch.tensor([RELATIONS.index(r) for _, _, r, _ in rows])
    e = torch.zeros(len(rows), len(EDGE_FIELDS))
    ev = torch.zeros_like(e, dtype=torch.bool)
    a, b = edge
    d = x[b, :3] - x[a, :3]
    dist = d.norm(dim=-1, keepdim=True)
    e[:, :7] = torch.cat([d, dist, d / dist.clamp_min(1e-8)], 1)
    ev[:, :4] = True
    ev[:, 4:7] = dist > 0
    length = torch.tensor([l for _, _, _, l in rows[:g_edges]])
    idx = EDGE_FIELDS.index("length_m")
    e[:g_edges, idx] = length
    ev[:g_edges, idx] = True
    pairs, group = (a.minimum(b) * size + a.maximum(b)).unique(return_inverse=True)
    flags = torch.zeros(size, 2, dtype=torch.bool)
    flags[:n, 0] = True
    flags[list(anchors.values()), 1] = True
    directed = edge[:, :g_edges]
    feat = torch.cat(
        [
            d[:g_edges] / (1 + dist[:g_edges]),
            length.log1p()[:, None],
            torch.full((g_edges, 1), 0.69314718),
            torch.zeros(g_edges, 1),
        ],
        1,
    )
    attrs = [[None] * len(DISCRETE) for _ in ids]
    for i in range(n):
        attrs[i][0] = str(ROLES)
    for i in range(end, offset):
        attrs[i][2:5] = ["near_landmark", "primary", "near"]
    raw = {
        "ids": ids,
        "kind": kind,
        "x": x,
        "valid": valid,
        "edge": edge,
        "rel": rel,
        "e": e,
        "ev": ev,
        "group": group,
        "pairs": len(pairs),
        "attrs": attrs,
        "labels": [None] * size,
        "origins": ["recorded"] * offset + ["member_centroid"] * len(rooms),
        "base_region": kind == KINDS.index("region"),
        "inventory_known": torch.zeros(size, dtype=torch.bool),
        "decision_flags": flags,
        "decision_edges": directed,
        "decision_features": feat,
    }
    features = torch.stack([vectors[k] for k in texts])
    g = inputs(raw, schema, features)
    index = build_index(g)
    check(clean_view(g), index)
    table = dict(
        node_ids=ids,
        node_kind=kind,
        coordinates=x[:, :3],
        coordinate_valid=valid[:, :3],
        edge_references=raw,
        **index,
        decision_flags=flags,
        decision_edges=directed,
        decision_features=feat,
    )
    if centers is None:
        # The global keypoint policy never reads legacy route clusters.
        keys = ("descriptions", "flags", "links", "link_features", "link_counts", "members")
        memory = dict(zip(keys, assemble_evidence(table, features), strict=True))
        memory.update(xyz=x[:, :3], kind=kind, valid=valid[:, :3].all(1), regions=index["region_rows"])
        return dict(scene=scene, ids=ids, index=index, inputs=g, memory=memory)
    select = kind == KINDS.index("geometry")
    c, t, p = route_index(select, directed, length, centers)
    mask = valid[:, :3].all(1)
    empty = torch.empty(0)
    memory = SceneMemory(
        scene,
        ids,
        empty,
        x[:, :3],
        kind,
        mask,
        kind == KINDS.index("approach"),
        c,
        t,
        p,
        index["region_rows"],
        empty,
        center_membership(table, c),
        *assemble_evidence(table, features),
        nearby_objects(x[:, :3], kind, mask),
    )
    return {
        "scene": scene,
        "ids": ids,
        "index": index,
        "inputs": g,
        "memory": vars(memory),
    }
