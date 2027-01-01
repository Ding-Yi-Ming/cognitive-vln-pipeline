"""Official converted MP3D graph, in source order. Includes decision anchors, excludes episodes."""

import json
import math
from collections import Counter
from pathlib import Path

import torch

from ..semantic.navigation_protocol import NAVIGATION_POLICIES, OFFICIAL_PROTOCOL
from .common import dump, file_info, load, read, save
from .decisions import decision_inputs

KINDS = ("geometry", "object", "region", "portal", "approach")
RELATIONS = (
    "geometry",
    "membership",
    "object_approach",
    "approach_geometry",
    "connected_passage",
    "object_anchor",
    "region_anchor",
    "region_parent",
    "portal_region",
    "portal_geometry",
)
FIELDS = (
    "x",
    "y",
    "z",
    "size_x",
    "size_y",
    "size_z",
    "min_x",
    "min_y",
    "min_z",
    "max_x",
    "max_y",
    "max_z",
    "floor",
    "clearance_m",
    "area_m2",
    "approach_range_m",
    "object_range_m",
)
EDGE_FIELDS = (
    "dx",
    "dy",
    "dz",
    "distance",
    "ux",
    "uy",
    "uz",
    "length_m",
    "clearance_m",
    "width_estimate_m",
)
DISCRETE = (
    "roles",
    "navigation_role",
    "kind",
    "approach_role",
    "approach_quality",
    "material",
    "shape",
    "color",
)
SPLITS = {
    "train": ("train", 61),
    "val_unseen": ("reference_only/val_unseen", 11),
    "test": ("reference_only/test", 18),
}
PROTOCOL = "full-static-mp3d-v6"


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key in map")
    return result


def finite(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"non-finite number {value}")
    return x


def numeric(rows):
    values = torch.tensor(
        [[0 if x is None else finite(x) for x in row] for row in rows],
        dtype=torch.float32,
    )
    valid = torch.tensor([[x is not None for x in row] for row in rows])
    if not torch.isfinite(values).all():
        raise ValueError("feature overflow")
    return values, valid


def text_of(kind, row):
    parts = [f"Node type: {kind}."]
    for key in (
        "name",
        "category",
        "label",
        "description",
        "function",
        "aliases",
        "features",
        "roles",
        "kind",
        "approach_role",
        "approach_quality",
    ):
        value = row.get(key)
        if value:
            if isinstance(value, list):
                value = ", ".join(value)
            parts.append(f"{key.replace('_', ' ').capitalize()}: {value}.")
    for key, value in sorted(row.get("attributes", {}).items()):
        parts.append(f"{key.capitalize()}: {value}.")
    return "\n".join(parts)


def graph(data):
    geo, sem = data["geometry"], data["semantic"]
    if (
        data["schema_version"] != 7
        or not geo["nodes"]
        or not geo["edges"]
        or data["settings"]["geometry_mode"] != "official_navmesh"
        or data["source"]["object_label_source"] != "official_mp3d"
        or sem.get("elevation_connectors")
    ):
        raise ValueError("expected complete official schema-7 MP3D conversion")
    return graph_records(data)


def graph_records(data):
    """Index schema-7 records after the dataset-specific provenance checks."""
    geo, sem = data["geometry"], data["semantic"]
    ids, kinds, texts, attrs, labels, rows, origins = [], [], [], [], [], [], []
    index = {}

    def add(kind, name, row, pos=None, origin=None, floor=None):
        if not name or name in index:
            raise ValueError(f"duplicate or missing node ID {name}")
        index[name] = len(ids)
        ids.append(name)
        kinds.append(KINDS.index(kind))
        texts.append(text_of(kind, row))
        values = {**row, **row.get("attributes", {})}
        attrs.append(
            [
                str(values[key]) if values.get(key) is not None else None
                for key in DISCRETE
            ]
        )
        labels.append(row.get("category"))
        extent = row.get("landmark_extent") or {}
        bounds = extent.get("bounds_xyz", [[None] * 3, [None] * 3])
        pos = row.get("position") or pos
        origins.append("recorded" if row.get("position") else origin)
        v = [
            *(pos or [None] * 3),
            *extent.get("size_xyz_m", [None] * 3),
            *bounds[0],
            *bounds[1],
            row.get("floor", floor),
            *(row.get(k) for k in FIELDS[13:]),
        ]
        if len(v) != len(FIELDS):
            raise ValueError(f"bad dimensions for {name}")
        rows.append(v)

    regions = {**sem["regions"], **sem["region_groups"]}
    if len(regions) != len(sem["regions"]) + len(sem["region_groups"]):
        raise ValueError("overlapping region IDs")
    for name, row in geo["nodes"].items():
        add("geometry", name, row)
    for name, row in sem["entities"].items():
        add("object", name, row)
    for name, row in data["context_landmarks"].items():
        if {
            "anchor",
            "targets",
            "threshold",
            "connections",
            "decision_anchor",
        } & row.keys():
            raise ValueError("Context landmarks cannot define navigation actions")
        add("object", name, row)
    for name, row in regions.items():
        points = [geo["nodes"][n]["position"] for n in row.get("nodes", [])]
        center = [sum(col) / len(points) for col in zip(*points)] if points else None
        add("region", name, row, center, "member_centroid" if center else None)
    for name, row in sem["portals"].items():
        add("portal", name, row)

    edges, relations, props = [], [], []
    memberships = set()

    def link(a, b, relation, record=None):
        if a not in index or b not in index:
            raise ValueError(f"dangling {relation} edge {a} -> {b}")
        if relation == "membership":
            if (a, b) in memberships:
                return  # bidirectional references to the same membership in JSON
            memberships.add((a, b))
        edges.append((index[a], index[b]))
        relations.append(RELATIONS.index(relation))
        props.append([(record or {}).get(k) for k in EDGE_FIELDS[7:]])

    for row in geo["edges"].values():
        if row["status"] != "geometry_verified" or row["length_m"] <= 0:
            raise ValueError("invalid native edge")
        link(row["from"], row["to"], "geometry", row)
    for name, row in geo["nodes"].items():
        for region in row["regions"]:
            link(name, region, "membership")
    for name, row in regions.items():
        for member in row.get("nodes", []) + (row.get("entities") or []):
            link(member, name, "membership")
        for node in row.get("anchors", []):
            link(name, node, "region_anchor")
        if row.get("parent_region") is not None:
            link(name, row["parent_region"], "region_parent")
    for name, row in data["context_landmarks"].items():
        if row["region"] is not None:
            link(name, row["region"], "membership")
    for name, row in sem["entities"].items():
        if row["region"] is not None:
            link(name, row["region"], "membership")
        if row["anchor"] is not None:
            link(name, row["anchor"], "object_anchor")
        for i, target in enumerate(row["targets"]):
            node = geo["nodes"][target["node"]]
            aid = f"approach:{name}:{i}"
            add("approach", aid, target, node["position"], "target_node", node["floor"])
            link(name, aid, "object_approach")
            link(aid, target["node"], "approach_geometry")
    for name, row in sem["portals"].items():
        for region in row["connections"]:
            link(name, region, "portal_region")
        for node in row["anchors"]:
            link(name, node, "portal_geometry")
    for row in sem["relations"].values():
        if row["type"] != "connected_passage" or row["status"] != "verified_geometry":
            raise ValueError("unexpected relation or supervision status")
        link(row["subject"], row["object"], row["type"])

    x, valid = numeric(rows)
    edge = torch.tensor(edges).T.contiguous()
    s, t = edge
    diff = x[t, :3] - x[s, :3]
    ok = valid[:, :3].all(1)
    length = diff.norm(dim=1, keepdim=True)
    relative = torch.cat((diff, length, diff / length.clamp_min(1e-8)), 1)
    rel_valid = (ok[s] & ok[t])[:, None].expand_as(relative).clone()
    rel_valid[:, 4:] &= length > 0
    raw, raw_valid = numeric(props)
    # Group all parallel and opposite edges before sampling supervision.
    pair = s.minimum(t) * len(ids) + s.maximum(t)
    pairs, group = torch.unique(pair, return_inverse=True)
    return dict(
        **decision_inputs(data, index, x[:, :3]),
        inventory_known=torch.tensor(
            [
                v in sem["regions"]
                and sem["regions"][v].get("entities", []) is not None
                for v in ids
            ]
        ),
        base_region=torch.tensor([v in sem["regions"] for v in ids]),
        ids=ids,
        kind=torch.tensor(kinds),
        texts=texts,
        labels=labels,
        attrs=attrs,
        x=x,
        valid=valid,
        origins=origins,
        edge=edge,
        rel=torch.tensor(relations),
        e=torch.cat((relative.masked_fill(~rel_valid, 0), raw), 1),
        ev=torch.cat((rel_valid, raw_valid), 1),
        group=group,
        pairs=len(pairs),
    )


def manifests(base, *, partitions=None):
    seen, splits, paths = set(), {}, {}
    revision = None
    for split, (folder, count) in SPLITS.items():
        if partitions is not None and split not in partitions:
            continue
        folder = base / folder
        manifest = read(folder / "manifest.json")
        scenes = manifest["scenes"]
        if (
            manifest.get("protocol") != OFFICIAL_PROTOCOL
            or any(manifest.get(k) != v for k, v in NAVIGATION_POLICIES.items())
            or not manifest.get("revision")
            or (revision is not None and revision != manifest["revision"])
            or manifest["split"] != split
            or len(scenes) != count
            or seen.intersection(scenes)
            or {p.parent.name for p in folder.glob("*/map.json")} != set(scenes)
        ):
            raise ValueError(f"incorrect building split {split}")
        revision = manifest["revision"]
        splits[split] = sorted(scenes)
        seen.update(scenes)
        for scene in scenes:
            if scenes[scene]["map"] != f"{scene}/map.json":
                raise ValueError(f"unexpected map path {scene}")
            paths[scene] = (folder / scene / "map.json", manifest["revision"])
    if partitions is not None and set(partitions) != splits.keys():
        raise ValueError("Unknown official building split")
    return splits, paths


def read_graph(path, scene, split):
    data = json.loads(
        path.read_bytes(),
        object_pairs_hook=unique,
        parse_constant=finite,
        parse_float=finite,
    )
    source = data["source"]
    if (
        source.get("training_map_protocol") != OFFICIAL_PROTOCOL
        or any(source.get(k) != v for k, v in NAVIGATION_POLICIES.items())
        or Path(source["scene"]).stem != scene
        or source["dataset_split"] != split
        or source.get("official_training_only") != (split == "train")
        or source.get("official_reference_only", False) != (split != "train")
    ):
        raise ValueError(f"invalid split provenance {path}")
    return graph(data)


def describe(g):
    return dict(
        nodes=len(g["ids"]),
        edges=len(g["rel"]),
        types=dict(Counter(KINDS[i] for i in g["kind"].tolist())),
        relations=dict(Counter(RELATIONS[i] for i in g["rel"].tolist())),
        missing=dict(zip(FIELDS, (~g["valid"]).sum(0).tolist())),
        missing_edge=dict(zip(EDGE_FIELDS, (~g["ev"]).sum(0).tolist())),
        missing_attr={
            k: sum(a[i] is None for a in g["attrs"]) for i, k in enumerate(DISCRETE)
        },
        category_missing=g["labels"].count(None),
        position_source=dict(Counter(o or "missing" for o in g["origins"])),
    )


def moments(graphs, field, mask):
    x = torch.cat([g[field] for g in graphs]).double()
    ok = torch.cat([g[mask] for g in graphs])
    count = ok.sum(0).clamp_min(1)
    mean = (x * ok).sum(0) / count
    std = (((x - mean).square() * ok).sum(0) / count).sqrt()
    return dict(mean=mean.tolist(), std=torch.where(std < 1e-6, 1.0, std).tolist())


def fit(graphs):
    labels = sorted({v for g in graphs for v in g["labels"] if v})
    attrs = sorted(
        {
            f"{i}:{v}"
            for g in graphs
            for a in g["attrs"]
            for i, v in enumerate(a)
            if v is not None
        }
    )
    return dict(
        protocol=PROTOCOL,
        fields=list(FIELDS),
        edge_fields=list(EDGE_FIELDS),
        kinds=list(KINDS),
        relations=list(RELATIONS),
        discrete=list(DISCRETE),
        labels=labels,
        attrs=attrs,
        x=moments(graphs, "x", "valid"),
        e=moments(graphs, "e", "ev"),
    )


def prepare(base, out):
    splits, paths = manifests(base)
    directory = out / "graphs"
    directory.mkdir(parents=True, exist_ok=True)
    maps = {}
    for split, scenes in splits.items():
        for scene in scenes:
            path, revision = paths[scene]
            print(split, scene, flush=True)
            g = read_graph(path, scene, split)
            g["source"] = dict(
                **file_info(path), revision=revision, split=split, scene=scene
            )
            maps[scene] = dict(**describe(g), **g["source"])
            save(directory / f"{scene}.pt", g)
    schema = fit([load(directory / f"{s}.pt") for s in splits["train"]])
    dump(out / "schema.json", schema)
    dump(
        out / "audit.json",
        dict(
            splits=splits,
            maps=maps,
            coordinates="Habitat Y up, metres",
            area="square metres",
            numeric_edge_source="delta, distance, unit vectors computed; "
            "path length, clearance and width recorded",
            row_order="source order within kind",
            relation_source="map references; no inferred negative pairs",
            fit_split="train",
            total_nodes=sum(g["nodes"] for g in maps.values()),
            total_edges=sum(g["edges"] for g in maps.values()),
        ),
    )
