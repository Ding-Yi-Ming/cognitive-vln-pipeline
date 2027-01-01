"""Build the diffusion policy's raw graph inputs from the audited MP3D export.

No episodes enter the graph builder. Geometry and text use the same node order.
The original snapshots remain immutable for paired historical replay.
"""

import argparse
import json
from math import dist, isclose
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.semantic.navigation_protocol import (
    NAVIGATION_POLICIES, OFFICIAL_LANDING_METHOD, OFFICIAL_PROTOCOL, OFFICIAL_SEMANTIC_POLICY,
)
from cognitive_vln.static_map.common import dump, file_info, load, read, save
from cognitive_vln.static_map.data import (
    KINDS,
    RELATIONS,
    finite,
    graph,
    manifests,
    unique,
)
from cognitive_vln.static_map.map_index import build_index


def validated_bindings(raw, audit, scene):
    """Check the primary region and each physical binding before indexing."""
    physical_ids = set(raw["semantic"]["entities"])
    landings = audit["approach_stages"]
    assigned = {eid for eid, row in landings.items() if row["result"] == "kept"}
    if assigned != physical_ids:
        raise ValueError(f"Incomplete landing census in {scene}")
    expected = set()
    for eid, obj in raw["semantic"]["entities"].items():
        node = obj["anchor"]
        stage = landings[eid]
        targets = obj["targets"]
        low, high = stage["support_range"]
        if (not low <= stage["support_y"] <= high
                or not targets or len(targets) != stage["exported"] or targets[0]["node"] != node
                or node != stage["node"] or obj["region"] not in raw["geometry"]["nodes"][node]["regions"]
                or eid not in raw["semantic"]["regions"][obj["region"]]["entities"]
                or stage["floor_y"] != raw["geometry"]["nodes"][node]["position"][1]):
            raise ValueError(f"Invalid primary landing in {scene}/{eid}")
        for i, (t, proof) in enumerate(zip(targets, stage["landings"], strict=True)):
            n = t["node"]
            point = raw["geometry"]["nodes"][n]
            gap = proof["gap_m"]
            near = gap <= audit["near_landing_range_m"]
            if (n != proof["node"] or (eid, n) in expected or eid not in point["entities"]
                    or t["approach_role"] != ("primary" if i == 0 else "alternative")
                    or t["approach_quality"] != ("near" if near else "nearest")
                    or not point["regions"] or proof["method"] != OFFICIAL_LANDING_METHOD
                    or proof["floor"] != point["floor"] or proof["node_y"] != point["position"][1]
                    or proof["support_y"] != stage["support_y"]
                    or proof["contact_xyz"][::2] != proof["contact_xz"]
                    or not isclose(dist(point["position"][::2], proof["contact_xz"]), gap, abs_tol=1e-7)
                    or round(gap, 3) != t["approach_range_m"]
                    or not 0 <= gap <= audit["max_landing_range_m"]
                    or (not near and len(targets) != 1)
                    or not low-1e-8 <= point["position"][1] <= high+1e-8
                    or n in stage["floor_rejections"]
                    or n in stage["wall_rejections"]):
                raise ValueError(f"Invalid landing in {scene}/{eid}/{n}")
            expected.add((eid, n))
    return expected


def build(job):
    path, revision, scene, split, folder, candidates = job
    raw = json.loads(
        path.read_bytes(),
        object_pairs_hook=unique,
        parse_constant=finite,
        parse_float=finite,
    )
    audit = read(path.with_name("conversion-audit.json"))

    src = raw["source"]
    owners = audit["island_by_floor"]
    if (
        src.get("training_map_protocol") != OFFICIAL_PROTOCOL
        or audit["protocol"] != OFFICIAL_PROTOCOL
        or src.get("training_semantic_policy") != OFFICIAL_SEMANTIC_POLICY
        or audit.get("training_semantic_policy") != OFFICIAL_SEMANTIC_POLICY
        or any(src.get(k) != v for k, v in NAVIGATION_POLICIES.items())
        or src["dataset_split"] != split
        or audit["split"] != split
        or src.get("official_training_only") != (split == "train")
        or src.get("official_reference_only", False) != (split != "train")
        or Path(src["scene"]).stem != scene
        or set(owners) != set(map(int, audit["islands"]))
    ):
        raise ValueError(f"Unverified map or split in {scene}")
    g = graph(raw)
    objects = {name for name, kind in zip(g["ids"], g["kind"].tolist(), strict=True)
               if kind == KINDS.index("object")}
    physical_ids = set(raw["semantic"]["entities"])
    context_ids = set(raw["context_landmarks"])
    surfaces = audit["geometry_only_surfaces"]
    if objects.intersection(surfaces) or Counter(surfaces.values()) != audit["geometry_only_counts"]:
        raise ValueError(f"Background surface retained or miscounted in {scene}")
    if (physical_ids & context_ids or objects != physical_ids | context_ids
            or len(context_ids) != audit["context_landmarks"]
            or len(physical_ids) != audit["exported_entities"]):
        raise ValueError(f"Lost or repeated landmark in {scene}")
    expected = validated_bindings(raw, audit, scene)
    idx = build_index(g)
    paths = g["edge"][:, g["rel"] == RELATIONS.index("approach_geometry")]
    to_node = dict(paths.T.tolist())
    pairs = idx["object_approach_index"].T.tolist()
    if (len(expected) != audit["exported_approaches"] or len(pairs) != len(expected)
            or len(to_node) != paths.shape[1] or len(to_node) != len(pairs)
            or {(g["ids"][o], g["ids"][to_node[p]]) for o, p in pairs} != expected):
        raise ValueError(f"Lost or repeated landing in indexed map for {scene}")
    nodes = raw["geometry"]["nodes"]
    positions = g["x"][:, :3].contiguous()
    rows = (g["kind"] == KINDS.index("geometry")).nonzero().flatten().tolist()
    lookup = {g["ids"][j]: j for j in rows}
    groups = Counter(owners[p["floor"]] for p in nodes.values())
    if (
        lookup.keys() != nodes.keys()
        or set(groups) != set(owners)
        or not g["valid"][rows, :3].all()
    ):
        raise ValueError("Lost navigation island or coordinate")
    physical = GeometryGraph(positions.numpy(), g["ids"], rows, candidates)
    for edge in raw["geometry"]["edges"].values():
        a, b = edge["from"], edge["to"]
        if (
            edge["status"] != "geometry_verified"
            or owners[nodes[a]["floor"]] != owners[nodes[b]["floor"]]
        ):
            raise ValueError("Unverified edge or inter-island teleport")
        physical.add(lookup[a], lookup[b], Edge(edge["path"], edge["length_m"]))
    links = {(u, v) for u in rows for v in physical.links[u]}
    if links != set(
        map(tuple, g["edge"][:, g["rel"] == RELATIONS.index("geometry")].T.tolist())
    ):
        raise ValueError("Physical and semantic graphs disagree on travel")
    info = dict(
        scene=scene,
        split=split,
        revision=revision,
        protocol=OFFICIAL_PROTOCOL,
        **file_info(path),
    )
    write_graph(folder, scene, physical, g, idx, info)
    return scene, dict(
        nodes=len(rows),
        edges=len(links),
        islands=len(groups),
        semantic_nodes=len(g["ids"]) - len(rows),
        **info,
    )


def write_graph(folder, scene, physical, g, idx, info):
    positions = g["x"][:, :3].contiguous()
    data = dict(
        node_ids=g["ids"],
        node_kind=g["kind"],
        coordinates=positions,
        coordinate_valid=g["valid"][:, :3].contiguous(),
        records={"texts": g["texts"], "source": info},
        edge_references={k: g[k] for k in ("edge", "rel", "e", "ev")},
        **{k: g[k] for k in ("decision_flags", "decision_edges", "decision_features")},
        **idx,
    )
    save(folder / "memory" / (scene + ".pt"), data)
    name = folder / "data" / (scene + ".graph")
    with name.with_suffix(".tmp").open("wb") as out:
        pickle.dump(physical, out, protocol=4)
    name.with_suffix(".tmp").replace(name)


def prepare(source, folder, workers):
    torch.set_num_threads(1)
    split, paths = manifests(source, partitions=("train", "val_unseen"))
    for sub in ("memory", "data", "text"):
        (folder / sub).mkdir(exist_ok=True, parents=True)
    candidates = read(Path("runs/map_point_policy_joint_c8/data/config.json"))[
        "candidates"
    ]
    jobs = [
        (*paths[sc], sc, name, folder, candidates)
        for name in ("val_unseen", "train")
        for sc in split[name]
    ]
    maps = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sc, record in pool.map(build, jobs):
            maps[sc] = record
            print(sc, record["nodes"], record["edges"], record["islands"], flush=True)
    dump(
        folder / "graphs.json",
        {"protocol": OFFICIAL_PROTOCOL, "maps": maps, "splits": split},
    )


def descriptions(folder, base):
    from cognitive_vln.map_policy.memory_adapter import text_table
    from cognitive_vln.static_map.text import encode

    cfg = read(base / "data/config.json")
    folder = folder.resolve()
    prior, table = text_table(cfg["data"]["map_text"])
    old = {text: i for i, text in enumerate(prior["texts"])}
    lookup, rows = {}, {}
    for sc in read(folder / "graphs.json")["maps"]:
        d = load(folder / "memory" / (sc + ".pt"))
        ids = [lookup.setdefault(t, len(lookup)) for t in d["records"]["texts"]]
        rows[sc] = {"ids": d["node_ids"], "text_index": torch.tensor(ids)}
    save(folder / "text/text_index.pt", {"texts": list(lookup), "rows": rows})
    missing = [t for t in lookup if t not in old]
    cache = load(Path(cfg["data"]["map_text"]) / "neobert.pt")
    vectors = table.new_empty(len(lookup), table.size(1))
    for text, i in lookup.items():
        if text in old:
            vectors[i] = table[old[text]]
    if missing:
        novel, meta = encode(
            "neobert", missing, Path(cfg["data"]["text_root"]).parent, "cuda"
        )
        if any(
            meta[k] != cache["metadata"][k]
            for k in ("checkpoint", "revision", "frozen")
        ):
            raise ValueError("Unexpected static description encoder")
        vectors[[lookup[t] for t in missing]] = novel.float()
    if not torch.isfinite(vectors).all():
        raise ValueError("Nonfinite descriptions")
    save(
        folder / "text/neobert.pt", {"vectors": vectors, "metadata": cache["metadata"]}
    )
    dump(folder / "text/stats.json", {"total": len(lookup), "new": len(missing)})
    print(
        "Verified description vocabulary", len(lookup), "new", len(missing), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("graphs", "text"))
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.stage == "graphs":
        prepare(a.source.resolve(), a.folder.resolve(), a.workers)
    else:
        descriptions(a.folder, a.source)
