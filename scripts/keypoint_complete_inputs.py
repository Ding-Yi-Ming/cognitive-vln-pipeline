"""Build the diffusion policy's raw graph inputs from the audited MP3D export.

No episodes enter the graph builder. Geometry and text use the same node order.
The original snapshots remain immutable for paired historical replay.
"""

import argparse
import json
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.semantic.navigation_protocol import OFFICIAL_PROTOCOL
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


def build(job):
    path, revision, scene, split, folder, candidates = job
    raw = json.loads(
        path.read_bytes(),
        object_pairs_hook=unique,
        parse_constant=finite,
        parse_float=finite,
    )
    audit = read(path.with_name("conversion-audit.json"))
    from cognitive_vln.semantic.navigation_protocol import NAVIGATION_POLICIES

    src = raw["source"]
    owners = audit["island_by_floor"]
    if (
        src.get("training_map_protocol") != OFFICIAL_PROTOCOL
        or audit["protocol"] != OFFICIAL_PROTOCOL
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
    landings = audit["approach_stages"]
    assigned = {eid for eid, row in landings.items() if row["result"] == "kept"}
    if assigned != physical_ids or len(assigned) != audit["exported_approaches"]:
        raise ValueError(f"Incomplete nearest landings in {scene}")
    for eid, obj in raw["semantic"]["entities"].items():
        node = obj["anchor"]
        point = raw["geometry"]["nodes"][node]
        stage = landings[eid]
        if (len(obj["targets"]) != 1 or obj["targets"][0]["node"] != node
                or node != stage["node"] or eid not in point["entities"]
                or obj["region"] not in point["regions"]
                or abs(point["position"][1] - stage["floor_y"]) > .45
                or node in stage["wall_rejections"]):
            raise ValueError(f"Invalid nearest landing in {scene}/{eid}")
    idx = build_index(g)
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
    return scene, dict(
        nodes=len(rows),
        edges=len(links),
        islands=len(groups),
        semantic_nodes=len(g["ids"]) - len(rows),
        **info,
    )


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
