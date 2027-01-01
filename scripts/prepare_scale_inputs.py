"""Export the actual 42-group training inputs and reread every landmark binding."""

import argparse
from pathlib import Path

import torch
from check_scale_instructions import strong
from export_scale_maps import PROTOCOL
from keypoint_complete_inputs import descriptions, write_graph
from keypoint_model import GraphInputs

from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.static_map.common import dump, file_info, read
from cognitive_vln.static_map.data import RELATIONS, graph_records
from cognitive_vln.static_map.map_index import build_index


def select(data, scene, kind, include_provisional=False):
    src = data["source"]
    if (
        src["protocol"] != PROTOCOL
        or src["scene"] != scene
        or src["dataset_split"] != "train"
        or src["annotations_from_instructions"]
        or data["schema_version"] != 7
        or data["settings"]["geometry_mode"] != "scalevln_navmesh"
        or src["object_label_source"] != kind
        or src["pseudo_labels"] != (kind == "auto")
        or kind not in {"auto", "manual"}
        or src["inventory_known"]
    ):
        raise ValueError("Invalid training source")
    if kind == "auto":
        if src["hard_targets"] or src["room_votes"] or src["wall_truth"]:
            raise ValueError("Provisional semantics cannot be authoritative")
        if include_provisional:
            return data
        sem = data["semantic"]
        sem["entities"] = {k: o for k, o in sem["entities"].items() if strong(o)}
        active = []
        for key, node in data["geometry"]["nodes"].items():
            node["entities"] = [eid for eid in node["entities"] if eid in sem["entities"]]
            if node["entities"]:
                active.append(key)
        data["decision_graph"]["object_nodes"] = active
    return data


def build(folder, path, scene, kind, cfg, revision, include_provisional=False):
    data = select(read(path), scene, kind, include_provisional)
    audit = read(path.with_name("binding-audit.json"))
    source = read(path.with_name("geometry.json"))
    if audit["scene"] != scene or source["scene"] != scene or audit["source"] != kind:
        raise ValueError("Different building in semantic or physical source")
    expected = set()
    for eid, obj in data["semantic"]["entities"].items():
        ev = audit["proof"][eid]
        lo, hi = ev["support_range"]
        if obj["anchor"] != obj["targets"][0]["node"] or not lo <= ev["support_y"] <= hi:
            raise ValueError("Invalid anchor")
        for t, q in zip(obj["targets"], ev["contacts"], strict=True):
            n = t["node"]
            node = data["geometry"]["nodes"][n]
            if (
                not lo - 1.0e-8 <= node["position"][1] <= hi + 1.0e-8
                or eid not in node["entities"]
                or (eid, n) in expected
            ):
                raise ValueError("Bad node membership")
            expected.add((eid, n))
    g = graph_records(data)
    index = build_index(g)
    if g["inventory_known"].any():
        raise ValueError("Unknown object assumed absent")
    pair = g["edge"][:, g["rel"] == RELATIONS.index("approach_geometry")].T.tolist()
    link = dict(pair)
    got = [(g["ids"][i], g["ids"][link[j]]) for i, j in index["object_approach_index"].T.tolist()]
    if len(pair) != len(expected) or len(got) != len(expected) or set(got) != expected:
        raise ValueError("Lost, changed or repeated approach")
    stats = source["stats"]
    n = stats["nodes"]
    if g["ids"][:n] != source["ids"] or not torch.equal(
        g["x"][:n, :3], torch.tensor(source["xyz"])
    ):
        raise ValueError("Geometry rows differ")
    graph = GeometryGraph(g["x"][:, :3].contiguous().numpy(), g["ids"], range(n), cfg["candidates"])
    for i, j, length, polyline in source["edges"]:
        graph.add(i, j, Edge(polyline, length))
    edges = {(a, b) for a, row in graph.links.items() for b in row}
    tensor = g["edge"][:, g["rel"] == RELATIONS.index("geometry")]
    if (
        set(map(tuple, g["decision_edges"].T.tolist())) != edges
        or not torch.equal(tensor, g["decision_edges"])
        or tensor.size(1) != stats["directed_edges"]
    ):
        raise ValueError("Semantic evidence changed the movement graph")
    info = dict(
        scene=scene,
        split="train",
        revision=revision,
        protocol=PROTOCOL,
        kind=kind,
        pseudo_labels=kind == "auto",
        provisional_input=kind == "auto" and include_provisional,
        **file_info(path),
    )
    write_graph(folder, scene, graph, g, index, info)
    return dict(
        nodes=n,
        edges=len(edges),
        islands=stats["islands"],
        bindings=len(expected),
        objects=len(data["semantic"]["entities"]),
        **info,
    ), stats


def prepare(out, base, folder, revision, include_provisional=False):
    torch.set_num_threads(1)
    for sub in ("data", "memory", "text"):
        (folder / sub).mkdir(exist_ok=True, parents=True)
    cfg = read(base / "data/config.json")
    cfg["run"] = str(folder)
    cfg["data"].update(
        memory_root=str(folder / "memory"),
        map_root=str(out / "maps"),
        surface_protocol=PROTOCOL,
        map_text=str(folder / "text"),
    )
    roster = read(out / "buildings.json")
    if len(roster) != 800 or set(roster) & set(read(base / "graphs.json")["maps"]):
        raise ValueError("Incomplete ScaleVLN or shared MP3D inputs")
    c = read(out.parent / "scale-full/config.json")
    manifest, checks = {}, {}
    for i, (k, spec) in enumerate(roster.items(), 1):
        if (folder / "user-paused.json").exists():
            raise RuntimeError("Paused")
        kind = spec["kind"]
        path = out / "maps" / kind / k / "map.json"
        manifest[k], checks[k] = build(folder, path, k, kind, c, revision, include_provisional)
        if i % 100 == 0:
            print("Indexed", i, k, flush=True)
    dump(
        folder / "graphs.json",
        {"maps": manifest, "protocol": PROTOCOL, "splits": {"train": list(manifest)}},
    )
    dump(folder / "surface-audit.json", {"train": {"scenes": checks}})
    dump(folder / "data/config.json", cfg)


def verify(folder):
    torch.set_num_threads(1)
    cfg = read(folder / "data/config.json")
    totals = {}
    for i, (scene, stats) in enumerate(read(folder / "graphs.json")["maps"].items(), 1):
        if (folder / "user-paused.json").exists():
            raise RuntimeError("Paused")
        graph = GeometryGraph.load(cfg, scene)
        frame = GraphInputs(cfg, scene).memory(graph, "cpu")
        if (
            frame.ids != graph.ids
            or len(frame.index.rows) != stats["nodes"]
            or len(frame.links[0]) != stats["edges"] + stats["bindings"]
            or not torch.isfinite(frame.descriptions).all()
        ):
            raise ValueError(f"Lost physical or semantic information in {scene}")
        totals[scene] = {
            key: stats[key] for key in ("bindings", "objects", "nodes", "edges", "kind")
        }
        if i % 100 == 0:
            print("Read", i, scene, flush=True)
    dump(folder / "reader.json", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("index", "descriptions", "read"))
    p.add_argument("out", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("revision")
    p.add_argument(
        "--include-provisional",
        action="store_true",
        help="Keep all bound detections as model inputs. Does not create hard labels.",
    )
    args = p.parse_args()
    if args.phase == "index":
        prepare(args.out, args.base, args.folder, args.revision, args.include_provisional)
    elif args.phase == "descriptions":
        torch.cuda.set_per_process_memory_fraction(0.07)
        descriptions(args.folder, args.base)
    else:
        verify(args.folder)
