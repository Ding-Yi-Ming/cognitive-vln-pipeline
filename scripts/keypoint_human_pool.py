"""Single, verified human training set on the full official physical and semantic map."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from keypoint_candidate_sweep import read
from keypoint_wait import exit_if_paused

SOURCES = ("r2r", "rxr")
COMPLETE = "diffusion-landing-v9"
ROUTES = "landing-v9-aligned"
STOPS = "landing-v9-stops"
POOL = "human-landing-v9"


def properties(path):
    s = path.stat()
    return [s.st_size, s.st_mtime_ns]


def input_versions(cfg, sc):
    data = cfg["data"]
    scene = Path(data["scene_root"]) / "mp3d" / sc / sc
    return {name: properties(path) for name, path in (
        ("house", scene.with_suffix(".house")), ("mesh", scene.with_suffix(".navmesh")),
        ("walls", scene.with_name(sc + "_semantic.ply")),
        ("memory", Path(data["memory_root"]) / f"{sc}.pt"))}


def check_landmarks(cfg, sc, record):
    """Check instance identities at the reader, independently of any command."""
    from cognitive_vln.semantic.official_training_map import read_house, context_landmarks
    from cognitive_vln.static_map.data import KINDS
    from keypoint_model import GraphInputs

    audit = read(Path(record["path"]).with_name("conversion-audit.json"))
    house = read_house(Path(cfg["data"]["scene_root"]) / "mp3d" / sc / f"{sc}.house")
    # Ask the same exporter for the complete landmark census without granting
    # any object an approach. A blocked approach cannot remove an instance.
    surfaces = {}
    expected = context_landmarks(house, {}, {}, {}, {}, audit["pruning"], surfaces=surfaces)
    if surfaces != audit["geometry_only_surfaces"]:
        raise ValueError(f"Mismatched background surface filter in {sc}")
    d = GraphInputs(cfg, sc).d
    rows = (d["node_kind"] == KINDS.index("object")).nonzero().flatten().tolist()
    ids = {d["node_ids"][i] for i in rows}
    portals = int((d["node_kind"] == KINDS.index("portal")).sum())
    approaches = d["object_approach_index"]
    if (len(ids) != len(rows) or ids != expected.keys()
            or approaches.shape[1] != audit["exported_approaches"]
            or approaches[0].unique().numel() != audit["exported_entities"]
            or len(rows) != audit["exported_entities"] + audit["context_landmarks"]
            or not d["coordinate_valid"][rows].all()
            or not all(d["records"]["texts"][i].strip() for i in rows)):
        raise ValueError(f"Incomplete semantic map in {sc}: {sorted(expected.keys()-ids)[:8]}")
    return dict(raw=audit["official_objects"], kept=len(ids), geometry_only=len(surfaces),
                approaches=audit["exported_approaches"], bound_objects=audit["exported_entities"],
                context=audit["context_landmarks"], unassigned=audit["context_without_region"],
                portals=portals, versions=input_versions(cfg, sc))


def partition(info, attachment):
    """Split by native connectivity, before consulting any route labels."""
    train = set(info["train"])
    if len(train) != 61 or train.intersection(info["unseen"]):
        raise ValueError("Invalid training buildings")
    held, used, disconnected = set(info["held_out_rxr"]), set(), set()
    tasks = defaultdict(dict)
    for src in SOURCES:
        for eid, row in attachment[src].items():
            sc = row["scene"]
            if (sc not in train or eid in used or eid in held or not row["attached"]
                    or eid.startswith("rxr/") != (src == "rxr")):
                raise ValueError("Invalid, held out or duplicate instruction")
            used.add(eid)
            if not row["native_connected"]:
                if row["reachable"]:
                    raise ValueError("Native connectivity and graph disagree")
                disconnected.add(eid)
            elif not row["reachable"] or row["stops"] <= 0:
                raise ValueError("Repair graph coverage before training")
            else:
                tasks[sc][eid] = src
    if (len(held) != 9 or len(used) != 30806 or tasks.keys() != train
            or any(len(attachment[s]) != n for s, n in zip(SOURCES, (10819, 19987)))):
        raise ValueError("Incomplete English training pool")
    return tasks, disconnected


def segment(index, nodes, stops, budget):
    """Use an exact minimum-leg decomposition of the reprojected walk."""
    from keypoint_paths import teaching_plan
    from keypoint_plan_train import waypoint_sets
    route, end, cost = teaching_plan(index.graph, tuple(nodes))
    if (list(route) != nodes or not 1 <= len(nodes)-1 <= budget or route[-1] not in stops
            or not set(stops) <= index.column.keys()):
        raise ValueError("Unverified walk or endpoints")
    positions = [0]
    while positions[-1] != len(route)-1:
        i = positions[-1]
        j = max(k for k in range(i+1, end[i]+1) if cost[k]+1 == cost[i])
        if index.path(route[i], route[j]) != nodes[i+1:j+1]:
            raise ValueError("Executor bypassed an arrival")
        positions.append(j)
    # A site merely passing the 3 m scorer need not follow the instruction.
    # Keep those sites for scoring, not as alternative final turns.
    choices = waypoint_sets(SimpleNamespace(route=route, end=end), positions, index, [route[-1]], budget)
    labels = [index.column[route[j]] for j in positions[1:]]
    if len(labels) != cost[0] or any(y not in group for y, group in zip(labels, choices, strict=True)):
        raise ValueError("Missing action choices")
    return dict(route=nodes, labels=labels, choices=choices, stops=stops)


def scene_labels(args):
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph
    from keypoint_paths import PointIndex
    from rxr_fit_pool import jobs

    cfg, sc, tasks, research, out = args
    index = PointIndex(GeometryGraph.load(cfg, sc))
    walks = read(research / ROUTES / f"{sc}.json")
    stops = read(research / STOPS / f"{sc}.json")
    if stops.keys() != tasks.keys():
        raise ValueError("Mismatched physical coverage")
    cache, result, excluded = {}, {}, {}
    for src, e in jobs(sc):
        exit_if_paused(out)
        i = e["id"]
        row = walks[src][i]
        if (e["scene"] != sc or row["trajectory"] != str(e["trajectory"])
                or src not in SOURCES or (i in tasks) != (row["status"] != "native_disconnected")):
            raise ValueError(f"Inconsistent source for {sc}/{i}")
        if i not in tasks:
            continue
        if row["status"] != "aligned":
            excluded[i] = row["status"]
            continue
        if tasks[i] != src or row["route"][0] != row["node"] or i in result:
            raise ValueError(f"Start or dataset changed in {sc}/{i}")
        key = tuple(row["route"]), tuple(stops[i])
        if key not in cache:
            cache[key] = segment(index, row["route"], stops[i], cfg["policy"]["edge_budget"])
        result[i] = dict(source=src, text=e["text"], rotation=e["rotation"],
                         trajectory=str(e["trajectory"]), **cache[key])
    if result.keys() | excluded.keys() != tasks.keys():
        raise ValueError("Missing route disposition")
    path = out / "labels" / f"{sc}.json"
    path.write_text(json.dumps(result, allow_nan=False))
    return sc, Counter(r["source"] for r in result.values()), excluded, sum(len(r["labels"]) for r in result.values())


def build(research, roster, out, workers=4):
    from cognitive_vln.semantic.navigation_protocol import OFFICIAL_PROTOCOL

    complete = research / COMPLETE
    cfg = read(complete / "data/config.json")
    info = read(roster / "english.json")
    meta = read(complete / "graphs.json")
    if (meta["protocol"] != OFFICIAL_PROTOCOL or cfg["data"]["surface_protocol"] != OFFICIAL_PROTOCOL
            or Path(cfg["run"]) != complete or cfg["policy"]["edge_budget"] != 117
            or cfg["navigation"]["success_m"] != 3
            or set(info["train"]) != set(meta["splits"]["train"])
            or set(info["unseen"]) != set(meta["splits"]["val_unseen"])):
        raise ValueError("Incompatible graph or study configuration")
    tasks, disconnected = partition(info, read(complete / "attachment.json")["entries"])
    for folder, scenes in ((ROUTES, meta["maps"]), (STOPS, tasks)):
        evidence = research / folder
        report = read(evidence / "summary.json")
        if (read(evidence / "done.exit") or report["complete"] != str(complete)
                or report["graphs"] != {sc: properties(complete / "data" / f"{sc}.graph") for sc in scenes}):
            raise ValueError("Stale physical evidence")
    for name in ("labels", "data", "paired"):
        (out / name).mkdir()
    # Only the fixed probe ID lists and language features survive the old experiment.
    for rel in ("english.json", "paired/english.json"):
        (out / rel).write_bytes((roster / rel).read_bytes())
    for path in (complete / "data").iterdir():
        if path.name != "config.json":
            (out / "data" / path.name).symlink_to(path.resolve(strict=True))
    cfg["run"] = str(out)
    (out / "data/config.json").write_text(json.dumps(cfg, indent=2))
    inventory = {}
    for sc, record in meta["maps"].items():
        exit_if_paused(out)
        inventory[sc] = check_landmarks(cfg, sc, record)
    print("Verified map inventory", sum(row["kept"] for row in inventory.values()), flush=True)
    counts = Counter()
    rejected = {}
    total = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sc, number, missing, points in pool.map(
                scene_labels, [(cfg, sc, tasks[sc], research, out) for sc in sorted(tasks)]):
            counts.update(number)
            rejected.update(missing)
            total += points
            print(sc, dict(number), points, flush=True)
    if sum(counts.values()) + len(disconnected) + len(rejected) != 30806:
        raise ValueError("Missing training instructions")
    proof = dict(complete=str(complete), coverage=counts, used=sum(counts.values()), points=total,
                 held_out=info["held_out_rxr"], disconnected=sorted(disconnected), excluded=rejected,
                 graphs=read(research / ROUTES / "summary.json")["graphs"], inventory=inventory,
                 labels={sc: properties(out / "labels" / f"{sc}.json") for sc in tasks})
    (out / "coverage.json").write_text(json.dumps(proof, indent=2))
    print(counts, total, Counter(rejected.values()), flush=True)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
