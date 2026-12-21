"""Verify the two independent selection rules and archive the high-level run."""

import gzip
import json
import math
import pickle
import zipfile
from pathlib import Path

from ..static_map.common import load
from .config import SPLITS, config, directory, parser, read, write
from .evaluate import headline
from .export import restore
from .geometry_graph import GeometryGraph


def archive_references(c):
    root = directory(c)
    destination = Path(c["run"]) / "reference-routes.jsonl.gz"
    with gzip.open(destination, "wt", compresslevel=3) as f:
        for split in SPLITS:
            for file in sorted(root.glob(split + "-*.pkl")):
                scene = file.stem.split("-")[-1]
                with file.open("rb") as source:
                    records = pickle.load(source)
                ids = {}
                for eid, _, trace in records:
                    ids.setdefault(id(trace), []).append(eid)
                for _, _, trace in records:
                    episodes = ids.pop(id(trace), None)
                    if not episodes:
                        continue
                    sequence = []
                    for x, (event, node, regions) in zip(
                        trace["samples"], trace["events"]
                    ):
                        sequence.append(
                            dict(
                                node=node,
                                position=x["position"],
                                rotation=x["rotation"],
                                event=event.tolist(),
                                traversed_regions=regions,
                                candidates=x["candidate_ids"],
                                targets=x["label"],
                            )
                        )
                    f.write(
                        json.dumps(
                            dict(
                                split=split,
                                scene=scene,
                                episodes=episodes,
                                invalid=trace["invalid"],
                                anchor_indices=trace["indices"],
                                states=sequence,
                            ),
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        + "\n"
                    )
    return destination


def check_paths(c, folder, threshold, limit):
    entries = read(directory(c) / "val_unseen-episodes.json")
    scene = None
    success = 0
    with gzip.open(folder / "trajectories.jsonl.gz", "rt") as f:
        for line in f:
            run = json.loads(line)
            entry = entries.pop(run["episode"])
            if scene != run["scene"]:
                scene = run["scene"]
                graph = GeometryGraph.load(c, scene)
                index = {s: i for i, s in enumerate(graph.ids)}
            if scene != entry["scene"]:
                raise ValueError("Scene mismatch")
            nodes = [index[k] for k in run["nodes"]]
            if not nodes:
                if (
                    entry["start"] is not None
                    or run["status"] != "NO_ATTACHMENT"
                    or run["metrics"]["success"]
                ):
                    raise ValueError("Invalid attachment failure")
                continue
            if (
                entry["start"] != nodes[0]
                or len(nodes) - 1 > limit
                or len(run["decisions"]) != len(nodes)
            ):
                raise ValueError("Route budget or start mismatch")
            length = 0.0
            points = [graph.xyz[nodes[0]].tolist()]
            for i, (d, u) in enumerate(zip(run["decisions"], nodes)):
                if d["node"] != graph.ids[u] or d["candidates"] != [
                    graph.ids[v] for v in graph.neighbors(u)
                ]:
                    raise ValueError("Incomplete neighbor list")
                if (d["stop_probability"] >= threshold) != (d["decision"] == "STOP"):
                    raise ValueError("Invalid STOP decision")
                if i + 1 < len(nodes):
                    v = nodes[i + 1]
                    if d["decision"] != "GO_TO" or d["selected"] != graph.ids[v]:
                        raise ValueError("Decision mismatch")
                    edge = graph.edge(u, v)
                    length += edge.length
                    points.extend(edge.path[1:])
            if points != run["path"] or not math.isclose(length, run["length_m"]):
                raise ValueError("Recorded path differs from selected edges")
            status = run["status"]
            if status == "MOVE_LIMIT":
                if len(nodes) - 1 != limit or d["decision"] != "GO_TO":
                    raise ValueError("Invalid budget failure")
            elif status != d["decision"] or status not in ("STOP", "NO_NEIGHBOR"):
                raise ValueError("Invalid terminal decision")
            ne = run["metrics"]["ne"]
            ok = (
                status == "STOP"
                and ne is not None
                and ne < c["navigation"]["success_m"]
            )
            if ok != run["metrics"]["success"]:
                raise ValueError("Incorrect success")
            success += int(ok)
    if entries:
        raise ValueError("Missing rollout episodes")
    return success


def report(c):
    out = Path(c["run"])
    epochs = [
        json.loads(line) for line in (out / "epochs.jsonl").read_text().splitlines()
    ]
    single = max(
        epochs,
        key=lambda row: (
            row["val_unseen"]["score"],
            -row["val_unseen"]["stop_bce"] - row["val_unseen"]["move_nll"],
        ),
    )
    closed = max(
        (row for row in epochs if row["rollout"]),
        key=lambda row: tuple(row["rollout"][k] for k in ("success", "spl", "ndtw")),
    )
    result = dict(
        condition="理想到达条件下的一跳几何选点结果",
        coverage=read(directory(c) / "coverage.json"),
        budget=read(directory(c) / "budget.json"),
        epochs=len(epochs),
        checkpoints={},
    )
    for name, expected in (("best_supervised", single), ("best_rollout", closed)):
        file = out / (name + ".pt")
        _, resolved = restore(file, c, "cpu")
        epoch = load(file)["epoch"]
        threshold = resolved["policy"]["stop_threshold"]
        if (
            epoch != expected["epoch"]
            or threshold != expected["val_unseen"]["threshold"]
        ):
            raise ValueError("Wrong checkpoint")
        folder = out / "rollouts" / "val_unseen" / name
        rollout = read(folder / "rollout.json")
        if (
            check_paths(c, folder, threshold, resolved["navigation"]["max_moves"])
            != rollout["counts"]["success"]
        ):
            raise ValueError("Rollout success mismatch")
        teacher = {}
        for split in ("val_unseen", "val_seen"):
            t = read(out / f"{name}-{split}-teacher.json")
            if (
                t["threshold"] != threshold
                or t["move"] != result["coverage"][split]["move"]
                or t["move"] != t["covered"]
            ):
                raise ValueError("Teacher coverage or STOP threshold mismatch")
            teacher[split] = dict(headline(t), groups=t["group"])
        result["checkpoints"][name] = dict(
            epoch=epoch, threshold=threshold, teacher=teacher, rollout=rollout
        )
    write(out / "report.json", result)
    return result


def package(c, archive, path):
    root = Path(c["run"])
    with zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4
    ) as z:
        for name in (
            "report.json",
            "training.json",
            "fit.json",
            "epochs.jsonl",
            "data/coverage.json",
            "data/budget.json",
            "data/words/metadata.json",
            "best_supervised.pt",
            "best_rollout.pt",
            "validation-subset.json",
            "reference-routes.jsonl.gz",
        ):
            z.write(root / name, name)
        for pattern in (
            "*-teacher.json",
            "data/*-episodes.json",
            "rollouts/val_unseen/*/rollout*",
            "rollouts/val_unseen/*/trajectories.jsonl.gz",
            "monitor/*/rollout.json",
            "revision.txt",
            "policy_tests.log",
            "regression.log",
        ):
            for file in root.glob(pattern):
                z.write(file, file.relative_to(root))
        for file in [
            Path(path),
            Path("docs/map_point_policy.md"),
            Path("requirements-map-policy.txt"),
            Path("tests/test_map_policy.py"),
            *Path("cognitive_vln/map_policy").glob("*.py"),
        ]:
            z.write(file, "source/" + str(file))


if __name__ == "__main__":
    p = parser()
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    c = config(args.config)
    result = report(c)
    archive_references(c)
    if args.zip:
        package(c, args.zip, args.config)
    for name, r in result["checkpoints"].items():
        print(name, r["epoch"], r["threshold"], r["rollout"]["success"])
