"""Verify the two independent selection rules and archive the high-level run."""

import gzip
import json
import math
import pickle
import zipfile
from pathlib import Path

from ..static_map.common import load
from ..static_map.selection import best
from .config import SPLITS, config, directory, parser, read, static_source, write
from .evaluate import headline
from .export import restore
from .geometry_graph import GeometryGraph
from .series import validation_rank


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
                    for x, (event, node) in zip(trace["samples"], trace["events"]):
                        sequence.append(
                            dict(
                                node=node,
                                position=x["position"],
                                rotation=x["rotation"],
                                event=event.tolist(),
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
            if entry["start"] != nodes[0] or len(nodes) - 1 > limit:
                raise ValueError("Route budget or start mismatch")
            length = 0.0
            points = [graph.xyz[nodes[0]].tolist()]
            offset = 0
            status = None
            for d in run["decisions"]:
                u = nodes[offset]
                options = graph.waypoints(u)
                ids = [graph.ids[v] for v in options]
                logits = d["move_logits"]
                if (
                    status is not None
                    or d["edge_index"] != offset
                    or d["node"] != graph.ids[u]
                    or d["candidates"] != ids
                    or len(logits) != len(ids)
                ):
                    raise ValueError("Invalid decision position or candidates")
                if d["stop_probability"] >= threshold:
                    status = "STOP"
                elif not options:
                    status = "NO_WAYPOINT"
                if status:
                    if d["decision"] != status or d["selected"] is not None:
                        raise ValueError("Invalid terminal decision")
                    continue
                selected = ids[logits.index(max(logits))]
                if d["decision"] != "GO_TO" or d["selected"] != selected:
                    raise ValueError("Waypoint score mismatch")
                for v in options[index[selected]].hops:
                    if offset == limit:
                        status = "MOVE_LIMIT"
                        break
                    if offset + 1 >= len(nodes) or nodes[offset + 1] != v:
                        raise ValueError("Deviated from selected path")
                    edge = graph.edge(nodes[offset], v)
                    offset += 1
                    length += edge.length
                    points.extend(edge.path[1:])
            if status is None or status != run["status"] or offset != len(nodes) - 1:
                raise ValueError("Incomplete execution record")
            if points != run["path"] or not math.isclose(length, run["length_m"]):
                raise ValueError("Recorded path differs from selected edges")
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


def static_summary(c, training):
    root = Path(c["data"]["memory_root"]).parent
    manifest = read(root / "export_manifest.json")
    source = static_source(c)
    history = read(root / "history.json")
    splits = read(root / "split_manifest.json")
    scenes = {s for split in splits.values() for s in split}
    if (
        training["static_source"] != source
        or best(history) != source["epoch"]
        or set(manifest["files"]) != scenes
        or set(read(root / "memory_access_report.json")) != scenes
    ):
        raise ValueError("Static export does not match the selected encoder")
    metrics = {}
    for split in ("train", "val", "test"):
        evaluation = read(root / f"evaluation_{split}.json")
        if any(
            evaluation["metadata"][k] != source[k]
            for k in ("epoch", "run_id", "checkpoint_hash")
        ):
            raise ValueError("Stale static evaluation")
        metrics[split] = dict(
            clean_loss=evaluation["clean_loss"], metrics=evaluation["metrics"]
        )
    sizes = read(root / "parameters.json")
    policy = training["parameters"]
    total = sum(sizes[k] for k in ("encoder", "heads", "frozen_text")) + policy["total"]
    return dict(
        source=source,
        buildings={s: len(v) for s, v in splits.items()},
        parameters=dict(**sizes, online=policy, total_including_decoders=total),
        metrics=metrics,
        encoding={
            k: manifest[k]
            for k in (
                "encoding_total_s",
                "encoding_peak_extra_gpu_bytes",
                "encoder_resident_bytes",
                "total_bytes",
            )
        },
        training_peak_gpu_bytes=max(
            row["training"]["gpu_peak_bytes"] or 0 for row in history
        ),
    )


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
    closed = max(epochs, key=lambda row: validation_rank(row["rollout"]))
    result = dict(
        condition="图上沿最短通行路径执行的多跳几何选点结果",
        static_metrics_scope="Nav2 initialization before navigation training",
        map_frozen=c["training"]["freeze_map_backbone"],
        coverage=read(directory(c) / "coverage.json"),
        budget=read(directory(c) / "budget.json"),
        epochs=len(epochs),
        static_map=static_summary(c, read(out / "training.json")),
        policy_training_peak_gpu_bytes=max(row["peak_bytes"] for row in epochs),
        checkpoints={},
    )
    for name, expected in (("best_supervised", single), ("best_rollout", closed)):
        file = out / (name + ".pt")
        model, resolved = restore(file, c, "cpu")
        if model.parameter_counts() != result["static_map"]["parameters"]["online"]:
            raise ValueError("Incorrect parameter report")
        epoch = load(file)["epoch"]
        threshold = resolved["policy"]["stop_threshold"]
        if (
            epoch != expected["epoch"]
            or threshold != expected["val_unseen"]["threshold"]
        ):
            raise ValueError("Wrong checkpoint")
        folder = out / "rollouts" / "val_unseen" / name
        rollout = read(folder / "rollout.json")
        if validation_rank(rollout) != validation_rank(expected["rollout"]):
            raise ValueError("Deployment rollout differs from full selection rollout")
        if (
            rollout["epoch"] != epoch
            or rollout["threshold"] != threshold
            or rollout["max_moves"] != resolved["navigation"]["max_moves"]
            or check_paths(c, folder, threshold, resolved["navigation"]["max_moves"])
            != rollout["counts"]["success"]
        ):
            raise ValueError("Rollout success mismatch")
        teacher = {}
        for split in ("val_unseen", "val_seen"):
            t = read(out / f"{name}-{split}-teacher.json")
            if (
                t["threshold"] != threshold
                or t["move"] != result["coverage"][split]["move"]
                or t["covered"] != result["coverage"][split]["covered"]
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
        static = Path(c["data"]["memory_root"]).parent
        for name in (
            "resolved_config.json",
            "parameters.json",
            "split_manifest.json",
            "field_coverage.json",
            "index_validation.json",
            "history.json",
            "evaluation_train.json",
            "evaluation_val.json",
            "evaluation_test.json",
            "memory_access_report.json",
            "export_manifest.json",
            "encoder_only.pt",
            "diagnostic_heads.pt",
        ):
            z.write(static / name, "static_map/" + name)
        for file in [
            Path(path),
            Path("configs/static_map_indexed.json"),
            Path("docs/static_map.md"),
            Path("requirements-static-map.txt"),
            Path("requirements-static-map-text.txt"),
            Path("scripts/train_static_map_indexed.sh"),
            Path("tests/test_static_map_indexed.py"),
            *Path("cognitive_vln/static_map").glob("*.py"),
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
