"""Entry points for the persistent RGB-D navigation experiment."""
import argparse
import csv
import fcntl
import gzip
import importlib.metadata
import json
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from math import dist, isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

from PIL import Image, ImageDraw

from ..habitat import Habitat
from ..io import digest, file_digest, read_json, relpath, write_json
from ..metrics import navigation_metrics
from ..scene_assets import resolve_scene_assets
from ..worker import ModelWorker
from .navigation import Task, run_navigation
from .teacher import Teacher
from .world import World


def annotation(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def select(cfg):
    groups = defaultdict(list)
    for row in annotation(cfg["annotation"])["episodes"]:
        if row["scene_id"].removeprefix("data/scene_datasets/") == cfg["scene"]:
            groups[str(row["trajectory_id"])].append(row)
    rng = random.Random(cfg["seed"])
    ids = sorted(groups)
    rng.shuffle(ids)
    count = cfg["mapping_tasks"] + cfg["evaluation_tasks"]
    if len(ids) < count:
        raise ValueError(f"scene has {len(ids)} distinct annotated trajectories; requested {count}")

    def manifest(keys):
        result = []
        for tid in keys:
            row = rng.choice(sorted(groups[tid], key=lambda r: str(r["episode_id"])))
            result.append({"id": str(row["episode_id"]), "trajectory_id": tid,
                           "start": row["start_position"], "rotation": row["start_rotation"],
                           "instruction": row["instruction"]["instruction_text"]})
        return result

    n = cfg["mapping_tasks"]
    mapping_rows=manifest(ids[:n])
    evaluation_rows=manifest(ids[n:count])
    pool_size=max(n,cfg["mapping"].get("candidate_pool_size",n))
    # Reserve extra mapping candidates only AFTER the unchanged held-out selection.
    mapping_rows+=manifest(ids[count:count+pool_size-n])
    return {"dataset": "R2R-CE-v1-3", "split": cfg["dataset_split"], "seed": cfg["seed"], "scene": cfg["scene"],
            "available_route_groups": len(groups), "annotation_sha256": file_digest(cfg["annotation"]),
            "selection": "shuffle distinct official trajectory IDs without consulting goals or references",
            "mapping": mapping_rows, "evaluation": evaluation_rows,
            **({"mapping_execution_budget":n} if pool_size>n else {})}


def runtime():
    src = Path(__file__).resolve().parents[1]
    return {"python": sys.version.split()[0], "source_sha256": digest({
        str(path.relative_to(src)): file_digest(path) for path in sorted(src.rglob("*.py"))})}


def scene(cfg):
    return resolve_scene_assets(relpath(cfg["scene_root"], cfg["scene"]))


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as run_lock:
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"run directory is already in use: {root}") from None
        yield


def immutable(path, value):
    if path.is_file() and read_json(path) != value:
        raise ValueError(f"run config differs; choose a new output directory: {path.parent}")
    if not path.is_file():
        write_json(path, value)


def task_from(row):
    return Task(row["start"], row["rotation"], row["instruction"])


def package_task(row, identity, result):
    return {"episode_id": row["id"], "trajectory_id": row["trajectory_id"], "instruction": row["instruction"],
            **identity, **result}


def build(args, cfg):
    root = Path(args.output).resolve()
    asset = scene(cfg)
    split = select(cfg)
    if not 0 <= args.tasks <= cfg["mapping_tasks"]:
        raise ValueError("mapping task count is outside the frozen split")
    provenance = {"teacher_mode": args.teacher, "selector": split["selection"], "uses_global_pathfinder": False,
                  "annotation_sha256": split["annotation_sha256"], "seed": cfg["seed"]}
    with locked(root), ExitStack() as stack:
        teacher = Teacher(args.teacher, cfg["teacher"], root, args.replay_cache)
        provenance["teacher_model"] = teacher.model
        det = cfg["mapping"]["detector_weights"]
        immutable(root / "run_config.json", {"config": cfg, "runtime": runtime(), "mode": "build", "provenance": provenance,
                                            "detector": None if args.no_detector else file_digest(det),
                                            "scene": asset.identity()})
        immutable(root / "split.json", split)
        world = World(cfg["scene"], cfg["mapping"], cfg["sensors"], asset.identity())
        detector = (stack.enter_context(ModelWorker(cfg["student"]["model_python"], "detector", det,
                                                    root / "detector.log")) if args.tasks and not args.no_detector else None)
        if not (root / "snapshot-00/map.json").is_file():
            world.save(root / "snapshot-00", 0, provenance)
        if args.tasks:
            sim = stack.enter_context(Habitat(asset.path, cfg["seed"], cfg["gpu"], sensors=cfg["sensors"]))
        summary = []
        for i, row in enumerate(split["mapping"][:args.tasks], 1):
            target = root / f"snapshot-{i:02d}"
            task_log = root / "teacher_episodes" / f"{i:02d}.json"
            if (target / "map.json").is_file():
                world = World.load(target / "map.json")
                record = read_json(task_log)
            else:
                before = teacher.stats()
                result = run_navigation(sim, task_from(row), world, cfg, "F", teacher=teacher, map_root=root, detector=detector)
                after = teacher.stats()
                cost = {key: after[key] - before[key] for key in ("gpt_calls", "cache_hits", "fallback_decisions",
                                                                 "gpt_seconds", "prompt_tokens", "completion_tokens")}
                cost["estimated_usd"] = None if after["estimated_usd"] is None else after["estimated_usd"] - (before["estimated_usd"] or 0)
                record = package_task(row, {"seed": cfg["seed"], "teacher_mode": args.teacher, "cost": cost}, result)
                record["travel_m"] = sum(dist(a["position"], b["position"]) for a, b in zip(result["steps"], result["steps"][1:]))
                write_json(task_log, record)
                world.save(target, i, provenance)
            coverage = read_json(target / "map.json")["coverage"]
            summary.append({key: record[key] for key in ("episode_id", "trajectory_id", "travel_m", "terminal",
                            "observations", "invalid_observations", "detector_calls", "detector_errors", "scan_actions",
                            "seconds", "cost")} | {"snapshot": i, **coverage})
            print(f"snapshot-{i:02d}  episode {row['id']}  {record['terminal']}  {record['travel_m']:.2f} m  "
                  f"{coverage['directed_edges']} directed edges", flush=True)
        write_json(root / "mapping_metrics.json", summary)
        write_jsonl(root / "teacher_trajectories.jsonl",
                    (read_json(root / "teacher_episodes" / f"{i:02d}.json") for i in range(1, args.tasks + 1)))


def write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def recall(logs, reference):
    """Fraction of decisions offering a path toward the next reference progress point."""
    result = []
    index = 0
    for log in logs:
        pos = log["position"]
        index = min(range(index, len(reference)), key=lambda j: dist(pos, reference[j]))
        if index == len(reference) - 1:
            continue
        target = next((p for p in reference[index+1:] if dist(p, reference[index]) >= .5), reference[-1])
        direct = dist(pos, target)
        if direct > 2. or direct < .24:
            continue
        allowed = [c for c in log["candidates"] if c["id"] not in log["masked_ids"] and c["kind"] in {"known", "frontier"}]
        hit = any(direct - min(dist(p, target) for p in c["path"][1:]) >= min(.24, direct / 2)
                  for c in allowed if len(c["path"]) > 1)
        result.append(int(hit))
    return {"candidate_recall": mean(result) if result else None, "candidate_recall_decisions": len(result)}


def score_episode(sim, row, reference, radius, run, data):
    steps = run["steps"]
    positions = {tuple(step["position"]) for step in steps}
    goal = row["goals"][0]["position"]
    errors = {p: sim.path(p, goal)[0] for p in positions}
    nearest = min(errors.values())
    last = errors[tuple(steps[-1]["position"])]
    first = errors[tuple(steps[0]["position"])]
    if not isfinite(first):
        raise ValueError(f"episode {data['episode_id']} has an unreachable annotated goal in this scene version")
    result = navigation_metrics(steps, run["stopped"], first, last, reference, radius)
    result.update(osr=int(nearest < radius), oracle_ne_m=nearest if isfinite(nearest) else None,
                  actions_with_stop=result["action_count"] + int(run["stopped"]),
                  **recall(run["decisions"], reference))
    map_coverage = data.get("map_reference_coverage", 0.)
    if result["sr"]:
        failure = None
    elif run["terminal"] == "invalid_observation":
        failure = "sensor_render"
    elif run["stopped"]:
        failure = "premature_stop"
    elif map_coverage < .4:
        failure = "low_map_coverage"
    elif result["candidate_recall"] is not None and result["candidate_recall"] < .5:
        failure = "candidate_recall"
    elif run["replans_after_failure"]:
        failure = "local_execution"
    else:
        failure = "ranking_or_budget"
    return {**result, "failure": failure, "start_geodesic_m": first}


def remove_teacher(world):
    world.entities = {ident: e for ident, e in world.entities.items() if e["source"] != "teacher"}
    for entity in world.entities.values():
        entity["attributes"] = [row for row in entity["attributes"] if row.get("source") != "teacher"]
    world.hypotheses.clear()
    world.relations.clear()
    for edge in world.edges.values():
        edge["events"] = world.edge_events(edge, include_teacher=False)


def metrics_tables(root, records):
    scalar = []
    for row in records:
        scalar.append({k: row[k] for k in ("episode_id", "trajectory_id", "level", "teacher_tasks", "terminal", "gpt_calls",
                                           "observations", "scan_actions", "turn_actions", "stage_conflicts", "replans_after_failure", "seconds",
                                           "map_reference_coverage", "unconfirmed_stages_at_stop")} |
                      row["metrics"] | {f"qwen_{k}": v for k, v in row["llm"].items()})
    if not scalar:
        return
    with (root / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scalar[0]))
        writer.writeheader()
        writer.writerows(scalar)
    groups = defaultdict(list)
    for row in scalar:
        groups[(row["teacher_tasks"], row["level"])].append(row)
    aggregate = []
    numeric = ("sr", "spl", "ne_m", "osr", "ndtw", "sdtw", "path_m", "action_count", "collision_count",
               "replans_after_failure", "candidate_recall", "map_reference_coverage", "qwen_calls", "qwen_output_tokens",
               "qwen_compute_seconds", "qwen_bypasses", "qwen_fallbacks")
    for (budget, level), rows in sorted(groups.items()):
        averages = {k: mean(vals) if (vals := [r[k] for r in rows if r[k] is not None]) else None for k in numeric}
        aggregate.append({"teacher_tasks": budget, "level": level, "episodes": len(rows), **averages,
                          "gpt_calls_total": sum(row["gpt_calls"] for row in rows),
                          "failure_counts": dict(Counter(row["failure"] for row in rows if row["failure"]))})
    write_json(root / "metrics.json", aggregate)


def evaluate(args, cfg):
    root = Path(args.output).resolve()
    split = read_json(Path(args.maps) / "split.json")
    if split != select(cfg):
        raise ValueError("mapping split differs from this configuration")
    if {row["trajectory_id"] for row in split["mapping"]} & {row["trajectory_id"] for row in split["evaluation"]}:
        raise ValueError("mapping and evaluation route groups overlap")
    asset = scene(cfg)
    identity = asset.identity()
    annotation_eval = {str(row["episode_id"]): row for row in annotation(cfg["annotation"])["episodes"]}
    reference_eval = annotation(cfg["reference"])
    maps = Path(args.maps)
    budgets = [int(v) for v in args.budgets.split(",")]
    levels = sorted(set(args.levels))
    if not levels or any(level not in "ABCDEF" for level in levels) or not budgets or min(budgets) < 0:
        raise ValueError("levels must use A–F and budgets must be nonnegative")
    cases = [(n, level) for n in sorted(set(budgets)) for level in levels
             if not args.budget_sweep or n == 1 or level == "F"]
    if not cases:
        raise ValueError("no requested evaluation cases")
    with locked(root), ExitStack() as stack:
        worker = None
        if args.scorer == "qwen":
            worker = stack.enter_context(ModelWorker(cfg["student"]["model_python"], "qwen-rank",
                                                    cfg["student"]["weights"], root / "qwen.log"))
        worker_meta = ({k: v for k, v in worker.meta.items() if k not in {"weights_allocated_mib", "torch_cpu_threads"}}
                       if worker else {"model": "rules", "parameters": 0})
        if worker:
            write_json(root / "model_runtime.json", worker.meta)
        immutable(root / "run_config.json", {
            "config": cfg, "runtime": runtime(), "mode": "evaluate", "cases": [list(x) for x in cases],
            "model": worker_meta, "map_source": args.semantic_source,
            "scene": identity, "split": split, "reference_sha256": file_digest(cfg["reference"]),
            "snapshots": {str(n): file_digest(maps / f"snapshot-{n:02d}" / "map.json") for n in {n for n, _ in cases}},
            "candidate_recall": "fraction of on-reference decisions with endpoint/polyline point advancing toward the next reference sample",
            "test_gpt_calls": 0, "pose": "Habitat ground-truth pose", "openai_teacher_in_policy": False})
        sim = stack.enter_context(Habitat(asset.path, cfg["seed"], cfg["gpu"], sensors=cfg["sensors"]))
        records = []
        for n, level in cases:
            map_path = maps / f"snapshot-{n:02d}" / "map.json"
            world = World.load(map_path)
            if world.identity != identity or world.scene != cfg["scene"]:
                raise ValueError("frozen map does not match current scene assets")
            if args.semantic_source == "detector":
                remove_teacher(world)
            for task in split["evaluation"]:
                episode_id = task["id"]
                target = relpath(root / "episodes", f"{n:02d}-{level}-{episode_id}.json")
                if target.is_file():
                    row = read_json(target)
                else:
                    result = run_navigation(sim, task_from(task), world, cfg, level, worker=worker)
                    reference = reference_eval[episode_id]["locations"]
                    coverage = mean(world.grid.state(p) == "free" for p in reference) if level != "A" else 0.
                    row = package_task(task, {"teacher_tasks": n, "level": level, "seed": cfg["seed"], "gpt_calls": 0,
                                               "model": worker_meta["model"], "map_sha256": file_digest(map_path),
                                               "map_reference_coverage": coverage}, result)
                    row["metrics"] = score_episode(sim, annotation_eval[episode_id], reference,
                                                   cfg["success_distance_m"], result, row)
                    write_json(target, row)
                    print(f"{n:02d}-{level}  episode {episode_id}  {row['terminal']:22} "
                          f"SR={row['metrics']['sr']}  NE={row['metrics']['ne_m']}  "
                          f"Qwen={row['llm']['calls']}", flush=True)
                records.append(row)
            write_jsonl(root / "student_trajectories.jsonl", records)
            metrics_tables(root, records)


def visualize(args, _cfg):
    data = read_json(args.map)
    world = World.load(args.map)
    cells = world.grid.as_dict()
    points = [p[:3] for p in cells["observed_cells"]] + cells["traversed_cells"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    levels = Counter(p[1] for p in points)
    selected = levels.most_common(1)[0][0] if levels and args.floor is None else args.floor
    points = [p for p in points if p[1] == selected]
    xmin, xmax = min((p[0] for p in points), default=0), max((p[0] for p in points), default=1)
    zmin, zmax = min((p[2] for p in points), default=0), max((p[2] for p in points), default=1)
    scale = min(16, 1300 / max(xmax - xmin + 1, zmax - zmin + 1))
    image = Image.new("RGB", (max(650, int((xmax - xmin + 1) * scale + 40)),
                             int((zmax - zmin + 1) * scale + 85)), "#161b24")
    draw = ImageDraw.Draw(image)
    text = f"{world.scene.split('/')[-1]} / {data['teacher_tasks']} map tasks / floor bin {selected}"
    draw.text((15, 12), text, fill="#ffffff")
    draw.text((15, 28), "Gray unknown  |  Blue free  |  Red occupied  |  Cyan directed edges  |  Gold landmarks", fill="#dde4f3")

    def xy(x, z):
        return (20 + (x - xmin) * scale, 58 + (z - zmin) * scale)

    for x, y, z, value in cells["observed_cells"]:
        if y == selected and value:
            a, b = xy(x, z)
            draw.rectangle((a, b, a+scale, b+scale), fill="#4d2330" if value > 0 else "#354e67")
    for x, y, z in cells["traversed_cells"]:
        if y == selected:
            a, b = xy(x, z)
            draw.rectangle((a, b, a+scale, b+scale), fill="#4e718b")

    def coord(p):
        return xy(p[0] / world.grid.cell_m, p[2] / world.grid.cell_m)

    for edge in world.edges.values():
        if all(world.grid.key(p)[1] == selected for p in (edge["polyline"][0], edge["polyline"][-1])):
            xy_path = [coord(p) for p in edge["polyline"]]
            draw.line(xy_path, fill="#51e1df", width=2)
            a, b = xy_path[-2:]
            x, y = b
            dx, dy = x-a[0], y-a[1]
            norm = (dx * dx + dy * dy) ** .5 or 1
            vx, vy = dx / norm, dy / norm
            draw.polygon([b, (x-7*vx-3*vy, y-7*vy+3*vx), (x-7*vx+3*vy, y-7*vy-3*vx)], fill="#b7ffff")
    for entity in world.entities.values():
        p = entity["position"]
        if p is not None and world.grid.key(p)[1] == selected:
            x, y = coord(p)
            draw.ellipse((x-3, y-3, x+3, y+3), fill="#ffe28a")
            draw.text((x+4, y-6), entity["category"][:22], fill="#ffe28a")
    if args.episode:
        record = read_json(args.episode)
        for a, b in zip(record["steps"], record["steps"][1:]):
            if world.grid.key(a["position"])[1] == world.grid.key(b["position"])[1] == selected:
                draw.line([coord(a["position"]), coord(b["position"])], fill="#f090ff", width=3)
        draw.text((15, 43), f"Magenta: episode {record['episode_id']}", fill="#f090ff")
    image.save(output)


def inspect(cfg):
    asset = scene(cfg)
    rows = [cfg["annotation"], cfg["reference"], cfg["student"]["weights"], cfg["mapping"]["detector_weights"]]
    packages = {}
    for name in ("habitat-sim", "numpy", "Pillow", "pydantic"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    # Habitat conda builds may omit wheel metadata.
    import habitat_sim
    packages["habitat-sim"] = habitat_sim.__version__
    print(json.dumps({"runtime": runtime(), "sim_packages": packages, "scene": str(asset.path),
                      "navmesh_is_environment_and_metrics_only": str(asset.navmesh),
                      "resources": {path: Path(path).exists() for path in rows},
                      "disk_free_gib": round(shutil.disk_usage(".").free / 2**30, 2),
                      "available_route_groups": select(cfg)["available_route_groups"],
                      "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                                             "--format=csv"], capture_output=True, text=True).stdout.strip()},
                     ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cognitive-vln pipeline")
    parser.add_argument("--config", default="configs/persistent-pipeline.json")
    parser.add_argument("--seed", type=int)
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("inspect-env")
    split = cmds.add_parser("split")
    split.add_argument("--output", required=True)
    mapping = cmds.add_parser("build-map")
    mapping.add_argument("--output", required=True)
    mapping.add_argument("--teacher", choices=["mock", "replay", "gpt"], default="mock")
    mapping.add_argument("--tasks", type=int, default=1)
    mapping.add_argument("--replay-cache")
    mapping.add_argument("--no-detector", action="store_true")
    validation = cmds.add_parser("validate-map")
    validation.add_argument("map")
    drawing = cmds.add_parser("visualize-map")
    drawing.add_argument("map")
    drawing.add_argument("--output", required=True)
    drawing.add_argument("--floor", type=int)
    drawing.add_argument("--episode")
    for cmd in ("run-student", "evaluate", "ablation"):
        eval_parser = cmds.add_parser(cmd)
        eval_parser.add_argument("--maps", required=True)
        eval_parser.add_argument("--output", required=True)
        eval_parser.add_argument("--scorer", choices=["qwen", "rules"], default="qwen")
        eval_parser.add_argument("--levels", default="ABCDEF" if cmd == "ablation" else "F")
        eval_parser.add_argument("--budgets", default="1")
        eval_parser.add_argument("--budget-sweep", action="store_true")
        eval_parser.add_argument("--semantic-source", choices=["all", "detector"], default="all")
    args = parser.parse_args(argv)
    cfg = read_json(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if not 3 <= cfg["planning"]["candidates"] <= 16 or not 1 <= cfg["planning"]["lookahead"] <= 3:
        parser.error("candidate count must be 3–16 and lookahead must be 1–3")
    if args.command == "inspect-env":
        inspect(cfg)
    elif args.command == "split":
        write_json(args.output, select(cfg))
    elif args.command == "build-map":
        build(args, cfg)
    elif args.command == "validate-map":
        world = World.load(args.map)
        frames = Path(args.map).resolve().parent.parent
        for observation in world.observations.values():
            for name in ("rgb", "depth"):
                if observation[name] is not None and not relpath(frames, observation[name]).is_file():
                    raise ValueError(f"missing observation evidence: {observation[name]}")
        print(json.dumps({"valid": True, "nodes": len(world.nodes), "edges": len(world.edges),
                          "entities": len(world.entities), "observations": len(world.observations)}))
    elif args.command == "visualize-map":
        visualize(args, cfg)
    else:
        evaluate(args, cfg)


if __name__ == "__main__":
    main()
