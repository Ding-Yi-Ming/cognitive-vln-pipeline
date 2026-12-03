"""Evaluate a frozen visual Qwen policy with egocentric actions and no map."""
import argparse
from collections import Counter
import json
from math import dist, isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

from PIL import Image, ImageDraw

from .habitat import Habitat, MOVES
from .io import file_digest, read_json, write_json
from .pipeline.cli import annotation, immutable, locked, runtime, scene, task_from, write_jsonl
from .v3.evaluate import evaluate_trajectory, write_table
from .worker import ModelWorker


# Positive angles turn left. Each pair specifies an exact turn and then a straight movement.
MOTION = {
    "A": (0, .5), "B": (0, 1.25), "C": (0, 2.5),
    "D": (45, .75), "E": (-45, .75),
    "F": (90, 1.5), "G": (-90, 1.5),
    "H": (90, 0.), "I": (-90, 0.), "J": (180, 0.),
}
STOP = "K"
VIEW_ORDER = ("front", "left", "back", "right")
SYSTEM = ("You control a camera robot indoors. Follow the instruction using the live images "
          "and what the robot actually did. Choose exactly one action letter. "
          "Select STOP when the robot has reached the requested stopping position.")


def motion_labels():
    labels = {}
    for code, (angle, meters) in MOTION.items():
        turn = "turn around 180 degrees" if angle == 180 else (
            f'turn {"left" if angle>0 else "right"} {abs(angle)} degrees' if angle else "")
        advance = f"move forward {meters:g} m" if meters else ""
        labels[code] = " then ".join(part for part in (turn, advance) if part)
    return {**labels, STOP: "STOP and finish the instruction"}


def panorama(observation, destination):
    """Compose the current four camera views without adding semantic annotations."""
    if "views" not in observation:
        Image.fromarray(observation["rgb"]).save(destination,quality=92)
        return
    width, height = 320, 240
    image = Image.new("RGB", (width*2, height*2))
    draw = ImageDraw.Draw(image)
    for index, camera in enumerate(VIEW_ORDER):
        x, y = (index % 2)*width, (index//2)*height
        picture = Image.fromarray(observation["views"][camera]["rgb"]).resize((width, height), Image.Resampling.LANCZOS)
        image.paste(picture, (x, y))
        draw.rectangle((x, y, x+54, y+14), fill="black")
        draw.text((x+3, y+1), camera.upper(), fill="white")
    image.save(destination, quality=92)


def command_request(instruction, history, image, labels, panoramic=True):
    observations = json.dumps(history, ensure_ascii=False, separators=(",", ":"))
    choices = "\n".join(f"{code}. {action}" for code, action in labels.items())
    view = ("The image shows FRONT (upper left), LEFT (upper right), BACK (lower left), "
              "and RIGHT (lower right), relative to the robot's current facing direction.\n" if panoramic else
              "The image shows only the robot's current forward RGB camera. Turn to look elsewhere.\n")
    prompt = (view +
              f"Instruction: {instruction}\n"
              f"Actual previous actions: {observations}\n"
              f"Available actions:\n{choices}\nBest letter:")
    return {"ids": list(labels), "system": SYSTEM, "prompt": prompt, "image": str(image)}


def execute(sim, observation, motion, travel, limits):
    angle, meters = motion
    rotations = int(abs(angle)/MOVES["turn_left"])
    turns = ["turn_left" if angle > 0 else "turn_right"]*rotations
    advance = ["move_forward"]*int(meters/MOVES["move_forward"])
    executed_turn = 0
    moved = 0.
    result = "executed"
    for action in (*turns, *advance):
        if len(sim.steps)-1 >= limits["max_actions"] or travel+moved >= limits["max_travel_m"]:
            result = "budget"
            break
        start = sim.steps[-1]["position"]
        observation = sim.step(action)
        step = sim.steps[-1]
        if action == "move_forward":
            distance = dist(start, step["position"])
            moved += distance
            if step["collided"] or distance < .06:
                result = "collision" if step["collided"] else "blocked"
                break
        else:
            executed_turn += 15 if action=="turn_left" else -15
    return observation, moved, {"turn_deg_left_positive": executed_turn,
                               "advanced_m": round(moved, 3), "result": result}


def navigate(sim, task, worker, limits, decisions_limit, images):
    start = perf_counter()
    observation = sim.reset(task.start, task.rotation)
    labels = motion_labels()
    history, logs = [], []
    travel = 0.
    terminal = "decision_budget"
    images.mkdir(parents=True, exist_ok=True)
    for index in range(decisions_limit):
        if len(sim.steps)-1 >= limits["max_actions"] or travel >= limits["max_travel_m"]:
            terminal = "action_or_distance_budget"
            break
        image = images/f"{index:02d}.jpg"
        panorama(observation, image)
        request = command_request(task.instruction, history, image, labels, "views" in observation)
        scoring = worker.call(request)
        scores = scoring["scores"]
        if set(scores) != set(labels) or not all(map(isfinite, scores.values())):
            raise RuntimeError("Qwen did not return a finite logit for each action")
        selected = max(labels, key=scores.__getitem__)
        row = {"index": index, "input": request, "scoring": scoring, "selected_id": selected,
               "action": labels[selected], "action_index_start": len(sim.steps)-1}
        logs.append(row)
        if selected == STOP:
            terminal = "stop"
            row.update(result="stop", action_index_end=len(sim.steps)-1)
            break
        observation, moved, executed = execute(sim, observation, MOTION[selected], travel, limits)
        travel += moved
        row.update(executed=executed, result=executed["result"], action_index_end=len(sim.steps)-1)
        history.append({"action": labels[selected], **executed})
        if executed["result"] == "budget":
            terminal = "action_or_distance_budget"
            break
    return {"steps": sim.steps, "decisions": logs, "terminal": terminal, "stopped": terminal=="stop",
            "seconds": perf_counter()-start,
            "llm": {"calls": len(logs),
                    "input_tokens": sum(d["scoring"]["input_tokens"] for d in logs),
                    "compute_seconds": sum(d["scoring"]["seconds"] for d in logs)}}


def summarize(out, rows):
    thresholds = {}
    for radius in ("3", "0.75"):
        stats = [r["threshold_metrics"][radius] for r in rows]
        thresholds[radius] = {
            k: mean(values) if (values:=[m[k] for m in stats if m[k] is not None]) else None
            for k in ("sr", "spl", "ne_m", "osr", "ndtw", "sdtw", "path_m", "collision_count")
        }
        thresholds[radius]["wrong_stop_count"] = sum(m["wrong_stop"] for m in stats)
    calls = sum(r["llm"]["calls"] for r in rows)
    tokens = sum(r["llm"]["input_tokens"] for r in rows)
    seconds = sum(r["llm"]["compute_seconds"] for r in rows)
    summary = {"episodes": len(rows), "threshold_metrics": thresholds,
               "terminal": dict(Counter(r["terminal"] for r in rows)),
               "model_calls": calls, "total_input_tokens": tokens, "total_model_seconds": seconds,
               "input_tokens_per_model_decision": tokens/max(1, calls),
               "seconds_per_model_decision": seconds/max(1, calls)}
    write_json(out/"summary.json", summary)
    write_table(out/"metrics.csv", [
        {"id": r["episode_id"], "terminal": r["terminal"], **r["llm"],
         **{f"{key}@{radius}m": value for radius, metrics in r["threshold_metrics"].items()
            for key, value in metrics.items()}} for r in rows])
    write_jsonl(out/"student_trajectories.jsonl", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/v3.json")
    parser.add_argument("--split", default="artifacts/v2-five/capture/split.json")
    parser.add_argument("--weights", nargs="+", default=["models/Qwen3.5-0.8B", "models/Qwen3.5-2B"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = read_json(args.config)
    split = read_json(args.split)
    tasks = split["evaluation"]
    if len(tasks)!=20 or len({r["trajectory_id"] for r in tasks})!=20 or split["scene"]!=cfg["scene"]:
        raise ValueError("expected all 20 held-out tasks in the configured scene")
    assets = scene(cfg)
    root = Path(args.output).resolve()
    limits = {key: cfg["execution"][key] for key in ("max_actions", "max_travel_m")}
    decision_limit = cfg["decision"]["max_decisions"]
    protocol = {"source": runtime(), "scene": assets.identity(), "split_sha256": file_digest(args.split),
                "annotation_sha256": file_digest(cfg["annotation"]), "reference_sha256": file_digest(cfg["reference"]),
                "episode_ids": [r["id"] for r in tasks], "thresholds_m": [3., .75], "sensor": cfg["sensors"],
                "online_observation": ("current labeled RGB panorama" if cfg["sensors"].get("panoramic") else "current front RGB")+" and executed egocentric action history",
                "limits": {**limits, "max_decisions": decision_limit}, "model_choice": "argmax of action letter logits",
                "moves": motion_labels(), "system": SYSTEM}
    root.mkdir(parents=True, exist_ok=True)
    immutable(root/"protocol.json", protocol)
    # The policy receives only the task instruction and starting pose. Goals and references are for scoring.
    goals = {str(r["episode_id"]): r["goals"][0]["position"] for r in annotation(cfg["annotation"])["episodes"]}
    reference = annotation(cfg["reference"])
    with Habitat(assets.path, cfg["seed"], cfg["gpu"], sensors=cfg["sensors"]) as sim:
        for weight_path in args.weights:
            out = root/Path(weight_path).name
            with locked(out), ModelWorker(cfg["student"]["model_python"], "qwen-rank", weight_path,
                                          out/"worker.log", timeout=180) as worker:
                immutable(out/"model.json", worker.meta)
                rows = []
                for episode in tasks:
                    eid = episode["id"]
                    target = out/"episodes"/f"{eid}.json"
                    if target.exists():
                        row = read_json(target)
                    else:
                        row = navigate(sim, task_from(episode), worker, limits, decision_limit, out/"rgb"/eid)
                        row.update(episode_id=eid, instruction=episode["instruction"],
                                   threshold_metrics=evaluate_trajectory(sim, row, goals[eid], reference[eid]["locations"]))
                        write_json(target, row)
                    rows.append(row)
                    summarize(out, rows)
                    print(f'{out.name} {eid:>5s} {row["terminal"]:24s} '
                          f'SR3={row["threshold_metrics"]["3"]["sr"]} calls={row["llm"]["calls"]}', flush=True)


if __name__ == "__main__":
    main()
