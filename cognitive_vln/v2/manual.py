"""Collect five instructed traversals on one scene using a file-based interactive Teacher."""
import argparse
from collections import Counter
from pathlib import Path
from time import sleep

import numpy as np
from PIL import Image, ImageDraw

from ..habitat import Habitat, heading_vector, signed_turn
from ..io import read_json, write_json
from ..pipeline.cli import locked, scene, select, write_jsonl
from ..pipeline.planning import yaw_from_forward
from ..pipeline.world import Grid, clearance


def panorama(obs):
    return obs.get("views", {"front": obs})


def safe(grid, free, hit, a, b):
    points = clearance(a, b, grid.radius_m)
    start = grid.key(a)
    return all(key == start or key not in hit and (key in free or grid.state(point) == "free")
               for point, key in zip(points, map(tuple, grid.keys(points))))


class Recorder:
    def __init__(self, root, sim, cfg):
        self.root = root
        self.sim = sim
        self.cfg = cfg
        self.grid = Grid(.10, cfg["mapping"]["floor_bin_m"],
                         cfg["sensors"]["radius_m"] + cfg["mapping"]["safety_margin_m"])
        self.frames = []
        self.traces = []
        self.fresh = set(), set()
        self.failures = Counter()

    def integrate(self, obs):
        pose = self.sim.pose()
        free, hit = set(), set()
        for view, item in panorama(obs).items():
            a, b = self.grid.observe(item["depth"], self.sim.camera(view), pose["position"], 5.)
            free.update(a)
            hit.update(b)
        self.fresh = free - hit, hit

    def save(self, obs, episode, event):
        ident = f"f{len(self.frames):05}"
        folder = self.root / "observations" / ident
        folder.mkdir(parents=True)
        views = {}
        for view, item in panorama(obs).items():
            jpg, depth = folder / f"{view}.jpg", folder / f"{view}.npz"
            Image.fromarray(item["rgb"]).save(jpg, quality=91)
            np.savez_compressed(depth, depth=item["depth"])
            views[view] = {"rgb": str(jpg.relative_to(self.root)), "depth": str(depth.relative_to(self.root)),
                           "camera": self.sim.camera(view)}
        self.frames.append({"id": ident, "episode_id": episode, "event": event, "pose": self.sim.pose(),
                            "views": views})
        return ident

    def options(self):
        point = self.sim.pose()["position"]
        yaw = yaw_from_forward(self.sim.forward())
        options = {}
        for angle in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
            heading = heading_vector(yaw + angle)
            limit = 0
            for step in range(1, 11):
                target = (point + heading * (.25 * step)).tolist()
                if not safe(self.grid, *self.fresh, point, target):
                    break
                limit = step
            if limit:
                options[f"{angle:+d}"] = limit
        return options

    def execute(self, angle, count, task_id, obs):
        start = self.sim.pose()["position"]
        forward = self.sim.forward()
        target_direction = heading_vector(yaw_from_forward(forward) + angle)
        turn = signed_turn(forward, target_direction)
        for _ in range(round(abs(turn) / 15)):
            obs = self.sim.step("turn_left" if turn > 0 else "turn_right")
        self.integrate(obs)
        advanced = 0
        failure = None
        for _ in range(count):
            before = self.sim.pose()["position"]
            target = (before + self.sim.forward() * .25).tolist()
            if not safe(self.grid, *self.fresh, before, target):
                failure = "depth_guard"
                break
            obs = self.sim.step("move_forward")
            after = self.sim.pose()["position"]
            if self.sim.steps[-1]["collided"] or np.linalg.norm(np.subtract(after, before)) < .10:
                failure = "collision"
                break
            advanced += 1
            self.grid.traverse(before, after)
            self.integrate(obs)
            if advanced % 3 == 0:
                self.save(obs, task_id, "forward")
        # The next decision records the endpoint even when a macro is interrupted.
        return obs, {"moves": advanced, "failure": failure, "start": start, "end": self.sim.pose()["position"]}


def preview(path, obs, options, position, instruction):
    canvas = Image.new("RGB", (880, 735), "#141820")
    draw = ImageDraw.Draw(canvas)
    for i, (name, item) in enumerate(panorama(obs).items()):
        x, y = i % 2 * 440, i // 2 * 330
        canvas.paste(Image.fromarray(item["rgb"]).resize((440, 330)), (x, y))
        draw.rectangle((x, y, x+91, y+17), fill="#101820")
        draw.text((x+3, y+2), name.upper(), fill="white")
    draw.text((8, 666), "Steps (0.25m) by relative yaw (+ left): " + str(options), fill="white")
    draw.text((8, 686), str([round(p, 2) for p in position]) + "   " + instruction[:105], fill="white")
    draw.text((8, 706), instruction[105:220], fill="white")
    canvas.save(path)


def collect(args, cfg):
    root = Path(args.output).resolve()
    with locked(root):
        if (root / "capture.json").exists():
            raise ValueError("this acquisition directory already contains a capture")
        split = select(cfg)
        write_json(root / "split.json", split)
        write_json(root / "config.json", cfg)
        with Habitat(scene(cfg).path, cfg["seed"], cfg["gpu"], sensors=cfg["sensors"]) as sim:
            rec = Recorder(root, sim, cfg)
            serial = 0
            for task in split["mapping"]:
                ident = task["id"]
                obs = sim.reset(task["start"], task["rotation"])
                rec.grid.traverse(task["start"], task["start"])
                rec.integrate(obs)
                decisions = []
                terminal = "decision_budget"
                for _ in range(args.max_decisions):
                    serial += 1
                    frame = rec.save(obs, ident, "decision")
                    options = rec.options()
                    image = root / f"view-{serial:03}.jpg"
                    preview(image, obs, options, sim.pose()["position"], task["instruction"])
                    write_json(root / "request.json", {
                        "seq": serial, "task": ident, "instruction": task["instruction"], "frame": frame,
                        "mosaic": image.name, "pose": sim.pose(), "max_forward_steps_by_yaw": options,
                        "prior": [d["choice"] for d in decisions[-4:]]})
                    print(f"Decision {serial} task {ident}: {options}", flush=True)
                    command = root / f"action-{serial:03}.json"
                    while not command.is_file():
                        sleep(.15)
                    choice = read_json(command)
                    note = {"frame": frame, "choice": choice}
                    decisions.append(note)
                    if choice.get("stop"):
                        terminal = "teacher_stop"
                        break
                    if choice.get("end"):
                        terminal = "teacher_unresolved"
                        break
                    angle, count = choice["yaw"], choice["steps"]
                    if type(angle) != int or type(count) != int or not 1 <= count <= options.get(f"{angle:+d}", 0):
                        raise ValueError(f"unsafe or invalid selection at decision {serial}")
                    obs, motion = rec.execute(angle, count, ident, obs)
                    note["motion"] = motion
                rec.traces.append({"episode_id": ident, "instruction": task["instruction"], "terminal": terminal,
                                   "decisions": decisions, "steps": sim.steps})
                write_jsonl(root / "teacher_trajectories.jsonl", rec.traces)
                write_json(root / "frames.json", rec.frames)
                print(f"Completed {ident}: {terminal} ({len(sim.steps)-1} actions)", flush=True)
        write_json(root / "capture.json", {"scene": cfg["scene"], "scene_identity": scene(cfg).identity(),
                                          "teacher": "interactive Codex visual decisions", "tasks":len(rec.traces),
                                          "frames":len(rec.frames), "views":sum(len(f["views"]) for f in rec.frames)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/v2.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-decisions", type=int, default=14)
    args = parser.parse_args()
    collect(args, read_json(args.config))


if __name__ == "__main__":
    main()
