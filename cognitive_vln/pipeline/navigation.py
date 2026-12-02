"""Closed-loop policy and local controller. This module never receives benchmark answers."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import dist
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from ..habitat import MOVES, heading_vector, signed_turn
from ..render_quality import background_fraction
from .planning import Planner, yaw_from_forward
from .scoring import LocalQwen, Rules
from .state import TaskState
from .teacher import update_semantics
from .world import Grid, clearance, vector


@dataclass(frozen=True)
class Task:
    start: list
    rotation: list
    instruction: str


class SensorStream:
    def __init__(self, sim, world, planner, settings, mapping_root=None, detector=None, level="F"):
        self.sim, self.world, self.planner, self.settings = sim, world, planner, settings
        self.root = Path(mapping_root) if mapping_root is not None else None
        self.detector, self.level = detector, level
        grid = world.grid
        self.local = Grid(grid.cell_m, grid.floor_m, grid.radius_m)
        self.frame = None
        self.anchor = None
        self.path = []
        self.refs = []
        self.executed_frames = []
        self.observations = 0
        self.detector_calls = 0
        self.detector_seconds = 0.
        self.render_failures = 0
        self.partial_observations = 0
        self.detector_errors = []
        self.fresh_labels = []
        self.obs = self.pose = self.camera = None

    def capture(self, obs, action=None, collided=False):
        prev = self.pose
        self.obs, self.pose, self.camera = obs, self.sim.pose(), self.sim.camera()
        self.observations += 1
        point = self.pose["position"]
        background = background_fraction(obs)
        depth = obs["depth"]
        valid_depth = np.count_nonzero(np.isfinite(depth) & (depth > .04)) / depth.size
        usable = background <= self.settings["max_background_fraction"] and valid_depth >= self.settings["min_depth_fraction"]
        if background > .02:
            self.partial_observations += 1
        if not usable:
            self.render_failures += 1
        if prev is None:
            self.local.traverse(point, point)
        elif not collided and dist(prev["position"], point) > .02:
            self.local.traverse(prev["position"], point)
        free, occupied = self.local.observe(depth, self.camera, point, self.settings["max_depth_m"]) if usable else (set(), set())
        self.planner.seen(free, occupied)
        if self.root is not None:
            frame = f"f{len(self.world.observations):06}"
            folder = Path("observations") / frame
            target = self.root / folder
            target.mkdir(parents=True)
            Image.fromarray(obs["rgb"]).save(target / "rgb.jpg", quality=89)
            np.savez_compressed(target / "depth.npz", depth=obs["depth"])
            self.world.observe(frame, self.pose, self.camera, str(folder / "rgb.jpg"), str(folder / "depth.npz"),
                               usable=usable, missing_depth_background=background)
            self.world.grid.integrate(free, occupied)
            if prev is None:
                self.world.grid.traverse(point, point)
                self.anchor = self.world.node(point, frame)
                self.path = [point]
                self.refs = [frame]
                self.executed_frames.append((point, frame))
            elif not collided and dist(prev["position"], point) > .02:
                self.world.grid.traverse(prev["position"], point)
                self.path.append(point)
                self.refs.append(frame)
                self.executed_frames.append((point, frame))
                if dist(self.path[0], point) >= self.settings["node_spacing_m"]:
                    self.commit()
            self.frame = frame
        return usable

    def commit(self):
        if self.root is None or len(self.path) < 2:
            return []
        point, frame = self.path[-1], self.refs[-1]
        end = self.world.node(point, frame)
        if self.anchor == end:
            return []
        self.world.connect(self.anchor, end, self.path, self.refs)
        edge = self.world.edges.get(f"{self.anchor}>{end}")
        self.anchor, self.path, self.refs = end, [point], [frame]
        return [] if not edge else self.world.edge_events(edge)

    def detect(self, decision):
        if self.detector is None or decision % self.settings["detector_interval"] != 0 or self.frame is None:
            return
        self.detector_calls += 1
        started = perf_counter()
        try:
            ref = self.world.observations[self.frame]["rgb"]
            response = self.detector.call({"image": str((self.root / ref).resolve())})
            self.world.detect(response, self.frame, self.obs["depth"], self.camera, self.anchor)
            self.fresh_labels = sorted({row["category"] for row in response["detections"]})
        except (RuntimeError, OSError, TimeoutError, ValueError) as error:
            self.detector_errors.append(type(error).__name__)
        finally:
            self.detector_seconds += perf_counter() - started


class LocalController:
    def __init__(self, sim, stream, planner, state, budget):
        self.sim, self.stream, self.planner, self.state, self.budget = sim, stream, planner, state, budget
        self.steps = []
        self.travel_m = 0.
        self.blocked = Counter()
        self.turn_steps = 0
        self.scan_steps = 0
        self.forward_steps = 0

    def reset(self, task):
        obs = self.sim.reset(task.start, task.rotation)
        self.steps.append(self.sim.pose())
        return self.stream.capture(obs)

    def step(self, action, events=()):
        prev = self.steps[-1]["position"]
        obs = self.sim.step(action)
        report = self.sim.steps[-1]
        self.steps.append(report)
        delta = dist(prev, report["position"])
        self.travel_m += delta
        valid = self.stream.capture(obs, action, report["collided"])
        if action == "move_forward":
            self.forward_steps += 1
        else:
            self.turn_steps += 1
        if valid:
            self.state.observe(delta, self.sim.forward(), events, delta > .03 and not report["collided"])
        if not valid:
            return "invalid_observation"
        if report["collided"] or action == "move_forward" and delta < .05:
            return "collision"
        return None

    def in_budget(self):
        return len(self.steps) - 1 < self.budget["max_actions"] and self.travel_m < self.budget["max_travel_m"]

    def scan(self, angle):
        max_turn = self.budget["scan_deg"]
        clipped = max(-max_turn, min(angle, max_turn))
        count = max(1, round(abs(clipped) / MOVES["turn_left"]))
        action = "turn_left" if clipped >= 0 else "turn_right"
        stage = self.state.index
        for _ in range(count):
            if not self.in_budget():
                return "budget"
            self.scan_steps += 1
            status = self.step(action)
            if status:
                return status
            if self.state.hard and self.state.index != stage:
                break
        return "scanned"

    def execute(self, candidate):
        if candidate["kind"] == "scan":
            phase = self.state.active
            if phase and phase.kind == "turn" and self.state.hard:
                target, _ = self.state.preferred(self.sim.forward(), .75)
            else:
                target = self.budget["scan_deg"] if self.state.scan_count % 3 == 0 else -self.budget["scan_deg"]
            self.state.scan_count += 1
            return self.scan(target)
        path = candidate["path"]
        idx = 1
        covered = 0.
        emitted = set()
        stage = self.state.index
        macro_actions = 0
        progress_origin = self.travel_m
        while idx < len(path):
            p = self.steps[-1]["position"]
            goal = path[idx]
            difference = vector(p, goal)
            distance = np.linalg.norm(difference[[0, 2]])
            if distance <= self.budget["waypoint_tolerance_m"]:
                covered += dist(path[idx - 1], goal)
                idx += 1
                continue
            if not self.in_budget():
                return "budget"
            if macro_actions >= self.budget["macro_actions"]:
                return "segment_budget"
            angle = signed_turn(self.sim.forward(), difference)
            if abs(angle) > self.budget["steer_tolerance_deg"]:
                action = "turn_left" if angle > 0 else "turn_right"
                status = self.step(action)
            else:
                target = np.asarray(p) + MOVES["move_forward"] * heading_vector(yaw_from_forward(self.sim.forward()))
                points = clearance(p, target, self.stream.local.radius_m)
                keys = set(map(tuple, self.stream.local.keys(points))) - {self.stream.local.key(p)}
                if keys & self.planner.live_occupied:
                    return "live_blocked"
                if not self.planner.allowed([p, target.tolist()], self.stream.local):
                    return "local_unverified"
                # The event crosses its arc threshold only after measured forward motion.
                old_travel = self.travel_m
                status = self.step("move_forward")
                if status == "collision":
                    self.planner.collision(self.stream.local.key(target))
                if not status:
                    estimate = min(covered + dist(path[idx-1], goal), max(covered, self.travel_m - progress_origin))
                    events = []
                    for event_index, event in enumerate(candidate["events"]):
                        if event_index not in emitted and event["s_m"] <= estimate + .08:
                            emitted.add(event_index)
                            events.append(event)
                    if events and self.travel_m > old_travel:
                        self.state.observe(0., self.sim.forward(), events, False)
            macro_actions += 1
            if status:
                return status
            if self.state.hard and stage != self.state.index:
                return "stage_advanced"
        return "arrived"


def local_context(stream, world, frame, anchor, planner, candidates, state, forward):
    valid = np.asarray(stream.obs["depth"]).squeeze()
    valid = valid[np.isfinite(valid) & (valid > .04)]
    quantiles = np.quantile(valid, [.1, .5, .9]).round(2).tolist() if valid.size else []
    nearby = []
    for ident, entity in world.entities.items():
        if frame in entity["views"] or (anchor and anchor in entity["anchors"]):
            nearby.append({"id": ident, "kind": entity["kind"], "category": entity["category"],
                           "confidence": entity["confidence"], "status": entity["status"]})
    return {"instruction": state.instruction, "state": state.describe(), "observation_ref": frame,
            "anchor": anchor, "pose": stream.pose, "depth_m_p10_p50_p90": quantiles, "local_entities": nearby[:16],
            "choices": [planner.candidate_evidence(row) for row in candidates]}


def run_navigation(sim, task, world, cfg, level, *, worker=None, teacher=None, map_root=None, detector=None):
    started = perf_counter()
    planner = Planner(world, level, cfg["planning"])
    stream = SensorStream(sim, world, planner, cfg["mapping"], map_root, detector, level)
    # Use the provided seed pose precisely. Ground-truth goal and path never enter this interface.
    state = TaskState(task.instruction, np.array([0., 0., -1.]), level == "F")
    controller = LocalController(sim, stream, planner, state, cfg["execution"])
    valid = controller.reset(task)
    state.heading = sim.forward()
    scorer = LocalQwen(worker, planner, cfg["student"]) if worker else Rules()
    logs = []
    stopped = False
    consecutive_scan = 0
    reason = "invalid_observation" if not valid else "decision_budget"
    if valid:
        for index in range(cfg["execution"]["max_decisions"]):
            if not controller.in_budget():
                reason = "action_or_distance_budget"
                break
            forward = sim.forward()
            position = sim.pose()["position"]
            frame, anchor = stream.frame, stream.anchor
            stream.detect(index)
            state.current_labels = stream.fresh_labels or (
                sum(planner.semantics(node), []) if level >= "C" and (node := world.nearest(position)) else [])
            preferred, step_length = state.preferred(forward, cfg["planning"]["local_step_m"])
            candidates = planner.candidates(position, forward, stream.local, preferred=preferred, step_length=step_length,
                                            scan=consecutive_scan < cfg["execution"]["max_scans_without_motion"])
            legal = [row for row in candidates if not state.hard_blocked(row, forward)]
            log = {"index": index, "position": position, "state": state.describe(), "candidates": candidates,
                   "masked_ids": [row["id"] for row in candidates if row not in legal], "frame": frame}
            logs.append(log)
            if not legal or all(row["kind"] == "stop" for row in legal) and consecutive_scan:
                reason = "no_safe_candidate"
                log["result"] = reason
                break
            result = None
            if teacher:
                jpg = (Path(map_root) / world.observations[frame]["rgb"]).read_bytes()
                context = local_context(stream, world, frame, anchor, planner, legal, state, forward)
                ident, result, info = teacher.choose(context, jpg, sha256(jpg).hexdigest(), legal, state, forward)
                log.update(scoring=info, teacher_response=result.model_dump() if result else None)
            else:
                try:
                    scores, info = scorer.score(task.instruction, state, legal, forward)
                except (RuntimeError, TimeoutError, OSError, ValueError) as error:
                    scores, _ = Rules().score(task.instruction, state, legal, forward)
                    info = {"mode": "rules_fallback", "error": type(error).__name__}
                ident = max(scores, key=scores.get)
                log.update(scores=scores, scoring=info)
            selected = next(row for row in legal if row["id"] == ident)
            state.decisions += 1
            log["selected_id"] = ident
            planner.visits[selected["key"]] += 1
            if selected["kind"] == "stop":
                stopped, reason = True, "stop"
                log["result"] = "stop"
                if teacher:
                    log["rejected_claims"] = update_semantics(world, result, frame, anchor, cfg["teacher"]["min_confidence"])
                break
            before_motion = controller.travel_m
            status = controller.execute(selected)
            log["result"] = status
            events = stream.commit()
            if teacher:
                log["rejected_claims"] = update_semantics(world, result, frame, anchor, cfg["teacher"]["min_confidence"])
            if teacher and events and level == "F":
                state.observe(0., sim.forward(), events, False)
            if status == "invalid_observation":
                reason = status
                break
            if status in {"collision", "live_blocked", "local_unverified", "segment_budget"}:
                controller.blocked[status] += 1
                planner.block(selected, sim.pose()["position"])
            if controller.travel_m - before_motion > .12:
                consecutive_scan = 0
            else:
                consecutive_scan += 1
    walked = stream.executed_frames
    for i in range(3, len(walked) - 3):
        point, frame = walked[i]
        if dist(walked[i-3][0], point) > .47 and dist(walked[i+3][0], point) > .47:
            world.mark_constriction(walked[i-3][0], point, walked[i+3][0], frame)
    model_calls = [row.get("scoring", {}) for row in logs if row.get("scoring", {}).get("mode") == "qwen_logits"]
    return {"terminal": reason, "stopped": stopped, "decisions": logs, "steps": controller.steps,
            "task_state": state.describe(), "completed_stages": state.completed,
            "unconfirmed_stages_at_stop": len(state.phases) - state.index if stopped else 0,
            "observations": stream.observations, "invalid_observations": stream.render_failures,
            "partial_observations": stream.partial_observations,
            "detector_calls": stream.detector_calls, "detector_errors": stream.detector_errors,
            "detector_seconds": stream.detector_seconds, "scan_actions": controller.scan_steps,
            "turn_actions": controller.turn_steps, "stage_conflicts": state.stage_conflicts,
            "scan_decisions": state.scan_count, "forward_actions": controller.forward_steps,
            "replans_after_failure": sum(controller.blocked.values()), "execution_failures": dict(controller.blocked),
            "map_matched_decisions": sum(any(c["kind"] == "known" for c in r["candidates"]) for r in logs),
            "llm": {"calls": len(model_calls), "input_tokens": sum(m["input_tokens"] for m in model_calls),
                    "output_tokens": sum(m["output_tokens"] for m in model_calls),
                    "compute_seconds": sum(m["seconds"] for m in model_calls),
                    "peak_gpu_mib": max((m["peak_gpu_mib"] for m in model_calls), default=None),
                    "peak_rss_mib": max((m["peak_rss_mib"] for m in model_calls), default=None),
                    "bypasses": sum(r.get("scoring", {}).get("mode") == "deterministic_bypass" for r in logs),
                    "fallbacks": sum(r.get("scoring", {}).get("mode") == "rules_fallback" for r in logs)},
            "seconds": perf_counter() - started}
