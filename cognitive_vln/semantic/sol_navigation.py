"""Evaluate unrestricted Sol node selection with the native motor."""
import argparse
import fcntl
import json
from math import dist
from pathlib import Path
from time import perf_counter

from cognitive_vln.habitat import Habitat
from cognitive_vln.io import read_json, write_json, file_metadata
from cognitive_vln.pipeline.cli import annotation, immutable, scene, task_from, write_jsonl
from cognitive_vln.mapping.geometry import Floor, edge_route, graph_distances
from cognitive_vln.mapping.semantic import LOCAL_OBJECT_ACTIVATION_M, route_points
from cognitive_vln.mapping.teacher_mapping import MappingTeacher
from cognitive_vln.semantic.evaluate import all_scene_episodes, per_episode, summarize, validate_frozen_map
from cognitive_vln.semantic.navigation import Live, Motor, Planner, record_history, smooth_route

from .decision_limits import DecisionGuard
from .visual_evidence import save_current
from .sol_context import (DIRECTIONAL_NO_ROUTE, DIRECTIONAL_POLICY, DIRECTIONAL_SYSTEM,
                          NO_ROUTE_SYSTEM, POLICY, SYSTEM, directional_preview, history_entry,
                          map_facts, movement_details, policy_for, relative, route_preview,
                          travel_sketch, with_current_rgb, xyz)

MODEL = "gpt-6.2-sol"
EFFORT = "medium"


def route_choices(planner, live, point, ids):
    routes = {}
    for distance, nid in planner.nearby_nodes(point, planner.nodes):
        if distance > planner.start_snap_m:
            break
        target = planner.nodes[nid]["position"]
        if distance > .02 and not planner.steerable(point, target, live.local):
            continue
        costs, parents = graph_distances(planner.nodes, planner.edges, nid, planner.blocked)
        for end in ids:
            if end not in costs:
                continue
            total = distance + costs[end]
            if end in routes and routes[end][0] <= total:
                continue
            routes[end] = (total, nid, edge_route(planner.edges, parents, end))
    return routes


def checked_path(planner, point, node, edges, local=None):
    path = route_points(planner.edges, edges, point) if edges else [point, node]
    return smooth_route(planner, path, local)


def usage(root):
    results = []
    if (root / "teacher_calls.jsonl").is_file():
        results = [row for row in map(json.loads, (root / "teacher_calls.jsonl").read_text().splitlines())
                   if row["event"] == "response" and row.get("status") == "ok"]
    return {"input_tokens": sum((r.get("usage") or {}).get("prompt_tokens", 0) or 0 for r in results),
            "output_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0) or 0 for r in results),
            "compute_seconds": sum(r.get("seconds", 0) for r in results), "bypasses": 0}


def decision_input(data, facts, instruction, planner, live, point, forward, radius, logs):
    static, bindings = facts
    policy = policy_for(data)
    nearby = [nid for nid, node in sorted(planner.nodes.items()) if dist(point, node["position"]) <= radius]
    offered = set(static["high_level_nodes"]) | set(nearby)
    routes = route_choices(planner, live, point, offered)
    if not routes and not logs:
        return None, {}
    options, rows = {}, {}
    local = live.local if live is not None else None
    for nid in sorted(offered):
        node = planner.nodes[nid]
        route = routes.get(nid)
        end = node["position"]
        edges = route[2] if route else []
        path = checked_path(planner, point, end, edges, local) if route else [point]
        row = {"position": xyz(end), "regions": node["regions"], "roles": node["roles"],
               "route_m": round(route[0], 2) if route else None,
               "bearing": relative(end, point, forward)["bearing"]}
        if nid in bindings:
            row["landmark_bindings"] = dict(bindings[nid])
        if route:
            via = [route[1], *(planner.edges[e]["to"] for e in edges)]
            if policy == DIRECTIONAL_POLICY:
                row.update(directional_preview(data, path, forward, via, edges))
            else:
                row.update(route_preview(data, path, forward, via, edges))
        rows[nid] = row
        options[nid] = {"id": nid, "kind": "known", "path": path, "edges": edges}
    portals = {pid: {**portal, **relative(portal["position"], point, forward)}
               for pid, portal in static["portals"].items()}
    for pid, portal in portals.items():
        for link in portal.get("nearest_nodes", []):
            if link["node"] in rows:
                rows[link["node"]].setdefault("nearest_openings", []).append({
                    "portal": pid, "description": portal["description"],
                    "distance_m": link["distance_m"], "binding_status": portal["binding_status"]})
    history = [history_entry(d, portals) for d in logs]
    return {"phase": policy, "instruction": instruction, **static, "portals": portals, "nearby_radius_m": radius,
            "nearby_nodes": nearby, "nodes": rows,
            "pose": {"position": xyz(point), "forward_vector": xyz(forward)},
            "executed_history": history}, options


def navigate(sim, task, data, floors, cfg, teacher, facts, *, rgb_dir=None):
    started = perf_counter()
    planner = Planner(data, floors, cfg, policy="map_only")
    live = Live(sim, planner, cfg)
    motor = Motor(sim, planner, live, cfg)
    ready = motor.reset(task)
    if ready:
        planner.attach_start(motor.steps[0]["position"], live.local)
    nearby_radius = cfg["evidence"].get("local_object_activation_m", LOCAL_OBJECT_ACTIVATION_M)
    history = {"movements": [], "replans": 0}
    logs = []
    stopped = False
    terminal = "decision_budget" if ready else "invalid_observation"
    guard = DecisionGuard(cfg["decision"])
    for _ in range(guard.budget if ready else 0):
        if not motor.available():
            terminal = "action_or_distance_budget"
            break
        point = sim.pose()["position"]
        forward = sim.forward()
        context, options = decision_input(data, facts, task.instruction, planner, live,
                                          point, forward, nearby_radius, logs)
        if context is None:
            terminal = "start_unattached"
            break
        # Motor availability and instruction completion are separate decisions.
        no_route = not any(row["route_m"] is not None for row in context["nodes"].values())
        if context["phase"] == DIRECTIONAL_POLICY:
            system = DIRECTIONAL_NO_ROUTE if no_route else DIRECTIONAL_SYSTEM
        else:
            system = NO_ROUTE_SYSTEM if no_route else SYSTEM
        images = []
        if rgb_dir is not None:
            if "front" not in live.last_views or live.last_views["front"].get("rgb") is None:
                raise ValueError("Current front RGB is required for visual Sol decisions")
            images = [save_current(live, rgb_dir, len(logs))]
            system = with_current_rgb(system)
        prompt_started = perf_counter()
        reply = teacher.json_request(system, context, images)
        selected = reply.get("node")
        stop = reply.get("stop") is True and set(reply) == {"stop"}
        valid = not no_route and isinstance(selected, str) and selected in options and set(reply) == {"node"}
        blocked = no_route and reply.get("blocked") is True and set(reply) == {"blocked"}
        if stop or valid or blocked:
            teacher.accept_review(system, context, images, reply)
        else:
            teacher.reject_review(system, context, images)
        log = {"position": point, "selected_id": "stop" if stop else selected,
               "candidates": list(options.values()), "resolution": "no_verified_path" if no_route else "all_high_and_nearby",
               "scoring": {"mode": "gpt_sol", "reply": reply, "seconds": perf_counter() - prompt_started,
                           "image_count": len(images), "high_nodes": len(context["high_level_nodes"]),
                           "nearby_nodes": len(context["nearby_nodes"])},
               "action_index_start": len(motor.steps)-1}
        if images:
            log["rgb_frame_at_decision"] = images[0]
        logs.append(log)
        if stop:
            result = "stop"
            stopped = True
            terminal = result
        elif no_route:
            terminal = "no_verified_path"
            result = terminal if blocked else "invalid_node_reply"
        elif not valid:
            result = "invalid_node_reply"
        elif context["nodes"][selected]["route_m"] is None:
            result = "route_unattached"
        else:
            option = options[selected]
            result = motor.execute(option)
            if motor.recovery is not None:
                log["motor_recovery"] = motor.recovery
            actual = motor.steps[log["action_index_start"]:]
            movement = record_history(planner.data, actual, result, selected)
            positions = [step["position"] for step in actual]
            if context["phase"] == DIRECTIONAL_POLICY:
                movement.update(movement_details(facts, movement, positions))
            log["actual_travel"] = travel_sketch(positions, forward)
            log["forward_after"] = xyz(sim.forward())
            history["movements"].append(movement)
            log["executed"] = movement
            if result == "collision":
                planner.block(option, sim.pose()["position"])
        log.update(result=result, position_after=xyz(sim.pose()["position"]),
                   action_index_end=len(motor.steps)-1)
        if stopped or no_route:
            break
        if result in {"budget", "invalid_observation"}:
            terminal = result
            break
        failure = guard.observe(log, selected if valid else None)
        if failure:
            terminal = failure
            break
    return {"navigation_policy": policy_for(data), "terminal": terminal, "stopped": stopped,
            "steps": motor.steps, "decisions": logs, "history": history,
            "start_attachment": planner.start_attachment, "gpt_calls": len(logs),
            "llm": {**usage(teacher.root), "calls": len(logs)},
            "embedding": {"calls": 0, "input_tokens": 0, "compute_seconds": 0},
            "seconds": perf_counter() - started}


def setup(args):
    from ..run_identity import require_current_revision
    cfg, data = read_json(args.config), read_json(args.map)
    require_current_revision(data["source"])
    validate_frozen_map(data, "map_only")
    assets = scene(cfg)
    capture = Path(data["capture_root"])
    if data["source"]["scene_identity"] != assets.identity():
        raise ValueError("Evaluation scene differs from the frozen map")
    if read_json(capture / "config.json")["sensors"] != cfg["sensors"]:
        raise ValueError("Evaluation sensors differ from capture")
    episodes = all_scene_episodes(cfg, read_json(capture / "split.json")["mapping"])["evaluation"]
    return cfg, data, assets, episodes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--current-rgb", action="store_true",
                        help="Attach the live front RGB frame to each decision (default: text only)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shard", type=int, help="Run only this zero-based shard")
    mode.add_argument("--summarize-only", action="store_true", help="Collect all completed shards")
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args(argv)
    if args.shards < 1 or (args.shard is not None and not 0 <= args.shard < args.shards):
        parser.error("--shard must be a zero-based index below a positive --shards")
    cfg, data, assets, episodes = setup(args)
    out = args.output
    run = {"model": MODEL, "reasoning_effort": EFFORT, "policy": policy_for(data),
           "map": str(args.map.resolve()), "map_metadata": file_metadata(args.map),
           "config": str(args.config.resolve()), "config_metadata": file_metadata(args.config),
           "annotation_metadata": file_metadata(cfg["annotation"]), "reference_metadata": file_metadata(cfg["reference"]),
           "scene": data["source"]["scene"]}
    if args.current_rgb:
        run["visual_input"] = "current_front_rgb"
    manifest = out / "sol-run.json"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not manifest.exists() and (args.summarize_only or (out / "episodes").exists()):
            raise ValueError("Cannot resume trajectories without a matching Sol run")
        immutable(manifest, run)

    def collect():
        rows = [read_json(out / "episodes" / (episode["id"] + ".json")) for episode in episodes]
        for ep, row in zip(episodes, rows):
            if (row["episode_id"] != ep["id"] or row["instruction"] != ep["instruction"]
                    or row["navigation_policy"] != run["policy"]):
                raise ValueError("Mismatched episode in Sol summary")
        summarize(out, rows)
        write_jsonl(out / "student_trajectories.jsonl", rows)

    if args.summarize_only:
        return collect()
    goals = {str(row["episode_id"]): row for row in annotation(cfg["annotation"])["episodes"]}
    refs = annotation(cfg["reference"])
    floors = [Floor.load(row) for row in data["floor_maps"]]
    facts = map_facts(data)
    teacher_cfg = {**cfg["teacher"], "model": MODEL, "reasoning_effort": EFFORT,
                   "max_calls_total": 2 * cfg["decision"]["max_decisions"],
                   "interactive_timeout_s": 960}
    teacher_cfg.pop("shared_cache_dir", None)
    with Habitat(assets.path, cfg["seed"], cfg["gpu"], sensors=cfg["sensors"]) as sim:
        batch = episodes if args.shard is None else episodes[args.shard::args.shards]
        for episode in batch:
            eid = episode["id"]
            target = out / "episodes" / (eid + ".json")
            if target.is_file():
                continue
            request_log = out / "requests" / eid
            request_log.mkdir(parents=True, exist_ok=True)
            teacher = MappingTeacher("gpt", teacher_cfg, request_log)
            rgb_dir = out / "rgb" / eid if args.current_rgb else None
            trajectory = navigate(sim, task_from(episode), data, floors, cfg, teacher, facts, rgb_dir=rgb_dir)
            row = per_episode(sim, trajectory, episode, goals, refs, cfg)
            write_json(target, row)
            print(eid, row["terminal"], "SR3", row["metrics"]["sr"], "calls", row["gpt_calls"], flush=True)
    if args.shard is None:
        collect()


if __name__ == "__main__":
    main()
