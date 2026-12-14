"""Evaluate ordered landmark search with the native Habitat motor on a frozen map."""
import argparse
from contextlib import ExitStack
from copy import copy
from dataclasses import asdict
from math import dist, isfinite
from pathlib import Path
from time import perf_counter

from ..habitat import Habitat
from ..io import file_metadata, read_json, write_json
from ..pipeline.cli import annotation, immutable, task_from, write_jsonl
from ..mapping.geometry import Floor
from ..mapping.semantic import route_points
from ..worker import ModelWorker
from .decision_limits import DecisionGuard
from .evaluate import per_episode, summarize
from .landmark_routes import LandmarkIndex
from .landmark_weights import ABLATIONS, resolve_weights
from .nav2_recovery import DecisionProgressChecker
from .route_elevation import choose_by_height
from .instruction_progress import choose_route
from .instruction_roles import focus_index
from .route_relations import choose_spatial_route
from .route_guard import arbitrate
from .pilot import route_groups, selected_episodes
from .joint_route_search import joint_proposals
from .contrast_stops import contrast_stops as compile_stops, replay_slot
from .route_recovery import alternatives, quarantine, recover_route
from .navigation import Live, Motor, Planner, record_history, smooth_route
from .sol_context import route_regions, travel_sketch
from .sol_navigation import checked_path, route_choices, setup

POLICY = "ordered_landmark_walk_v1"
SYSTEM = ("Choose one complete route and stopping place for the indoor instruction. "
          "Match the sequence of rooms, turns and landmarks, especially the final clause. "
          "S = straight, L/R = left/right in degrees. Door proximity does not prove crossing. "
          "Room labels can repeat. Waypoints are approximate. Reply with one option letter.")


def materialize(planner, option, point, local):
    """Smooth within legs only, so an instructed detour cannot be shortcut."""
    path = [point]
    segment = []
    anchors = set(option["matched"])
    for key in option["edges"]:
        segment.append(key)
        if planner.edges[key]["to"] in anchors:
            leg = smooth_route(planner, route_points(planner.edges, segment, path[-1]), local)
            path.extend(leg[1:])
            segment = []
    if segment:
        raise ValueError("missing final landmark alignment")
    if not option["edges"]:
        path.append(planner.nodes[option["goal"]]["position"])
    return path


def describe(index, planner, option, forward):
    nodes = [planner.start_attachment["node"]] + [planner.edges[k]["to"] for k in option["edges"]]
    rooms = route_regions(planner.data, nodes)
    room_path = " > ".join("/".join(index.names[r] for r in group) for group in rooms)
    goal = option["goal"]
    region_info = [index.documents[r] for r in planner.nodes[goal]["regions"]]
    nearby = [index.documents[k] for k in index.local[goal]]
    turns = travel_sketch(option["path"], forward)
    return (f"{room_path}. Travel: {turns or 'here'}. "
            f"Stop in {', '.join(region_info) or 'unlabelled area'}. "
            f"Nearby: {'; '.join(nearby) or 'no bound landmark'}")


def choose(instruction, routes, ranker):
    """Counterbalance letter/position preference and retain a map score prior."""
    if not ranker or len(routes) == 1:
        return routes[0], {"mode": "graph", "calls": 0}
    letters = list("ABCDEFGHIJKLMNOP"[:len(routes)])
    scores = {r["id"]: 2. * r["score"] for r in routes}
    passes = []
    for order in (routes, routes[::-1]):
        lines = [f"{letter}. {row['description']}" for letter, row in zip(letters, order)]
        request = dict(ids=letters, system=SYSTEM,
                       prompt="Instruction: " + instruction + "\n" + "\n".join(lines) + "\nBest letter:")
        result = ranker.call(request)
        logits = result["scores"]
        if set(logits) != set(letters) or not all(map(isfinite, logits.values())):
            raise ValueError("invalid route logits")
        for letter, row in zip(letters, order):
            scores[row["id"]] += .5 * logits[letter]
        passes.append({"order": [r["id"] for r in order], **result})
    stats = {k: sum(p[k] for p in passes) for k in ("input_tokens", "output_tokens", "seconds")}
    return max(routes, key=lambda r: scores[r["id"]]), {
        "mode": "qwen_logits", "calls": len(passes), "passes": passes, "combined": scores, **stats}


def proposals(index, instruction, planner, start, forward, point, local, **search):
    routes, cues, embedding = index.routes(instruction, planner, start, forward, **search)
    for route in routes:
        route.update(id=route["goal"], kind="known", path=materialize(planner, route, point, local))
        route["description"] = describe(index, planner, route, forward)
    return routes, cues, embedding


def guarded_proposals(index, instruction, planner, start, forward, point, local):
    # Share immutable corpus, worker and base vectors. Never change the
    # live index or combine raw scores from differently segmented queries.
    plain = copy(index)
    plain.contextual = plain.roles = False
    args = (instruction, planner, start, forward, point, local)
    base, original, cost = proposals(plain, *args)
    rich, cues, extra = proposals(index, *args)
    for key, value in extra.items():
        cost[key] += value
    if not base and not rich:
        return [], [], cost, None
    if base:
        old, prior = choose_by_height(instruction, base)
    if rich:
        new, spatial = choose_spatial_route(instruction, rich, cues, index, planner, forward)
    if base and rich:
        evidence = arbitrate(instruction, old, new, cues, index, planner)
    else:
        evidence = dict(selected="spatial" if rich else "ordered", reason="only_proposal")
    evidence["pools"] = dict(ordered=[r["goal"] for r in base], spatial=[r["goal"] for r in rich])
    evidence["interpreted_cues"] = cues
    if evidence["selected"] == "spatial":
        spatial["guard"] = evidence
        return rich, cues, cost, (new, spatial)
    prior["guard"] = evidence
    return base, original, cost, (old, prior)


def navigate(sim, task, data, floors, cfg, index, ranker, *, height_aware=False, check_progress=False,
             instruction_aware=False, adaptive_execution=False, spatial_routes=False, guarded_routes=False,
             joint_routes=False, entrance_aware=False, contrast_stops=False, contrast_slot=1):
    if contrast_stops:
        joint_routes = entrance_aware = True
    started = perf_counter()
    planner = Planner(data, floors, cfg, policy="map_only")
    live = Live(sim, planner, cfg)
    motor = Motor(sim, planner, live, cfg)
    ready = motor.reset(task)
    point = motor.steps[0]["position"]
    start = planner.attach_start(point, live.local)["node"] if ready else None
    guard = DecisionGuard(cfg["decision"])
    progress = DecisionProgressChecker(point, guard.max_stationary) if check_progress else None
    llm = dict(calls=0, input_tokens=0, output_tokens=0, compute_seconds=0., bypasses=0)
    embedding = dict(calls=0, input_tokens=0, compute_seconds=0.)
    logs, cues = [], []
    attempted = set()
    nearby = {}
    terminal = "start_unattached" if ready else "invalid_observation"
    if start:
        forward = sim.forward()
        args = (index, task.instruction, planner, start, forward, point, live.local)
        if joint_routes:
            routes, cues, embedding, ranked = joint_proposals(*args, proposals, entrance_aware=entrance_aware)
            if contrast_stops and routes:
                routes, ranked = compile_stops(routes, ranked, planner, index, point, forward,
                                               live.local, materialize, describe)
        elif guarded_routes:
            routes, cues, embedding, ranked = guarded_proposals(*args)
        else:
            routes, cues, embedding = proposals(*args)
        terminal = "ungrounded_instruction" if not routes else "decision_budget"
        if contrast_stops and routes and contrast_slot != 1:
            ranked = replay_slot(routes, ranked, contrast_slot)
            if ranked is None:
                routes = []
                terminal = "contrast_slot_unavailable"
    for attempt in range(guard.budget if start and routes else 0):
        if not motor.available():
            terminal = "action_or_distance_budget"
            break
        if attempt == 0:
            if guarded_routes or joint_routes:
                choice, scoring = ranked
            elif spatial_routes:
                choice, scoring = choose_spatial_route(task.instruction, routes, cues, index, planner, forward)
            elif instruction_aware:
                choice, scoring = choose_route(task.instruction, routes, cues, index, planner, forward)
            elif height_aware:
                choice, scoring = choose_by_height(task.instruction, routes)
            else:
                choice, scoring = choose(task.instruction, routes, ranker)
            llm.update(calls=scoring["calls"], input_tokens=scoring.get("input_tokens", 0),
                       compute_seconds=scoring.get("seconds", 0.))
            goal = choice["goal"]
            if adaptive_execution:
                nearby = alternatives(planner, goal, cues[focus_index(cues)], index)
        elif logs[-1]["result"] == "arrived":
            # An explicit controller STOP only after reaching the selected endpoint.
            logs.append(dict(position=point, selected_id="stop", result="stop", candidates=[],
                             action_index_start=len(motor.steps)-1, action_index_end=len(motor.steps)-1,
                             scoring={"mode": "endpoint_arrival"}))
            terminal = "stop"
            break
        elif adaptive_execution:
            choice = recover_route(planner, live, point, goal, nearby, attempted)
            if not choice:
                terminal = "no_verified_path"
                break
            routes = [choice]
            scoring = dict(mode="verified_alternate", original=goal,
                           substitute=choice["goal"] != goal, blocked=sorted(planner.blocked))
        else:
            # Never change the semantic destination on physical failure.
            retry = route_choices(planner, live, point, [goal]).get(goal)
            if not retry:
                terminal = "no_verified_path"
                break
            path = checked_path(planner, point, planner.nodes[goal]["position"], retry[2], live.local)
            choice = dict(id=goal, kind="known", edges=retry[2], path=path)
            routes, scoring = [choice], {"mode": "recover_endpoint"}
        selected = choice["id"]
        log = dict(position=point, selected_id=selected, candidates=routes, scoring=scoring,
                   action_index_start=len(motor.steps)-1, resolution="landmark_walk")
        result = motor.execute(choice)
        point = sim.pose()["position"]
        positions = [s["position"] for s in motor.steps[log["action_index_start"]:]]
        log.update(result=result, action_index_end=len(motor.steps)-1, position_after=point,
                   executed={"moved_m": sum(dist(a, b) for a, b in zip(positions, positions[1:]))})
        logs.append(log)
        if motor.recovery:
            log["motor_recovery"] = motor.recovery
        if result in {"budget", "invalid_observation"}:
            terminal = result
            break
        if adaptive_execution:
            log["executed"] = record_history(planner.data, motor.steps[log["action_index_start"]:],
                                             result, selected)
            if result != "arrived":
                attempted.add((selected, tuple(choice["edges"])))
                log["excluded_edge"] = quarantine(planner, choice, point)
        elif result == "collision":
            planner.block(choice, point)
        if progress and result != "arrived":
            advancing = progress.check(point)
            log["failed_near_baseline"] = progress.count
            if not advancing:
                terminal = "repeated_stationary_goal"
                break
        failure = guard.observe(log, selected)
        if failure:
            terminal = failure
            break
    return dict(navigation_policy=POLICY, terminal=terminal, stopped=terminal == "stop",
                steps=motor.steps, decisions=logs, cues=cues, start_attachment=planner.start_attachment,
                gpt_calls=0, llm=llm, embedding=embedding, seconds=perf_counter()-started)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "map", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--lexical-only", action="store_true", help="Disable the MiniLM encoder")
    parser.add_argument("--landmark-ablation", choices=ABLATIONS, default="orig",
                        help="Scoring control for plain ordered landmark search")
    parser.add_argument("--ranker", type=Path, help="Optional local Qwen checkpoint for route reranking")
    parser.add_argument("--height-aware", action="store_true",
                        help="Rerank graph candidates by instructed height changes")
    parser.add_argument("--check-progress", action="store_true",
                        help="Bound repeated local failures near a baseline pose")
    parser.add_argument("--instruction-aware", action="store_true", help="Rerank five height-ranked routes")
    parser.add_argument("--adaptive-execution", action="store_true", help="Avoid failed edges and recover nearby")
    parser.add_argument("--contextual-landmarks", action="store_true", help="Encode room and approach context")
    parser.add_argument("--route-roles", action="store_true", help="Separate travel and stopping landmarks")
    parser.add_argument("--spatial-routes", action="store_true", help="Score relations on all candidate routes")
    parser.add_argument("--guarded-routes", action="store_true", help="Compare ordered and spatial proposals")
    parser.add_argument("--joint-routes", action="store_true", help="Cross-score every ordered and spatial walk")
    parser.add_argument("--entrance-aware", action="store_true", help="Use local entry evidence in joint ranking")
    parser.add_argument("--contrast-stops", action="store_true", help="Choose three distinct R2R stopping alternatives")
    parser.add_argument("--contrast-slot", type=int, choices=(1, 2, 3), default=1,
                        help="Replay a fixed alternative for motor diagnostics, with --contrast-stops")
    parser.add_argument("--route-split", choices=("development", "validation"))
    parser.add_argument("--development-ids", nargs="+", help="Keep these instructions and siblings in development")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--episode-ids", nargs="+")
    args = parser.parse_args(argv)
    if args.development_ids and not args.route_split:
        parser.error("--development-ids requires --route-split")
    if args.contrast_slot != 1 and not args.contrast_stops:
        parser.error("--contrast-slot requires --contrast-stops")
    if args.contrast_stops:
        args.entrance_aware = True
    if args.entrance_aware:
        args.joint_routes = True
    if args.guarded_routes and args.joint_routes:
        parser.error("choose either --guarded-routes or joint route ranking")
    if args.guarded_routes or args.joint_routes:
        args.spatial_routes = True
    if args.spatial_routes:
        args.route_roles = True
    if args.route_roles:
        args.contextual_landmarks = True
    if args.contextual_landmarks and (args.instruction_aware or args.ranker):
        parser.error("contextual search excludes --ranker and --instruction-aware")
    if args.instruction_aware or args.spatial_routes:
        args.height_aware = True
    if args.adaptive_execution:
        args.check_progress = True
    if args.height_aware and args.ranker:
        parser.error("--height-aware is a graph-only reranker and excludes --ranker")
    options = {name: True for name in ("height_aware", "check_progress", "instruction_aware",
                                       "adaptive_execution", "spatial_routes", "guarded_routes",
                                       "joint_routes", "entrance_aware", "contrast_stops") if getattr(args, name)}
    if args.contrast_slot != 1:
        options["contrast_slot"] = args.contrast_slot
    indexing = {}
    if args.contextual_landmarks:
        indexing = dict(contextual=True, roles=args.route_roles)
    if args.landmark_ablation != "orig" and (args.ranker or indexing or args.height_aware):
        parser.error("--landmark-ablation requires ordered search without reranking")
    cfg, data, assets, episodes = setup(args)
    weights = resolve_weights(args.landmark_ablation, data["geometry"])
    scoring = {}
    if args.landmark_ablation != "orig":
        scoring = dict(landmark_ablation=args.landmark_ablation, landmark_weights=asdict(weights))
    split = {}
    if args.route_split:
        mapping = read_json(Path(data["capture_root"])/"split.json")["mapping"]
        groups = route_groups(episodes, mapping, development_ids=args.development_ids, seed=args.split_seed)
        episodes = groups[args.route_split]
        split = dict(route_split=args.route_split, split_seed=args.split_seed,
                     split_routes={k: sorted({str(e["trajectory_id"]) for e in v}) for k, v in groups.items()})
    episodes = selected_episodes(episodes, args.episode_ids)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        def worker(kind, path):
            return stack.enter_context(ModelWorker(cfg["student"]["model_python"], kind, path, out/(kind+".log")))
        encoder = None if args.lexical_only else worker("text-embed", cfg["embedding"]["weights"])
        ranker = worker("qwen-rank", args.ranker) if args.ranker else None
        immutable(out/"run.json", dict(policy=POLICY, map=str(args.map.resolve()), config=str(args.config.resolve()),
                  map_metadata=file_metadata(args.map), config_metadata=file_metadata(args.config),
                  encoder=encoder.meta if encoder else None, ranker=str(args.ranker) if ranker else None,
                  weights=ranker.meta["weight_files"] if ranker else None, rgb=False, blink=False,
                  episode_ids=[e["id"] for e in episodes], **options, **indexing, **split, **scoring))
        index = LandmarkIndex(data, encoder, weights=weights, **indexing)
        if args.contextual_landmarks:
            write_json(out/"landmark-context.json", index.context)
        write_json(out/"models.json", dict(index_stats=index.cost, encoder=encoder.meta if encoder else None,
                                           ranker=ranker.meta if ranker else None))
        floors = [Floor.load(f) for f in data["floor_maps"]]
        goals = {str(e["episode_id"]): e for e in annotation(cfg["annotation"])["episodes"]}
        refs = annotation(cfg["reference"])
        rows = []
        with Habitat(assets.path, cfg["seed"], cfg["gpu"], sensors=cfg["sensors"]) as sim:
            for episode in episodes:
                eid = episode["id"]
                path = out/"episodes"/(eid+".json")
                if not path.exists():
                    raw = navigate(sim, task_from(episode), data, floors, cfg, index, ranker, **options)
                    row = per_episode(sim, raw, episode, goals, refs, cfg)
                    write_json(path, row)
                else:
                    row = read_json(path)
                    if row["episode_id"] != eid or row["instruction"] != episode["instruction"]:
                        raise ValueError("episode mismatch")
                rows.append(row)
                print(eid, row["terminal"], "SR3", row["metrics"]["sr"], flush=True)
        summarize(out, rows)
        write_jsonl(out/"student_trajectories.jsonl", rows)


if __name__ == "__main__":
    main()
