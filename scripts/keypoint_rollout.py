"""Retrieve a subgoal, follow its shortest path, then decide again."""

import math
from functools import partial
from itertools import groupby
from time import perf_counter

import torch
from c8_joint_rollout import Evaluation as GraphEvaluation
from keypoint_search import search
from keypoint_supervision import inputs, pose

from cognitive_vln.map_policy.dataset import Segment
from cognitive_vln.map_policy.policy import Timer
from cognitive_vln.map_policy.rollout import initialize


def execute(graph, index, state, run, target, budget=None):
    if target is None:
        run["status"] = "STOP"
        return [], 0.0
    path = index.path(state.node, target)
    # Keep the full planned length even if the physical budget cuts a move short.
    # The model's float32 distance features are rounded, unlike recorded edges.
    length, previous = 0.0, state.node
    for v in path:
        length += graph.edge(previous, v).length
        previous = v
    events = []
    for v in path:
        if budget is not None and len(run["nodes"]) - 1 >= budget:
            run["status"] = "MOVE_LIMIT"
            break
        edge = graph.edge(state.node, v)
        run["returns"] += int(v == state.previous)
        run["revisits"] += int(state.node_visits[v] > 0)
        run["path"].extend(edge.path[1:])
        run["nodes"].append(graph.ids[v])
        events.append(state.advance(v))
        run["length_m"] = state.distance
    return events, length


@torch.inference_mode()
def navigate(net, encoded, graph, starts, budget, wait=None, *, intent=None, trace_goals=False):
    m = encoded.memory
    if net.training or graph.ids != m.ids:
        raise ValueError("Invalid deployment policy or map")
    states, runs = zip(*(initialize(graph, e) for e in starts), strict=True)
    active = [i for i, s in enumerate(states) if s is not None]
    pending = {i: [states[i].event] for i in active}
    histories = {i: [states[i].node] for i in active}
    memory = None
    while active:
        if wait is not None:
            wait()
        timer = Timer(m.xyz.device, len(active) == 1, len(active) == 1)
        segments = []
        for i in active:
            state = states[i]
            row = pose(
                len(pending[i]) - 1,
                state.start,
                state.initial_rotation,
                state.node,
                state.position.tolist(),
                state.rotation,
            )
            segments.append(
                Segment(m.scene, starts[i].eid, starts[i].words, pending[i], [row])
            )
        x = inputs(segments, m, [histories[i] for i in active])
        timer.mark("transfer")
        y = net(encoded, x, memory=memory)
        if intent is not None:
            y = intent.revise(y, active)
        timer.mark("map_read")
        plans = search(y)
        stops = y.stop.tolist()
        timer.mark("selection")
        if trace_goals:
            # Record predictions only after choosing the action. Resolve the
            # graph IDs here so a later audit never needs validation labels
            # in the policy, or another forward pass.
            values, columns = y.goal.topk(min(5, y.goal.size(1)), dim=1)
            goals = m.rows[columns].masked_fill(~values.isfinite(), -1).tolist()
        keep = []
        for j, i in enumerate(active):
            state, run = states[i], runs[i]
            start = perf_counter()
            plan = plans[j]
            # Consecutive copies denote a single arrival. Keep the original
            # forecast for diagnostics, including any nonconsecutive returns.
            itinerary = [u for u, _ in groupby(plan.nodes)]
            target = itinerary[0] if itinerary else None
            if not math.isfinite(stops[j]) or any(
                not math.isfinite(v) for _, v in plan.finalists
            ):
                raise ValueError("Invalid action scores")
            if target is not None and (target == state.node or stops[j] >= 0):
                raise ValueError("Invalid first keypoint")
            # Preserve binary STOP odds and the point score margin for replay.
            ranks = [(u, v - plan.finalists[0][1]) for u, v in plan.finalists]
            node = state.node
            rotation = state.rotation
            edge_index = len(run["nodes"]) - 1
            pending[i], length = execute(graph, m.index, state, run, target, budget)
            histories[i].extend(u for _, u in pending[i])
            run["decisions"].append(
                {
                    "node": graph.ids[node],
                    "edge_index": edge_index,
                    "rotation": rotation,
                    "candidates": [graph.ids[v] for v, _ in ranks],
                    "move_logits": [value for _, value in ranks],
                    "stop_logit": stops[j],
                    "decision": "STOP" if target is None else "GO_TO",
                    "selected": graph.ids[target] if target is not None else None,
                    "plan": [graph.ids[u] for u in itinerary],
                    "raw_plan": [graph.ids[u] for u in plan.nodes],
                    "first_points_scored": plan.scored,
                    "score_scope": "top_two_after_global_scoring",
                    "planned_m": length,
                    "executed_edges": len(pending[i]),
                    "batch_size": len(active),
                    "extra_gpu_bytes": timer.extra_bytes,
                    "times": dict(
                        candidate=1000 * (perf_counter() - start), **timer.times
                    ),
                }
            )
            if trace_goals:
                run["decisions"][-1]["goal_top5"] = [graph.ids[u] for u in goals[j] if u >= 0]
            if run["status"] is None:
                keep.append(j)
        if intent is not None:
            intent.advance(y, plans, active, keep)
        active = [active[j] for j in keep]
        memory = y.memory.select(keep) if active else None
    return runs


class Evaluation(GraphEvaluation):
    rollout = staticmethod(partial(navigate, trace_goals=True))
    decision = "joint_route_and_goal_then_shortest_path"

    def encode(self, net, maps, scene):
        return net.encode(maps(self.memories[scene]))


def plan_statistics(traces):
    """Inspect actual decisions after scoring, including unfinished final segments."""
    import gzip
    import json
    from collections import Counter

    totals = Counter()
    for trace in traces:
        with gzip.open(trace, "rt") as stream:
            for run in map(json.loads, stream):
                totals["episodes"] += 1
                if "departure_plan" in run:
                    from keypoint_plan_audit import verify_plan
                    verify_plan(run)
                    points = [u for u, _ in groupby(run["departure_plan"])]
                    totals.update(
                        generations=1, moves=sum(d["decision"] == "GO_TO" for d in run["decisions"]),
                        forecasts=len(run["departure_plan"]), keypoints=len(points),
                        points=run["decisions"][0]["first_points_scored"], multi=int(len(points) > 1),
                    )
                    continue
                cursor = 0
                for d in run["decisions"]:
                    if d["edge_index"] != cursor or d["node"] != run["nodes"][cursor]:
                        raise ValueError("Discontinuous keypoint history")
                    if d["decision"] == "STOP":
                        if d["plan"] or d["executed_edges"]:
                            raise ValueError("Unexpected movement on STOP")
                        continue
                    if d["plan"][0] != d["selected"]:
                        raise ValueError("The first keypoint must control execution")
                    cursor += d["executed_edges"]
                    if run["nodes"][cursor] != d["selected"] and not (
                        run["status"] == "MOVE_LIMIT" and cursor == 117
                    ):
                        raise ValueError("The planner skipped a keypoint")
                    totals.update(
                        moves=1,
                        forecasts=len(d["raw_plan"]),
                        keypoints=len(d["plan"]),
                        points=d["first_points_scored"],
                        multi=int(len(d["plan"]) > 1),
                    )
                if cursor != max(0, len(run["nodes"]) - 1):
                    raise ValueError("Unaccounted movement")
    n = max(1, totals["generations"] or totals["moves"])
    return {
        "episodes": totals["episodes"],
        "moves": totals["moves"],
        "departure_plans": totals["generations"],
        "average_points": totals["points"] / n,
        "multi_keypoint_rate": totals["multi"] / n,
        "average_horizon": totals["keypoints"] / n,
        "consecutive_repeat_rate": (totals["forecasts"] - totals["keypoints"])
        / max(1, totals["forecasts"]),
    }
