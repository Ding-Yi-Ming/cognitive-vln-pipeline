"""Retrieve a subgoal, run one conventional shortest-path query, then decide again."""

import math
from time import perf_counter

import torch
from c8_joint_rollout import Evaluation as GraphEvaluation
from keypoint_paths import shortest_path
from keypoint_supervision import inputs, pose

from cognitive_vln.map_policy.dataset import Segment
from cognitive_vln.map_policy.policy import Timer
from cognitive_vln.map_policy.rollout import initialize


def execute(graph, state, run, target, budget):
    if target is None:
        run["status"] = "STOP"
        return [], 0.0
    path, length = shortest_path(graph, state.node, target)
    events = []
    for v in path:
        if len(run["nodes"]) - 1 >= budget:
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
def navigate(net, encoded, graph, starts, budget):
    m = encoded.memory
    if net.training or graph.ids != m.ids:
        raise ValueError("Invalid deployment policy or map")
    states, runs = zip(*(initialize(graph, e) for e in starts), strict=True)
    active = [i for i, s in enumerate(states) if s is not None]
    pending = {i: [states[i].event] for i in active}
    histories = {i: [states[i].node] for i in active}
    previous = None
    while active:
        timer = Timer(m.xyz.device, True, len(active) == 1)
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
        y = net(encoded, x, previous)
        timer.mark("map_read")
        ids, scores, blocks = net.choose(y, x)
        scores = scores.tolist()
        ids = ids.tolist()
        stops = y.stop.tolist()
        block_ids = blocks.tolist()
        timer.mark("selection")
        keep = []
        for j, i in enumerate(active):
            state, run = states[i], runs[i]
            start = perf_counter()
            ranks = [
                (v, value)
                for v, value in zip(ids[j], scores[j], strict=True)
                if value != -float("inf")
            ]
            if not math.isfinite(stops[j]) or any(
                v < 0 or not math.isfinite(value) for v, value in ranks
            ):
                raise ValueError("Invalid action scores")
            choice = (
                max(range(len(ranks)), key=lambda k: ranks[k][1]) if ranks else None
            )
            target = (
                None
                if choice is None or stops[j] >= ranks[choice][1]
                else ranks[choice][0]
            )
            node = state.node
            rotation = state.rotation
            edge_index = len(run["nodes"]) - 1
            pending[i], length = execute(graph, state, run, target, budget)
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
                    "blocks": block_ids[j],
                    "planned_m": length,
                    "executed_edges": len(pending[i]),
                    "batch_size": len(active),
                    "extra_gpu_bytes": timer.extra_bytes,
                    "times": dict(
                        candidate=1000 * (perf_counter() - start), **timer.times
                    ),
                }
            )
            if run["status"] is None:
                keep.append(j)
        active = [active[j] for j in keep]
        previous = y.history[:, keep, :].contiguous() if active else None
    return runs


class Evaluation(GraphEvaluation):
    rollout = staticmethod(navigate)
    decision = "stop_or_keypoint_then_shortest_path"

    def encode(self, net, maps, scene):
        return net.encode(maps(self.memories[scene]))
