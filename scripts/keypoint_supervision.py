"""Order-preserving keypoint demonstrations. Targets stay out of policy inputs."""

import random
from dataclasses import dataclass

import numpy as np
import torch
from keypoint_paths import shortest_path, teaching_plan

EMPTY = np.empty((0, 12), dtype=np.float32)


def pose(t, start, initial, node, position, rotation):
    return {
        "t": t,
        "start": start,
        "initial_rotation": initial,
        "node": node,
        "position": position,
        "rotation": rotation,
        "rows": [],
        "geometry": EMPTY,
    }


@dataclass
class Demo:
    scene: str
    eid: str
    words: torch.Tensor
    events: list
    samples: list
    route: tuple
    end: list
    cost: list


def prepare(seg, graph, cache):
    """Drop all dense local actions. Only verified arrivals and poses survive."""
    from cognitive_vln.map_policy.candidates import RouteState

    raw = tuple(int(x["node"]) for x in seg.samples)
    if raw != tuple(int(u) for _, u in seg.events) or raw[0] != seg.samples[0]["start"]:
        raise ValueError("Mismatched history and reference poses")
    if raw not in cache:
        cache[raw] = teaching_plan(graph, raw)
    route, end, cost = cache[raw]
    if len(route) > 118:
        raise ValueError("Training trajectory exceeds evaluation budget")
    start = route[0]
    initial = seg.samples[0]["initial_rotation"]
    if route == raw:
        events = seg.events
        samples = [
            pose(i, start, initial, u, x["position"], x["rotation"])
            for i, (u, x) in enumerate(zip(raw, seg.samples, strict=True))
        ]
    else:
        state = RouteState(graph, start, initial)
        events, samples = [], []
        for i, u in enumerate(route):
            if i:
                state.advance(u)
            events.append(state.event)
            samples.append(
                pose(i, start, initial, u, state.position.tolist(), state.rotation)
            )
    return Demo(seg.scene, seg.eid, seg.words, events, samples, route, end, cost)


def decisions(demo, verify_graph=None):
    """Resample tied optimal segmentations each pass, keeping the full GRU prefix."""
    from cognitive_vln.map_policy.dataset import Segment

    samples = []
    i = 0
    route = demo.route
    while i < len(route) - 1:
        candidates = range(i + 1, demo.end[i] + 1)
        efficient = [j for j in candidates if demo.cost[j] + 1 == demo.cost[i]]
        j = random.choice(efficient)
        if verify_graph is not None:
            for k in candidates:
                if shortest_path(verify_graph, route[i], route[k])[0] != list(
                    route[i + 1 : k + 1]
                ):
                    raise ValueError("Label shortcuts an intermediate waypoint")
            if demo.end[i] + 1 < len(route):
                k = demo.end[i] + 1
                if route[i] != route[k] and shortest_path(
                    verify_graph, route[i], route[k]
                )[0] == list(route[i + 1 : k + 1]):
                    raise ValueError("Missed legal endpoint")
        samples.append(
            dict(
                demo.samples[i],
                options=[(route[k], k in efficient) for k in candidates],
            )
        )
        i = j
    samples.append(dict(demo.samples[i], options=[]))
    if len(samples) != demo.cost[0] + 1 or samples[-1]["t"] != len(demo.events) - 1:
        raise ValueError("Wrong STOP or incomplete segmentation")
    return Segment(demo.scene, demo.eid, demo.words, demo.events, samples)


def inputs(segments, m, histories=None):
    from cognitive_vln.map_policy.dataset import collate

    data = collate(segments).to(m.xyz.device).inputs
    rows = [x["node"] for s in segments for x in s.samples]
    if histories is None:
        # Include the current arrival and never the rest of a training route.
        histories = [
            [u for _, u in s.events[: x["t"] + 1]] for s in segments for x in s.samples
        ]
    if [h[-1] for h in histories] != rows:
        raise ValueError("Pose and causal history disagree")
    n = len(rows)
    visits = np.zeros((n, len(m.ids)), dtype=np.int16)
    counts = np.zeros((n, len(m.index.owner)), dtype=np.int32)
    here = []
    for i, h in enumerate(histories):
        for u in h:
            visits[i, u] += 1
            counts[i, m.index.slots[u][0]] += 1
        here.append(m.index.slots[h[-1]][0])
    components, sizes = m.index.accessible(rows)
    for k, values in {
        "components": components,
        "counts": sizes,
        "current_region": here,
        "region_visits": counts,
        "visits": visits,
        "edges": [len(h) - 1 for h in histories],
    }.items():
        data[k] = torch.as_tensor(values, device=m.xyz.device)
    return data


def targets(segments, m):
    """Predict the whole ordered suffix at each real decision. No future poses enter x."""
    index = m.index
    lengths, goals, query, step, regions = [], [], [], [], []
    origin, horizon, legal, efficient = [], [], [], []
    offset = 0
    for s in segments:
        goal = index.slots[s.samples[-1]["node"]][0]
        for i, current in enumerate(s.samples):
            t = len(lengths)
            length = len(s.samples) - 1 - i
            if bool(current["options"]) != bool(length):
                raise ValueError("Only the last decision can be STOP")
            lengths.append(length)
            goals.append(goal)
            for ahead in range(length):
                origin.append(t)
                horizon.append(ahead)
                # Preserve equivalence for the first action. Later labels follow
                # the selected coherent, minimum-decision demonstration.
                choices = (
                    current["options"]
                    if ahead == 0
                    else [(s.samples[i + ahead + 1]["node"], True)]
                )
                starts = {}
                valid, best = [], []
                for u, good in choices:
                    region, k = index.slots[u]
                    if region not in starts:
                        starts[region] = offset
                        offset += int(index.sizes[region])
                        query.append(t)
                        step.append(ahead)
                        regions.append(region)
                    point = starts[region] + k
                    valid.append(point)
                    if good:
                        best.append(point)
                legal.append(valid)
                efficient.append(best)

    def padded(rows):
        width = max(map(len, rows), default=0)
        return [row + [-1] * (width - len(row)) for row in rows]

    return {
        key: torch.tensor(values, device=m.xyz.device, dtype=torch.long)
        for key, values in {
            "length": lengths,
            "goal": goals,
            "origin": origin,
            "horizon": horizon,
            "query": query,
            "step": step,
            "region": regions,
            "legal": padded(legal),
            "efficient": padded(efficient),
        }.items()
    }


def segment_loss(log_probs, indices):
    selected = log_probs[indices.clamp_min(0)].masked_fill(indices < 0, -torch.inf)
    return -selected.logsumexp(1)


FUTURE_WEIGHT = 0.5
COUNT_WEIGHT = 0.25


def loss(net, output, x, t):
    from torch.nn import functional as F

    length = t["length"]
    stop = F.binary_cross_entropy_with_logits(
        output.stop, (length == 0).float(), reduction="none"
    )
    goal = F.cross_entropy(output.goal, t["goal"], reduction="none")
    count = F.cross_entropy(
        output.length, length - 1, ignore_index=-1, reduction="none"
    )
    first, future = torch.zeros_like(stop), torch.zeros_like(stop)
    if t["query"].numel():
        joint, _, _, _ = net.points(output, x, t["query"], t["step"], t["region"])
        movement = 0.5 * (
            segment_loss(joint, t["legal"]) + segment_loss(joint, t["efficient"])
        )
        now = t["horizon"] == 0
        first = first.index_add(0, t["origin"], movement * now)
        future = future.index_add(0, t["origin"], movement * (~now)) / (
            length - 1
        ).clamp_min(1)

    def per_instruction(values):
        counts = torch.bincount(x["episode"], minlength=len(x["words"]))
        return values.new_zeros(len(counts)).index_add(0, x["episode"], values) / counts

    return tuple(per_instruction(v) for v in (stop + first, goal, future, count))
