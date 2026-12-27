"""Order-preserving keypoint demonstrations. Targets stay out of policy inputs."""

import random
from dataclasses import dataclass

import numpy as np
import torch
from keypoint_paths import optimal_transitions, shortest_path, teaching_plan
from torch.nn import functional as F

EMPTY = np.empty((0, 12), dtype=np.float32)
NO_TRIAL = 2  # Signed preferences use -1 for near, 0 for a tie and +1 for far.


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
    terminal_start: int


class OverBudget(ValueError):
    """The complete physical demonstration cannot finish within the move limit."""

    def __init__(self, edges):
        super().__init__(f"Training trajectory exceeds evaluation budget ({edges} edges)")
        self.edges = edges


def prepare(seg, graph, cache, full_route, *, reference=None, alternative=None):
    """Recover the reference tail discarded by the dense local-action loader.

    A verified physical route may replace the dense trace between the same
    endpoints. Rebuild all history from its actual edges, including the joins.
    The full reference endpoint anchors the goal and is the final STOP.
    """
    from cognitive_vln.map_policy.candidates import RouteState

    prefix = tuple(int(x["node"]) for x in seg.samples)
    raw = tuple(map(int, full_route))
    if (
        not prefix
        or prefix != tuple(int(u) for _, u in seg.events)
        or prefix[0] != seg.samples[0]["start"]
        or raw[:len(prefix)] != prefix
        or seg.samples[0]["label"]["route"][-1] != raw[-1]
    ):
        raise ValueError("Mismatched history, endpoint or full reference")
    if raw not in cache:
        cache[raw] = teaching_plan(graph, raw)
    route, end, cost = cache[raw]
    if alternative is not None and reference is None:
        raise ValueError("An alternative needs a certified training reference")
    if reference is not None:
        if tuple(reference["raw"]) != raw:
            raise ValueError("Verified route refers to another training trace")
        if "over_budget" in reference:
            if reference["over_budget"] != len(route) - 1 or len(route) <= 118:
                raise ValueError("Stale route budget")
        else:
            verified = tuple(reference["nodes"])
            terminal = reference["terminal"]
            if (not 0 < terminal < len(verified) <= 118 or verified[0] != raw[0]
                    or verified[-1] != raw[-1] or (verified != route) != reference["repaired"]):
                raise ValueError("Verified route changed the endpoints or repair status")
            if verified not in cache:
                cache[verified] = teaching_plan(graph, verified)
            route, end, cost = cache[verified]
            if route != verified:
                raise ValueError("Executor no longer reproduces the verified route")
            if alternative is not None:
                candidate = tuple(alternative["nodes"])
                old, new = alternative["original_visits"], alternative["visits"]
                terminal = alternative["terminal"]
                if (alternative != reference["alternative"] or not 0 < terminal < len(candidate) <= 118
                        or candidate[:2] != route[:2] or candidate[-1] != route[-1]
                        or old != sorted(old) or new != sorted(new) or not old or not new
                        or old[0] != 0 or old[-1] != len(route) - 1
                        or new[0] != 0 or new[-1] != len(candidate) - 1
                        or [route[t] for t in old] != [candidate[t] for t in new]):
                    raise ValueError("Anchor route changed a required visit or departure")
                if candidate not in cache:
                    cache[candidate] = teaching_plan(graph, candidate)
                initial_cost = cost[0]
                route, end, cost = cache[candidate]
                if (route != candidate or cost[0] >= initial_cost
                        or initial_cost - cost[0] != alternative["saved"]):
                    raise ValueError("Anchor route must be executable with fewer decisions")
            raw = route
            prefix = route[:terminal + 1]
    if len(route) > 118:
        raise OverBudget(len(route) - 1)
    # Executing a noncanonical edge can insert extra arrivals. Locate the
    # original terminal boundary by progress, even on routes with revisits.
    terminal_start = len(prefix) - 1
    if route != raw:
        physical_prefix = teaching_plan(graph, prefix)[0]
        if route[:len(physical_prefix)] != physical_prefix:
            raise ValueError("Physical prefix differs from full demonstration")
        terminal_start = len(physical_prefix) - 1
    initial = seg.samples[0]["initial_rotation"]
    state = RouteState(graph, route[0], initial)
    events, samples = [], []
    for i, u in enumerate(route):
        if i:
            state.advance(u)
        events.append(state.event)
        samples.append(pose(i, route[0], initial, u, state.position.tolist(), state.rotation))
    return Demo(seg.scene, seg.eid, seg.words, events, samples, route, end, cost, terminal_start)


def final_approach(route, valid):
    """First arrival after which the entire physical suffix stays in the goal."""
    if not route or route[-1] not in valid:
        raise ValueError("Demonstration must end at an acceptable stop")
    t = len(route) - 1
    while t and route[t - 1] in valid:
        t -= 1
    return t


def decisions(demo, verify_graph=None, *, replan=False):
    """Sample an optimal segmentation, optionally observing one earlier arrival.

    A short executed action changes what the planner sees next, not what the
    expert wanted at the previous state. Keep both halves executable and keep
    every original decision. Each label is optimal from its own arrival.
    """
    from cognitive_vln.map_policy.dataset import Segment

    route = demo.route
    positions = [0]
    inserted = False
    while positions[-1] < len(route) - 1:
        i = positions[-1]
        j = random.choice([k for k in range(i + 1, demo.end[i] + 1)
                           if demo.cost[k] + 1 == demo.cost[i]])
        if replan and i == 0 and j > 1 and demo.cost[1] == demo.cost[0] and j <= demo.end[1]:
            # The paired trial actually visited route[1]. Never create a
            # different short arrival farther along the demonstration.
            positions.append(1)
            inserted = True
        positions.append(j)
    if len(positions) != demo.cost[0] + 1 + inserted or positions[-1] != len(demo.events) - 1:
        raise ValueError("Wrong STOP or incomplete segmentation")
    samples = []
    for i in positions[:-1]:
        candidates = range(i + 1, demo.end[i] + 1)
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
                options=[(route[k], demo.cost[k] + 1 == demo.cost[i]) for k in candidates],
            )
        )
    samples.append(dict(demo.samples[positions[-1]], options=[]))
    return Segment(demo.scene, demo.eid, demo.words, demo.events, samples)


def training_decisions(demo, verify_graph=None, *, trial=None):
    """Revisit a failed short move only when the matched long move succeeded."""
    if trial is None:
        return decisions(demo, verify_graph)
    near, far = trial["near"], trial["far"]
    if (demo.end[0] <= 1 or near["node"] != demo.route[1]
            or far["node"] != demo.route[demo.end[0]]):
        raise ValueError("Distance trial and demonstration disagree")
    return decisions(demo, verify_graph, replan=not near["success"] and far["success"])


def inputs(segments, m, histories=None):
    from cognitive_vln.map_policy.dataset import collate

    data = collate(segments).to(m.xyz.device).inputs
    # Segment lengths are already known on the host. Moving the histogram
    # back from CUDA for the recurrent plan would synchronize every forward.
    data["episode_sizes"] = [len(s.samples) for s in segments]
    rows = [x["node"] for s in segments for x in s.samples]
    if histories is None:
        # Include the current arrival and never the rest of a training route.
        histories = [
            [u for _, u in s.events[: x["t"] + 1]] for s in segments for x in s.samples
        ]
    if [h[-1] for h in histories] != rows:
        raise ValueError("Pose and causal history disagree")
    visits = np.zeros((len(rows), len(m.rows)), dtype=np.int16)
    for i, h in enumerate(histories):
        for u in h:
            visits[i, m.index.column[u]] += 1
    distance, departure, predecessor = m.index.routes(rows)
    for k, values in {
        "accessible": np.isfinite(distance),
        "geodesic": distance,
        "departure": departure,
        "predecessor": predecessor,
        "visits": visits,
        "edges": [len(h) - 1 for h in histories],
    }.items():
        data[k] = torch.as_tensor(values).to(m.xyz.device, non_blocking=True)
    return data


def targets(segments, m, demos, trials=None, *, stops=None):
    index = m.index
    lengths, goals, origin, horizon = [], [], [], []
    stop_mask, boundaries = [], []
    legal, efficient, starts, finals, plan_origin = [], [], [], [], []
    layers, preferences, first_slots = [], [], []
    state_count = 0
    for s in segments:
        demo = demos[s.eid]
        if demo.scene != s.scene:
            raise ValueError("Demonstration building mismatch")
        # The local loader may have waited for an annotation anchor after
        # arrival. Check every physical edge, not just the sampled decisions.
        boundary = (final_approach(demo.route, stops[s.eid])
                    if stops is not None else demo.terminal_start)
        boundaries.append(boundary)
        goal = index.column[demo.route[-1]]
        for current in s.samples:
            t = len(lengths)
            progress = current["t"]
            length = demo.cost[progress]
            if demo.route[progress] != current["node"] or bool(current["options"]) != bool(length):
                raise ValueError("Physical progress or STOP target mismatch")
            stop_mask.append(progress < boundary or length == 0)
            lengths.append(length)
            goals.append(goal)
            choices = current["options"]
            if not length:
                continue
            legal.append([index.column[u] for u, _ in choices])
            efficient.append([index.column[u] for u, good in choices if good])
            trial = trials.get(s.eid) if trials and progress == 0 else None
            if trial is not None:
                if (trial["near"]["node"], trial["far"]["node"]) != (choices[0][0], choices[-1][0]):
                    raise ValueError("Distance feedback disagrees with demonstrated prefix")
                preferences.append({"near": -1, None: 0, "far": 1}[trial["prefer"]])
            else:
                preferences.append(NO_TRIAL)
            offset = len(origin)
            first_slots.append(offset)
            origin.extend([t] * length)
            horizon.extend(range(length))
            transitions = optimal_transitions(demo, progress)
            positions = sorted({progress} | {j for edges in transitions for _, j, _ in edges})
            state = {p: state_count + i for i, p in enumerate(positions)}
            state_count += len(positions)
            starts.append(state[progress])
            finals.append(state[len(demo.route) - 1])
            plan_origin.append(t)
            for ahead, edges in enumerate(transitions):
                if ahead == len(layers):
                    layers.append([])
                layers[ahead].extend(
                    (state[i], state[j], offset + ahead, index.column[node])
                    for i, j, node in edges
                )

    def padded(rows):
        width = max(map(len, rows), default=1)
        return [row + [-1] * (width - len(row)) for row in rows]

    result = {
        key: torch.tensor(values, dtype=torch.long).to(m.xyz.device, non_blocking=True)
        for key, values in {
            "length": lengths, "goal": goals, "origin": origin, "horizon": horizon,
            "legal": padded(legal), "efficient": padded(efficient),
            "preference": preferences, "first_slots": first_slots,
            "plan_starts": starts, "plan_finals": finals, "plan_origin": plan_origin,
        }.items()
    }
    if not legal:
        for name in ("legal", "efficient"):
            result[name] = result[name].reshape(0, 1)
    result["stop_mask"] = torch.tensor(stop_mask, dtype=torch.bool).to(m.xyz.device, non_blocking=True)
    result["terminal_start"] = boundaries
    result["plan_states"] = state_count
    result["plan_layers"] = []
    result["plan_groups"] = []
    # The lattice is a property of the demonstration. Grouping target indices
    # here avoids a variable-size CUDA unique and host wait at every horizon.
    for edges in layers:
        layer = torch.tensor(edges, dtype=torch.long).T.contiguous()
        unique, group = torch.unique(layer[1], sorted=True, return_inverse=True)
        result["plan_layers"].append(layer.to(m.xyz.device, non_blocking=True))
        result["plan_groups"].append((unique.to(m.xyz.device, non_blocking=True),
                                      group.to(m.xyz.device, non_blocking=True)))
    return result


def joint_plan_loss(log_probs, t):
    alpha = log_probs.new_full((t["plan_states"],), -torch.inf)
    alpha = alpha.index_fill(0, t["plan_starts"], 0)
    for layer, (unique, group) in zip(t["plan_layers"], t["plan_groups"], strict=True):
        source, _, slot, point = layer
        values = alpha[source] + log_probs[slot, point]
        maxima = values.new_full((len(unique),), -torch.inf).scatter_reduce(
            0, group, values, reduce="amax", include_self=True,
        ).detach()
        sums = values.new_zeros(len(unique)).scatter_add(
            0, group, (values - maxima[group]).exp(),
        )
        alpha = alpha.index_copy(0, unique, maxima + sums.log())
    result = log_probs.new_zeros(len(t["length"]))
    values = -alpha[t["plan_finals"]] / t["length"][t["plan_origin"]]
    return result.index_add(0, t["plan_origin"], values)


def segment_loss(log_probs, indices):
    selected = log_probs.gather(1, indices.clamp_min(0)).masked_fill(
        indices < 0, -torch.inf
    )
    return -selected.logsumexp(1)


def destination_columns(items, base, stops):
    """Training targets only. Graph IDs and compact action columns differ."""
    rows = [[base.index.column[u] for u in sorted(stops[s.eid])] for s in items]
    if not all(rows):
        raise ValueError("Empty training destination")
    width = max(map(len, rows))
    return torch.tensor([r + [-1] * (width - len(r)) for r in rows],
                        device=base.rows.device, dtype=torch.long)


def destination_loss(scores, columns):
    """Marginal likelihood of all valid sites, once per decision."""
    return segment_loss(scores.float().log_softmax(1), columns)


FUTURE_WEIGHT = 0.5
COUNT_WEIGHT = 0.25
BRANCH_WEIGHT = 0.25
PROGRESS_WEIGHT = 0.25


def progress_loss(scores, geodesic, legal, preference):
    """Compare only points whose entire executed path matches the demonstration."""
    valid = legal >= 0
    columns = legal.clamp_min(0)
    meters = geodesic.gather(1, columns).float().masked_fill(~valid, 0)
    logits = scores.gather(1, columns).masked_fill(~valid, -torch.inf)
    far = valid.sum(1, keepdim=True) - 1
    margin = logits.gather(1, far)[:, 0] - logits[:, 0]
    # Without paired evidence, maximize expected progress within the prefix.
    maximum = meters.amax(1, keepdim=True)
    regret = (maximum - meters) / maximum.clamp_min(1e-8)
    expected = (logits.softmax(1) * regret).sum(1)
    # Successful short moves can defeat long ones. Ties and double failures
    # provide no ranking label, while ordinary imitation remains in force.
    paired = F.softplus(-margin * preference).masked_fill(preference == 0, 0)
    return torch.where(preference == NO_TRIAL, expected, paired)


def branch_loss(log_probs, departure, legal):
    """Log mass of all destinations that begin with the demonstrated edge.

    Legal endpoints enumerate the executable prefix in order, so column zero
    is the very next physical node, even when the chosen keypoint is far away.
    """
    same = departure == legal[:, :1]
    return -log_probs.masked_fill(~same, -torch.inf).logsumexp(1)


def destination_rank(scores, columns):
    """Compare the best acceptable point with its strongest real competitor."""
    # destination_columns places a valid entry first and pads on the right.
    # Repeat that entry for padding so column zero can still be a negative.
    valid = torch.zeros_like(scores, dtype=torch.bool)
    valid.scatter_(1, torch.where(columns < 0, columns[:, :1], columns), True)
    positive = scores.masked_fill(~valid, -torch.inf).amax(1)
    negative = scores.masked_fill(valid, -torch.inf).amax(1)
    return F.softplus(negative - positive)


def goal_by_instruction(values, episode, counts, initial_share, *, scores=None, destinations=None):
    """Reserve part of the fixed goal budget for the first, unassisted read."""
    mean = values.new_zeros(len(counts)).index_add(0, episode, values) / counts
    if not initial_share:
        return mean
    # inputs() concatenates all states of each demonstration in time order.
    start = counts.cumsum(0) - counts
    initial = values[start]
    if destinations is not None:
        # Keep the full likelihood to learn from missing candidates too.
        initial = .5 * (initial + destination_rank(scores[start].float(), destinations))
    return torch.lerp(mean, initial, initial_share)


def loss(output, x, t, *, initial_goal_share=0.):
    length = t["length"]
    stop = F.binary_cross_entropy_with_logits(
        output.stop, (length == 0).float(), reduction="none"
    )
    # A valid earlier stop is neither required nor a negative. The GO loss
    # still teaches how to finish the route conditional on continuing.
    stop = stop.masked_fill(~t["stop_mask"], 0)
    goal = F.cross_entropy(output.goal, t["goal"], reduction="none")
    if "destinations" in t:
        # Preserve precise endpoint grounding inside the acceptable set.
        area = destination_loss(output.goal, t["destinations"][x["episode"]])
        goal = 0.5 * (goal + area)
    count = F.cross_entropy(
        output.length, length - 1, ignore_index=-1, reduction="none"
    )
    first, future = torch.zeros_like(stop), torch.zeros_like(stop)
    if t["origin"].numel():
        # The CPU plan already supplies the exact maximum horizon.
        joint = output.scores(t["origin"], t["horizon"], width=len(t["plan_layers"])).log_softmax(-1)
        now = t["first_slots"]
        moving = t["plan_origin"]
        legal = segment_loss(joint[now], t["legal"])
        efficient = segment_loss(joint[now], t["efficient"])
        progress = progress_loss(joint[now], x["geodesic"][moving], t["legal"], t["preference"])
        # If following a winning point needs more decisions on the reference,
        # avoid pushing it away through the minimum-length lattice.
        far = t["legal"].gather(1, (t["legal"] >= 0).sum(1, keepdim=True) - 1)
        chosen = torch.where(t["preference"][:, None] == -1, t["legal"][:, :1], far)
        conflict = (t["preference"].abs() == 1) & ~(t["efficient"] == chosen).any(1)
        movement = 0.5 * (legal + torch.where(conflict, legal, efficient))
        branch = branch_loss(joint[now], x["departure"][moving], t["legal"])
        movement = (1 - BRANCH_WEIGHT) * movement + BRANCH_WEIGHT * branch
        first = first.index_add(0, moving, movement + PROGRESS_WEIGHT * progress)
        inconsistent = torch.zeros_like(length, dtype=torch.bool).index_copy(0, moving, conflict)
        future = joint_plan_loss(joint, t).masked_fill(inconsistent, 0)
        count = count.masked_fill(inconsistent, 0)

    counts = x["episode"].new_zeros(len(x["words"])).index_add(
        0, x["episode"], torch.ones_like(x["episode"])
    )

    def per_instruction(values):
        return values.new_zeros(len(counts)).index_add(0, x["episode"], values) / counts

    route = goal_by_instruction(goal, x["episode"], counts, initial_goal_share,
                                scores=output.goal, destinations=t.get("destinations"))
    return per_instruction(stop + first), route, per_instruction(future), per_instruction(count)
