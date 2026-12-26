"""Closed-loop training on training buildings. No deployment or scoring changes."""
import math
from contextlib import contextmanager
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from keypoint_paths import shortest_path, teaching_plan
from keypoint_rollout import execute
from keypoint_supervision import COUNT_WEIGHT, FUTURE_WEIGHT, inputs, loss, pose, targets
from rxr_scratch_batches import GOAL_WEIGHT, MAX_STATE_POINTS, TEXT_WEIGHT, chunks, text_alignment
from cognitive_vln.map_policy.dataset import Segment
from cognitive_vln.map_policy.rollout import Start, initialize

BUDGET = 117


def success_sets(data, pool):
    if data["split"] != "train" or set(data["records"]) != set(pool.texts):
        raise ValueError("Require precisely the R2R training split")
    stops = {}
    for eid, demo in pool.demos.items():
        scene, ids = data["records"][eid]
        if scene != demo.scene or demo.route[-1] not in ids:
            raise ValueError(f"Invalid training goal {eid}")
        stops[eid] = set(ids)
    return stops


def correction(graph, index, route, cursor, node, remaining):
    """Rejoin the closest remaining demonstration, preserving its ordered suffix."""
    distances = index.tree(node)[0]
    j = min(range(cursor, len(route)), key=lambda i: (distances[index.column[route[i]]], i))
    if not math.isfinite(distances[index.column[route[j]]]):
        return None
    path = shortest_path(graph, node, route[j])[0] if node != route[j] else []
    suffix = (node, *path, *route[j+1:])
    if len(suffix) - 1 > remaining:
        # Near the physical deadline, supervise only if a direct recovery still fits.
        path = shortest_path(graph, node, route[-1])[0] if node != route[-1] else []
        if len(path) > remaining:
            return None
        suffix = (node, *path)
    return teaching_plan(graph, suffix)


def return_weight(success, initial, final):
    """Undiscounted terminal reward plus telescoping progress, with a constant baseline."""
    return float(success) + .25 * (math.exp(-final/3) - math.exp(-initial/3)) - .05


def log_policy(stop, points, action):
    """The STOP probability and the conditional distribution over all reachable points."""
    moving = action >= 0
    values = F.logsigmoid(stop)
    if moving.any():
        values = values.clone()
        values[moving] = (F.logsigmoid(-stop[moving]) +
                          points[moving].log_softmax(1).gather(1, action[moving, None])[:, 0])
    return values


@torch.no_grad()
def collect(net, maps, demos, stochastic, *, first_moves=None):
    scene = demos[0].scene
    if scene not in maps.allowed or any(d.scene != scene for d in demos):
        raise ValueError("Only training buildings can supply feedback")
    if first_moves is not None and (stochastic or len(first_moves) != len(demos)):
        raise ValueError("Expect one paired deterministic intervention per lane")
    graph = maps.graphs[scene]
    memory = net.encode(maps(maps.memories[scene]))
    base = memory.memory
    lanes = []
    for d in demos:
        state, run = initialize(graph, Start(d.eid, d.route[0], d.samples[0]["initial_rotation"], d.words))
        lanes.append(SimpleNamespace(d=d, state=state, run=run, events=[state.event], rows=[], actions=[], logp=[]))
    active = lanes.copy()
    plan = None
    while active:
        segments = []
        for lane in active:
            s = lane.state
            row = pose(len(lane.events)-1, s.start, s.initial_rotation, s.node, s.position.tolist(), s.rotation)
            lane.rows.append(row)
            segments.append(Segment(scene, lane.d.eid, lane.d.words, lane.events, [row]))
        y = net(memory, inputs(segments, base), memory=plan)
        can_move = y.points.isfinite().any(1)
        if not torch.isfinite(y.stop).all() or torch.isnan(y.points).any():
            raise ValueError("Nonfinite rollout policy")
        if stochastic:
            halt = torch.rand_like(y.stop) < y.stop.sigmoid()
            logits = y.points.masked_fill(~can_move[:, None], 0)
            columns = torch.multinomial(logits.softmax(1), 1)[:, 0]
        else:
            halt, columns = y.stop >= 0, y.points.argmax(1)
        choices = base.rows[columns].masked_fill(halt | ~can_move, -1)
        if stochastic:
            values = log_policy(y.stop, y.points, columns.masked_fill(halt | ~can_move, -1))
            for lane, value in zip(active, values.tolist(), strict=True):
                lane.logp.append(value)
        moves = choices.tolist() if first_moves is None else first_moves
        for lane, node in zip(active, moves, strict=True):
            target = None if node < 0 else node
            lane.actions.append(target)
            arrivals, _ = execute(graph, lane.state, lane.run, target, BUDGET)
            if first_moves is not None:
                if (not arrivals or len(arrivals) > lane.d.end[0]
                        or tuple(v for _, v in arrivals) != lane.d.route[1:len(arrivals)+1]):
                    raise ValueError("Intervention left the physical demonstration")
                lane.first_m = lane.state.distance
            lane.events.extend(arrivals)
            if target is not None and not arrivals and lane.run["status"] is None:
                raise ValueError("No progress after executing a keypoint")
        first_moves = None
        keep = [i for i, lane in enumerate(active) if lane.run["status"] is None]
        plan = y.memory.select(keep) if keep else None
        active = [active[i] for i in keep]
    return lanes


def compare_moves(near, far):
    """Success first. Only compare decision counts when both runs succeed."""
    if near["success"] != far["success"]:
        return "near" if near["success"] else "far"
    if not near["success"] or near["moves"] == far["moves"]:
        return None
    return "near" if near["moves"] < far["moves"] else "far"


@torch.no_grad()
def distance_trials(net, maps, demos, stops):
    """From identical starts execute two legal prefixes, then let the policy finish."""
    if any(d.eid.startswith("rxr/") or d.eid not in stops or d.route[-1] not in stops[d.eid]
           for d in demos):
        raise ValueError("Expected audited R2R training demonstrations")
    eligible = [d for d in demos if d.end and d.end[0] > 1]
    if not eligible:
        return {}
    paired = [d for d in eligible for _ in range(2)]
    moves = [d.route[j] for d in eligible for j in (1, d.end[0])]
    training = net.training, maps.training
    net.eval()
    maps.eval()
    try:
        lanes = collect(net, maps, paired, False, first_moves=moves)
    finally:
        net.train(training[0])
        maps.train(training[1])

    def outcome(lane):
        success = lane.run["status"] == "STOP" and lane.state.node in stops[lane.d.eid]
        return dict(node=lane.actions[0], meters=lane.first_m, success=success,
                    moves=sum(v is not None for v in lane.actions), status=lane.run["status"],
                    final=lane.state.node)

    results = {}
    for d, a, b in zip(eligible, lanes[::2], lanes[1::2], strict=True):
        near, far = outcome(a), outcome(b)
        if far["meters"] > near["meters"]:
            results[d.eid] = dict(near=near, far=far, prefer=compare_moves(near, far))
    return results


def feedback_rows(lane, graph, base, valid, stochastic):
    d = lane.d
    success = lane.run["status"] == "STOP" and lane.state.node in valid
    index = base.index
    goal = index.column[d.route[-1]]
    final = index.tree(lane.state.node)[0][goal]
    cursor = 0
    last = 0
    examples = []
    for row, action in zip(lane.rows, lane.actions, strict=True):
        u, t = row["node"], row["t"]
        if lane.events[t][1] != u or len(lane.events) != len(lane.run["nodes"]):
            raise ValueError("History does not match executed trajectory")
        if stochastic:
            weight = return_weight(success, index.tree(u)[0][goal], final)
            examples.append((row, (index.column[action] if action is not None else -1, weight, lane.logp[len(examples)])))
        else:
            for _, v in lane.events[last:t+1]:
                if cursor + 1 < len(d.route) and d.route[cursor+1] == v:
                    cursor += 1
                elif d.route[cursor] != v and v in d.route[cursor+1:]:
                    cursor = d.route.index(v, cursor+1)
            last = t+1
            label = correction(graph, index, d.route, cursor, u, BUDGET-t)
            if label is not None:
                examples.append((row, (label, u in valid)))
    if not examples:
        raise ValueError("Missing feedback, including at the expert start")
    return examples, success


def corrected_targets(labels, scene, base):
    """Build targets in their own coordinate system. Actual histories stay in inputs."""
    segments, demos = [], {}
    for i, ((route, end, cost), valid) in enumerate(labels):
        demos[i] = SimpleNamespace(scene=scene, route=route, end=end, cost=cost,
                                   terminal_start=0 if valid else 1)
        options = [(route[j], cost[j]+1 == cost[0]) for j in range(1, end[0]+1)] if end else []
        sample = dict(t=0, node=route[0], options=options)
        segments.append(SimpleNamespace(eid=i, scene=scene, samples=[sample]))
    return targets(segments, base, demos)


@contextmanager
def replay_rnns(net):
    # cuDNN needs training buffers for backward. Preserve exact inference
    # dropout probabilities for all layers during policy-gradient replay.
    saved = [(m, m.dropout, m.training) for m in net.modules() if isinstance(m, torch.nn.RNNBase)]
    try:
        for m, _, _ in saved:
            m.dropout = 0.
            m.train()
        yield
    finally:
        for m, dropout, training in saved:
            m.dropout = dropout
            m.train(training)


def feedback_update(net, maps, pool, ids, opt, stops, stochastic, check, groups=()):
    demos = [pool.demos[i] for i in ids]
    scene = demos[0].scene
    if scene not in maps.allowed or any(d.scene != scene or d.eid not in stops for d in demos):
        raise ValueError("Unexpected online feedback split")
    graph, base = maps.graphs[scene], maps.memories[scene]
    # Use deployment mode to collect trajectories without dropout.
    net.eval()
    maps.eval()
    opt.zero_grad(set_to_none=True)
    lanes = collect(net, maps, demos, stochastic)
    if not stochastic:
        net.train()
        maps.train()
    labels, segments, audit = {}, [], []
    # A sampled action's log probability depends on all preceding plan updates.
    # Pack complete lanes together but never restart memory midway through one.
    limit = BUDGET + 1 if stochastic else max(1, MAX_STATE_POINTS // len(base.rows))
    hits = states = 0
    for lane in lanes:
        pairs, success = feedback_rows(lane, graph, base, stops[lane.d.eid], stochastic)
        hits += success
        states += len(pairs)
        for offset in range(0, len(pairs), limit):
            part = pairs[offset:offset+limit]
            rows = [row for row, _ in part]
            # Keep all causal events through the last supervised state only.
            seg = Segment(scene, lane.d.eid, lane.d.words, lane.events[:rows[-1]["t"]+1], rows)
            labels[id(seg)] = ([label for _, label in part], len(part)/len(pairs))
            segments.append(seg)
        if check:
            audit.append(dict(id=lane.d.eid, success=success, status=lane.run["status"],
                              history=[v for _, v in lane.events], choices=lane.actions,
                              states=[r["t"] for r in lane.rows], supervised=[r["t"] for r,_ in pairs],
                              feedback=[v if stochastic else v[0][0] for _,v in pairs]))
    value = replay_error = 0.
    for part in chunks(segments, len(base.rows)):
        x = inputs(part, base)
        if set(x) & {"goal", "reward", "route", "options", "length", "progress"}:
            raise ValueError("Label leakage")
        if stochastic:
            with replay_rnns(net):
                y = net(net.encode(maps(base)), x)
        else:
            y = net(net.encode(maps(base)), x)
        supervision = [v for s in part for v in labels[id(s)][0]]
        if stochastic:
            a, w, sampled = zip(*supervision)
            action = torch.tensor(a, device=y.stop.device)
            logp = log_policy(y.stop, y.points, action)
            replay_error = max(replay_error, (logp.detach()-logp.new_tensor(sampled)).abs().max().item())
            if replay_error > .05:
                raise ValueError(f"Policy replay log probability changed by {replay_error}")
            objective = -(logp * y.stop.new_tensor(w)).sum() / len(ids)
        else:
            t = corrected_targets(supervision, scene, base)
            if not torch.equal(y.current, y.current.new_tensor([v[0][0][0] for v in supervision])):
                raise ValueError("Expert corrected another pose")
            first, goal, future, count = loss(y, x, t)
            weights = first.new_tensor([labels[id(s)][1] for s in part])
            objective = (weights * (first + GOAL_WEIGHT*goal + FUTURE_WEIGHT*future
                                    + COUNT_WEIGHT*count)).sum() / len(ids)
        if not objective.isfinite():
            raise ValueError("Nonfinite online objective")
        objective.backward()
        value += objective.item()
        del y, objective
    if groups:
        if stochastic:
            raise ValueError("Policy gradient must not see paraphrase labels")
        net.train()
        alignment = text_alignment(net, pool, groups, base.xyz.device)
        (TEXT_WEIGHT * alignment).backward()
        net.eval()
    norms = [torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True).item()
             for m in (net, maps)]
    before = {}
    if check:
        for name, layers in {**net.groups(), "map_encoder": (maps.model,),
                             "projection": (maps.projection,)}.items():
            params = [p for layer in layers for p in layer.parameters()
                      if p.grad is not None and p.grad.abs().max().item() > 0]
            if params:
                p = max(params, key=lambda p: p.grad.abs().max().item())
                before[name] = (p, p.detach().clone())
    opt.step()
    result = dict(action=value, decisions=states, rollout_success=int(hits),
                  sampled_actions=sum(len(x.actions) for x in lanes),
                  replay_logp_max_error=replay_error, policy_norm=norms[0], map_norm=norms[1])
    if check:
        changed = [name for name,(p,v) in before.items() if p.isfinite().all() and not torch.equal(p,v)]
        if not {"map_encoder", "projection"} <= set(changed) or len(changed) < 3:
            raise ValueError("Online feedback did not update both policy and map")
        result.update(scene=scene, ids=ids, supervision=audit, changed=changed)
    return result
