"""Closed-loop training on training buildings. No deployment or scoring changes."""
import math
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from keypoint_paths import teaching_plan
from keypoint_rollout import execute
from keypoint_supervision import (
    PAIR_WEIGHT, destination_columns, destination_loss, final_approach, inputs, loss,
    pose, targets,
)
from rxr_scratch_batches import GOAL_WEIGHT, MAX_STATE_POINTS, TEXT_WEIGHT, chunks, text_alignment
from cognitive_vln.map_policy.dataset import Segment
from cognitive_vln.map_policy.rollout import Start, initialize

BUDGET = 117


def success_sets(data, pool):
    if data["split"] != "train" or set(data["records"]) != set(pool.texts):
        raise ValueError("Require precisely the source's training split")
    stops = {}
    for eid, demo in pool.demos.items():
        scene, ids = data["records"][eid]
        if scene != demo.scene or demo.route[-1] not in ids:
            raise ValueError(f"Invalid training goal {eid}")
        stops[eid] = set(ids)
    return stops


def recovery_suffix(index, route, cursor, node, remaining):
    """Rejoin the closest remaining demonstration, preserving its ordered suffix."""
    distances = index.tree(node)[0]
    j = min(range(cursor, len(route)), key=lambda i: (distances[index.column[route[i]]], i))
    if not math.isfinite(distances[index.column[route[j]]]):
        return None
    path = index.path(node, route[j]) if node != route[j] else []
    suffix = (node, *path, *route[j+1:])
    if len(suffix) - 1 > remaining:
        # Near the physical deadline, supervise only if a direct recovery still fits.
        path = index.path(node, route[-1]) if node != route[-1] else []
        if len(path) > remaining:
            return None
        suffix = (node, *path)
    return suffix


def correction(graph, index, route, cursor, node, remaining):
    suffix = recovery_suffix(index, route, cursor, node, remaining)
    return None if suffix is None else teaching_plan(graph, suffix)


def recovery_columns(index, route, cursor, node, remaining):
    """Return only the executable first segment, using the executor's tree."""
    suffix = recovery_suffix(index, route, cursor, node, remaining)
    if suffix is None:
        return None
    if len(suffix) < 2 or suffix[-1] != route[-1]:
        raise ValueError("Recovery does not reach the demonstrated goal")
    # Both the approach and the prepared demonstration have already been
    # expanded into executable edges. Stop at the first predecessor mismatch.
    parent = index.tree(node)[2]
    previous = index.column[node]
    result = []
    for v in suffix[1:]:
        col = index.column[v]
        if v == node or parent[col] != previous:
            break
        result.append(col)
        previous = col
    if not result:
        raise ValueError("Expected a prepared, executable first recovery edge")
    return result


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
def collect(net, maps, demos, stochastic, *, first_moves=None, encoded=None, initial_goals=None,
            for_replay=False):
    scene = demos[0].scene
    if scene not in maps.allowed or any(d.scene != scene for d in demos):
        raise ValueError("Only training buildings can supply feedback")
    if first_moves is not None and (stochastic or len(first_moves) != len(demos)):
        raise ValueError("Expect one paired deterministic intervention per lane")
    graph = maps.graphs[scene]
    memory = encoded if encoded is not None else net.encode(maps(maps.memories[scene]))
    base = memory.memory
    if base.scene != scene:
        raise ValueError("Rollouts and encoded map disagree")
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
        # Match the differentiable replay's BF16 kernels. Discard this graph
        # immediately after the step; sampling and physical execution stay detached.
        x = inputs(segments, base)
        with torch.set_grad_enabled(for_replay):
            y = net(memory, x, memory=plan)
        if initial_goals is not None and plan is None:
            for lane, goal in zip(active, y.memory.goal.detach().cpu().numpy(), strict=True):
                initial_goals.setdefault(lane.d.eid, goal)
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
            arrivals, _ = execute(graph, base.index, lane.state, lane.run, target, BUDGET)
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
        del y
    return lanes


def compare_moves(near, far):
    """Success first. Only compare decision counts when both runs succeed."""
    if near["success"] != far["success"]:
        return "near" if near["success"] else "far"
    if not near["success"] or near["moves"] == far["moves"]:
        return None
    return "near" if near["moves"] < far["moves"] else "far"


def feedback_source(eid):
    """Accept original and reworded English routes with verified training goals."""
    key = eid.removeprefix("rewrite/")
    if key.isdecimal():
        return "r2r"
    if key.startswith("rxr/") and key[4:].isdecimal():
        return "rxr"
    raise ValueError("Online feedback requires an English navigation demonstration")


@torch.no_grad()
def distance_trials(net, maps, demos, stops):
    """From identical starts execute two legal prefixes, then let the policy finish."""
    if (len({feedback_source(d.eid) for d in demos}) != 1
            or any(d.eid not in stops or d.route[-1] not in stops[d.eid] for d in demos)):
        raise ValueError("Expected audited demonstrations from one training source")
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


def advance_cursor(route, cursor, arrivals):
    """Advance only through the observed prefix, keeping repeated visits in order."""
    for _, node in arrivals:
        if cursor + 1 < len(route) and route[cursor + 1] == node:
            cursor += 1
        elif route[cursor] != node and node in route[cursor + 1:]:
            cursor = route.index(node, cursor + 1)
    return cursor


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
            cursor = advance_cursor(d.route, cursor, lane.events[last:t+1])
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
    encoded = net.encode(maps(base)) if stochastic else None
    lanes = collect(net, maps, demos, stochastic, encoded=encoded, for_replay=stochastic)
    if not stochastic:
        net.train()
        maps.train()
    labels, segments, audit, sampled_labels = {}, [], [], []
    limit = max(1, MAX_STATE_POINTS // len(base.rows))
    hits = states = 0
    for lane in lanes:
        pairs, success = feedback_rows(lane, graph, base, stops[lane.d.eid], stochastic)
        hits += success
        states += len(pairs)
        if stochastic:
            sampled_labels.append([label for _, label in pairs])
        else:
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
    if stochastic:
        y, order = replay_sampled(net, encoded, lanes)
        actions, weights, sampled = zip(*(sampled_labels[i][t] for i, t in order), strict=True)
        logp, replay_error = checked_log_policy(y, actions, sampled)
        objective = -(logp * y.stop.new_tensor(weights)).sum() / len(ids)
        if not objective.isfinite():
            raise ValueError("Nonfinite online objective")
        objective.backward()
        value = objective.item()
    for part in chunks(segments, len(base.rows)):
        x = inputs(part, base)
        if set(x) & {"goal", "reward", "route", "options", "length", "progress"}:
            raise ValueError("Label leakage")
        y = net(net.encode(maps(base)), x)
        supervision = [v for s in part for v in labels[id(s)][0]]
        t = corrected_targets(supervision, scene, base)
        if not torch.equal(y.current, y.current.new_tensor([v[0][0][0] for v in supervision])):
            raise ValueError("Expert corrected another pose")
        first, goal, pairs = loss(y, x, t)
        weights = first.new_tensor([labels[id(s)][1] for s in part])
        objective = (weights * (first + GOAL_WEIGHT*goal + PAIR_WEIGHT*pairs)).sum() / len(ids)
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
        for name, layers in {**net.groups(), **maps.audit_groups()}.items():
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
        if not maps.audit_groups().keys() <= set(changed) or not set(net.groups()).intersection(changed):
            raise ValueError("Online feedback did not update both policy and map")
        result.update(scene=scene, ids=ids, supervision=audit, changed=changed)
    return result


# Demonstrations, sampled outcomes and recovery all share one optimizer step.
RECOVERY_WEIGHT = .5
OUTCOME_WEIGHT = .15


def advantages(success, group_size=2):
    """Average the existing pairwise reward difference over all other attempts.

    Each contiguous group starts from one instruction and pose. Excluding
    the current sample keeps its baseline independent of its own actions.
    """
    if group_size < 2 or not success or len(success) % group_size:
        raise ValueError("Incomplete rollout group")
    result = []
    for start in range(0, len(success), group_size):
        group = success[start:start + group_size]
        wins = sum(group)
        result.extend((group_size * float(won) - wins) / (group_size - 1) for won in group)
    return result


def group_outcomes(lanes, ids, stops, group_size):
    """Align rewards by command before replaying the sampled steps."""
    if (group_size < 2 or len(ids) != len(set(ids)) or len(lanes) != group_size * len(ids)
            or any(lane.d.eid != ids[k // group_size] for k, lane in enumerate(lanes))):
        raise ValueError("Rollout groups do not match the sampled instructions")
    won = [l.run["status"] == "STOP" and l.state.node in stops[l.d.eid] for l in lanes]
    outcomes = [sum(won[i:i+group_size]) for i in range(0, len(won), group_size)]
    # Keep a paired control within each group without changing the updates.
    first_pair = sum(won[i] != won[i+1] for i in range(0, len(won), group_size))
    counts = dict(groups=len(ids), all_won=outcomes.count(group_size), all_failed=outcomes.count(0),
                  discordant=sum(0 < n < group_size for n in outcomes),
                  first_pair_discordant=first_pair)
    return won, advantages(won, group_size), counts


def recovery_labels(lane, graph, index, valid):
    """Correct failed decisions from their actual histories, never from a reset pose."""
    d = lane.d
    boundary = final_approach(d.route, valid)
    cursor = offset = 0
    on_demo = True
    result = []
    for row in lane.rows:
        u, t = row["node"], row["t"]
        if lane.events[t][1] != u or t < offset:
            raise ValueError("Out-of-order recovery state")
        arrivals = lane.events[offset:t+1]
        on_demo = on_demo and tuple(v for _, v in arrivals) == d.route[offset:t+1]
        cursor = advance_cursor(d.route, cursor, arrivals)
        offset = t + 1
        # A missed legal STOP is the correction. Never teach a contradictory
        # movement, and never replace the genuine goal with the current pose.
        if u in valid:
            # A demonstrated pass-through can leave the goal and return
            # later. Do not contradict its GO target with an early STOP.
            result.append(None if on_demo and t < boundary else [])
            continue
        result.append(recovery_columns(index, d.route, cursor, u, BUDGET - t))
    return result


def checked_log_policy(y, actions, sampled):
    action = torch.as_tensor(actions, device=y.stop.device)
    logp = log_policy(y.stop, y.points, action)
    drift = (logp.detach() - logp.new_tensor(sampled)).abs().amax().item()
    if not math.isfinite(drift) or drift > .05:
        raise ValueError(f"Sampled action and replay differ by {drift}")
    return logp, drift


def paired_loss(y, actions, sampled, advantage, recovery, scale):
    """Joint STOP/GO likelihood and ordered correction on the same policy states."""
    from keypoint_supervision import segment_loss

    logp, drift = checked_log_policy(y, actions, sampled)
    policy = -(logp * logp.new_tensor(advantage)).sum()
    correction_loss = y.stop.new_zeros(())
    labeled = [i for i, r in enumerate(recovery) if r is not None]
    if labeled:
        should_stop = y.stop.new_tensor([not recovery[i] for i in labeled])
        losses = F.binary_cross_entropy_with_logits(y.stop[labeled], should_stop, reduction="none")
        weight = losses.new_tensor(scale)
        correction_loss = (losses * weight[labeled]).sum()
        go = [i for i in labeled if recovery[i]]
        if go:
            width = max(len(recovery[i]) for i in go)
            columns = torch.tensor([recovery[i] + [-1] * (width-len(recovery[i])) for i in go],
                                   device=y.points.device, dtype=torch.long)
            movement = segment_loss(y.points[go].float().log_softmax(1), columns)
            correction_loss = correction_loss + (movement * weight[go]).sum()
    return policy, correction_loss, drift


def replay_sampled(net, encoded, lanes):
    """Rebuild the exact active batch and prefix padding from each sampling step.

    BF16 action probabilities can change when flattening unrelated time steps
    together. Compact in sampling order, including lanes with zero advantage,
    and keep the recurrent goal attached to the next step's computation graph.
    """
    from keypoint_policy import RETAIN_PAIRS, RETAIN_TOKENS

    base = encoded.memory
    active = list(range(len(lanes)))
    plan = None
    order, outputs = [], []
    step = retained = 0
    while active:
        segments = []
        for i in active:
            lane = lanes[i]
            row = lane.rows[step]
            segments.append(Segment(base.scene, lane.d.eid, lane.d.words,
                                    lane.events[:row["t"]+1], [row]))
            order.append((i, step))
        x = inputs(segments, base)
        if set(x) & {"goal", "reward", "route", "options", "length", "progress"}:
            raise ValueError("Label leakage")
        # Only keep a bounded prefix of activations. Map encoding is shared
        # across steps and checkpointing never resamples an action.
        retained += len(active)
        if retained * len(base.ids) > RETAIN_TOKENS or retained * len(base.rows)**2 > RETAIN_PAIRS:
            y = checkpoint(net, encoded, x, plan, use_reentrant=False, preserve_rng_state=False)
        else:
            y = net(encoded, x, memory=plan)
        outputs.append((y.current, y.stop, y.points, y.goal))
        step += 1
        keep = [j for j, i in enumerate(active) if step < len(lanes[i].rows)]
        plan = y.memory.select(keep) if keep else None
        active = [active[j] for j in keep]
    current, stop, points, goal = (torch.cat(v) for v in zip(*outputs, strict=True))
    if current.tolist() != [lanes[i].rows[t]["node"] for i, t in order]:
        raise ValueError("Replay lost the sampled pose")
    return SimpleNamespace(stop=stop, points=points, goal=goal), order


def grouped_feedback(net, maps, pool, ids, stops, audit):
    """Accumulate gradients before the imitation loss, clipping and single optimizer step."""
    group_size = pool.feedback_rollouts
    demos = [pool.demos[i] for i in ids]
    scene = demos[0].scene
    if (stops is None or scene not in maps.allowed or group_size < 2 or len(set(ids)) != len(ids)
            or len({feedback_source(i) for i in ids}) != 1
            or any(d.scene != scene or d.eid not in stops or d.route[-1] not in stops[d.eid]
                   for d in demos)):
        raise ValueError("Unexpected grouped feedback data")
    base, graph = maps.memories[scene], maps.graphs[scene]
    training = net.training, maps.training
    net.eval()
    maps.eval()
    try:
        encoded = net.encode(maps(base))
        lanes = collect(net, maps, [d for d in demos for _ in range(group_size)], True,
                        encoded=encoded, for_replay=True)
        won, adv, counts = group_outcomes(lanes, ids, stops, group_size)
        labels, traces = [], []
        corrected_go = corrected_stop = 0
        for lane, win, weight in zip(lanes, won, adv, strict=True):
            actions = [base.index.column[v] if v is not None else -1 for v in lane.actions]
            recovery = ([None] * len(actions) if win else
                        recovery_labels(lane, graph, base.index, stops[lane.d.eid]))
            if not len(actions) == len(recovery) == len(lane.rows) == len(lane.logp):
                raise ValueError("Incomplete sampled episode")
            if audit:
                traces.append(dict(eid=lane.d.eid, nodes=[u for _, u in lane.events],
                                   t=[s["t"] for s in lane.rows], actions=lane.actions,
                                   recovery_columns=recovery, status=lane.run["status"],
                                   success=win, advantage=weight))
            corrected_go += sum(bool(r) for r in recovery)
            corrected_stop += recovery.count([])
            n = sum(r is not None for r in recovery)
            labels.append(list(zip(actions, lane.logp, [weight]*len(actions),
                                   recovery, [1/max(1,n)]*len(actions), strict=True)))
        pg = recover = max_drift = goal_recovery = 0.
        goal_states = 0
        if not all(won):
            y, order = replay_sampled(net, encoded, lanes)
            args = list(zip(*(labels[i][t] for i, t in order), strict=True))
            policy, repair, drift = paired_loss(y, *args)
            # Failed lanes keep their actual history. Only states with a
            # feasible recovery or valid STOP receive destination supervision.
            labeled = [j for j, label in enumerate(args[3]) if label is not None]
            if labeled:
                columns = destination_columns([lane.d for lane in lanes], base, stops)
                area = destination_loss(y.goal[labeled], columns[[order[j][0] for j in labeled]])
                weights = area.new_tensor(args[4])[labeled]
                goal_cost = (weights * area).sum()
                repair = repair + GOAL_WEIGHT * goal_cost
                goal_recovery += goal_cost.detach().item() / len(lanes)
                goal_states += len(labeled)
            objective = (OUTCOME_WEIGHT * policy + RECOVERY_WEIGHT * repair) / len(lanes)
            if not objective.isfinite():
                raise ValueError("Nonfinite feedback loss")
            objective.backward()
            pg += policy.item()/len(lanes)
            recover += repair.item()/len(lanes)
            max_drift = max(max_drift, drift)
            del y, policy, repair, objective
        if goal_states != corrected_go + corrected_stop:
            raise ValueError("Destination and recovery states differ")
        return dict(attempts=len(lanes), successes=sum(won), **counts,
                    goal_states=goal_states, goal_recovery_loss=goal_recovery,
                    correct_moves=corrected_go, correct_stops=corrected_stop,
                    policy_loss=pg, recovery_loss=recover, replay_error=max_drift,
                    **({"traces": traces} if audit else {}))
    finally:
        net.train(training[0])
        maps.train(training[1])
