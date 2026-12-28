"""Aggregate corrections on deployment trajectories from English training buildings."""

from collections import Counter, defaultdict
from contextlib import nullcontext
import random
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.dataset import Segment
from cognitive_vln.map_policy.rollout import Start, initialize
from keypoint_continuations import SAMPLES, verify
from keypoint_feedback import BUDGET, RECOVERY_WEIGHT, collect, recovery_columns, recovery_labels
from keypoint_rollout import execute, navigate
from keypoint_supervision import destination_columns, destination_loss, inputs, pose, segment_loss
from keypoint_wait import exit_if_paused
from rxr_scratch_batches import GOAL_WEIGHT, chunks


ROTATION = 4


def shard(core, epoch, seed):
    """Refresh each unmodified human command once per cycle, including prior successes."""
    scenes = defaultdict(list)
    for name in ("r2r", "rxr"):
        for eid, demo in core[name].demos.items():
            if not (eid.isdecimal() if name == "r2r" else eid.startswith("rxr/") and eid[4:].isdecimal()):
                raise ValueError("DAgger expects original English training commands")
            scenes[demo.scene].append(eid)
    selected = {}
    for scene, ids in sorted(scenes.items()):
        ids.sort()
        random.Random(f"{seed}/dagger/{scene}").shuffle(ids)
        part = ids[(epoch - 1) % ROTATION::ROTATION]
        if part:
            selected[scene] = part
    return selected


def start(d):
    return Start(d.eid, d.route[0], d.samples[0]["initial_rotation"], d.words)


def _physical(demo, graph, index, valid, trace):
    """Recover each pose from the executed keypoints. Never feed a future action to the policy."""
    nodes, actions = trace["nodes"], trace["actions"]
    if (demo.scene != trace["scene"] or not actions or not nodes or nodes[0] != demo.route[0]
            or demo.route[-1] not in valid or len(nodes) > BUDGET + 1):
        raise ValueError("Invalid DAgger origin or destination")
    state, run = initialize(graph, start(demo))
    lane = SimpleNamespace(d=demo, events=[state.event], rows=[])
    for move in actions:
        if run["status"] is not None or move == state.node:
            raise ValueError("Invalid action after terminal or empty move")
        lane.rows.append(pose(len(lane.events)-1, state.start, state.initial_rotation,
                              state.node, state.position.tolist(), state.rotation))
        arrivals, _ = execute(graph, index, state, run, move, BUDGET)
        lane.events.extend(arrivals)
    if (not run["status"] or run["status"] != trace["status"]
            or nodes != [u for _, u in lane.events]
            or trace["steps"] != [r["t"] for r in lane.rows]):
        raise ValueError("DAgger trajectory differs from physical replay")
    return lane, run["status"] == "STOP" and state.node in valid


def replay(demo, graph, index, valid, trace):
    lane, success = _physical(demo, graph, index, valid, trace)
    if success:
        return None
    # Only correct a mistaken decision. Preserve the causal prefix, including
    # its earlier correct moves. Give any matching executable prefix credit.
    labels = recovery_labels(lane, graph, index, valid)
    errors = {}
    for j, (action, label) in enumerate(zip(trace["actions"], labels, strict=True)):
        if label is None:
            continue
        if label and action is not None and index.column[action] in label:
            continue
        if not label and action is None:
            continue
        errors[j] = label
    if not errors:
        return None
    end = max(errors)
    segment = Segment(demo.scene, demo.eid, demo.words, lane.events[:lane.rows[end]["t"]+1],
                      lane.rows[:end+1])
    return segment, errors


def continuation(demo, graph, index, valid, trace):
    """Teach only the movement and destination from the first changed decision."""
    other = trace["continuation"]
    lane, success = _physical(demo, graph, index, valid, other)
    fork = next((j for j, (a, b) in enumerate(zip(trace["actions"], other["actions"]))
                 if a != b), None)
    if (not success or fork is None or other["scene"] != trace["scene"]
            or trace["steps"][:fork+1] != other["steps"][:fork+1]):
        raise ValueError("Not a successful continuation from the same decisions")
    end = other["steps"][fork] + 1
    if trace["nodes"][:end] != other["nodes"][:end]:
        raise ValueError("Inconsistent history before the fork")
    labels = {}
    nodes = tuple(other["nodes"])
    for j in range(fork, len(lane.rows)):
        cursor, action = other["steps"][j], other["actions"][j]
        node = nodes[cursor]
        if action is None:
            # At the destination the navigation loss teaches only the goal area.
            labels[j] = []
        elif node not in valid:
            options = recovery_columns(index, nodes, cursor, node, BUDGET - cursor)
            if not options or index.column[action] not in options:
                raise ValueError("Sampled action is not an executable prefix")
            labels[j] = options
    if not any(labels.values()) and other["actions"][fork] is not None:
        return None
    segment = Segment(demo.scene, demo.eid, demo.words, lane.events, lane.rows)
    return segment, labels


def alternatives(out, ids, demos, net, maps, stops, encoded):
    """Sample only on failed commands. Rank before checking reference anchors."""
    index = encoded.memory.index
    options = defaultdict(list)
    for k in range(0, len(ids), 32 // SAMPLES):
        exit_if_paused(out)
        batch = [demos[i] for i in ids[k:k+32 // SAMPLES] for _ in range(SAMPLES)]
        goals = {}
        lanes = collect(net, maps, batch, True, encoded=encoded, initial_goals=goals)
        for lane in lanes:
            i, node = lane.d.eid, lane.state.node
            if lane.run["status"] != "STOP" or node not in stops[i]:
                continue
            mass = float(goals[i][index.tree(node)[0] < 3.].sum())
            options[i].append(dict(
                scene=lane.d.scene, status="STOP", mass=mass,
                nodes=[u for _, u in lane.events], actions=lane.actions,
                steps=[r["t"] for r in lane.rows]))
    for traces in options.values():
        traces.sort(key=lambda t: -t["mass"])
    return options


@torch.inference_mode()
def collect_shard(out, selected, demos, net, maps, stops, epoch, sample_continuations):
    """Use the same deterministic rollout and STOP as validation on train maps only."""
    training = net.training, maps.training
    net.eval()
    maps.eval()
    failed, counts, choices = {}, Counter(), {}
    try:
        for scene, ids in selected.items():
            exit_if_paused(out)
            if (scene not in maps.allowed or scene in maps.unseen or scene in maps.auxiliary
                    or any(demos[i].scene != scene for i in ids)):
                raise ValueError("Unexpected collection map")
            graph = maps.graphs[scene]
            reverse = {g: j for j, g in enumerate(graph.ids)}
            encoded = net.encode(maps(maps.memories[scene]))
            for k in range(0, len(ids), 32):
                exit_if_paused(out)
                batch = ids[k:k+32]
                rollouts = navigate(net, encoded, graph, [start(demos[i]) for i in batch], BUDGET)
                for eid, run in zip(batch, rollouts, strict=True):
                    if run["episode"] != eid or run["nodes"][0] != graph.ids[demos[eid].route[0]]:
                        raise ValueError("DAgger changed the starting episode")
                    nodes = [reverse[g] for g in run["nodes"]]
                    counts["collected"] += 1
                    if run["status"] == "STOP" and nodes[-1] in stops[eid]:
                        counts["success"] += 1
                        continue
                    decisions = run["decisions"]
                    failed[eid] = dict(
                        epoch=epoch, scene=scene, status=run["status"], nodes=nodes,
                        steps=[q["edge_index"] for q in decisions],
                        actions=[reverse[q["selected"]] if q["selected"] is not None else None
                                 for q in decisions])
            missed = [i for i in ids if i in failed]
            if missed and sample_continuations:
                # Sampling must not perturb later dropout or online rollout seeds.
                device = encoded.memory.rows.device
                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    seed = int(torch.initial_seed()) + epoch + counts["collected"]
                    generator = (torch.cuda.default_generators[device.index]
                                 if device.type == "cuda" else torch.default_generator)
                    generator.manual_seed(seed % (2**63))
                    options = alternatives(out, missed, demos, net, maps, stops, encoded)
                counts["sampled"] += len(missed) * SAMPLES
                counts["stopped_in_goal"] += sum(map(len, options.values()))
                if options:
                    choices[scene] = options
            del encoded
        candidates = {s: {i: [r["nodes"] for r in traces] for i, traces in options.items()}
                      for s, options in choices.items()}
        for i, rank in (verify(out, candidates) if candidates else {}).items():
            trace = failed[i]
            trace["continuation"] = choices[trace["scene"]][i][rank]
            counts["verified"] += 1
    finally:
        net.train(training[0])
        maps.train(training[1])
    return failed, counts


def aggregate(out, dest, previous, epoch, seed, net, maps, core, pools, stops, *, sample_continuations):
    """Replace refreshed episodes even when the policy has since learned them."""
    selected = shard(core, epoch, seed)
    demos = {i: d for pool in core.values() for i, d in pool.demos.items()}
    old = {}
    if previous is not None and "dagger" in previous["training"]["exposure"]:
        prior = read(out / previous["tag"] / "dagger.json")
        if prior["epoch"] != epoch - 1 or prior["summary"] != previous["training"]["exposure"]["dagger"]:
            raise ValueError("Incorrect aggregation boundary")
        old = prior["traces"]
    failed, counts = collect_shard(out, selected, demos, net, maps, stops, epoch, sample_continuations)
    refreshed = {i for ids in selected.values() for i in ids}
    if (counts["collected"] != len(refreshed)
            or counts["success"] + len(failed) != len(refreshed)):
        raise ValueError("Incomplete on-policy collection")
    traces = {i: trace for i, trace in old.items() if i not in refreshed}
    traces.update(failed)
    retained = {}
    for eid, trace in traces.items():
        d = demos[eid]
        if (not 0 <= epoch - trace["epoch"] < ROTATION or d.scene not in maps.allowed
                or d.scene in maps.unseen or d.scene in maps.auxiliary):
            raise ValueError("Stale or held-out correction")
        result = replay(d, maps.graphs[d.scene], maps.memories[d.scene].index, stops[eid], trace)
        if result is None:
            counts["no_correction"] += 1
            continue
        name = "rxr" if eid.startswith("rxr/") else "r2r"
        pools[name].corrections[eid] = result
        if "continuation" in trace:
            other = continuation(d, maps.graphs[d.scene], maps.memories[d.scene].index,
                                 stops[eid], trace)
            if other is not None:
                pools[name].continuations[eid] = other
                counts["continuations"] += 1
                counts["continuation_states"] += len(other[1])
            else:
                counts["no_movement"] += 1
        retained[eid] = trace
        counts[name] += 1
        counts["reused" if eid in old and eid not in refreshed else "fresh"] += 1
        for j, label in result[1].items():
            counts["states"] += 1
            counts["missed_stop" if not label else
                   "early_stop" if trace["actions"][j] is None else "wrong_move"] += 1
    summary = dict(counts)
    write(dest / "dagger.json", dict(epoch=epoch, summary=summary, traces=retained))
    print("DAgger train-only collection and replay", summary, flush=True)
    return summary


def correction_loss(y, segments, labels, base, stops, *, stop_only=(), movement_only=False):
    """Keep STOP on failure histories. Move goal and point losses together."""
    positions, owners, targets, weights = [], [], [], []
    offset = 0
    for owner, s in enumerate(segments):
        errors = labels[s.eid][1]
        for j, label in errors.items():
            positions.append(offset + j)
            owners.append(owner)
            targets.append(label)
            weights.append(1 / len(errors))
        offset += len(s.samples)
    scores = y.stop[positions].float()
    weight = scores.new_tensor(weights)
    loss = scores.new_zeros(())
    if not movement_only:
        binary = F.binary_cross_entropy_with_logits(
            scores, scores.new_tensor([not r for r in targets]), reduction="none")
        loss = (binary * weight).sum()
    nav = [j for j, owner in enumerate(owners) if segments[owner].eid not in stop_only]
    if not nav:
        return loss
    goal = destination_loss(y.goal[[positions[j] for j in nav]],
                            destination_columns(segments, base, stops)[[owners[j] for j in nav]])
    loss = loss + GOAL_WEIGHT * (goal * weight[nav]).sum()
    go = [j for j in nav if targets[j]]
    if go:
        width = max(map(len, targets))
        cols = torch.tensor([targets[j] + [-1]*(width-len(targets[j])) for j in go],
                            device=scores.device, dtype=torch.long)
        logits = y.points[[positions[j] for j in go]].float().log_softmax(1)
        loss = loss + (segment_loss(logits, cols) * weight[go]).sum()
    return loss


def train_corrections(net, maps, base, ids, pool, stops, check):
    bank, suffix = pool.corrections, pool.continuations
    if any(i in suffix and i not in bank for i in ids):
        raise ValueError("Continuation without failed history")
    total = base.xyz.new_zeros(())
    stats = {}
    for key, labels in (("dagger", bank), ("continuation", suffix)):
        segments = [labels[i][0] for i in ids if i in labels]
        movement_only = key == "continuation"
        # Extra histories must not shift dropout or sampling for subsequent batches.
        devices = [base.xyz.device] if base.xyz.is_cuda else []
        with (torch.random.fork_rng(devices=devices) if movement_only and segments else nullcontext()):
            for part in chunks(segments, len(base.rows)):
                x = inputs(part, base)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = net(net.encode(maps(base)), x)
                loss = correction_loss(y, part, labels, base, stops,
                                       stop_only=() if movement_only else suffix,
                                       movement_only=movement_only) / len(ids)
                (RECOVERY_WEIGHT * loss).backward()
                total += loss.detach()
                del y, x, loss
        stats[key + "_episodes"] = len(segments)
        stats[key + "_states"] = sum(len(labels[s.eid][1]) for s in segments)
        if check:
            stats[key + "_labels"] = [
                dict(id=s.eid, history=[u for _, u in s.events], steps=[r["t"] for r in s.samples],
                     labels=[[j, [int(base.index.rows[c]) for c in label]]
                             for j, label in labels[s.eid][1].items()])
                for s in segments]
    stats["dagger_loss"] = total.item()
    return stats
