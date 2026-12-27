"""Aggregate corrections on deployment trajectories from English training buildings."""

from collections import Counter, defaultdict
import random
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.dataset import Segment
from cognitive_vln.map_policy.rollout import Start, initialize
from keypoint_feedback import BUDGET, RECOVERY_WEIGHT, recovery_labels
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


def replay(demo, graph, index, valid, trace):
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
    if run["status"] == "STOP" and state.node in valid:
        return None
    # Only correct a mistaken decision. Preserve the causal prefix, including
    # its earlier correct moves. Give any matching executable prefix credit.
    labels = recovery_labels(lane, graph, index, valid)
    errors = {}
    for j, (action, label) in enumerate(zip(actions, labels, strict=True)):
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


@torch.inference_mode()
def collect_shard(out, selected, demos, net, maps, stops, epoch):
    """Use the same deterministic rollout and STOP as validation on train maps only."""
    training = net.training, maps.training
    net.eval()
    maps.eval()
    failed, counts = {}, Counter()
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
            del encoded
    finally:
        net.train(training[0])
        maps.train(training[1])
    return failed, counts


def aggregate(out, dest, previous, epoch, seed, net, maps, core, pools, stops):
    """Replace refreshed episodes even when the policy has since learned them."""
    selected = shard(core, epoch, seed)
    demos = {i: d for pool in core.values() for i, d in pool.demos.items()}
    old = {}
    if previous is not None and "dagger" in previous["training"]["exposure"]:
        prior = read(out / previous["tag"] / "dagger.json")
        if prior["epoch"] != epoch - 1 or prior["summary"] != previous["training"]["exposure"]["dagger"]:
            raise ValueError("Incorrect aggregation boundary")
        old = prior["traces"]
    failed, counts = collect_shard(out, selected, demos, net, maps, stops, epoch)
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


def correction_loss(y, segments, labels, base, stops):
    """Imitate the graph expert only at selected decisions. No stale policy gradients."""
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
    loss = F.binary_cross_entropy_with_logits(
        scores, scores.new_tensor([not r for r in targets]), reduction="none")
    goal = destination_loss(y.goal[positions], destination_columns(segments, base, stops)[owners])
    loss = loss + GOAL_WEIGHT * goal
    go = [j for j, r in enumerate(targets) if r]
    if go:
        width = max(map(len, targets))
        cols = torch.tensor([targets[j] + [-1]*(width-len(targets[j])) for j in go],
                            device=scores.device, dtype=torch.long)
        logits = y.points[[positions[j] for j in go]].float().log_softmax(1)
        loss = loss.index_add(0, torch.tensor(go, device=scores.device), segment_loss(logits, cols))
    return (loss * loss.new_tensor(weights)).sum()


def train_corrections(net, maps, base, ids, bank, stops, check):
    segments = [bank[i][0] for i in ids if i in bank]
    total = base.xyz.new_zeros(())
    for part in chunks(segments, len(base.rows)):
        x = inputs(part, base)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(net.encode(maps(base)), x)
        loss = correction_loss(y, part, bank, base, stops) / len(ids)
        (RECOVERY_WEIGHT * loss).backward()
        total += loss.detach()
        del y, x, loss
    stats = dict(dagger_episodes=len(segments), dagger_loss=total.item(),
                 dagger_states=sum(len(bank[s.eid][1]) for s in segments))
    if check:
        stats["dagger_labels"] = [
            dict(id=s.eid, history=[u for _, u in s.events], steps=[r["t"] for r in s.samples],
                 labels=[[j, [int(base.index.rows[c]) for c in label]]
                         for j, label in bank[s.eid][1].items()])
            for s in segments]
    return stats
