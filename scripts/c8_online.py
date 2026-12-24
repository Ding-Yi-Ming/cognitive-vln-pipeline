"""C8-J2. Online updates from real graph arrivals under the current policy.

C8 already samples groups and compares with a frozen reference as in ETP-R1.
Here the movement is sampled, but the return integrates over every reachable
STOP time. One on-policy update per batch, with full-distribution KL.
"""

import json
import os
import random
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
from c8_actions import C8, SamplingPolicy, action_scores, marginal_objective
from c8_route_supervision import prefix_weights
from c8_training_paths import AUX, EPOCHS
from torch.utils.checkpoint import checkpoint

from cognitive_vln.map_policy.config import read
from cognitive_vln.map_policy.dataset import Segment, collate
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.rollout import Start, initialize, transition

SAMPLES = 4
MAX_EDGES = 117
HORIZON = MAX_EDGES + 1
REPLAY_ROWS = 80
BATCH = 4
BETA = 0.03
ARMS = ("r2r", "mixed")


def habitat(c, out, action):
    return {
        "args": [
            c["data"]["simulator"],
            str(Path(__file__).with_name("c8_training_paths.py")),
            action,
            str(out),
        ],
        "env": {
            **os.environ,
            "PYTHONPATH": str(Path.cwd()),
            "HABITAT_SIM_LOG": "quiet",
            "MAGNUM_LOG": "quiet",
        },
    }


@contextmanager
def reward_server(c, out):
    with subprocess.Popen(
        **habitat(c, out, "serve"),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:

        def query(scene, lanes):
            requests = [
                (lane.trace.eid, [x["node"] for x in lane.trace.samples])
                for lane in lanes
            ]
            print(json.dumps([scene, requests]), file=proc.stdin, flush=True)
            answer = proc.stdout.readline()
            if not answer:
                raise RuntimeError("Missing training rewards")
            rows = json.loads(answer)
            if len(rows) != len(requests) or any(
                len(r) != len(x[1]) for r, x in zip(rows, requests, strict=True)
            ):
                raise ValueError("Missing decision rewards")
            return rows

        try:
            yield query
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("Reward worker failed")


class Tasks:
    def __init__(self, out, memories):
        self.memories = memories
        self.plans = read(out / "sampling.json")
        self.starts = {}
        starts = read(out / "training_starts.json")
        meta = read(C8 / "data/words/metadata.json")
        aux = read(AUX / "words/metadata.json")
        if (
            set(starts) != set(memories)
            or set(self.plans) != set(memories)
            or any(meta[k] != aux[k] for k in ["repo", "revision", "weights"])
        ):
            raise ValueError("Wrong training buildings or text snapshot")
        for scene, group in starts.items():
            primary = torch.load(
                C8 / "data/words" / f"train-{scene}.pt",
                mmap=True,
                weights_only=True,
                map_location="cpu",
            )
            other = {}
            if any(eid.startswith("rxr/") for eid in group):
                other = torch.load(
                    AUX / "words" / f"rxr-{scene}.pt",
                    mmap=True,
                    weights_only=True,
                    map_location="cpu",
                )
            self.starts[scene] = {}
            for eid, (node, rotation, text) in group.items():
                original, words = (other if eid.startswith("rxr/") else primary)[eid]
                if (
                    original != text
                    or words.requires_grad
                    or words.ndim != 2
                    or words.shape[1] != 768
                    or not len(words)
                ):
                    raise ValueError("Incorrect frozen instruction " + eid)
                self.starts[scene][eid] = Start(eid, node, rotation, words)
            rows = self.plans[scene]
            if len(rows) != EPOCHS or any(
                len(row["r2r"]) != len(row["mixed"]) or not row["r2r"] for row in rows
            ):
                raise ValueError("Unmatched instruction budget")
            if {eid for row in rows for arm in ARMS for eid in row[arm]} != set(group):
                raise ValueError("Instruction schedule mismatch")

    def batches(self, epoch, arm, seed):
        scenes = sorted(self.plans)
        random.Random(seed + epoch * 113).shuffle(scenes)
        for scene in scenes:
            ids = self.plans[scene][epoch - 1][arm]
            for k in range(0, len(ids), BATCH):
                yield scene, [self.starts[scene][eid] for eid in ids[k : k + BATCH]]


@dataclass
class Trial:
    trace: Segment
    slots: list = field(default_factory=list)
    logp: list = field(default_factory=list)
    stop: list = field(default_factory=list)


@torch.no_grad()
def collect(net, memory, graph, starts, temperature):
    if net.training or graph.ids != memory.ids:
        raise ValueError("Sampling requires a deterministic policy and matching graph")
    trials = []
    states = []
    paths = []
    for start in starts:
        for _ in range(SAMPLES):
            state, path = initialize(graph, start)
            if state is None:
                raise ValueError("Missing training start")
            states.append(state)
            paths.append(path)
            trials.append(
                Trial(Segment(memory.scene, start.eid, start.words, [state.event], []))
            )
    policy = SamplingPolicy(net, memory)
    live = list(range(len(trials)))
    remaining = [1.0] * len(trials)
    for t in range(HORIZON):
        if not live:
            break
        segments = []
        for i in live:
            tr = trials[i].trace
            row = states[i].snapshot(len(tr.events) - 1)
            tr.samples.append(row)
            segments.append(Segment(tr.scene, tr.eid, tr.words, tr.events, [row]))
        x = collate(segments).to(memory.xyz.device).inputs
        scores = policy.score(live, x, temperature)
        moves = scores[:, 1:]
        # Slot 0 is a placeholder only for a dead end. Here STOP has mass 1.
        fallback = (~x["valid"].any(1, keepdim=True)).float()
        slot = torch.multinomial(torch.cat((fallback, moves.exp()), 1), 1)
        chosen = scores.gather(1, slot).flatten().masked_fill(slot.flatten() == 0, 0.0)
        prob = scores.softmax(1)[:, 0]
        active = []
        for i, j, logp, stop in zip(
            live, slot.flatten().tolist(), chosen.tolist(), prob.tolist(), strict=True
        ):
            tr = trials[i]
            tr.slots.append(j)
            tr.logp.append(logp)
            tr.stop.append(stop)
            # Stop summing a training tail only below float32 resolution.
            # This is a bound on omitted probability mass, never a decision
            # threshold. Deployment always runs to STOP or the official cap.
            remaining[i] *= 1 - stop
            if j and t + 1 < HORIZON and remaining[i] > torch.finfo(torch.float32).eps:
                target = tr.trace.samples[-1]["rows"][j - 1]
                events = transition(
                    graph, states[i], paths[i], "GO_TO", target, MAX_EDGES
                )
                if paths[i]["status"] is None:
                    tr.trace.events.extend(events)
                    active.append(i)
        live = active
    return trials


def check_trace(trial, graph, start):
    """Rebuild every executed waypoint, verifying intermediate GRU events too."""
    state, path = initialize(graph, start)
    tr = trial.trace
    events = [state.event]
    if tr.eid != start.eid or not torch.equal(start.words, tr.words):
        raise ValueError("Training instruction mismatch")
    for i, (row, slot) in enumerate(zip(tr.samples, trial.slots, strict=True)):
        snapshot = state.snapshot(len(events) - 1)
        if (
            any(
                row[k] != snapshot[k]
                for k in (
                    "start",
                    "node",
                    "t",
                    "rows",
                    "rotation",
                    "position",
                    "candidate_ids",
                )
            )
            or not (row["geometry"] == snapshot["geometry"]).all()
            or ("label" in row)
            or not 0 <= slot <= len(row["rows"])
            or bool(slot) != bool(row["rows"])
        ):
            raise ValueError("Invalid position, permutation or move")
        if i + 1 < len(tr.samples):
            target = row["rows"][slot - 1]
            events.extend(transition(graph, state, path, "GO_TO", target, MAX_EDGES))
    if len(tr.events) != len(events) or any(
        i != j or not (a == b).all()
        for (a, i), (b, j) in zip(tr.events, events, strict=True)
    ):
        raise ValueError("Invalid history")


def replay_group(net, reference, maps, base, original, part, labels, temp, check):
    if len({a.trace.eid for a in part}) != 1 or len(part) != SAMPLES:
        raise ValueError("The baseline must come from the same instruction")
    m = maps(base)
    if (
        not m.local.requires_grad
        or not m.topology.requires_grad
        or base.descriptions.requires_grad
    ):
        raise ValueError("Incorrect gradient boundary")

    def forward(x):
        # cuDNN reserves recurrent state for backward only in train mode.
        gru = net.history.gru
        dropout = gru.dropout
        try:
            gru.train()
            gru.dropout = 0.0
            output = net(m, x)
            return action_scores(output, x["valid"], temp), output.diagnostics[
                "route_logits"
            ][:, -1]
        finally:
            gru.dropout = dropout
            gru.eval()

    def replay(segments, actions, chunked):
        x = collate(segments).to(base.xyz.device).inputs
        if x["words"].requires_grad:
            raise ValueError("Unexpected gradient through frozen text")
        with torch.no_grad():
            prior = action_scores(reference(original, x), x["valid"], temp)
        scores, goal = (
            checkpoint(forward, x, use_reentrant=False) if chunked else forward(x)
        )
        slots = torch.tensor(actions, device=scores.device)
        logq = scores.gather(1, slots[:, None]).flatten().masked_fill(slots == 0, 0.0)
        stop = scores.softmax(1)[:, 0]
        safe = scores.isfinite()
        ref = prior.log_softmax(1)
        cur = scores.log_softmax(1)
        kl = (ref.exp() * (ref.masked_fill(~safe, 0) - cur.masked_fill(~safe, 0))).sum(
            1
        )
        return logq, stop, kl, goal

    if sum(len(a.slots) for a in part) <= REPLAY_ROWS:
        logq, stop, kl, goal = replay(
            [a.trace for a in part], [i for tr in part for i in tr.slots], False
        )
    else:
        # Keep the complete causal event prefix for each time slice. Only
        # split the rows at which the model must produce a decision.
        pieces = []
        for trial in part:
            tr = trial.trace
            for lo in range(0, len(tr.samples), REPLAY_ROWS):
                rows = tr.samples[lo : lo + REPLAY_ROWS]
                seg = Segment(
                    tr.scene, tr.eid, tr.words, tr.events[: rows[-1]["t"] + 1], rows
                )
                pieces.append(replay([seg], trial.slots[lo : lo + len(rows)], True))
        logq, stop, kl, goal = (
            torch.cat(column) for column in zip(*pieces, strict=True)
        )
    if check:
        for key, actual in [("stop", stop), ("logp", logq)]:
            cached = actual.new_tensor([v for t in part for v in getattr(t, key)])
            # Shapes differ between concurrent exploration and full-prefix
            # replay. Compare probability mass, including very rare moves.
            delta = (
                (actual.detach().exp() - cached.exp()).abs()
                if key == "logp"
                else (actual.detach() - cached).abs()
            )
            print(
                "replay probability difference",
                key,
                part[0].trace.eid,
                delta.max().item(),
                delta.mean().item(),
            )
            if delta.max() > 0.005 or delta.mean() > 0.0005:
                raise ValueError("Inconsistent sampling and replay")
    sizes = [len(t.trace.samples) for t in part]
    lengths = torch.tensor(sizes, device=stop.device)
    present = torch.arange(max(sizes), device=stop.device)[None, :] < lengths[:, None]

    def padded(t):
        return t.new_zeros(present.shape).masked_scatter(present, t)

    target = stop.new_tensor([v for row in labels for v in row])
    loss, value, tail, anchor = marginal_objective(
        padded(stop), padded(logq), padded(target), present, padded(kl), BETA
    )
    if not loss.isfinite():
        raise ValueError("Non-finite online objective")
    metrics = torch.stack(
        (value.mean(), tail.mean(), anchor.mean(), padded(target).amax(1).mean())
    )
    return loss, metrics, goal, prefix_weights(padded(stop), present)


def update(
    net,
    reference,
    maps,
    base,
    original,
    graph,
    starts,
    temp,
    optimizer,
    scheduler,
    measure,
    check,
):
    net.eval()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        m = maps(base)
    trials = collect(net, m, graph, starts, temp)
    labels = measure(base.scene, trials)
    totals = []
    for i, item in enumerate(starts):
        block = slice(i * SAMPLES, (i + 1) * SAMPLES)
        if check:
            for trial in trials[block]:
                check_trace(trial, graph, item)
        loss, stats, _, _ = replay_group(
            net,
            reference,
            maps,
            base,
            original,
            trials[block],
            labels[block],
            temp,
            check,
        )
        (loss / len(starts)).backward()
        totals.append(stats)

    def clip(model):
        return torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        ).item()

    nav_grad, map_grad = clip(net), clip(maps)
    if check:
        snapshots = {
            g["name"]: [
                (p, p.detach().clone()) for p in g["params"] if p.grad is not None
            ]
            for g in optimizer.param_groups
        }
        policy_gradients = {
            k: sum(p.grad is not None for m in layers for p in m.parameters())
            for k, layers in net.groups().items()
        }
        if not all(policy_gradients.values()) or any(
            p.grad is not None for p in reference.parameters()
        ):
            raise ValueError("Missing policy gradients or trainable reference")
    # Groups with no successful stop and identical reference policies
    # have zero learning signal. Never step Adam solely on stale momentum.
    changed = []
    if nav_grad or map_grad:
        optimizer.step()
        if check:
            for name, entries in snapshots.items():
                if (
                    not entries
                    or not torch.stack([p.isfinite().all() for p, _ in entries]).all()
                ):
                    raise ValueError("Invalid parameter group " + name)
                if any(not torch.equal(p, before) for p, before in entries):
                    changed.append(name)
    scheduler.step()
    audits = {}
    if check:
        audits = {
            "changed": changed,
            "policy_gradients": policy_gradients,
            "sample": [
                {
                    "eid": s.eid,
                    "nodes": [r["node"] for r in trials[i * SAMPLES].trace.samples],
                    "slots": trials[i * SAMPLES].slots,
                    "stop_success": labels[i * SAMPLES],
                }
                for i, s in enumerate(starts)
            ],
        }
    per_instruction = torch.stack(totals)
    values = per_instruction.sum(0).tolist()
    data = dict(
        zip(
            ("expected_success", "residual", "kl", "visited_at_decision"),
            values,
            strict=True,
        )
    )
    data.update(
        instructions=len(starts),
        rxr=sum(x.eid.startswith("rxr/") for x in starts),
        paths=len(trials),
        decisions=sum(len(t.slots) for t in trials),
        policy_grad=nav_grad,
        map_grad=map_grad,
        steps=int(nav_grad > 0 or map_grad > 0),
    )
    for source in ("r2r", "rxr"):
        idx = [
            i
            for i, item in enumerate(starts)
            if item.eid.startswith("rxr/") == (source == "rxr")
        ]
        if idx:
            data[source + "_expected_sum"] = per_instruction[idx, 0].sum().item()
            data[source + "_residual_sum"] = per_instruction[idx, 1].sum().item()
            data[source + "_decisions"] = sum(
                len(trials[i * SAMPLES + q].slots) for i in idx for q in range(SAMPLES)
            )
    data["max_decisions"] = max(len(t.slots) for t in trials)
    return data, audits


def train_epoch(
    root, dest, c, tasks, net, reference, maps, optimizer, scheduler, epoch, arm, record
):
    from c8_generalization import nav2

    started = time.monotonic()
    seed = c["seed"] + epoch * 113
    batches = list(tasks.batches(epoch, arm, c["seed"]))
    temp = 1.3 - 0.3 * (epoch - 1) / (EPOCHS - 1)
    check_index = random.Random(seed).randint(len(batches) // 3, 2 * len(batches) // 3)
    covered = set()
    changes = set()
    totals = Counter()
    prior_scene = None
    max_decisions = 0
    with reward_server(c, root) as measure:
        for i, (scene, starts) in enumerate(batches, 1):
            memory = tasks.memories[scene]
            if prior_scene != scene:
                graph = GeometryGraph.load(c, scene)
                original = nav2(memory)
                prior_scene = scene
            sources = {"rxr" if s.eid.startswith("rxr/") else "r2r" for s in starts}
            check = bool(sources - covered) or i in (check_index, 2)
            torch.manual_seed(seed * 1000 + i)
            info, audits = update(
                net,
                reference,
                maps,
                memory,
                original,
                graph,
                starts,
                temp,
                optimizer,
                scheduler,
                measure,
                check,
            )
            max_decisions = max(max_decisions, info["max_decisions"])
            totals.update(info)
            if check:
                covered.update(sources)
                changes.update(audits["changed"])
                record(
                    dest,
                    "audits.jsonl",
                    {
                        "epoch": epoch,
                        "batch": i,
                        "scene": scene,
                        "arm": arm,
                        "random": i == check_index,
                        **info,
                        **audits,
                    },
                )
            if check or i % 10 == 0 or i == len(batches):
                n = totals["instructions"]
                print(
                    arm,
                    epoch,
                    "batch",
                    i,
                    "/",
                    len(batches),
                    "instructions",
                    n,
                    "RxR",
                    totals["rxr"],
                    "expected training SR",
                    round(totals["expected_success"] / n, 4),
                    "horizon residual",
                    round(totals["residual"] / n, 4),
                    "KL",
                    round(totals["kl"] / n, 5),
                    "grads",
                    round(info["policy_grad"], 4),
                    round(info["map_grad"], 4),
                    "seconds",
                    round(time.monotonic() - started, 1),
                )
    if changes != {g["name"] for g in optimizer.param_groups} or ("rxr" in covered) != (
        arm == "mixed"
    ):
        raise ValueError("Incomplete source or update audit")
    for k in ("expected_success", "residual", "kl", "visited_at_decision"):
        totals[k] /= totals["instructions"]
    totals["max_decisions"] = max_decisions
    totals["r2r"] = totals["instructions"] - totals["rxr"]
    for source in ("r2r", "rxr"):
        if totals[source]:
            for metric in ("expected", "residual"):
                totals[source + "_" + metric] = (
                    totals.pop(source + "_" + metric + "_sum") / totals[source]
                )
    return dict(totals, temperature=temp, seconds=time.monotonic() - started)
