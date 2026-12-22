"""Closed-loop group-relative updates on R2R training buildings only.

Adapted from ETP-R1 (Ye et al., 2025). We sample the explicit binary STOP
then the conditional waypoint, replay actual edge histories, and normalize
each rollout independently of its number of decisions.
"""

import copy
import json
import math
import os
import random
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.nn import functional as F

from .config import directory, read
from .dataset import Segment, collate
from .geometry_graph import GeometryGraph
from .rollout import Start, initialize, transition


@contextmanager
def training_rewards(c):
    with subprocess.Popen(
        [
            c["data"]["simulator"],
            "-m",
            "cognitive_vln.map_policy.train_reward",
            str(directory(c) / "config.json"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path.cwd()),
            "HABITAT_SIM_LOG": "quiet",
            "MAGNUM_LOG": "quiet",
        },
    ) as process:

        def measure(scene, paths):
            tasks = [
                [
                    r["episode"],
                    r["path"][0],
                    r["path"][-1],
                    r["length_m"],
                    r["status"] == "STOP",
                    r["decisions"],
                ]
                for r in paths
            ]
            print(
                json.dumps([scene, tasks], allow_nan=False),
                file=process.stdin,
                flush=True,
            )
            reply = process.stdout.readline()
            if not reply:
                raise RuntimeError("Training reward worker exited without scores")
            scores = json.loads(reply)
            if len(scores) != len(paths):
                raise ValueError("Missing training rewards")
            return scores

        try:
            yield measure
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Training reward worker failed")


def log_policy(output, valid, threshold, temperature):
    """Columns are STOP, NO_WAYPOINT, then the valid destinations in their input order."""
    stop = (
        output.stop_logit.float() - math.log(threshold / (1 - threshold))
    ) / temperature
    go = F.logsigmoid(-stop)
    no_move = ~valid.any(-1)
    move = output.move_logits.float() / temperature
    move = move.masked_fill(~valid, -torch.inf).masked_fill(no_move[:, None], 0)
    conditional = F.log_softmax(move, -1).masked_fill(~valid, -torch.inf)
    return torch.cat(
        [
            F.logsigmoid(stop)[:, None],
            go.masked_fill(~no_move, -torch.inf)[:, None],
            go[:, None] + conditional,
        ],
        -1,
    )


def relative_advantages(reward, group_size):
    if group_size < 2 or reward.numel() % group_size:
        raise ValueError("Each instruction needs a full group of samples")
    grouped = reward.view(-1, group_size)
    std = grouped.std(-1, correction=0, keepdim=True)
    return ((grouped - grouped.mean(-1, keepdim=True)) / std.clamp_min(1e-6)).flatten()


def objective(logp, old, ref, advantage, epsilon, beta):
    ratio = (logp - old).exp()
    surrogate = torch.minimum(
        ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage
    )
    gap = ref - logp
    kl = gap.expm1() - gap
    return -surrogate + beta * kl, kl


@dataclass
class PathSample:
    trace: Segment
    moves: list = field(default_factory=list)
    logp: list = field(default_factory=list)


@torch.no_grad()
def sample(net, m, graph, starts, threshold, temperature, budget, max_steps):
    if net.training or m.ids != graph.ids:
        raise ValueError("Sampling requires eval mode and a matching graph")
    samples = []
    states = []
    paths = []
    for item in starts:
        state, path = initialize(graph, item)
        if state is None:
            raise ValueError("Unattached training start")
        states.append(state)
        paths.append(path)
        samples.append(
            PathSample(Segment(m.scene, item.eid, item.words, [state.event], []))
        )
    active = list(range(len(starts)))
    for _ in range(max_steps):
        segments = []
        for i in active:
            s = samples[i].trace
            row = states[i].snapshot(len(s.events) - 1)
            s.samples.append(row)
            segments.append(Segment(m.scene, s.eid, s.words, s.events, [row]))
        batch = collate(segments).to(m.xyz.device)
        probs = log_policy(
            net(m, batch.inputs), batch.inputs["valid"], threshold, temperature
        )
        actions = torch.multinomial(probs.exp(), 1)
        taken = probs.gather(1, actions).flatten().tolist()
        following = []
        for i, a, p in zip(active, actions.flatten().tolist(), taken, strict=True):
            lane = samples[i]
            lane.moves.append(a)
            lane.logp.append(p)
            cmd = "STOP" if a == 0 else "NO_WAYPOINT" if a == 1 else "GO_TO"
            node = lane.trace.samples[-1]["rows"][a - 2] if a >= 2 else None
            paths[i]["decisions"].append(
                [states[i].position.tolist(), float(states[i].distance)]
            )
            events = transition(graph, states[i], paths[i], cmd, node, budget)
            lane.trace.events.extend(events)
            if paths[i]["status"] is None:
                following.append(i)
        active = following
        if not active:
            break
    for i in active:
        paths[i]["status"] = "TRAIN_HORIZON"
    return samples, paths


def replay(net, m, batch, actions, threshold, temperature):
    # cuDNN must reserve recurrent state for backward. Disable only recurrent
    # dropout so that replay uses the same action distribution as sampling.
    gru = net.history.gru
    training, dropout = gru.training, gru.dropout
    try:
        if torch.is_grad_enabled():
            gru.train()
            gru.dropout = 0.0
        output = net(m, batch.inputs)
        value = log_policy(output, batch.inputs["valid"], threshold, temperature)
    finally:
        gru.train(training)
        gru.dropout = dropout
    return value.gather(1, actions[:, None]).flatten(), output


def prefix_losses(output, labels, weights, threshold):
    """One instruction per group. All-failure groups still teach negative STOP."""
    stop = output.stop_logit.float() - math.log(threshold / (1 - threshold))
    scores = output.diagnostics["prefix_scores"]
    stop_loss = F.binary_cross_entropy_with_logits(stop, labels[:, 0], reduction="none")
    score_loss = F.binary_cross_entropy_with_logits(
        scores, labels, reduction="none"
    ).mean(-1)
    # Within a group, prefer successful decisions with less wasted travel.
    # Weight both distributions by inverse path length to avoid favoring long traces.
    quality = labels.sum(-1) * weights
    target = F.normalize(quality, p=1, dim=0)
    order = F.log_softmax(scores.mean(-1) + weights.log(), dim=0)
    rank_loss = -(target * order).sum() * weights.sum()
    return torch.stack(
        [(weights * stop_loss).sum(), (weights * score_loss).sum(), rank_loss]
    )


def update_group(
    net, ref, optimizer, m, samples, rewards, labels, settings, threshold, temperature
):
    device = m.xyz.device
    adv = relative_advantages(rewards[:, 0], settings["group_size"])
    # Replay bounded chunks, accumulating a single group gradient even for long paths.
    chunks = []
    size = settings["group_size"]
    if len(labels) != len(samples) or any(
        len(y) != len(s.moves) for y, s in zip(labels, samples)
    ):
        raise ValueError("Each decision needs a counterfactual STOP target")
    coefficients = rewards.new_tensor(
        [settings[k] for k in ("stop_weight", "score_weight", "rank_weight")]
    )
    for i in range(0, len(samples), size):
        part = samples[i : i + size]
        if len({s.trace.eid for s in part}) != 1 or len(part) != size:
            raise ValueError("Prefix ranking requires a full group for one instruction")
        targets = rewards.new_tensor([y for path in labels[i : i + size] for y in path])
        batch = collate([s.trace for s in part]).to(device)
        actions = torch.tensor([a for s in part for a in s.moves], device=device)
        old = torch.tensor([p for s in part for p in s.logp], device=device)
        ep = batch.inputs["episode"]
        weights = 1.0 / (
            len(samples) * torch.tensor([len(s.moves) for s in part], device=device)[ep]
        )
        with torch.no_grad():
            reference = replay(ref, m, batch, actions, threshold, temperature)[0]
        chunks.append((batch, actions, old, reference, adv[i + ep], weights, targets))
    sums = torch.zeros(7, device=device)
    for _ in range(settings["updates"]):
        optimizer.zero_grad(set_to_none=True)
        for batch, actions, old, reference, a, weights, targets in chunks:
            current, output = replay(net, m, batch, actions, threshold, temperature)
            loss, kl = objective(
                current, old, reference, a, settings["clip"], settings["kl"]
            )
            auxiliary = prefix_losses(output, targets, weights, threshold)
            value = (loss * weights).sum() + coefficients @ auxiliary
            value.backward()
            with torch.no_grad():
                clipped = ((current - old).exp() - 1).abs() > settings["clip"]
                sums[4:] += auxiliary
                sums[:3] += torch.stack(
                    [value, (kl * weights).sum(), (clipped * weights).sum()]
                )
        sums[3] += torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
    return sums / settings["updates"]


def select_starts(segments, entries, settings, rng):
    # Allocate equal quotas and backfill sparse distance bands without replacement.
    pool = [s for s in segments if s.samples[0]["t"] == 0]
    count = min(settings["instructions_per_scene"], len(pool))
    bands = [[], [], []]
    for s in pool:
        length = entries[s.eid]["length_m"]
        bands[int(length >= 8) + int(length >= 12)].append(s)
    chosen = [s for band in bands for s in rng.sample(band, min(len(band), count // 3))]
    used = {s.eid for s in chosen}
    chosen += rng.sample([s for s in pool if s.eid not in used], count - len(chosen))
    rng.shuffle(chosen)
    return [
        Start(s.eid, s.samples[0]["start"], s.samples[0]["initial_rotation"], s.words)
        for s in chosen
    ]


class OnlineTraining:
    def __init__(self, net, data, threshold):
        if data.split != "train":
            raise ValueError("Online training cannot use validation demonstrations")
        self.data = data
        self.settings = data.c["training"]["online"]
        self.threshold = threshold
        self.reference = copy.deepcopy(net).requires_grad_(False).eval()
        self.reference.history.gru.flatten_parameters()
        self.optimizer = torch.optim.AdamW(
            [
                {
                    "params": [
                        p
                        for name, p in net.named_parameters()
                        if not name.startswith("joint.ground.proposals.alignment.")
                    ]
                },
                {
                    "params": net.joint.ground.proposals.alignment.parameters(),
                    "lr": self.settings["alignment_lr"],
                },
            ],
            lr=self.settings["lr"],
            weight_decay=data.c["training"]["weight_decay"],
        )
        self.entries = read(directory(data.c) / "train-episodes.json")
        self.budget = read(directory(data.c) / "budget.json")["max_moves"]

    def epoch(self, net, epoch):
        start = time.monotonic()
        c = self.data.c
        settings = self.settings
        rng = random.Random(c["seed"] + epoch * 113)
        progress = (epoch - 1) / max(1, c["training"]["max_epochs"] - 1)
        temperature = settings["temperature"] * (1 - progress) + progress
        net.eval()  # gradients on during replay, stochastic layers off in both passes
        scenes = list(self.data.segments)
        rng.shuffle(scenes)
        metrics = []
        totals = []
        routes = short = long = decisions = truncated = successful = missed = 0
        with training_rewards(c) as measure:
            for j, scene in enumerate(scenes, 1):
                graph = GeometryGraph.load(c, scene)
                m = self.data.memories[scene]
                selected = select_starts(
                    self.data.segments[scene], self.entries, settings, rng
                )
                routes += len(selected)
                short += sum(self.entries[s.eid]["length_m"] < 8 for s in selected)
                long += sum(self.entries[s.eid]["length_m"] >= 12 for s in selected)
                n = settings["batch_size"]
                for i in range(0, len(selected), n):
                    starts = [
                        s
                        for s in selected[i : i + n]
                        for _ in range(settings["group_size"])
                    ]
                    samples, paths = sample(
                        net,
                        m,
                        graph,
                        starts,
                        self.threshold,
                        temperature,
                        self.budget,
                        settings["max_decisions"],
                    )
                    final, labels = zip(*measure(scene, paths), strict=True)
                    rewards = torch.tensor(
                        final, device=m.xyz.device, dtype=torch.float32
                    )
                    successful += sum(y[0] for path in labels for y in path)
                    missed += sum(
                        not result[1] and any(y[0] for y in path)
                        for result, path in zip(final, labels, strict=True)
                    )
                    metrics.append(
                        update_group(
                            net,
                            self.reference,
                            self.optimizer,
                            m,
                            samples,
                            rewards,
                            labels,
                            settings,
                            self.threshold,
                            temperature,
                        )
                    )
                    totals.append(rewards)
                    decisions += sum(len(s.moves) for s in samples)
                    truncated += sum(p["status"] == "TRAIN_HORIZON" for p in paths)
                if j % 10 == 0 or j == len(scenes):
                    print(
                        "online",
                        epoch,
                        "buildings",
                        j,
                        "instructions",
                        routes,
                        "decisions",
                        decisions,
                        flush=True,
                    )
        reward, success, spl = torch.cat(totals).mean(0).tolist()
        loss, kl, clipped, gradient, stop_bce, score_bce, rank = (
            torch.stack(metrics).mean(0).tolist()
        )
        return {
            "temperature": temperature,
            "instructions": routes,
            "long_instructions": long,
            "short_instructions": short,
            "successful_decisions": successful,
            "missed_trajectories": missed,
            "stop_bce": stop_bce,
            "score_bce": score_bce,
            "rank_loss": rank,
            "trajectories": routes * settings["group_size"],
            "decisions": decisions,
            "truncated": truncated,
            "optimizer_steps": len(metrics) * settings["updates"],
            "mean_reward": reward,
            "sampled_success": success,
            "sampled_spl": spl,
            "loss": loss,
            "kl": kl,
            "clip_fraction": clipped,
            "grad_norm": gradient,
            "seconds": time.monotonic() - start,
        }
