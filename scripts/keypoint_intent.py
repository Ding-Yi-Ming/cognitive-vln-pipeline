"""Inference-only, paired 2x2 test of retaining goals and future keypoints."""
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch

import c8_rxr_validation
from c8_generalization import stage
from keypoint_wait import exit_if_paused
from keypoint_model import initialize
from keypoint_rollout import Evaluation, navigate, plan_statistics
from train_k4 import restore
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.static_map.common import file_info


ARMS = {"control": (False, False), "goal": (True, False),
        "route": (False, True), "both": (True, True)}


def carry(current, previous, valid):
    """Equal mixture on the current support. Missing prior mass is a no-op."""
    if previous is None:
        return current
    if previous.shape != current.shape or valid.shape != current.shape:
        raise ValueError("Forecast and current map indices differ")
    prior = previous.masked_fill(~valid, 0)
    mass = prior.sum(1, keepdim=True)
    normalized = prior / mass.masked_fill(mass == 0, 1)
    return torch.where(mass > 0, (current + normalized) / 2, current)


def adjust_points(logits, previous):
    if previous is None:
        return logits
    legal = logits.isfinite()
    use = ((previous > 0) & legal).any(1, keepdim=True)
    # A lane with no legal moves still goes through the normal STOP code.
    fresh = logits.masked_fill(~legal.any(1, keepdim=True), 0).softmax(1)
    prob = carry(fresh, previous, legal)
    scores = prob.clamp_min(torch.finfo(prob.dtype).tiny).log().masked_fill(~legal, -torch.inf)
    return torch.where(use, scores, logits)


def prior_slots(plans, keep):
    """The first forecast after the executed point, skipping consecutive repeats."""
    for out_row, batch_row in enumerate(keep):
        nodes = plans[batch_row].nodes
        if not nodes:
            raise ValueError("STOP lane retained an itinerary")
        for slot, node in enumerate(nodes[1:], 1):
            if node != nodes[0]:
                yield out_row, batch_row, slot
                break


class Intent:
    """One batch only. Track lanes by rollout index, never by an external episode ID."""

    def __init__(self, arm, count):
        self.use_goal, self.use_route = ARMS[arm]
        self.goal = self.prior = self.expected = None
        self.trace = [[] for _ in range(count)]

    def belief(self, layer, args, fresh):
        self.raw_goal = fresh
        self.updated = carry(fresh, self.goal, args[0].isfinite()) if self.use_goal else fresh
        return self.updated

    def revise(self, y, active):
        if self.expected is not None and (list(active), y.current.tolist()) != self.expected:
            raise ValueError("Forecast attached to a different agent or arrival")
        revised = adjust_points(y.points, self.prior) if self.use_route else y.points
        rows = y.encoded.memory.rows
        prior = self.prior if self.prior is not None else torch.zeros_like(y.points)
        prior = prior.masked_fill(~y.points.isfinite(), 0)
        previous = rows[prior.argmax(1)].masked_fill(~prior.any(1), -1)
        audit = torch.stack((rows[self.raw_goal.argmax(1)], rows[self.updated.argmax(1)],
                             rows[y.points.argmax(1)], previous), dim=1).tolist()
        for i, values in zip(active, audit, strict=True):
            self.trace[i].append(values)
        return replace(y, points=revised)

    def advance(self, y, plans, active, keep):
        if not keep:
            return
        self.expected = ([active[j] for j in keep], [plans[j].nodes[0] for j in keep])
        if self.use_goal:
            self.goal = self.updated[keep]
        if self.use_route:
            self.prior = y.points.new_zeros((len(keep), y.points.shape[1]))
            slots = list(prior_slots(plans, keep))
            if slots:
                dest, origin, horizon = torch.tensor(slots, device=y.points.device).T
                self.prior[dest] = y.scores(origin, horizon).softmax(1)


class IntentEvaluation(Evaluation):
    def rollout(self, net, memory, graph, starts, budget):
        state = Intent(self.arm, len(starts))
        hook = net.navigation.belief.register_forward_hook(state.belief)
        try:
            runs = navigate(net, memory, graph, starts, budget, intent=state)
        finally:
            hook.remove()
        for run, trace in zip(runs, state.trace, strict=True):
            for d, values in zip(run["decisions"], trace, strict=True):
                goal, updated, point, prior = values
                d["intent"] = dict(raw_goal=graph.ids[goal], used_goal=graph.ids[updated],
                                   raw_point=graph.ids[point],
                                   prior_point=graph.ids[prior] if prior >= 0 else None)
        return runs


def run(checkpoint, out):
    root = checkpoint.parent
    exit_if_paused(out)
    with stage(out, "preflight"):
        c = read(root / "data/config.json")
        info = read(root / "english.json")
        if (Path(c["run"]).resolve() != root or c["policy"]["edge_budget"] != 117
                or c["navigation"]["success_m"] != 3):
            raise ValueError("Different source run or scoring rules")
        if not all((checkpoint / split).is_dir() for split in ("r2r", "rxr-en", "val_seen")):
            raise ValueError("Missing matched reference rollouts")
        net, maps, _ = initialize(c, info, "cuda")
        restore(root, checkpoint.name, net, maps)
        net.requires_grad_(False)
        maps.requires_grad_(False)
        ev = IntentEvaluation(c, "cuda", memories=maps.memories)
        seen = IntentEvaluation(c, "cuda", split="val_seen", memories=maps.memories)
        if set(ev.roster.scenes) != maps.unseen or not set(seen.roster.scenes) <= maps.allowed:
            raise ValueError("Inconsistent building split")
        write(out / "protocol.json", {
            "weights": file_info(checkpoint / "weights.pt"), "arms": ARMS,
            "history_weight": 0.5, "training": False, "move_budget": 117,
            "primary": "full unseen success under unchanged scoring",
            "long": "finite Habitat start-to-goal distance >= 12 m",
            "goal": "last updated belief over destination nodes",
            "route": "last plan's next distinct slot after the executed arrival",
        })
    metrics = Path(__file__).with_name("keypoint_intent_metrics.py")
    results = {}
    with stage(out, "intent"):
        for arm in ARMS:
            exit_if_paused(out)
            dest = out / arm
            dest.mkdir()
            ev.arm = seen.arm = arm
            print("Starting", arm, checkpoint.name, flush=True)
            with stage(out, arm + "-r2r"):
                val = ev.run(net, maps, 1, dest / "r2r")
                plan = plan_statistics([dest / "r2r/trajectories.jsonl.gz"])
                if plan["episodes"] != 1839:
                    raise ValueError("Incomplete R2R action audit")
                print(arm, "R2R unseen", val["counts"], flush=True)
            with stage(out, arm + "-seen"):
                seen_scores = seen.run(net, maps, 1, dest / "val_seen")
            with stage(out, arm + "-rxr"):
                rxr = c8_rxr_validation.validate(c, net, maps, ev, 1, dest / "rxr-en")["all"]
            with stage(out, arm + "-paired"):
                # Only this separate, post-rollout process gets evaluation labels.
                subprocess.run([c["data"]["simulator"], str(metrics), str(checkpoint), str(dest)],
                               env={**os.environ, "PYTHONPATH": str(Path.cwd())}, check=True)
                results[arm] = dict(r2r=val, val_seen=seen_scores, rxr=rxr,
                                    paired=read(dest / "paired.json"), plan=plan)
                write(out / "partial.json", results)
    with stage(out, "verify"):
        for arm, row in results.items():
            for split, n in (("r2r", 1839), ("rxr", 3669), ("val_seen", 778)):
                after = row["paired"][split]["all"]
                if after["n"] != n or after["after"] != row[split]["counts"]["success"]:
                    raise ValueError("Incomplete or inconsistent paired evaluation")
        write(out / "summary.json", dict(control_reproduced=True, arms=results))
        print("All plan-memory contrasts verified", flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
