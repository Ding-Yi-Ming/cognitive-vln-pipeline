"""Full C8 graph execution for joint actions. Goals enter only the scorer."""

import torch
from c8_actions import action_scores, choose

from cognitive_vln.map_policy.config import write
from cognitive_vln.map_policy.dataset import Segment, collate
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.memory_adapter import MemoryAdapter
from cognitive_vln.map_policy.policy import Timer
from cognitive_vln.map_policy.rollout import (
    ValidationRollout,
    initialize,
    score_runs,
    transition,
)
from cognitive_vln.map_policy.series import validation_rank


@torch.inference_mode()
def navigate(net, m, graph, starts, budget):
    if net.training or graph.ids != m.ids:
        raise ValueError("Invalid deployment model or graph")
    states, runs = zip(*(initialize(graph, e) for e in starts), strict=True)
    active = [i for i, s in enumerate(states) if s is not None]
    pending = {i: [states[i].event] for i in active}
    previous = None
    while active:
        rows = [states[i].snapshot(len(pending[i]) - 1) for i in active]
        timer = Timer(m.xyz.device, True, len(active) == 1)
        segments = [
            Segment(m.scene, starts[i].eid, starts[i].words, pending[i], [r])
            for i, r in zip(active, rows, strict=True)
        ]
        x = collate(segments).to(m.xyz.device).inputs
        timer.mark("transfer")
        output = net(m, x, timer=timer, previous=previous)
        scores = action_scores(output, x["valid"])
        choices = choose(scores).tolist()
        probs = scores.softmax(1)[:, 0].tolist()
        scores = scores.cpu()
        timer.mark("output")
        keep = []
        for j, (i, row) in enumerate(zip(active, rows, strict=True)):
            slot = choices[j]
            target = row["rows"][slot - 1] if slot else None
            cmd = "GO_TO" if slot else "STOP"
            run = runs[i]
            run["decisions"].append(
                {
                    "node": graph.ids[states[i].node],
                    "edge_index": len(run["nodes"]) - 1,
                    "rotation": states[i].rotation,
                    "candidates": row["candidate_ids"],
                    "stop_probability": probs[j],
                    "stop_logit": float(scores[j, 0]),
                    "move_score_type": "conditional_log_probability",
                    "move_logits": scores[j, 1 : 1 + len(row["rows"])].tolist(),
                    "decision": cmd,
                    "selected": graph.ids[target] if slot else None,
                    "batch_size": len(active),
                    "times": dict(candidate=row["candidate_ms"], **timer.times),
                    "extra_gpu_bytes": timer.extra_bytes,
                }
            )
            pending[i] = transition(graph, states[i], run, cmd, target, budget)
            if run["status"] is None:
                keep.append(j)
        active = [active[j] for j in keep]
        previous = output.history_state[:, keep, :].contiguous() if active else None
    return runs


class Evaluation:
    rollout = staticmethod(navigate)
    decision = "argmax_stop_here_or_waypoint"

    def encode(self, net, maps, scene):
        return maps(self.memories[scene])

    def __init__(self, c, device, split="val_unseen", subset=None, memories=None):
        self.roster = ValidationRollout(c, split=split)
        if subset is not None:
            if split != "train":
                raise ValueError("Only the training diagnostic may be subsampled")
            self.roster.scenes = {
                s: [e for e in eps if (s, e.eid) in subset]
                for s, eps in self.roster.scenes.items()
            }

        self.memories = {}
        self.graphs = {}
        if self.roster.max_moves != 117 or c["navigation"]["success_m"] != 3:
            raise ValueError("Formal navigation conditions changed")
        for scene in self.roster.scenes:
            self.memories[scene] = (
                MemoryAdapter(c, scene).tensors(device)
                if memories is None
                else memories[scene]
            )
            self.graphs[scene] = GeometryGraph.load(c, scene)

    @torch.no_grad()
    def run(self, net, maps, epoch, dest, limit=None):
        net.eval()
        runs = []
        for s, starts in self.roster.scenes.items():
            m = self.encode(net, maps, s)
            batch = starts if limit is None else starts[:limit]
            groups = [batch[:1], batch[1:32]] + [
                batch[i : i + 32] for i in range(32, len(batch), 32)
            ]
            for part in groups:
                if not part:
                    continue
                for path in self.rollout(
                    net, m, self.graphs[s], part, self.roster.max_moves
                ):
                    runs.append({"scene": s, **path})
            print("evaluation", epoch, s, len(runs), flush=True)
            if limit is not None:
                break
        if limit is None:
            expected = {
                (s, start.eid)
                for s, entries in self.roster.scenes.items()
                for start in entries
            }
            actual = {(r["scene"], r["episode"]) for r in runs}
            if actual != expected or len(actual) != len(runs):
                raise ValueError("Incomplete or repeated rollouts")
        split = self.roster.split
        scores = score_runs(self.roster.c, runs, split, dest)
        scores.update(
            epoch=epoch,
            split=split if limit is None else "smoke",
            max_moves=117,
            decision=self.decision,
        )
        if limit is None and split == "val_unseen":
            validation_rank(scores)
        write(dest / "rollout.json", scores)
        return scores
