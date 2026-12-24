"""Model-driven graph arrivals. Reference paths and goals only enter the offline scorer."""

import gzip
import json
import os
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..static_map.common import load
from .candidates import RouteState
from .ce_data import episodes
from .config import config, directory, parser, read, write
from .dataset import Segment, collate
from .export import restore
from .geometry_graph import GeometryGraph
from .inspect import percentiles
from .memory_adapter import MemoryAdapter
from .policy import Timer, action
from .series import EPISODES
from .teacher import command_ids


@dataclass
class Start:
    eid: str
    node: int
    rotation: list
    words: torch.Tensor


def initialize(graph, e):
    if e.node is None:
        return None, dict(
            episode=e.eid,
            status="NO_ATTACHMENT",
            nodes=[],
            path=[],
            length_m=0.0,
            decisions=[],
            returns=0,
            revisits=0,
        )
    state = RouteState(graph, e.node, e.rotation)
    return state, dict(
        episode=e.eid,
        status=None,
        nodes=[graph.ids[e.node]],
        path=[state.position.tolist()],
        length_m=0.0,
        decisions=[],
        returns=0,
        revisits=0,
    )


def transition(graph, state, run, command, v, max_moves):
    """Execute the selected path edge by edge, returning only new GRU events."""
    if command != "GO_TO":
        run["status"] = command
        return []
    events = []
    for target in state.waypoints[v].hops:
        if len(run["nodes"]) - 1 >= max_moves:
            run["status"] = "MOVE_LIMIT"
            break
        edge = graph.edge(state.node, target)
        run["returns"] += int(target == state.previous)
        run["revisits"] += int(state.node_visits[target] > 0)
        run["path"].extend(edge.path[1:])
        run["nodes"].append(graph.ids[target])
        events.append(state.advance(target))
        run["length_m"] = state.distance
    return events


@torch.inference_mode()
def navigate(net, m, graph, starts, threshold, limit, profile=False):
    """Consume all new edge events, then decide once at the selected waypoint."""
    states, runs = zip(*(initialize(graph, e) for e in starts))
    active = [i for i, s in enumerate(states) if s is not None]
    previous = None
    context = None
    pending = {i: [states[i].event] for i in active}
    while active:
        snapshots = [states[i].snapshot(len(pending[i]) - 1) for i in active]
        timer = Timer(m.xyz.device, True, profile and len(active) == 1)
        segments = [
            Segment(m.scene, starts[i].eid, starts[i].words, pending[i], [x])
            for i, x in zip(active, snapshots)
        ]
        batch = collate(segments).to(m.xyz.device)
        timer.mark("transfer")
        out = net(m, batch.inputs, timer, previous, context)
        scores = out.move_logits.cpu().numpy()
        probabilities = out.stop_logit.sigmoid().cpu().tolist()
        timer.mark("output")
        keep = []
        for j, (i, x) in enumerate(zip(active, snapshots)):
            state, run = states[i], runs[i]
            command, v = action(x["rows"], scores[j], probabilities[j], threshold)
            run["decisions"].append(
                dict(
                    node=graph.ids[state.node],
                    edge_index=len(run["nodes"]) - 1,
                    rotation=state.rotation,
                    candidates=x["candidate_ids"],
                    stop_probability=probabilities[j],
                    move_logits=scores[j, : len(x["rows"])].tolist(),
                    decision=command,
                    selected=graph.ids[v] if v is not None else None,
                    batch_size=len(active),
                    extra_gpu_bytes=timer.extra_bytes,
                    times=dict(candidate=x["candidate_ms"], **timer.times),
                )
            )
            pending[i] = transition(graph, state, run, command, v, limit)
            if run["status"] is None:
                keep.append(j)
        active = [active[j] for j in keep]
        previous = out.history_state[:, keep, :].contiguous() if active else None
        context = out.context.survivors(keep) if active else None
    return runs


def runs_for_scene(net, m, graph, starts, threshold, limit, profile):
    # Isolate a latency sample per building. Other routes are batched for throughput.
    for index in range(0, len(starts), 32):
        group = starts[index : index + 32]
        if index == 0:
            yield from navigate(net, m, graph, group[:1], threshold, limit, profile)
            group = group[1:]
        if group:
            yield from navigate(net, m, graph, group, threshold, limit, profile)


def aggregate(runs):
    values = defaultdict(list)
    latency = defaultdict(list)
    extra = defaultdict(list)
    statuses = Counter()
    for run in runs:
        statuses[run["status"]] += 1
        for k, v in run["metrics"].items():
            if v is not None:
                values[k].append(v)
        for k in ("length_m", "returns", "revisits"):
            values[k].append(run[k])
        values["moves"].append(max(len(run["nodes"]) - 1, 0))
        values["decisions"].append(len(run["decisions"]))
        values["waypoint_commands"].append(
            sum(d["decision"] == "GO_TO" for d in run["decisions"])
        )
        for d in run["decisions"]:
            if d["batch_size"] == 1:
                for k, v in d["extra_gpu_bytes"].items():
                    extra[k].append(v)
                latency["total"].append(sum(d["times"].values()))
                for k, v in d["times"].items():
                    latency[k].append(v)
    summary = {k: float(np.mean(v)) for k, v in values.items()}
    summary.update(
        episodes=len(runs),
        statuses=dict(statuses),
        latency_ms_single={k: percentiles(v) for k, v in latency.items()},
        peak_extra_gpu_bytes_single={k: max(v) for k, v in extra.items()},
        latency_samples=len(latency["candidate"]),
        stop_error_count=len(values["stop_error"]),
        ne_count=len(values["ne"]),
        counts={
            k: int(sum(values[k]))
            for k in (
                "success",
                "entered",
                "missed",
                "never_entered",
                "unattached",
                "returns",
                "revisits",
            )
        },
        episodes_with_backtrack=sum(r["returns"] > 0 for r in runs),
        episodes_with_revisit=sum(r["revisits"] > 0 for r in runs),
    )
    return summary


def score_runs(c, runs, split, out):
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        source, target = tmp / "paths.jsonl", tmp / "scores.json"
        with source.open("w") as f:
            for r in runs:
                f.write(
                    json.dumps(
                        {
                            k: r[k]
                            for k in ("scene", "episode", "path", "status", "length_m")
                        }
                    )
                    + "\n"
                )
        write(tmp / "config.json", c)
        subprocess.run(
            [
                c["data"]["simulator"],
                "-m",
                "cognitive_vln.map_policy.scoring",
                str(tmp / "config.json"),
                split,
                str(source),
                str(target),
            ],
            check=True,
            env={
                **os.environ,
                "PYTHONPATH": str(Path.cwd()),
                "HABITAT_SIM_LOG": "quiet",
                "MAGNUM_LOG": "quiet",
            },
        )
        metrics = read(target)
    with gzip.open(out / "trajectories.jsonl.gz", "wt", compresslevel=2) as f:
        for r in runs:
            r["metrics"] = metrics.pop(r["episode"])
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
    if metrics:
        raise ValueError("Score count mismatch")
    return aggregate(runs)


class ValidationRollout:
    def __init__(self, c, data=None, split="val_unseen", limit=None):
        self.c, self.split = c, split
        self.monitor = data is not None
        self.scenes = {}
        self.graphs = {}
        if self.monitor and (
            limit is not None or split != "val_unseen" or data.split != split
        ):
            raise ValueError("Training requires full val_unseen rollouts")
        if limit is not None and limit < 1:
            raise ValueError("Diagnostic limit must be positive")
        self.memories = data.memories if self.monitor else {}
        groups = episodes(c, split)
        entries = read(directory(c) / f"{split}-episodes.json")
        ids = [e["id"] for group in groups.values() for e in group]
        if len(ids) != len(entries) or set(ids) != entries.keys():
            raise ValueError("Incomplete or duplicated rollout roster")
        if split == "val_unseen" and limit is None and len(ids) != EPISODES:
            raise ValueError("Incomplete val_unseen split")
        self.max_moves = read(directory(c) / "budget.json")["max_moves"]
        for scene, eps in sorted(groups.items()):
            if limit is not None:
                if limit <= 0:
                    break
                eps = eps[:limit]
                limit -= len(eps)
            words = load(directory(c) / "words" / f"{split}-{scene}.pt")
            self.scenes[scene] = []
            for e in eps:
                eid = e["id"]
                text, features = words[eid]
                tokens = command_ids(c, text)
                if (
                    text != e["text"]
                    or scene != entries[eid]["scene"]
                    or len(tokens) != len(features)
                ):
                    raise ValueError("Episode mismatch")
                # Only the landmark-independent surface attachment is loaded.
                self.scenes[scene].append(
                    Start(eid, entries[eid]["start"], e["rotation"], tokens)
                )

    def run(self, net, threshold, epoch, out=None):
        net.eval()
        runs = []
        if out is None:
            out = Path(self.c["run"]) / "monitor" / f"epoch-{epoch:02}"
        for scene, starts in self.scenes.items():
            if scene not in self.memories:
                self.memories[scene] = MemoryAdapter(self.c, scene).tensors(
                    next(net.parameters()).device
                )
            if scene not in self.graphs:
                self.graphs[scene] = GeometryGraph.load(self.c, scene)
            graph = self.graphs[scene]
            memory = self.memories[scene]
            if memory.ids != graph.ids:
                raise ValueError("Stale graph")
            for r in runs_for_scene(
                net, memory, graph, starts, threshold, self.max_moves, not self.monitor
            ):
                runs.append(dict(scene=scene, **r))
            if not self.monitor:
                print(scene, len(runs), flush=True)
        expected = {
            (scene, s.eid) for scene, starts in self.scenes.items() for s in starts
        }
        if (
            len(runs) != len(expected)
            or {(r["scene"], r["episode"]) for r in runs} != expected
        ):
            raise ValueError("Missing or repeated rollout")
        result = score_runs(self.c, runs, self.split, out)
        result.update(
            policy_resident_bytes=sum(p.nbytes for p in net.parameters()),
            epoch=epoch,
            threshold=threshold,
            max_moves=self.max_moves,
            split=self.split,
            condition="图上沿最短通行路径执行的多跳几何选点结果",
        )
        write(out / "rollout.json", result)
        return result


if __name__ == "__main__":
    p = parser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=("val_seen", "val_unseen"), default="val_unseen")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    c = config(args.config)
    net, resolved = restore(args.checkpoint, c, "cuda")
    runner = ValidationRollout(c, split=args.split, limit=args.limit)
    if runner.max_moves != resolved["navigation"]["max_moves"]:
        raise ValueError("Inconsistent deployment budget")
    out = (
        args.checkpoint.parent
        / ("diagnostic" if args.limit else "rollouts")
        / args.split
        / args.checkpoint.stem
    )
    result = runner.run(
        net, resolved["policy"]["stop_threshold"], load(args.checkpoint)["epoch"], out
    )
    print(result, flush=True)
