"""Separate simulator process for the project's Habitat / PyTorch Python ABIs."""

import gzip
import json
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path

import numpy as np
import torch

from ..static_map.common import load
from .ce_data import episodes
from .config import config, directory, parser, write
from .dataset import Segment, collate
from .export import restore
from .inspect import percentiles
from .memory_adapter import MemoryAdapter
from .policy import Timer, action


@contextmanager
def simulator_pipe(c, scene, asset):
    parent, child = Pipe()
    fd = child.fileno()
    env = {
        **os.environ,
        "PYTHONPATH": str(Path.cwd()),
        "HABITAT_SIM_LOG": "quiet",
        "MAGNUM_LOG": "quiet",
    }
    proc = subprocess.Popen(
        [c["data"]["simulator"], "-m", "cognitive_vln.map_policy.executor", str(fd)],
        pass_fds=(fd,),
        env=env,
    )
    child.close()
    try:
        parent.send((c, scene, asset))
        yield parent
        parent.send(None)
    finally:
        parent.close()
        if proc.wait() != 0:
            raise RuntimeError(f"Simulator exited with {proc.returncode}")


def navigate(pipe, net, m, words, start, rotation, limits):
    pipe.send(("start", (start, rotation)))
    state = None
    selected = Counter()
    history = []
    failures = 0
    status = "HIGH_LEVEL_LIMIT"
    x, events, _, _ = pipe.recv()
    for _ in range(limits["episode_high_level_limit"]):
        if not x["rows"]:
            status = x["status"]
            break
        timer = Timer(m.xyz.device, True)
        batch = collate([Segment(m.scene, "current", words, events, [x])]).to(
            m.xyz.device
        )
        timer.mark("transfer")
        result = net(m, batch.inputs, timer, state)
        state = result.history_state[None]
        pred = action(
            x["candidate_ids"],
            m.xyz[x["rows"]].cpu().numpy(),
            result.logits[0].cpu().numpy(),
        )
        timer.mark("output")
        item = dict(
            position=x["position"],
            rotation=x["rotation"],
            choice=pred,
            candidates=len(x["rows"]),
            read_nodes=result.diagnostics["read_nodes"],
            times=dict(candidate=x["candidate_ms"], **timer.times),
        )
        history.append(item)
        if pred["action"] == "STOP":
            status = "STOP"
            break
        selected[pred["node_id"]] += 1
        pipe.send(("move", pred["node_id"]))
        x, events, execution, ms = pipe.recv()
        item.update(execution=execution, actions=len(events), execution_ms=ms)
        failures += int(execution != "SUBGOAL_REACHED")
        if execution == "ACTION_LIMIT" or not events:
            status = execution
            break
    return dict(
        status=status,
        decisions=history,
        failures=failures,
        repeats=sum(v - 1 for v in selected.values()),
        high_level=len(history),
    )


@torch.inference_mode()
def rollout(c, checkpoint, split, out, limit):
    net, adapt = restore(checkpoint, c, "cuda")
    if adapt:
        adapt.model.eval()
    times = defaultdict(list)
    stats = []
    statuses = Counter()
    with gzip.open(out / "rollout.jsonl.gz", "wt", compresslevel=2) as stream:
        for scene, eps in sorted(episodes(c, split).items()):
            if limit and len(stats) >= limit:
                break
            words = load(directory(c) / "words" / f"{split}-{scene}.pt")
            m = MemoryAdapter(c, scene).tensors("cuda")
            if adapt:
                m = adapt(m)[0]
            with simulator_pipe(c, scene, eps[0]["asset"]) as pipe:
                for e in eps:
                    if limit and len(stats) >= limit:
                        break
                    text, features = words[e["id"]]
                    if text != e["text"]:
                        raise ValueError("Wrong instruction")
                    begin = time.perf_counter()
                    trace = navigate(
                        pipe, net, m, features, e["start"], e["rotation"], c["executor"]
                    )
                    seconds = time.perf_counter() - begin
                    pipe.send(
                        (
                            "finish",
                            (e["goal"], e["locations"], trace["status"] == "STOP"),
                        )
                    )
                    steps, scores = pipe.recv()
                    statuses[trace["status"]] += 1
                    for d in trace["decisions"]:
                        for name, ms in d["times"].items():
                            times[name].append(ms)
                    scores.update(
                        seconds=seconds,
                        **{k: trace[k] for k in ("high_level", "failures", "repeats")},
                    )
                    stats.append(scores)
                    stream.write(
                        json.dumps(
                            dict(
                                scene=scene,
                                episode=e["id"],
                                steps=steps,
                                metrics=scores,
                                **trace,
                            ),
                            allow_nan=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    if len(stats) % 50 == 0:
                        print("rollout", len(stats), dict(statuses), flush=True)
    metrics = {
        k: float(np.mean([s[k] for s in stats if s[k] is not None]))
        for k in stats[0]
        if any(s[k] is not None for s in stats)
    }
    report = dict(
        split=split,
        checkpoint=str(checkpoint),
        episodes=len(stats),
        metrics=metrics,
        statuses=dict(statuses),
        missing_distance=sum(s["ne"] is None for s in stats),
        latency_ms={k: percentiles(v) for k, v in times.items()},
        settings=c["executor"],
        execution="Known full NavMesh, discrete turns and forward steps, no visual policy",
    )
    write(out / "rollout.json", report)
    print(report, flush=True)
    return report


if __name__ == "__main__":
    p = parser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--compare", type=Path)
    p.add_argument("--split", choices=("val_seen", "val_unseen"), default="val_unseen")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    c = config(args.config)
    checkpoints = [args.checkpoint]
    if args.compare and load(args.compare)["epoch"] != load(args.checkpoint)["epoch"]:
        checkpoints.append(args.compare)
    results = []
    for ck in checkpoints:
        out = (
            args.checkpoint.parent
            / ("diagnostic" if args.limit else "rollouts")
            / args.split
            / ck.stem
        )
        out.mkdir(parents=True, exist_ok=True)
        results.append(rollout(c, ck, args.split, out, args.limit))
    if args.split == "val_unseen" and not args.limit:
        best = max(
            results,
            key=lambda r: tuple(r["metrics"][k] for k in ("success", "spl", "ndtw")),
        )
        shutil.copyfile(best["checkpoint"], args.checkpoint.parent / "best_rollout.pt")
        write(
            args.checkpoint.parent / "rollout-selection.json",
            dict(best=best, runs=results),
        )
