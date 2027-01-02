"""Continue the latest optimizer state one complete epoch at a time, without metric early stopping.

The outer tmux watcher owns hourly updates. A separate terminal callback for
each epoch can review the results while the next epoch is already running.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from goal_route_changes import outcomes, read
from goal_route_review import review, training_rollouts
from keypoint_wait import exit_if_paused, wait
from prepare_goal_precision import TRAIN_SUCCESS_M


def replace(path, data):
    with TemporaryDirectory(dir=path.parent) as scratch:
        tmp = Path(scratch) / path.name
        if isinstance(data, Path):
            tmp.hardlink_to(data)
            # POSIX rename between links to the same file is a no-op.
        else:
            tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        tmp.replace(path)


def promote(root, run, record, previous=None):
    """The first rank is strict. The trainer separately maintains the official best."""
    rank = [record["validation"]["r2r"]["precision"]["hits"], *record["rank"]]
    best = previous and previous["best_precision"]
    if not best or rank > best["rank"]:
        replace(root / "best-precision.pt", run / "latest.pt")
        best = dict(epoch=record["epoch"], rank=rank)
    replace(root / "best-official.pt", run / "best.pt")
    replace(root / "latest.pt", run / "latest.pt")
    status = dict(
        epoch=record["epoch"],
        run=str(run),
        best_precision=best,
        best_official=record["best"],
        last=record,
    )
    replace(root / "summary.json", status)
    return status


def retire(root, epoch):
    """Bound disk use, retaining summaries, errors and two restorable rounds plus both records."""
    old = root / f"focus{epoch - 2:02}"
    if not (old / "done.exit").exists() or read(old / "done.exit") != 0:
        return
    if read(old / "owner.json") != str(root) or not all(
        (root / name).is_file() for name in ["best-precision.pt", "latest.pt", "best-official.pt"]
    ):
        raise ValueError("Unverified checkpoint ownership")
    for name in ("latest.pt", "best.pt"):
        (old / name).unlink(missing_ok=True)
    # Collection details are transient. Retain the small aggregate and audit files.
    decisions = old / "decisions"
    for path in [decisions / "decisions.json", *decisions.glob("room-*.json")]:
        if path.name not in ("room-counts.json", "room-edits.json"):
            path.unlink(missing_ok=True)


def snapshot(root, run):
    """Select a committed version at the epoch boundary. Ignore work-in-progress."""
    revision = (root / "revision.txt").read_text().strip()
    if (
        not revision.isalnum()
        or subprocess.check_output(
            ["git", "rev-parse", "--verify", revision + "^{commit}"], text=True
        ).strip()
        != revision
    ):
        raise ValueError("Expected pinned commit")
    (run / "revision.txt").write_text(revision + "\n")
    files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", revision, "scripts"], text=True
    )
    for f in files.splitlines():
        p = Path(f)
        if (
            p.parent == Path("scripts")
            and p.suffix in {".cpp", ".py"}
            and p.name.startswith(
                (
                    "keypoint_",
                    "goal_route_",
                    "collect_goal_prefixes",
                    "prepare_goal_",
                    "prepare_route_",
                    "train_goal_route",
                )
            )
        ):
            (run / p.name).write_bytes(subprocess.check_output(["git", "show", f"{revision}:{f}"]))


def wake_on_epoch(root, run, session, supervised_only):
    thread = (root / "thread.txt").read_text().strip()
    (run / "thread.txt").write_text(thread + "\n")
    wake = Path.home() / ".local/share/research-tools/codex_wake_on_result.py"
    args = [
        str(wake),
        "--thread",
        thread,
        "--directory",
        str(run),
        "--progress-interval",
        "0",
        "--description",
        f"0.75 米连续训练 {run.name}，请核对精确命中与正式评测，下一轮自动续训",
    ]
    for stage in [
        f"done.exit:{os.getpid()}",
        *([] if supervised_only else ["collect.exit"]),
        "fit.exit",
        "eval.exit",
        "save.exit",
        "transfer.exit",
        "audit.exit",
    ]:
        args.extend(["--stage", stage])
    cmd = "exec " + shlex.join(args) + " >>" + shlex.quote(str(run / "wake.log")) + " 2>&1"
    subprocess.run(
        ["tmux", "new-window", "-d", "-t", session, "-n", "watch-" + run.name, cmd], check=True
    )


def stage(run, name, script, *args):
    exit_if_paused(run.parent)
    exit_if_paused(run)
    env = dict(
        os.environ, w=str(run), PYTHONPATH=str(run) + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    cmd = [sys.executable, "-u", "-P", str(run / script), *map(str, args)]
    print(run.name, name, shlex.join(cmd), flush=True)
    with (run / "log").open("a") as log:
        with subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
            replace(run / (name + ".pid"), process.pid)
            code = process.wait()
    if code:
        replace(run / (name + ".exit"), code)
        raise subprocess.CalledProcessError(code, cmd)


def training_outputs(run, previous, epoch, supervised_only):
    e = f"{epoch:02}"
    checks = {
        "fit": [f"fit-{e}.json", f"checks-{e}.json", "auxiliary-labels.json"],
        "eval": [f"epoch-{e}/metrics.json", f"epoch-{e}/trajectories.jsonl.gz"],
        "save": [f"epoch-{e}/training.json", "latest.pt", "best.pt"],
        "transfer": ["after/rxr-en/result.json", "after/val_seen/metrics.json"],
    }
    if supervised_only:
        if (run / "decisions").exists() or (run / "interventions.json").exists():
            raise ValueError("Unexpected online correction data")
    else:
        checks["fit"].append("interventions.json")
    for label, paths in checks.items():
        if not all((run / path).stat().st_size for path in paths) or (
            label == "save" and (run / "latest.pt").samefile(previous / "latest.pt")
        ):
            raise ValueError(f"Incomplete {label} for {run}")
        replace(run / (label + ".exit"), 0)


def run_epoch(args, previous, epoch, status):
    root = args.out
    run = root / f"focus{epoch:02}"
    run.mkdir()
    replace(run / "owner.json", str(root))
    replace(root / "active.json", dict(run=str(run), epoch=epoch, parent=str(previous)))
    replace(run / "run.pid", os.getpid())
    wake_on_epoch(root, run, args.session, args.supervised_only)
    try:
        snapshot(root, run)
        for name in ("latest.pt", "best.pt"):
            (run / name).hardlink_to(previous / name)
        roster = args.demos / "roster.json"
        if args.supervised_only:
            training = None
            mode = ["--supervised-only"]
        else:
            decisions = run / "decisions"
            stage(
                run,
                "collect",
                "collect_goal_prefixes.py",
                args.inputs,
                args.parent,
                previous / "latest.pt",
                args.demos,
                roster,
                decisions,
                "--decisions",
            )
            training = training_rollouts(decisions, args.demos, args.distances)
            print("Training rollouts", epoch - 1, training, flush=True)
            replace(
                run / "parent-rollouts.json",
                dict(
                    epoch=epoch - 1,
                    selection_m=read(decisions / "policy.json")["selection_m"],
                    counts=training,
                ),
            )
            replace(decisions / "done.exit", 0)
            replace(run / "collect.exit", 0)
            mode = ["--decisions", decisions]
        stage(
            run,
            "fit",
            "train_goal_route.py",
            args.inputs,
            args.parent,
            run,
            "--demonstrations",
            args.demos,
            "--roster",
            roster,
            *mode,
            "--epochs",
            epoch,
            *args.fit_args,
        )
        training_outputs(run, previous, epoch, args.supervised_only)
        stage(
            run,
            "analysis",
            "goal_route_changes.py",
            previous,
            run,
            "--rooms",
            args.rooms,
            "--cohort",
            args.cohort,
        )
        record = review(previous, run, epoch, args.demos, training)
        replace(run / "review.json", record)
        status = promote(root, run, record, status)
        print("Completed", record, flush=True)
        replace(run / "audit.exit", 0)
        retire(root, epoch)
    except BaseException:
        replace(run / "done.exit", 1)
        raise
    replace(run / "done.exit", 0)
    return run, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument(
        "--supervised-only", action="store_true", help="Skip rollout collection and corrections"
    )
    for name in ("out", "previous", "inputs", "parent", "demos", "distances", "rooms", "cohort"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fit-args", nargs=argparse.REMAINDER, required=True)
    args = parser.parse_args()
    previous = args.previous
    root = args.out
    exit_if_paused(root)
    print("Waiting for", previous, "without loading a model", flush=True)
    wait(previous, ["done.exit"], [read(previous / "run.pid")])
    exit_if_paused(root)
    if (root / "summary.json").exists():
        status = read(root / "summary.json")
        if Path(status["run"]) != previous:
            raise ValueError("Use the latest completed optimizer checkpoint")
    else:
        (source,) = previous.glob("epoch-*/training.json")
        report = read(source)
        rows = outcomes(previous, "r2r")
        hits = sum(r["ne"] is not None and r["ne"] < TRAIN_SUCCESS_M for r in rows.values())
        status = promote(
            root,
            previous,
            dict(
                epoch=report["epoch"],
                rank=report["rank"],
                best=report["best"],
                validation=dict(r2r=dict(precision=dict(hits=hits))),
            ),
        )
    while True:
        exit_if_paused(root)
        exit_if_paused(previous)
        previous, status = run_epoch(args, previous, status["epoch"] + 1, status)


if __name__ == "__main__":
    main()
