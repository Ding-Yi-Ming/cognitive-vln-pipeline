"""Stage a tested training revision for the next epoch of a live run."""

import argparse
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile


def prepare_update(out, after, reason, *, long_routes=None, gemini=None, finish=False):
    """Publish a complete, committed snapshot. The active worker never reads a checkout."""
    if not re.fullmatch(r"(joint|r2r)-[0-9]{2,}", after) or not reason.strip():
        raise ValueError("Specify the current epoch and a reason")
    phase = "joint" if (out / "expanded.path").exists() else "r2r"
    if finish and (phase != "joint" or long_routes is not None or gemini is not None):
        raise ValueError("Only a mixed run can finish at a boundary without new data")
    if not after.startswith(phase + "-") or not (out / after).is_dir():
        raise ValueError("Specify the active training epoch")
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    def active():
        if any((out / f).exists() for f in ("runner.exit", "user-paused.json", "summary.json")):
            raise ValueError("Run is not active")
        if (out / f"{phase}-{int(after.split('-')[1])+1:02d}").exists():
            raise ValueError("Next epoch already started")

    active()
    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no", "--", "scripts"):
        raise ValueError("Commit and verify the training code before staging it")
    updates = out / "epoch-updates"
    updates.mkdir(exist_ok=True)
    dest = updates / after
    # Keep the approved supplement on subsequent code-only updates.
    for applied in sorted(updates.glob("joint-*/resumed.json"), reverse=True):
        if long_routes is None and (applied.parent / "long-routes.path").is_file():
            long_routes = Path((applied.parent / "long-routes.path").read_text().strip())
        if gemini is None and (applied.parent / "gemini.path").is_file():
            gemini = Path((applied.parent / "gemini.path").read_text().strip())
    if gemini is not None:
        gemini = gemini.resolve(strict=True)
        if phase != "joint":
            raise ValueError("Gemini requires mixed training")
        info = gemini_manifest(gemini, out)
        if not json.loads((out / "data/config.json").read_text())["training"].get("gemini"):
            raise ValueError("Cannot change the set of active training sources")
    if long_routes is not None:
        long_routes = long_routes.resolve(strict=True)
        coverage = json.loads((long_routes / "coverage.json").read_text())
        words = json.loads((long_routes / "data/words/metadata.json").read_text())
        if (phase != "joint" or coverage["split"] != "train"
                or words["count"] != sum(coverage["counts"].values())):
            raise ValueError("Expected audited training-only long routes")
    with tempfile.TemporaryDirectory(dir=updates) as tmp:
        staging = Path(tmp) / "ready"
        code = staging / "code"
        code.mkdir(parents=True)
        for name in git("ls-tree", "--name-only", revision + ":scripts").splitlines():
            if name.endswith((".py", ".cpp")):
                source = subprocess.check_output(["git", "show", f"{revision}:scripts/{name}"], cwd=root)
                if name.endswith(".py"):
                    compile(source, name, "exec")
                (code / name).write_bytes(source)
        (staging / "revision.txt").write_text(revision + "\n")
        if finish:
            (staging / "finish-after-validation").touch()
        if long_routes is not None:
            (staging / "long-routes.path").write_text(str(long_routes) + "\n")
        if gemini is not None:
            (staging / "gemini.path").write_text(str(gemini) + "\n")
            (staging / "gemini.json").write_text(json.dumps(info, indent=2))
        (staging / "change.json").write_text(json.dumps(
            dict(after=after, revision=revision, reason=reason, finish=finish), ensure_ascii=False, indent=2))
        active()
        staging.rename(dest)
    return dest


def gemini_manifest(root, out):
    """Pin the independently verified corpus before publishing a boundary update."""
    base = Path((out / "expanded.path").read_text().strip()).resolve(strict=True)
    verified = root / "verified.json"
    report = json.loads(verified.read_text())
    coverage = json.loads((root / "coverage.json").read_text())
    words = json.loads((root / "data/words/metadata.json").read_text())
    expected = json.loads((base / "data/words/metadata.json").read_text())
    commands = root / "commands.json"
    n = coverage["counts"]["gemini"]
    if (coverage != report["coverage"] or coverage["base"] != str(base)
            or coverage["split"] != "train" or coverage["new_buildings"] != 0
            or n < 1 or n != report["totals"]["gemini"] or n != words["count"]
            or any(words[k] != expected[k] for k in ("repo", "revision", "weights"))
            or any(p.stat().st_mtime_ns > verified.stat().st_mtime_ns
                   for p in (commands, root / "coverage.json", root / "data/words/metadata.json"))):
        raise ValueError("Expected a verified training-only Gemini corpus")
    stat = commands.stat()
    return dict(directory=str(root), coverage=coverage,
                commands=dict(path=str(commands.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))


def setup_root(out):
    """Rebuild inputs separately so earlier manifests and checkpoints remain intact."""
    if "VLN_AFTER_EPOCH" not in os.environ:
        return out
    folder = out / "epoch-updates" / os.environ["VLN_AFTER_EPOCH"]
    if Path(__file__).resolve().parent != folder / "code":
        raise ValueError("Worker and staged revision disagree")
    (folder / "english-pool").symlink_to(out / "english-pool", target_is_directory=True)
    return folder


def parameter_order(net, maps, opt):
    names = {id(p): (prefix + name, list(p.shape), str(p.dtype))
             for prefix, module in (("policy.", net), ("map.", maps))
             for name, p in module.named_parameters()}
    return [(group["name"], [names[id(p)] for p in group["params"]]) for group in opt.param_groups]


def apply_if_ready(out, tag, net, maps, opt):
    """Only called between completed validation and the following training epoch."""
    update = out / "epoch-updates" / tag
    if os.environ.get("VLN_AFTER_EPOCH") == tag or not update.is_dir():
        return
    import numpy as np
    import torch
    from cognitive_vln.static_map.common import save
    from keypoint_wait import exit_if_paused

    exit_if_paused(out)
    change = json.loads((update / "change.json").read_text())
    if change["after"] != tag or change["revision"] != (update / "revision.txt").read_text().strip():
        raise ValueError("Incorrect staged epoch")
    current = Path(__file__).resolve().parent
    code = update / "code"
    entry = code / Path(sys.argv[0]).name
    if not entry.is_file() or not (code / "keypoint_epoch.py").is_file():
        raise ValueError("Incomplete staged worker")
    # Validation can also consume random values. Resume from this exact boundary.
    engine, keys, index, gaussian, cached = np.random.get_state()
    save(update / "boundary.pt", dict(
        tag=tag, order=parameter_order(net, maps, opt), python=random.getstate(),
        numpy=(engine, keys.tolist(), index, gaussian, cached),
        cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()))
    paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
             if p and Path(p).resolve() != current]
    env = dict(os.environ, VLN_AFTER_EPOCH=tag, PYTHONPATH=os.pathsep.join([str(code), *paths]))
    print("Applying training revision at epoch boundary", change, flush=True)
    os.execve(sys.executable, [sys.executable, str(entry), *sys.argv[1:]], env)


def resume_epoch(out, folder, net, maps, rates, decay_epochs):
    import train_k4 as k
    from cognitive_vln.static_map.common import load

    tag = folder.name
    phase = tag.split("-")[0]
    with (out / "epochs.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    status = (k.phase_status if (folder / "finish-after-validation").exists()
              else k.training_status)(rows, phase)
    if not rows or rows[-1]["tag"] != tag or status["epochs"] != len(rows):
        raise ValueError("Epoch history does not match the requested boundary")
    for row in rows:
        k.phase_rank(row, phase)
        for stage in ("fit", "r2r"):
            if k.read(out / f"{stage}-{row['tag']}.exit") != 0:
                raise ValueError("Incomplete epoch at handoff")
    for name in ("english-original.json", "english.json", "anchor-routes.json"):
        if k.read(out / name) != k.read(folder / name):
            raise ValueError(f"Changed training or validation manifest: {name}")
    before, after = [k.read(p / "data/config.json") for p in (out, folder)]
    for key in ("model", "history", "candidates", "policy", "map_architecture"):
        if before[key] != after[key]:
            raise ValueError(f"Architecture migration required for {key}")
    for key in ("seed", "sources", "freeze_text_backbone", "selection", "data", "max_epochs",
                "precision", "phases", "learning_rates", "batch", "training_references", "prefixes",
                "scale_cycle", "auxiliary_cycle", "ranking"):
        if before["training"].get(key) != after["training"].get(key):
            raise ValueError(f"Training contract changed for {key}")
    checkpoint = load(out / "optimizer.pt")
    if (folder / "gemini.path").is_file():
        from keypoint_mixed_data import GEMINI_CYCLE
        root = Path((folder / "gemini.path").read_text().strip()).resolve(strict=True)
        approved = k.read(folder / "gemini.json")
        if (approved != gemini_manifest(root, out)
                or after["training"].get("gemini") != dict(approved, cycle=GEMINI_CYCLE)):
            raise ValueError("Gemini training data changed after staging")
    elif before["training"].get("gemini") != after["training"].get("gemini"):
        raise ValueError("Gemini expansion needs an explicitly staged directory")
    boundary = load(folder / "boundary.pt")
    opt, lr, steps = restore_boundary(out, tag, rows, net, maps, rates, decay_epochs, checkpoint, boundary)
    k.write(out / "r2r-status.json", status)
    k.write(folder / "resumed.json", dict(through=tag, steps=steps, lr=lr.get_last_lr(),
                                         validation=status))
    print("Resumed training", tag, steps, lr.get_last_lr(), flush=True)
    return rows, opt, lr


def restore_boundary(out, tag, rows, net, maps, rates, decay_epochs, checkpoint, boundary):
    """Restore the post-validation state, including the ordering of optimizer parameters."""
    import numpy as np
    import torch
    import train_k4 as k

    if checkpoint["tag"] != tag or boundary["tag"] != tag:
        raise ValueError("Optimizer and weights are from different epochs")
    k.restore(out, tag, net, maps)
    opt, lr = k.optimizer(net, maps, rates, rows[0]["training"]["steps"] * decay_epochs)
    if boundary["order"] != parameter_order(net, maps, opt):
        raise ValueError("Optimizer parameter order changed")
    opt.load_state_dict(checkpoint["optimizer"])
    lr.load_state_dict(checkpoint["schedule"])
    steps = sum(row["training"]["steps"] for row in rows)
    if lr.last_epoch != steps or lr.get_last_lr() != [g["lr"] for g in opt.param_groups]:
        raise ValueError("Learning-rate schedule and optimizer disagree")
    random.setstate(boundary["python"])
    np.random.set_state(boundary["numpy"])
    torch.set_rng_state(boundary["cpu"])
    torch.cuda.set_rng_state(boundary["cuda"])
    return opt, lr, steps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--after", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--finish", action="store_true", help="Verify the best checkpoint after this epoch")
    parser.add_argument("--long-routes", type=Path, help="Additional verified training directory")
    parser.add_argument("--gemini", type=Path, help="Replace the active verified Gemini training pool")
    args = parser.parse_args()
    print(prepare_update(args.run.resolve(strict=True), args.after, args.reason,
                         long_routes=args.long_routes, gemini=args.gemini, finish=args.finish))
