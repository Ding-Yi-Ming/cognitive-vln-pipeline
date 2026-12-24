"""C8 + Nav2 only. Compare the paired loss on identical demonstration states.

Run inside the C8 snapshot so the Habitat subprocess uses the original
simulator interface. From the repository root with its environment active:

    root=$PWD
    cd "$(cat runs/map_point_policy_joint_c8/source.path)"
    PYTHONPATH="$PWD:$root/artifacts/static-map-20261218/deps" \
        "$root/.model/bin/python" "$root/scripts/c8_generalization.py" --out /path/to/fresh/run

Only the C8 policy is copied in memory. Neither arm exports weights.
"""

import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch


def accepted(logp, stop_logits, batch, threshold):
    """C8 log_policy columns are STOP, no waypoint, then legal moves.

    Rollout first thresholds STOP, then takes the best move. Argmax over
    the joint distribution would implement a different decision rule.
    """
    target = batch.targets
    valid = batch.inputs["valid"]
    positive, stop = target["positive"], target["stop"]
    if (positive & ~valid).any() or (stop & positive.any(1)).any():
        raise ValueError("Contradictory or padded demonstration target")
    mask = torch.zeros_like(logp, dtype=torch.bool)
    mask[:, 0] = stop
    mask[:, 2:] = positive
    supervised = target["reliable"] & mask.any(1)
    # Never differentiate logsumexp over an entirely empty set.
    mask[~supervised, 0] = True
    mass = logp.masked_fill(~mask, -torch.inf).logsumexp(1)
    stopped = stop_logits.float().sigmoid() >= threshold
    if valid.shape[1]:
        top = logp[:, 2:].masked_fill(~valid, -torch.inf).argmax(1)
        correct_move = positive.gather(1, top[:, None]).squeeze(1)
    else:
        correct_move = torch.zeros_like(stop)
    correct = supervised & torch.where(stopped, stop, correct_move)
    return mass.masked_fill(~supervised, 0), correct, supervised


def paired_loss(student, alternate, batch, threshold, log_policy):
    """Use another human wording only to flag a demonstrated decision to repair."""
    valid = batch.inputs["valid"]
    logp = log_policy(student, valid, threshold, 1)
    mass, correct, _ = accepted(logp, student.stop_logit, batch, threshold)
    with torch.no_grad():
        other = log_policy(alternate, valid, threshold, 1)
        teacher_mass, teacher_ok, _ = accepted(
            other, alternate.stop_logit, batch, threshold
        )
        first_visit = torch.tensor(
            [
                not x.get("label", {}).get("repeat_stop", False)
                for _, x in batch.records
            ],
            device=valid.device,
        )
        use = first_visit & teacher_ok & ~correct
        weight = teacher_mass.exp().masked_fill(~use, 0)
    # The whole equivalent set is one outcome. Preserve C8's per-batch
    # normalization so a single hard case cannot dominate an update.
    return -(weight * mass).mean(), use


def read(path):
    return json.loads(path.read_text())


ROOT = Path("runs/map_point_policy_joint_c8")
NAV2 = Path("runs/static_map_spatial_c9/seed_173/neobert")


def baseline(device):
    from cognitive_vln.map_policy import export

    source = Path((ROOT / "source.path").read_text().strip())
    if (
        Path.cwd().resolve() != source.resolve()
        or Path(export.__file__).resolve().parents[2] != source.resolve()
        or (ROOT / "revision.txt").read_text().strip()
        != "c179125127af33164a2b814b6addd98f87881f32"
    ):
        raise ValueError("Use the C8 source snapshot recorded in source.path")
    c = read(ROOT / "data/config.json")
    net, cfg = export.restore(ROOT / "best_rollout.pt", c, device)
    threshold = cfg["policy"]["stop_threshold"]
    if (
        threshold != 0.25
        or cfg["navigation"]["max_moves"] != 117
        or cfg["navigation"]["success_m"] != 3
    ):
        raise ValueError("Expected the original C8 navigation protocol")
    return c, net, threshold


def nav2(memory):
    """Read exactly the frozen, training-aligned feature tables of C8 + Nav2."""
    saved = torch.load(
        ROOT / "nav2" / f"{memory.scene}.pt", weights_only=True, map_location="cpu"
    )
    if (
        saved["scene"] != memory.scene
        or saved["source"] != read(NAV2 / "export_manifest.json")["run_id"]
        or saved["parent"] != read(ROOT / "data/ready.json")["static_source"]["run_id"]
        or saved["ids"] != memory.ids
        or not torch.equal(saved["region_rows"], memory.regions.cpu())
        or saved["local"].shape != memory.local.shape
        or saved["topology"].shape != memory.topology.shape
    ):
        raise ValueError(f"Wrong Nav2 map or node order for {memory.scene}")
    return replace(
        memory,
        local=saved["local"].to(memory.xyz.device),
        topology=saved["topology"].to(memory.xyz.device),
    )


def training_batches(data):
    """One C8 batch per training building, without padding small buildings. Freeze the draw for both arms."""
    split = read(NAV2 / "split_manifest.json")
    allowed = set(split["train"])
    if (
        data.split != "train"
        or set(data.segments) != allowed
        or allowed.intersection(split["val_unseen"] + split["test"])
        or data.aligned != 10176
        or len(allowed) != 61
    ):
        raise ValueError("Expected the 61 C8 training buildings only")
    from cognitive_vln.map_policy.dataset import collate, pair_starts

    roster = read(ROOT / "data/train-episodes.json")
    size = data.c["training"]["segments_per_batch"]
    scenes = sorted(allowed)
    random.shuffle(scenes)
    batches = []
    for scene in scenes:
        segments = pair_starts(list(data.segments[scene]))[:size]
        if not segments or any(roster[s.eid]["scene"] != scene for s in segments):
            raise ValueError("Invalid training batch")
        b = collate(segments, shuffle=True)
        audit_batch(data.memories[scene], b, roster)
        batches.append(b)
    return batches


def audit_batch(m, b, roster):
    """Independently check the permuted IDs, positive sets and decision prefix."""
    if any(t.requires_grad for t in (m.local, m.topology, b.inputs["words"])):
        raise ValueError("Expected frozen external features")
    x, y = b.inputs, b.targets
    for i, (eid, row) in enumerate(b.records):
        label = row["label"]
        t = row["t"]
        ep = int(x["episode"][i])
        nodes = roster[eid]["node_ids"]
        pos = {row["candidate_ids"][j] for j in label["positive"]}
        ids = x["candidates"][i]
        if (
            not y["reliable"][i]
            or bool(y["stop"][i]) != label["stop"]
            or label["stop"] != (t >= roster[eid]["first_stop"])
            or label["repeat_stop"] != (t > roster[eid]["first_stop"])
            or (label["stop"] and pos)
            or int(x["step"][i]) != t
            or int(x["start"][i]) != roster[eid]["start"]
            or m.ids[row["node"]] != nodes[t]
            or [m.ids[k] for k in x["anchors"][ep, : t + 1]] != nodes[: t + 1]
            or sorted(m.ids[k] for k in ids[x["valid"][i]])
            != sorted(row["candidate_ids"])
            or {m.ids[k] for k in ids[y["positive"][i]]} != pos
        ):
            raise ValueError(
                f"Incorrect demonstration or candidate permutation: {eid}/{t}"
            )


def adapt(parent, data, batches, threshold, *, guarded):
    """A bounded, in-memory R2R probe, not another full C8 training cycle.

    Same demonstration loss, EMA, feature augmentation, optimizer groups, seed,
    schedule and segment permutations. Only the paired decision loss differs.
    """
    from cognitive_vln.map_policy.distillation import (
        MovingTeacher,
        decision_distillation,
    )
    from cognitive_vln.map_policy.online import log_policy

    from cognitive_vln.map_policy.augmentation import augmented_view
    from cognitive_vln.map_policy.losses import losses
    from cognitive_vln.map_policy.train import schedule, seed_all, setup

    seed_all(data.c["seed"])
    net = deepcopy(parent).train()
    net.history.gru.flatten_parameters()
    settings = data.c["training"]
    teacher = MovingTeacher(net, data, threshold)
    optimizer, _, *_ = setup(net, data, 1)
    n = len(batches)
    warmup = max(1, int(n * settings["warmup_fraction"]))
    history = []
    for i, batch in enumerate(batches):
        # collate() created these batches only once. Batch.to modifies its two dictionaries.
        device = next(net.parameters()).device
        b = replace(batch, inputs=batch.inputs.copy(), targets=batch.targets.copy()).to(
            device
        )
        m = data.memories[b.scene]
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * schedule(i, n, warmup)
        optimizer.zero_grad(set_to_none=True)
        view, x = augmented_view(
            m, b.inputs, random.randrange(4), settings["feature_dropout"]
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            peer = teacher.predict(m, b, 1)
            y = net(view, x)
        stop, move = losses(y, b, settings)
        if stop is None or move is None:
            raise ValueError("Missing STOP or MOVE supervision")
        paired, use = paired_loss(y, peer, b, threshold, log_policy)
        if not guarded:
            paired = decision_distillation(y, peer, b, threshold)
        loss = (
            settings["stop_loss_weight"] * stop
            + settings["move_loss_weight"] * move
            + settings["distillation_weight"] * paired
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), settings["clip_grad_norm"], error_if_nonfinite=True
        )
        if not torch.isfinite(loss) or norm <= 0:
            raise ValueError("Invalid training signal")
        optimizer.step()
        teacher.update(net)
        row = {
            "batch": i + 1,
            "scene": b.scene,
            "states": len(b.records),
            "stop_labels": int(b.targets["stop"].sum()),
            "moves": int(b.targets["positive"].any(1).sum()),
            "stop": float(stop.detach()),
            "move": float(move.detach()),
            "paired": float(paired.detach()),
            "eligible": int(use.sum()),
            "norm": float(norm),
        }
        history.append(row)
        if i in {0, n // 2, n - 1}:
            for head in [net.head.stop, net.head.score]:
                if not any(
                    p.grad is not None and p.grad.norm() > 0 for p in head.parameters()
                ):
                    raise ValueError("Missing decision head gradients")
            print("guarded" if guarded else "control", row, flush=True)
    for head, original in [
        (net.head.stop, parent.head.stop),
        (net.head.score, parent.head.score),
    ]:
        if all(
            torch.equal(a, b)
            for a, b in zip(head.parameters(), original.parameters(), strict=True)
        ):
            raise ValueError("No change in the decision head")
    return net.eval(), history


def results(directory):
    rows = {}
    with gzip.open(directory / "trajectories.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            key = (r["scene"], r["episode"])
            if key in rows:
                raise ValueError("Duplicate rollout")
            rows[key] = r["metrics"]["success"]
    return rows


def compare(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("Different episode sets")
    gain = sum(not a[k] and b[k] for k in a)
    loss = sum(a[k] and not b[k] for k in a)
    return {
        "total": len(a),
        "before": sum(a.values()),
        "after": sum(b.values()),
        "gained": gain,
        "lost": loss,
        "net": gain - loss,
    }


def summarize(split, runs, tasks):
    groups = defaultdict(list)
    for key in runs["parent"]:
        groups[(key[0], tasks[key])].append(key)
    totals = Counter(
        sum(runs["parent"][k] for k in group)
        for group in groups.values()
        if len(group) == 3
    )
    if split == "val_unseen" and (len(groups) != 613 or sum(totals.values()) != 613):
        raise ValueError("Incomplete route triples")
    summary = {"triples": dict(totals), "comparisons": {}}
    for label, left, right in [
        ("control_vs_parent", "parent", "control"),
        ("guarded_vs_parent", "parent", "guarded"),
        ("guarded_vs_control", "control", "guarded"),
    ]:
        a, b = runs[left], runs[right]
        result = compare(a, b)
        for tag, predicate in [
            ("all_failed", lambda n, size: n == 0),
            ("mixed", lambda n, size: 0 < n < size),
            ("all_succeeded", lambda n, size: n == size),
        ]:
            keys = [
                k
                for g in groups.values()
                if predicate(sum(runs["parent"][i] for i in g), len(g))
                for k in g
            ]
            if keys:
                result[tag] = compare({k: a[k] for k in keys}, {k: b[k] for k in keys})
        result["scenes"] = {
            s: compare(
                {k: a[k] for k in a if k[0] == s}, {k: b[k] for k in b if k[0] == s}
            )
            for s in sorted({k[0] for k in a})
        }
        summary["comparisons"][label] = result
    return summary


@contextmanager
def stage(out, name):
    from cognitive_vln.map_policy.config import write

    code = 1
    try:
        yield
        code = 0
    finally:
        write(out / f"{name}.exit", code)


def prepare(out):
    from cognitive_vln.map_policy.ce_data import corpus
    from cognitive_vln.map_policy.config import write
    from cognitive_vln.map_policy.dataset import Dataset
    from cognitive_vln.map_policy.train import seed_all

    c, parent, threshold = baseline("cuda")
    # Check raw split isolation before any optimization. Only the training
    # dataset is passed to the adaptation function.
    rosters = {
        split: {
            (sc, e["id"]): e["trajectory"] for sc, eps in groups.items() for e in eps
        }
        for split, groups in corpus(c).items()
    }
    train = Dataset(c, "train", "cuda")
    train.memories = {s: nav2(m) for s, m in train.memories.items()}
    seed_all(c["seed"])
    batches = training_batches(train)
    write(
        out / "batch_ids.json",
        {b.scene: [(eid, x["t"]) for eid, x in b.records] for b in batches},
    )
    models = {"parent": parent}
    for label in ("control", "guarded"):
        models[label], history = adapt(
            parent, train, batches, threshold, guarded=label == "guarded"
        )
        write(out / f"{label}.json", history)
    touched = {(b.scene, eid) for b in batches for eid, _ in b.records}
    rosters["train"] = {key: rosters["train"][key] for key in touched}
    return c, threshold, models, rosters


def run(out):
    from cognitive_vln.map_policy.config import write
    from cognitive_vln.map_policy.memory_adapter import MemoryAdapter
    from cognitive_vln.map_policy.rollout import ValidationRollout

    out.mkdir(parents=True, exist_ok=True)
    (out / "started").touch(exist_ok=False)
    with stage(out, "adapt"):
        c, threshold, models, rosters = prepare(out)
    # No optimizer or alternate language input is used below this point.
    for split, size in [
        ("val_unseen", 1839),
        ("val_seen", 778),
        ("train", len(rosters["train"])),
    ]:
        with stage(out, split):
            validation = ValidationRollout(c, split=split)
            tasks = rosters[split]
            if split == "train":
                # Re-evaluate only the IDs touched in the short intervention.
                # This is not an estimate of SR over all 10,176 training IDs.
                validation.scenes = {
                    s: [e for e in episodes if (s, e.eid) in tasks]
                    for s, episodes in validation.scenes.items()
                }
            if len(tasks) != size or validation.max_moves != 117:
                raise ValueError("Incorrect validation roster or budget")
            for s in validation.scenes:
                validation.memories[s] = nav2(MemoryAdapter(c, s).tensors("cuda"))
            runs = {}
            for label, net in models.items():
                print("rollout", split, label, flush=True)
                dest = out / split / label
                scores = validation.run(net, threshold, 6, dest)
                rows = results(dest)
                if rows.keys() != tasks.keys() or scores["counts"]["success"] != sum(
                    rows.values()
                ):
                    raise ValueError("Scoring mismatch")
                if split == "val_unseen" and label == "parent":
                    original = results(ROOT / "nav2/c8_nav2")
                    if sum(original.values()) != 1188 or rows != original:
                        raise ValueError(
                            f"C8 baseline replay changed: {compare(original, rows)}"
                        )
                runs[label] = rows
                print(split, label, scores["counts"], flush=True)
            summary = summarize(split, runs, tasks)
            write(out / f"{split}.json", summary)
            print(
                split,
                {k: v["net"] for k, v in summary["comparisons"].items()},
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
