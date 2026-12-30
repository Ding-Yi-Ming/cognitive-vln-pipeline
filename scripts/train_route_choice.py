"""Fit only readouts of a frozen E7 scorer on its real proposals.

Both arms see exactly the same five paths, example order, dropout and labels.
Fitting, calibration, selection and reporting use disjoint buildings.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import torch

from keypoint_frozen_ranking import choices, distinct_splits, outcomes, read_limited
from keypoint_route_choice import WalkReadout, unpack, walk_loss
from keypoint_verifier import fit_selection
from keypoint_wait import exit_if_paused


def write_row(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def load(cache, out):
    if int((cache / "done.exit").read_text()) != 0:
        raise ValueError("Incomplete collection")
    state = read_limited(cache / "readout.pt", out, 32)
    meta = json.loads((cache / "collected.json").read_text())
    if state["tag"] != "joint-07":
        raise ValueError("Unexpected parent")
    panels = {}
    for part in ("calibration", "select", "unseen", "train"):
        rows = panels[part] = []
        for file in sorted((cache / "walks").glob(part+"-*.pt")):
            b = read_limited(file, out, 32)
            b.update(b.pop("y"))
            b["x"] = {k: v.cuda() for k, v in b["x"].items()}
            if part == "train":
                b["targets"] = {k: b[k].cuda() for k in ("labels", "keep", "prefix", "supervise")}
            if not torch.equal(choices(b["initial"], state["calibration"]), b["original"]):
                raise ValueError(f"Original ranking changed in {file}")
            rows.append(b)
            if len(rows) % 250 == 0:
                print("loaded", part, len(rows), "GiB", round(torch.cuda.memory_allocated()/2**30, 2),
                      flush=True)
        if (len(rows) != meta["counts"][part]["batches"]
                or sum(len(b["ids"]) for b in rows) != meta["counts"][part]["n"]
                or {b["scene"] for b in rows} != set(meta["scenes"][part])):
            raise ValueError(f"Missing data for {part}")
    distinct_splits(panels)
    return state, panels


def join(panel, field):
    return torch.cat([b[field] for b in panel])


@torch.no_grad()
def predict(out, model, panel, *, hide_mentions=False):
    model.eval()
    values = []
    for b in panel:
        exit_if_paused(out)
        x = unpack(b["x"])
        if hide_mentions:
            x["objects"] = torch.zeros_like(x["objects"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores, _ = model(x)
        values.append(scores)
    values = torch.cat(values).cpu()
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite scores")
    return values


def results(panel, logits, coeff):
    long = join(panel, "long") if "long" in panel[0] else None
    stats = outcomes(join(panel, "labels"), choices(logits, coeff), join(panel, "original"), long)
    if long is not None:
        if stats["n"] != 1827 or stats["covered"] != 1482 or stats["old"] != 1217:
            raise ValueError("Wrong candidate set")
        stats.update(official_denominator=1839, unattached=12)
    return stats


def by_source(panel, logits, coeff):
    """Separate fitting from generalization on the two training corpora."""
    ids = [k for b in panel for k in b["ids"]]
    rxr = torch.tensor([k.startswith("rxr/") for k in ids])
    hit, picked, original = join(panel, "labels"), choices(logits, coeff), join(panel, "original")
    return {source: outcomes(hit[mask], picked[mask], original[mask])
            for source, mask in (("r2r", ~rxr), ("rxr_en", rxr))}


@torch.no_grad()
def evaluate(out, panels, model, name, epoch, best, start, loss=None):
    def scores(key):
        values = predict(out, model, panels[key])
        if not epoch and not torch.equal(values, join(panels[key], "initial")):
            raise ValueError(f"Changed frozen {key} predictions")
        return values

    dev = panels["calibration"]
    beta, fit = fit_selection(scores("calibration"), join(dev, "labels"), join(dev, "keep"))
    select = scores("select")
    selection = results(panels["select"], select, beta)
    if selection["success"] > best[0]:
        best[:] = [selection["success"], name, epoch]
        save = dict(model=model.state_dict(), calibration=beta, arm=name, epoch=epoch,
                    selected=best[0], parent="joint-07")
        torch.save(save, out / "selected.tmp")
        (out / "selected.tmp").replace(out / "selected.pt")

    # Compare memorization and transfer on fixed proposals by source, without
    # adding either diagnostic to the checkpoint criterion.
    train_by_source = by_source(panels["train"], scores("train"), beta)
    select_by_source = by_source(panels["select"], select, beta)
    # No unseen metric influences optimization, checkpointing, calibration or stopping.
    held = scores("unseen")
    rows = panels["unseen"]
    report = dict(arm=name, epoch=epoch, loss=loss, calibration=fit, selected=best.copy(),
                  train_by_source=train_by_source, select_by_source=select_by_source,
                  select=selection, unseen_raw=results(rows, held, (1., 0.)),
                  unseen=results(rows, held, beta))
    saved = dict(ids=[k for b in rows for k in b["ids"]], logits=held, coefficients=beta)
    if model.comparison is not None:
        hidden = predict(out, model, rows, hide_mentions=True)
        report["without_mentions"] = results(rows, hidden, beta)
        saved["without_mentions"] = hidden
    torch.save(saved, out / f"{name}-{epoch}.pt")
    report["seconds"] = round(time.monotonic() - start, 2)
    write_row(out / "metrics.jsonl", report)
    print("result", name, epoch, "select", selection["success"], "unseen", report["unseen"],
          "chosen", best, "seconds", report["seconds"], flush=True)


def step(model, optimizer, x, labels, calibration, audit):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    before = {k: v.detach().clone() for k, v in model.named_parameters()} if audit else {}
    with torch.autocast(calibration.device.type, enabled=calibration.is_cuda, dtype=torch.bfloat16):
        scores, steps = model(x)
    loss = walk_loss(scores, steps, labels, calibration)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    proof = {}
    if audit:
        if norm.item() <= 0 or any(v.grad is None for v in model.parameters()):
            raise ValueError("Missing scorer gradient")
        changed = {k: (v.detach()-before[k]).abs().max().item() for k,v in model.named_parameters()}
        for label, _ in model.named_children():
            proof[label] = max(v for k,v in changed.items() if k.startswith(label+"."))
            if not proof[label]:
                raise ValueError(f"No update for {label}")
        proof["grad_norm"] = norm.item()
    return loss.detach(), proof


def run(cache, out, epochs, seed):
    if (out / "metrics.jsonl").exists() or epochs < 1:
        raise ValueError("Use an empty experiment and positive epochs")
    start = time.monotonic()
    torch.cuda.set_per_process_memory_fraction(.16)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    state, panels = load(cache, out)
    prior = state["calibration"].cuda()
    arms = {}
    for name in ("readout", "comparison"):
        model = WalkReadout(state, name == "comparison").cuda()
        groups = [dict(params=model.predict.parameters(), lr=1e-5)]
        if model.comparison is not None:
            groups.append(dict(params=model.comparison.parameters(), lr=3e-4))
        arms[name] = model, torch.optim.AdamW(groups, weight_decay=.01)
        print("only scorer", name, sum(p.numel() for p in model.parameters()), flush=True)
    best = [-1, "", 0]
    evaluate(out, panels, arms["readout"][0], "baseline", 0, best, start)
    for epoch in range(1, epochs+1):
        batches = panels["train"].copy()
        random.Random(seed + epoch).shuffle(batches)
        totals = {name: torch.zeros((), device="cuda") for name in arms}
        seen = Counter()
        for i,b in enumerate(batches, 1):
            exit_if_paused(out)
            x = unpack(b["x"])
            y = b["targets"]
            ids = b["ids"]
            seen.update(ids)
            audit = i <= 2 or i % 100 == 0 or i == len(batches)
            proof = {}
            for name, (model, opt) in arms.items():
                torch.cuda.manual_seed(seed + epoch * len(batches) + i)
                loss, proof[name] = step(model, opt, x, y, prior, audit)
                totals[name] += loss
            if audit:
                write_row(out / "updates.jsonl",
                          dict(epoch=epoch, step=i, scene=b["scene"], task=ids[0],
                               hits=b["labels"][0].tolist(), prior=int(b["original"][0]),
                               supervised=int(b["supervise"].sum()), update=proof))
                print("fit", epoch, i, len(seen), "mean loss",
                      [round(float(x)/i, 5) for x in totals.values()], "peak GiB",
                      round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
        if len(seen) != 22631 or any(v != 1 for v in seen.values()):
            raise ValueError("Training examples were dropped or repeated")
        for name, (model, _) in arms.items():
            evaluate(out, panels, model, name, epoch, best, start, float(totals[name])/len(batches))
    print("complete", best, "seconds", time.monotonic()-start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=4607)
    run(**vars(parser.parse_args()))
