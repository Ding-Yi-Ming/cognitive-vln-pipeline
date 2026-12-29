"""Matched ablations for additional data and masked-plan corrections from joint-11."""

from collections import Counter
import copy
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch

import keypoint_added_routes as extra
import train_joint_endpoints as joint
import train_route_adaptation as t

# Equal-step comparisons after each of the first two epochs. Complete the
# full six-epoch data cycle in the joint arm, retaining the best validation.
EPOCHS = {"expanded": 2, "recovery": 2, "combined": t.ADAPTATION_EPOCHS}


def variants(original):
    """Share the immutable text bank, never parameters, optimizer states or gradients."""
    arms = {}
    source = original.module
    names = {p: k for k, p in source.named_parameters()}
    for label in EPOCHS:
        if label == "combined":
            arm = original
            dest = arm.folder.parent / label
            arm.folder.rename(dest)
            arm.folder = dest
        else:
            net = copy.deepcopy(source, {id(source.bank): source.bank})
            parameters = dict(net.named_parameters())
            parts = {name: [parameters[names[p]] for p in group] for name, group in original.parts.items()}
            opt = torch.optim.AdamW([dict(params=p, name=k, lr=joint.RATES[k]) for k, p in parts.items()],
                                    weight_decay=.01, fused=True)
            folder = original.folder.parent / label
            folder.mkdir()
            arm = SimpleNamespace(module=net, parts=parts, opt=opt, folder=folder, rows=[], stop=False)
        arm.name = label
        arm.recover = label in ("recovery", "combined")
        arm.add_data = label in ("expanded", "combined")
        arms[label] = arm
    return arms


def record_plan(ctx, epoch, schedule):
    counts, points, scenes = Counter(), Counter(), set()
    rows = []
    for source, sc, batch in schedule:
        counts[source] += len(batch)
        points[source] += sum(len(r["labels"]) for r in batch)
        scenes.add(sc)
        rows.append([r["id"] for r in batch])
    if len({x for group in rows for x in group}) != counts.total():
        raise ValueError("Repeated auxiliary instruction within an epoch")
    t.write(ctx.out / f"added-{epoch:02d}.json", dict(counts=counts, points=points, ids=rows))
    print("Auxiliary supervision", epoch, "scenes", len(scenes), "commands", counts,
          "points", points, "largest batch", max(map(len, rows)), flush=True)
    return counts


def fit(ctx, arms):
    with t.k.stage(ctx.out, "fit"):
        for epoch in range(1, max(EPOCHS.values())+1):
            schedule = ctx.expansion.plan(epoch, len(ctx.data))
            counts = record_plan(ctx, epoch, schedule)
            for label, arm in arms.items():
                if epoch > EPOCHS[label]:
                    continue
                print("Training", label, "epoch", epoch, flush=True)
                stats = joint.train_epoch(ctx, arm, epoch, added=schedule if arm.add_data else None)
                if stats["added"] != (counts if arm.add_data else Counter()):
                    raise ValueError("Missing or unexpected added data")
                t.exit_if_paused(ctx.out)
                ev = t.evaluation_context(ctx, arm)
                ev.end_epoch = EPOCHS[label]
                t.validate(ev, arm, epoch, stats)
            del schedule
    with t.k.stage(ctx.out, "verify"):
        for arm in arms.values():
            t.exit_if_paused(ctx.out)
            t.finish(t.evaluation_context(ctx, arm), arm)


def run(base, snapshot, prepared, out, catalog):
    with t.k.stage(out, "preflight"):
        ctx = t.setup(base, snapshot, prepared, out, "joint")
        ctx.end_epoch = max(EPOCHS.values())
        novel = joint.prepare(ctx, prepared)
        ctx.expansion = extra.AddedRoutes(catalog, base, ctx.maps)
        cfg = t.read(out / "config.json")
        cfg.update(mode="transfer", epochs=EPOCHS, catalog=str(catalog), available=ctx.expansion.counts,
                   cycles=extra.CYCLE, auxiliary_weight=extra.WEIGHT, correction_weight=joint.recovery.WEIGHT,
                   correction="first incompatible online reveal in draw zero of all-failed groups",
                   reward="executed stop success +1, failure -1, group standardized")
        t.write(out / "config.json", cfg)
        t.baseline(ctx)
    with t.k.stage(out, "features"):
        started = time.perf_counter()
        arm = joint.initialize(ctx, novel)
        arms = variants(arm)
        t.check_frozen(ctx)
        initial = ctx.ev.run(arm.module, ctx.maps, 0, out / "untrained")
        changes = t.compare(out / "baseline", out / "untrained")
        ctx.control = max(ctx.control, initial["counts"]["success"])
        t.write(out / "untrained.json", dict(r2r=initial, changes=changes))
        print("Zero-update five plans", initial["counts"], changes, "feature seconds",
              round(time.perf_counter()-started, 2), flush=True)
    fit(ctx, arms)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
