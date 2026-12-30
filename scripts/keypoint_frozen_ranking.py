"""Fit only the route critic on fixed proposal trees. No generator or map is loaded."""

import argparse
import io
import json
import random
import time
from pathlib import Path

import torch
from keypoint_ranking import ranking_loss
from keypoint_verifier import RouteCritic, fit_selection


def distinct_splits(panels):
    """Keep fitting, score calibration, checkpoint selection and reporting separate."""
    scenes, ids = set(), set()
    for name, batches in panels.items():
        current = {b["scene"] for b in batches}
        # R2R numbers episodes independently per official split. The three
        # internal partitions are all from train and share one namespace.
        official = "val_unseen" if name == "unseen" else "train"
        keys = [(official, k) for b in batches for k in b["ids"]]
        if not current or scenes & current or ids.intersection(keys) or len(set(keys)) != len(keys):
            raise ValueError(f"Empty split or repeated scenes/instructions in {name}")
        scenes.update(current)
        ids.update(keys)
        for b in batches:
            hits, keep, raw = b["labels"], b["keep"], b["initial"]
            if (hits.shape != keep.shape or hits.shape != raw.shape or
                    hits.shape != (len(b["ids"]), 5) or keep.dtype != torch.bool or
                    not torch.isfinite(raw).all() or not ((hits == 0) | (hits == 1)).all() or
                    not keep[:, 0].all() or (hits.bool().any(1) != (hits.bool() & keep).any(1)).any()):
                raise ValueError(f"Invalid cached route group in {name}")


def choices(logits, coefficients):
    scale, greedy = coefficients
    scores = logits.float() * scale
    scores[:, 0] += greedy
    return scores.sigmoid().argmax(1)


def outcomes(hits, picked, old, long=None):
    """All executable instances count, including ties and homogeneous groups."""
    n = len(picked)
    here = torch.arange(n)
    correct = hits[here, picked].bool()
    greedy = hits[:, 0].bool()
    prior = hits[here, old].bool()
    can = hits.bool().any(1)
    unique = hits.sum(1) == 1
    result = dict(n=n, first=int(greedy.sum()), covered=int(can.sum()), old=int(prior.sum()),
                  success=int(correct.sum()), changed=int((picked != old).sum()),
                  rescued=int((correct & ~greedy).sum()), lost=int((~correct & greedy).sum()),
                  gained_vs_old=int((correct & ~prior).sum()), lost_vs_old=int((~correct & prior).sum()),
                  only_one=[int((correct & unique).sum()), int(unique.sum())])
    if long is not None:
        result["long"] = [int((correct & long).sum()), int(long.sum())]
    return result


def compress_batch(features, sites):
    """Store static site, local and object features once per physical site.

    Verify the lookup reproduces every original input. Motion, previous
    context and language stay separate even on visits to the same site.
    """
    cols, *other = features
    if len(features) != 13 or cols.ndim != 2:
        raise ValueError("Expected route verifier inputs")
    if not torch.equal(sites, features[5]):
        raise ValueError("Different site tables for a frozen scene")
    other[4] = sites
    unique, lookup = cols.flatten().unique(return_inverse=True)
    first = torch.full_like(unique, cols.numel())
    first.scatter_reduce_(0, lookup, torch.arange(cols.numel(), device=cols.device), "amin")
    lookup = lookup.view_as(cols)
    for i in (6, 8):
        small = features[i].flatten(0, 1).index_select(0, first)
        if not torch.equal(features[i], small[lookup]):
            raise ValueError("Site features differ across observations")
        other[i - 1] = small
    return (cols, *other), lookup


def expand_batch(features, lookup):
    restored = list(features)
    for i in (6, 8):
        restored[i] = features[i][lookup]
    return tuple(restored)


def read_limited(path, out, mib_per_second):
    """Read one frozen batch at a bounded rate, with no burst after idle time."""
    if mib_per_second <= 0:
        raise ValueError("Expected a positive MiB/s limit")
    with path.open("rb") as src, io.BytesIO() as buf:
        while True:
            if (out / "user-paused.json").exists():
                raise RuntimeError("Paused")
            started = time.monotonic()
            chunk = src.read(1 << 20)
            if not chunk:
                break
            buf.write(chunk)
            delay = len(chunk) / (mib_per_second * (1 << 20)) - (time.monotonic() - started)
            if delay > 0:
                time.sleep(delay)
        buf.seek(0)
        return torch.load(buf, map_location="cpu", weights_only=True)


def collect(folder, out, mib_per_second):
    def load(prefix):
        batches = []
        for path in sorted(folder.glob(f"{prefix}-*.pt")):
            if (out / "user-paused.json").exists():
                raise RuntimeError("Paused")
            # Check small labels and split membership before reading activations.
            b = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            del b["features"]
            b["path"] = path
            for key in ("initial", "labels", "keep"):
                b[key] = b[key].clone()
            batches.append(b)
        return batches

    dev = load("dev")
    calibration = set(sorted({b["scene"] for b in dev})[::2])
    panels = dict(train=load("train"), calibration=[b for b in dev if b["scene"] in calibration],
                  select=[b for b in dev if b["scene"] not in calibration], unseen=load("unseen"))
    distinct_splits(panels)
    sites = {}
    for name, batches in panels.items():
        for n, b in enumerate(batches, 1):
            raw = read_limited(b["path"], out, mib_per_second)
            if (raw["ids"] != b["ids"] or raw["scene"] != b["scene"] or
                    any(not torch.equal(raw[k], b[k]) for k in ("initial", "labels", "keep"))):
                raise ValueError("Replay changed after split validation")
            features = tuple(t.to("cuda") for t in raw.pop("features"))
            table = sites.setdefault(b["scene"], features[5])
            b["features"], b["lookup"] = compress_batch(features, table)
            if n % 50 == 0:
                print("cached", name, n, "GiB", round(torch.cuda.memory_allocated()/2**30, 2))
    return panels


def run(cache, out, epochs, lr, seed, read_mib_s):
    if epochs < 1 or lr <= 0:
        raise ValueError("Expected positive epochs and learning rate")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "user-paused.json").exists():
        raise RuntimeError("Paused")
    log = out / "metrics.jsonl"
    if log.exists():
        raise FileExistsError(log)
    torch.cuda.set_per_process_memory_fraction(.27)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    start = time.perf_counter()
    state = read_limited(cache / "critic.pt", out, read_mib_s)
    panels = collect(cache / "frozen", out, read_mib_s)
    critic = RouteCritic(state["config"], state["width"]).cuda()
    critic.load_state_dict(state["weights"], strict=True)
    active = sum(p.numel() for p in critic.parameters() if p.requires_grad)
    print("only critic", active, "lr", lr, "seed", seed, "epochs", epochs)
    fixed, labels, keep, baseline = {}, {}, {}, {}
    for name, batches in panels.items():
        labels[name], keep[name], fixed[name] = (
            torch.cat([b[k] for b in batches]) for k in ("labels", "keep", "initial"))
        baseline[name] = choices(fixed[name], (1., 0.))
        hit = labels[name].bool()
        mixed = (keep[name] & hit).any(1) & (keep[name] & ~hit).any(1)
        print(name, "scenes", len({b["scene"] for b in batches}), "mixed", int(mixed.sum()),
              outcomes(hit, baseline[name], baseline[name]))
    long = torch.tensor([v for b in panels["unseen"] for v in b["long"]], dtype=torch.bool)

    def call(b):
        if (out / "user-paused.json").exists():
            raise RuntimeError("Paused")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return critic(*expand_batch(b["features"], b["lookup"])).float()

    @torch.no_grad()
    def predict(name):
        critic.eval()
        values = torch.cat([call(b).cpu() for b in panels[name]])
        if not values.isfinite().all():
            raise ValueError("Non-finite critic output")
        return values

    def evaluate(method, epoch, loss=None):
        # Make checkpoint and calibration decisions before scoring unseen episodes.
        scores = {k: predict(k) for k in ("train", "calibration", "select")}
        beta, report = fit_selection(scores["calibration"], labels["calibration"], keep["calibration"])
        selected = choices(scores["select"], beta)
        hits = int(labels["select"].gather(1, selected[:, None]).sum())
        if hits > best[0]:
            best[:] = [hits, method, epoch]
            torch.save(dict(critic=critic.state_dict(), selection_weights=beta, epoch=epoch,
                            method=method, seed=seed, lr=lr, select=hits), out / "selected.pt")
        scores["unseen"] = predict("unseen")
        if epoch == 0:
            for name, logits in scores.items():
                if not torch.equal(choices(logits, (1., 0.)), baseline[name]):
                    raise ValueError(f"Replay disagrees with original choices on {name}")
        result = dict(method=method, epoch=epoch, calibration=report, loss=loss, selected=best.copy(),
                      seconds=round(time.perf_counter() - start, 2))
        for name in ("train", "select", "unseen"):
            for tag, coeff in (("raw", (1., 0.)), ("calibrated", beta)):
                idx = choices(scores[name], coeff)
                result[f"{name}_{tag}"] = outcomes(labels[name], idx, baseline[name],
                                                    long if name == "unseen" else None)
        torch.save(dict(logits=scores["unseen"], beta=beta,
                        ids=[k for b in panels["unseen"] for k in b["ids"]]),
                   out / f"{method}-{epoch}.pt")
        with log.open("a") as f:
            f.write(json.dumps(result, allow_nan=False) + "\n")
        print(method, epoch, "loss", loss, "train,dev,unseen (raw/calibrated)", [
            (result[f"{k}_raw"]["success"], result[f"{k}_calibrated"]["success"])
            for k in ("train", "select", "unseen")], "selected", best, "elapsed", result["seconds"])

    best = [-1, None, None]
    evaluate("original", 0)
    for mode in ("listwise", "pairwise"):
        torch.manual_seed(seed)
        rng = random.Random(seed)
        critic.load_state_dict(state["weights"], strict=True)
        optimizer = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=.01)
        order = list(panels["train"])
        for epoch in range(1, epochs + 1):
            rng.shuffle(order)
            critic.train()
            losses = []
            for b in order:
                optimizer.zero_grad(set_to_none=True)
                logits = call(b)
                loss = ranking_loss(logits, b["labels"].cuda(), b["keep"].cuda(), listwise=mode == "listwise")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
                if not losses and epoch == 1:
                    if norm.item() <= 0 or not all(p.grad is not None for p in critic.parameters() if p.requires_grad):
                        raise ValueError("Missing critic gradient")
                    print("audit", mode, b["scene"], b["source"], b["ids"][0], "gradient", norm.item())
                optimizer.step()
                losses.append(loss.detach())
            if epoch == 1 and all(torch.equal(x.cpu(), state["weights"][k])
                                  for k, x in critic.state_dict().items()):
                raise ValueError("No critic parameter changed")
            evaluate(mode, epoch, float(torch.stack(losses).mean()))
    print("complete", best, "peak GiB", torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=4606)
    parser.add_argument("--read-mib-s", type=int, default=32)
    run(**vars(parser.parse_args()))
