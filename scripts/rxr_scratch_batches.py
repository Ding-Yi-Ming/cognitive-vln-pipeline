"""Source-pure full passes over executable demonstrations and English paraphrases."""

import math
import random
from collections import defaultdict
from dataclasses import dataclass

import torch
from c8_dual_batches import check_dense_batch, dense_nll, load_scene
from c8_route_supervision import ROUTE_WEIGHT, demo_localization
from rxr_fit_pool import POOL, jobs, read
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

BATCH = 8
MAX_STATES = 256
TEXT_WEIGHT = 0.1
TEMPERATURE = 0.1


@dataclass
class Pool:
    demos: dict
    texts: dict
    routes: dict
    starts: dict


def load_training(folder, manifest):
    from cognitive_vln.map_policy.rollout import Start

    result = {name: Pool({}, {}, defaultdict(list), {}) for name in ("rxr", "r2r")}
    coverage = read(POOL / "coverage.json")
    selected = {k: set(map(tuple, v)) for k, v in manifest["diagnostic"].items()}
    for scene in manifest["train"]:
        segments, live = load_scene(POOL, scene)
        f = folder / "data/words" / f"train-{scene}.pt"
        extra = (
            torch.load(f, map_location="cpu", mmap=True, weights_only=True)
            if f.exists()
            else {}
        )
        for src, e in jobs(scene):
            i = e["id"]
            p = result[src]
            if (
                i in p.texts
                or (i in segments) == (i in extra)
                or (src == "rxr") != i.startswith("rxr/")
                or scene != e["scene"]
            ):
                raise ValueError("Overlapping batches, sources or roles")
            if i in segments:
                seg = segments.pop(i)
                if len(seg.events) != len(seg.samples) or any(
                    r["t"] != j
                    or bool(r["label"]["stop"]) != (j == len(seg.samples) - 1)
                    for j, r in enumerate(seg.samples)
                ):
                    raise ValueError("Incomplete prefix or repeated STOP")
                p.demos[i] = seg
                words = seg.words
                if (scene, i) in selected[src]:
                    if i not in live:
                        raise ValueError(
                            "Training diagnostic requires an executable start"
                        )
                    p.starts.setdefault(scene, []).append(
                        Start(i, seg.samples[0]["start"], e["rotation"], words)
                    )
            else:
                text, words = extra.pop(i)
                if text != e["text"]:
                    raise ValueError("Incorrect supplemental instruction")
            if words.requires_grad or not len(words) or words.size(1) != 768:
                raise ValueError("Incorrect frozen word features")
            p.texts[i] = words
            p.routes[scene, str(e["trajectory"])].append(i)
        if segments or extra:
            raise ValueError("Unmatched inputs")
    for src, p in result.items():
        count = coverage["counts"][src]
        if (
            len(p.texts)
            != sum(
                v["instructions"]
                for k, v in manifest["languages"].items()
                if (k == "r2r-en") == (src == "r2r")
            )
            or len(p.demos) != count["demos"]
            or sum(len(x.samples) for x in p.demos.values()) != count["steps"]
            or sum(map(len, p.starts.values())) != 256
            or any(len(ids) < 2 for ids in p.routes.values())
        ):
            raise ValueError("Incomplete training or diagnostic coverage")
        print("pool", src, len(p.texts), len(p.demos), len(p.routes), count["steps"])
    return result


def schedule(pool, seed):
    """Shuffle building batches globally. Distribute route groups over the same updates."""
    rng = random.Random(seed)
    scenes = defaultdict(list)
    for i, seg in pool.demos.items():
        scenes[seg.scene].append(i)
    batches = []
    for s, ids in sorted(scenes.items()):
        rng.shuffle(ids)
        # Avoid tiny final batches that would overweight a single instruction.
        n = math.ceil(len(ids) / BATCH)
        batches.extend(ids[j::n] for j in range(n))
    rng.shuffle(batches)
    routes = list(pool.routes)
    rng.shuffle(routes)
    n = len(batches)
    if len(routes) < 2 * n:
        raise ValueError("Need multiple route labels per text batch")
    return [
        (ids, [pool.routes[r] for r in routes[j::n]]) for j, ids in enumerate(batches)
    ]


def contrastive(summary, labels):
    """Other English instructions on the same trajectory are the positives."""
    features = F.normalize(summary.float(), dim=-1)
    logits = features @ features.T / TEMPERATURE
    diag = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    same = labels[:, None] == labels[None, :]
    if not (same & ~diag).any(1).all() or not (~same).any(1).all():
        raise ValueError("Missing positive or negative route")
    scores = logits.masked_fill(diag, -torch.inf)
    return (
        scores.logsumexp(1) - scores.masked_fill(~same, -torch.inf).logsumexp(1)
    ).mean()


def chunks(segments):
    rows = []
    size = 0
    for seg in segments:
        if rows and size + len(seg.samples) > MAX_STATES:
            yield rows
            rows = []
            size = 0
        rows.append(seg)
        size += len(seg.samples)
    if rows:
        yield rows


def update(net, maps, pool, batch, opt, check):
    from cognitive_vln.map_policy.dataset import collate

    ids, groups = batch
    segments = [pool.demos[i] for i in ids]
    scene = segments[0].scene
    if any(seg.scene != scene for seg in segments) or scene not in maps.allowed:
        raise ValueError("Invalid training building")
    base = maps.memories[scene]
    device = base.xyz.device
    opt.zero_grad(set_to_none=True)
    stats = torch.zeros(4, device=device)
    # Do not retain a graph across long sequences or reuse map outputs after updates.
    for items in chunks(segments):
        b = collate(items, shuffle=True)
        if check:
            check_dense_batch(b, items)
        b = b.to(device)
        m = maps(base)
        if not m.local.requires_grad or not m.topology.requires_grad:
            raise ValueError("Missing gradients for map readout")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(m, b.inputs)
        nll = dense_nll(y, b)
        route, missing = demo_localization(
            y.diagnostics["route_logits"],
            m.travel,
            items,
            b.inputs["episode"],
            net.success_radius,
        )
        ((nll + ROUTE_WEIGHT * route).sum() / len(ids)).backward()
        stats[:3] += torch.stack(
            [nll.detach().sum(), route.detach().sum(), missing.sum()]
        ) / len(ids)
        del y, m, b
    rows = [(k, pool.texts[i]) for k, g in enumerate(groups) for i in g]
    labels = torch.tensor([k for k, _ in rows], device=device)
    tokens = pad_sequence([t for _, t in rows], batch_first=True).to(device)
    mask = (
        torch.arange(tokens.size(1), device=device)[None, :]
        < torch.tensor([len(t) for _, t in rows], device=device)[:, None]
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, summary = net.reader.language(tokens, mask)
    alignment = contrastive(summary, labels)
    (TEXT_WEIGHT * alignment).backward()
    stats[3] = alignment.detach()
    norms = [
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        for m in (net, maps)
    ]
    result = dict(
        zip(
            ("action", "route", "missing_stages", "text", "policy_norm", "map_norm"),
            torch.cat([stats, torch.stack(norms)]).tolist(),
            strict=True,
        )
    )
    if check:
        groups = {**net.groups(), "map_encoder": (maps,)}
        before = {}
        for name, layers in groups.items():
            grad = [
                p for layer in layers for p in layer.parameters() if p.grad is not None
            ]
            if not grad or not any(p.grad.abs().max().item() > 0 for p in grad):
                raise ValueError("No gradient in " + name)
            before[name] = [(p, p.detach().clone()) for p in grad]
    opt.step()
    if check:
        for name, params in before.items():
            if not torch.stack(
                [p.isfinite().all() for p, _ in params]
            ).all() or not any(not torch.equal(p, v) for p, v in params):
                raise ValueError("Missing or invalid update in " + name)
        result.update(scene=scene, ids=ids, changed=list(before))
    return result
