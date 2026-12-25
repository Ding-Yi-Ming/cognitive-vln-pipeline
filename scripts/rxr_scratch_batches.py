"""Source-pure full passes over executable demonstrations and English paraphrases."""

import math
import random
from collections import defaultdict
from dataclasses import dataclass

import torch
from c8_dual_batches import load_scene
from keypoint_supervision import (
    COUNT_WEIGHT,
    FUTURE_WEIGHT,
    decisions,
    inputs,
    loss,
    prepare,
    targets,
)
from rxr_fit_pool import POOL, jobs, read
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

GOAL_WEIGHT = 0.25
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


def load_training(folder, manifest, c):
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph
    from cognitive_vln.map_policy.rollout import Start

    result = {name: Pool({}, {}, defaultdict(list), {}) for name in ("rxr", "r2r")}
    coverage = read(POOL / "coverage.json")
    selected = {k: set(map(tuple, v)) for k, v in manifest["diagnostic"].items()}
    raw_counts = defaultdict(int)
    for number, scene in enumerate(manifest["train"], 1):
        graph = GeometryGraph.load(c, scene)
        cache = {}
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
                raw_counts[src] += len(seg.samples)
                p.demos[i] = prepare(seg, graph, cache)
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
        if number == 1 or number % 10 == 0:
            print(
                "verified keypoint labels",
                number,
                "/",
                len(manifest["train"]),
                flush=True,
            )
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
            or raw_counts[src] != count["steps"]
            or sum(map(len, p.starts.values())) != 256
            or any(len(ids) < 2 for ids in p.routes.values())
        ):
            raise ValueError("Incomplete training or diagnostic coverage")
        print(
            "pool",
            src,
            len(p.texts),
            len(p.demos),
            len(p.routes),
            "arrivals",
            sum(len(d.samples) for d in p.demos.values()),
            "decisions",
            sum(1 + d.cost[0] for d in p.demos.values()),
        )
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
    ids, groups = batch
    scene = pool.demos[ids[0]].scene
    if any(pool.demos[i].scene != scene for i in ids) or scene not in maps.allowed:
        raise ValueError("Invalid training building")
    base = maps.memories[scene]
    graph = None
    if check:
        from cognitive_vln.map_policy.geometry_graph import GeometryGraph

        graph = GeometryGraph.load(maps.config, scene)
    segments = [decisions(pool.demos[i], graph) for i in ids]
    device = base.xyz.device
    opt.zero_grad(set_to_none=True)
    stats = torch.zeros(10, device=device)
    for items in chunks(segments):
        x = inputs(items, base)
        t = targets(items, base)
        m = maps(base)
        if not m.local.requires_grad or not m.topology.requires_grad:
            raise ValueError("Missing gradients for map readout")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(net.encode(m), x)
            nll, route, future, count = loss(y, x, t)
        total = (
            nll + GOAL_WEIGHT * route + FUTURE_WEIGHT * future + COUNT_WEIGHT * count
        )
        (total.sum() / len(ids)).backward()
        with torch.no_grad():
            stats[:4] += torch.stack(
                [v.sum() for v in (nll, route, future, count)]
            ) / len(ids)
            length = t["length"]
            now = t["horizon"] == 0
            best = y.points[:, 0].argmax(1)
            hits = (best[t["origin"][now], None] == t["legal"][now]).any(1)
            stats[4] += hits.sum()
            stats[5] += (length > 0).sum()
            stats[6] += len(length)
            stats[7] += (y.length.argmax(1) + 1 == length).sum()
            stats[8] += len(t["origin"])
        if check:
            expected = [
                len(s.samples) - 1 - j for s in items for j in range(len(s.samples))
            ]
            if (
                y.current.tolist()
                != [row["node"] for item in items for row in item.samples]
                or length.tolist() != expected
                or not torch.isfinite(total).all()
                or not torch.equal(y.goal.isfinite(), x["accessible"])
                or not torch.equal(
                    y.points[:, 0].isfinite(),
                    x["accessible"] & (base.rows[None] != y.current[:, None]),
                )
                or not torch.equal(
                    y.points[:, 1:].isfinite(),
                    x["accessible"][:, None].expand_as(y.points[:, 1:]),
                )
                or base.rows[t["goal"]].tolist()
                != [s.samples[-1]["node"] for s in items for _ in s.samples]
                or len(t["origin"]) != sum(expected)
            ):
                raise ValueError("Invalid keypoint sequence, history, point or STOP")
        del y, m, x, t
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
    stats[9] = alignment.detach()
    norms = [
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        for m in (net, maps)
    ]
    result = dict(
        zip(
            (
                "action",
                "route",
                "future",
                "count",
                "point_hits",
                "go_labels",
                "decisions",
                "length_hits",
                "forecast_labels",
                "text",
                "policy_norm",
                "map_norm",
            ),
            torch.cat([stats, torch.stack(norms)]).tolist(),
            strict=True,
        )
    )
    if check:
        groups = {
            **net.groups(),
            "map_encoder": (maps.model,),
            "projection": (maps.projection,),
        }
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
        result.update(
            scene=scene,
            ids=ids,
            changed=list(before),
            sampled_steps=[[x["t"] for x in s.samples] for s in segments],
        )
    return result
