"""Add independent ScaleVLN location targets without teaching route length.

Use the audited train-only exports. Route and stop annotations never enter
the policy input. Only a map, pose, and instruction are visible at departure.
"""
import heapq
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.rollout import Start
from keypoint_plan import destination_loss
from keypoint_wait import exit_if_paused


SCALE_WEIGHT = .25


def approved_rows(batches):
    """Index an independently saved, audited training roster, ignoring its order."""
    by_scene = defaultdict(set)
    seen = set()
    for step in batches:
        for scene, ids in step:
            for row in ids:
                if type(row) is not int or row < 0 or row in seen:
                    raise ValueError("Invalid or repeated ScaleVLN roster ID")
                seen.add(row)
                by_scene[scene].add(row)
    if not seen:
        raise ValueError("Empty ScaleVLN roster")
    return dict(by_scene)


def verify(record, scene, kind, bits, index, *, approved=None):
    route, points, stops = record["route"], record["points"], record["stops"]
    if approved is None:
        if (bits is None or not bits & 1 or not bits & 16
                or record["tier"] != ("ordered" if bits & 8 else "endpoint_only")
                or bool(bits & 32) != (len(points) > 1)):
            raise ValueError("Unverified ScaleVLN flags")
    elif bits is not None or record["row"] not in approved:
        raise ValueError("Record outside the approved ScaleVLN roster")
    rotation = record["rotation"]
    if (record["scene"] != scene or record["source"] != kind or not record["text"].strip()
            or record["tier"] not in {"ordered", "endpoint_only"}
            or len(rotation) != 4 or not math.isclose(math.hypot(*rotation), 1., abs_tol=1.e-5)
            or len(route) < 2 or not points or points[-1] != route[-1]
            or any(u not in index.column for u in route)
            or len(set(stops)) != len(stops) or route[0] in stops or route[-1] not in stops
            or not all(u in index.column for u in stops)):
        raise ValueError(f"Unverified ScaleVLN location {scene}/{record['row']}")
    replay = [route[0]]
    for u in points:
        replay.extend(index.path(replay[-1], u))
    if route != replay:
        raise ValueError("ScaleVLN path differs from the live directed executor")


def unambiguous(items):
    """Discard contradictory targets for identical inputs. Keep one per input."""
    groups = defaultdict(list)
    for r in items:
        key = (r["route"][0], tuple(r["rotation"]), tuple(re.findall(r"\w+", r["text"].lower())))
        groups[key].append(r)
    for rows in groups.values():
        if len(rows) == 1 or len({r["route"][-1] for r in rows}) == 1:
            yield rows[0]


def schedule(scenes, widths, steps, seed):
    """Assign each extra command exactly once, with bounded memory per scene."""
    if steps < 1 or not scenes:
        raise ValueError("Missing supervised batches or ScaleVLN commands")
    rng = random.Random(seed)
    parts = []
    for sc, rows in sorted(scenes.items()):
        ids = sorted(rows)
        n = math.ceil(len(ids)/widths[sc])
        if n:
            rng.shuffle(ids)
            # Equal-sized slices avoid near-empty tail batches.
            parts.extend((sc, ids[i::n]) for i in range(n))
    rng.shuffle(parts)
    plans = [[] for _ in range(steps)]
    loads = [(0, k) for k in range(steps)]
    for sc, batch in sorted(parts, key=lambda p: -len(p[1])):
        size, k = heapq.heappop(loads)
        plans[k].append((sc, batch))
        heapq.heappush(loads, (size + len(batch), k))
    rng.shuffle(plans)
    return plans


def prepare(base, human, cfg, out, read_map, *, roster=None):
    folder = base / "expanded"
    for name in ("expanded", "candidates", "replay", "confirm"):
        if read(base / name / "done.exit") != 0:
            raise ValueError("Incomplete ScaleVLN audit")
    inventory = read(base / "candidates/inventory.json")
    approved = approved_rows(read(roster)) if roster is not None else None
    c = read(folder / "data/config.json")
    graphs = read(folder / "graphs.json")
    checks = read(folder / "reader.json")
    human_scenes = set(read(human / "graphs.json")["maps"])
    if (Path(c["run"]) != folder.resolve() or c["model"] != cfg["model"]
            or c["data"]["text_root"] != cfg["data"]["text_root"]
            or c["data"]["surface_protocol"] != "scalevln-training-surface-1"
            or c["navigation"]["success_m"] != 3
            or cfg["navigation"]["success_m"] != 3
            or set(graphs["splits"]) != {"train"}
            or set(graphs["splits"]["train"]) != set(graphs["maps"])
            or set(checks) != set(graphs["maps"]) or set(checks) != set(inventory["buildings"])
            or any(sc.split("-", 1)[-1] in human_scenes for sc in checks)):
        raise ValueError("Wrong ScaleVLN split, graph or model configuration")
    scenes, memories, widths, seen = {}, {}, {}, set()
    counts = Counter()
    examples = {}
    for sc, spec in sorted(graphs["maps"].items()):
        exit_if_paused(out)
        source = spec["kind"]
        if (source not in ("manual", "auto") or spec["split"] != "train"
                or spec["scene"] != sc or any(spec[k] != v for k, v in checks[sc].items())):
            raise ValueError(f"Wrong ScaleVLN building {sc}")
        with (base / "candidates" / source / (sc + ".jsonl")).open() as stream:
            rows = list(map(json.loads, stream))
        stats = inventory["buildings"][sc]
        if (Counter(r["tier"] for r in rows) != Counter({
                tier: stats.get(tier, 0) for tier in ("ordered", "endpoint_only")})
                or sum(len(r["points"]) > 1 for r in rows) != stats.get("multi", 0)):
            raise ValueError("Wrong ScaleVLN candidate inventory")
        allowed = None if approved is None else approved.pop(sc, set())
        if allowed is not None and {r["row"] for r in rows} != allowed:
            raise ValueError(f"ScaleVLN roster and approved export differ for {sc}")
        if not rows:
            continue
        _, memory = read_map(c, sc)
        flags = (dict(np.load(base / "replay/ids" / (sc + ".npy"), allow_pickle=False).tolist())
                 if allowed is None else {})
        for r in rows:
            key = r["row"]
            if key in seen:
                raise ValueError("Repeated ScaleVLN training ID")
            seen.add(key)
            verify(r, sc, source, flags.get(key), memory.index, approved=allowed)
        selected = {r["row"]: r for r in unambiguous(rows)}
        if selected:
            scenes[sc], memories[sc] = selected, memory
            widths[sc] = max(1, min(160, 327680 // len(memory.xyz)))
            counts[source + "_buildings"] += 1
            for key, r in selected.items():
                counts[source] += 1
                counts[r["tier"]] += 1
                counts["multi"] += int(len(r["points"]) > 1)
                examples.setdefault((source, r["tier"], len(r["points"]) > 1), r)
    counts["selected"] = sum(map(len, scenes.values()))
    counts["excluded"] = len(seen) - counts["selected"]
    if approved or (roster is not None and counts["excluded"]):
        raise ValueError("ScaleVLN roster coverage changed")
    if not counts["selected"]:
        raise ValueError("No usable ScaleVLN targets")
    write(out / "scale-inventory.json", dict(counts=counts, examples=list(examples.values()),
                                             roster=str(roster) if roster else None))
    print("ScaleVLN verified", counts, flush=True)
    return scenes, memories, widths

def location_loss(scores, goal, alternatives):
    return .5 * (F.cross_entropy(scores, goal, reduction="none") + destination_loss(scores, alternatives))


def accumulate(model, tokenizer, pool, parts, register, encode, *, expected, audit):
    """Accumulate on the same optimizer step as a full human batch.

    The teacher labels never reach the length, denoising or turn losses.
    Use a constant denominator per step to give each additional example
    the same training weight, including those in small buildings.
    """
    scenes, maps, _ = pool
    total = model.condition.weight.new_zeros(())
    evidence = []
    checks = {}
    guards = []
    if audit:
        # Inspect the auxiliary contribution itself, before gradients from
        # either source have been combined or clipped.
        def record(key):
            def trace(grad):
                checks[key] = checks.get(key, 0.) + float(grad.detach().float().norm())
            return trace

        for name, p in dict(map=model.map_encoder.geometry.weight, reader=model.reader.spatial[0].weight,
                            goal=model.navigation.query[-1].weight, language=model.tail.norm.weight,
                            length=model.navigation.count.weight, transition=model.revise.weight).items():
            guards.append(p.register_hook(record(name)))
    try:
        for sc, batch in parts:
            m = maps[sc]
            data = [scenes[sc][i] for i in batch]
            entries = [(f"scale/{i}", r["text"]) for i, r in zip(batch, data, strict=True)]
            register(model, tokenizer, sc, entries)
            starts = [Start(key, r["route"][0], r["rotation"], model.bank.rows[sc, key][0][0])
                      for (key, _), r in zip(entries, data, strict=True)]
            end = torch.tensor([m.index.column[r["route"][-1]] for r in data], device=m.xyz.device)
            sites = pad_sequence([torch.tensor([m.index.column[u] for u in r["stops"]])
                                  for r in data], batch_first=True, padding_value=-1).to(m.xyz.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                state = model(encode(model, m), starts)
                loss = location_loss(state.destination, end, sites)
            if audit:
                if (not torch.isfinite(loss).all() or not (end[:, None] == sites).any(1).all()
                        or state.here.tolist() != [m.index.column[s.node] for s in starts]):
                    raise ValueError("ScaleVLN supervision and actual model input disagree")
                evidence.append(dict(scene=sc, source=data[0]["source"], size=len(batch),
                                     row=batch[0], start=starts[0].node, goal=int(m.index.rows[int(end[0])]),
                                     tier=data[0]["tier"], sites=len(data[0]["stops"]),
                                     loss=float(loss[0].detach())))
            total = total + loss.detach().sum()
            (SCALE_WEIGHT * loss.sum() / expected).backward()
            model.bank.rows.clear()
            del state, loss
    finally:
        for handle in guards:
            handle.remove()
    if audit and parts:
        if (set(checks) != {"map", "reader", "goal", "language"}
                or not all(math.isfinite(x) and x > 0 for x in checks.values())):
            raise ValueError(f"Unexpected ScaleVLN gradient path {checks}")
    return total, dict(examples=evidence, gradients=checks)


class Grounding:
    """Mix one pass of the audited pool into one full human epoch."""

    def __init__(self, base, inputs, cfg, out, read_map, *, roster=None):
        self.pool = prepare(base, inputs, cfg, out, read_map, roster=roster)
        self.size = sum(len(rows) for rows in self.pool[0].values())

    def begin(self, seed, steps, out):
        scenes, _, widths = self.pool
        self.batches = schedule(scenes, widths, steps, seed)
        self.expected = self.size / steps
        self.seen = 0
        self.loss = 0.
        self.seed = seed
        self.audit = set()
        seen = set()
        for step, parts in enumerate(self.batches, 1):
            for sc, batch in parts:
                source = scenes[sc][batch[0]]["source"]
                if source not in seen:
                    self.audit.add(step)
                    seen.add(source)
        write(out, self.batches)
        print("ScaleVLN schedule", self.size, "locations,", sum(map(len, self.batches)),
              "microbatches,", steps, "joint updates", flush=True)

    def backward(self, model, tokenizer, step, register, encode, audit):
        parts = self.batches[step-1]
        # Keep the human training stream and dropout draws reproducible.
        with torch.random.fork_rng(devices=[model.condition.weight.device]):
            torch.cuda.manual_seed(self.seed * 100000 + step)
            loss, proof = accumulate(model, tokenizer, self.pool, parts, register, encode,
                                     expected=self.expected, audit=audit)
        self.seen += sum(len(batch) for _, batch in parts)
        self.loss = self.loss + loss
        return proof

    def stats(self):
        return dict(scale_examples=self.seen, scale_loss=round(float(self.loss)/max(1, self.seen), 5),
                    scale_weight=SCALE_WEIGHT)
