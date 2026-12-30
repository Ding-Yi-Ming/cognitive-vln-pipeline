"""Extra supervision for the existing full-map read and diffusion policy."""

import copy
import heapq
import json
import random
from collections import Counter
from dataclasses import replace

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from cognitive_vln.map_policy.rollout import Start
from keypoint_plan import departure
from keypoint_world import prepare_scene
from keypoint_yaw import map_view, pose_view

WEIGHT = .12


def restricted_map(base, objects):
    """Only walkable points, optionally with raw object instances. No region features."""
    if base.native is not None or base.local is not None:
        raise ValueError("Mask the raw map before computing any learned features")
    physical = base.rows
    obj = ((base.kind == 1) & base.valid).nonzero().flatten() if objects else physical[:0]
    keep = torch.cat((physical, obj))
    if (base.kind[physical] != 0).any():
        raise ValueError("Unexpected non-geometry route point")
    remap = torch.full_like(base.kind, -1, dtype=torch.long)
    remap[keep] = torch.arange(len(keep), device=keep.device)
    edges = remap[base.links]
    mask = (edges >= 0).all(0)
    edges = edges[:, mask]
    features = base.link_features[mask].clone()
    features[:, 5] = 0  # remove event hints on physical edges
    desc = base.descriptions[keep].clone()
    desc[:len(physical)].zero_()  # geometry text can include semantic roles
    # Only physical paths are shared. The route reader must use the compact
    # instance rows, and the geometry-only run must have no landmark IDs.
    if not hasattr(base.index, "_route_observations"):
        base.index._route_observations = prepare_scene(base)
    paths, ids, center = base.index._route_observations
    index = copy.copy(base.index)
    landmarks = remap[ids.clamp_min(0)].masked_fill(ids < 0, -1)
    if not objects and (landmarks >= 0).any():
        raise ValueError("Object leaked into geometry-only trajectory")
    index._route_observations = paths, landmarks, center if objects else torch.zeros_like(center)
    return replace(
        base, index=index, ids=[base.ids[i] for i in keep.tolist()],
        kind=base.kind[keep], valid=base.valid[keep], xyz=base.xyz[keep],
        rows=remap[physical], descriptions=desc,
        flags=base.flags.new_zeros((len(keep), base.flags.size(1))),
        regions=base.regions[:0], members=base.members.new_zeros((len(keep), 0)),
        passages=base.passages[:, :0], approach=base.approach.new_zeros(len(keep)),
        links=edges, link_features=features, link_counts=torch.bincount(edges[1], minlength=len(keep)),
    )


def branch_loss(logits, target):
    """Reward the actual stop set and prefer it over its paired alternative."""
    # Each adjacent pair has the same start and different, disjoint destinations.
    scores = logits.float()
    valid = target >= 0
    if not len(scores) or len(scores) % 2:
        raise ValueError("Need two commands per spatial contrast")
    def mass(cols, mask):
        return scores.gather(1, cols.clamp_min(0)).masked_fill(~mask, -torch.inf).logsumexp(1)
    hit = mass(target, valid)
    opposite = mass(target.view(-1, 2, target.size(1)).flip(1).reshape_as(target),
                    valid.view(-1, 2, target.size(1)).flip(1).reshape_as(valid))
    nll = scores.logsumexp(1) - hit
    pair = F.softplus(opposite - hit)
    return (nll + pair) * .5, hit - opposite


def pair_capacity(nodes):
    """Limit activations by the full map, even for the paired reduced view."""
    if nodes <= 0:
        raise ValueError("Empty spatial map")
    # Two adjacent chunks fit together on the 58 audited training maps.
    return max(1, 2 * min(40, 60_000 // nodes))


def schedule(buckets, steps, seed):
    """Assign every pair once. No truncation, double sampling or lost last batch."""
    rng = random.Random(seed)
    jobs = []
    for scene, objects, pairs, width in buckets:
        order = list(range(len(pairs)))
        rng.shuffle(order)
        jobs.extend((scene, objects, [pairs[k] for k in order[i:i+width]])
                    for i in range(0, len(order), width))
    rng.shuffle(jobs)
    if steps < 1:
        raise ValueError("Empty human schedule")
    # Put small remainders into the lightest steps, then randomize which
    # navigation batches they accompany. Never split a contrast or drop a tail.
    slots = [[] for _ in range(steps)]
    loads = [(0, i) for i in range(steps)]
    for job in sorted(jobs, key=lambda item: len(item[2]), reverse=True):
        count, i = loads[0]
        slots[i].append(job)
        heapq.heapreplace(loads, (count + len(job[2]), i))
    rng.shuffle(slots)
    return slots


@torch.no_grad()
def encode_prefix(net, tokenizer, texts):
    """Cache only the frozen NeoBERT prefix. Recompute the tail on every batch."""
    if net.lower.training or any(p.requires_grad for p in net.lower.parameters()):
        raise ValueError("Text prefix must be frozen")
    result = {}
    for start in range(0, len(texts), 128):
        part = texts[start:start+128]
        tokens = tokenizer(part, padding=True, return_tensors="pt", return_special_tokens_mask=True)
        attention = tokens.attention_mask
        lengths = attention.sum(1)
        cols = torch.arange(attention.size(1))
        valid = attention.bool() & ~tokens.special_tokens_mask.bool()
        if not torch.equal(valid, (cols > 0) & (cols < lengths[:, None] - 1)):
            raise ValueError("Unexpected token layout")
        x = net.lower(input_ids=tokens.input_ids.cuda(), attention_mask=attention.cuda()).last_hidden_state
        for i, (text, n) in enumerate(zip(part, lengths.tolist(), strict=True)):
            result[text] = x[i, :n].detach().clone()
    return result


class SpatialTraining:
    def __init__(self, file, maps, net, tokenizer):
        manifest = json.loads(file.read_text())
        scenes = manifest["train"]
        if not scenes or set(scenes) - maps.allowed or set(scenes) & maps.unseen:
            raise ValueError("Foreign scene in spatial training")
        self.summary = manifest["summary"]
        self.maps = maps
        self.budget = net.budget
        self.views = {}
        self.buckets = []
        texts = set()
        for scene, rows in scenes.items():
            base = maps.memories[scene]
            for objects in (False, True):
                data = [p for p in rows if ("objects" in p) == objects]
                if not data:
                    continue
                for p in data:
                    if (len(p["texts"]) != 2 or p["texts"][0] == p["texts"][1]
                            or len(p["ends"]) != 2 or len(p["stops"]) != 2
                            or set(p["stops"][0]).intersection(p["stops"][1])
                            or any(u not in stops for u, stops in zip(p["ends"], p["stops"]))
                            or len(p["via"]) > 1):
                        raise ValueError("Invalid pair")
                    texts.update(p["texts"])
                width = pair_capacity(len(base.xyz))
                self.buckets.append((scene, objects, data, width))
        counts = Counter()
        for _, _, pairs, _ in self.buckets:
            counts.update(p["kind"] for p in pairs)
        if dict(counts) != self.summary["all"]["kinds"] or len(texts) != self.summary["all"]["strings"]:
            raise ValueError("Partial spatial dataset")
        self.prefix = encode_prefix(net, tokenizer, sorted(texts))

    @property
    def examples_per_epoch(self):
        return 2 * self.summary["all"]["examples"]

    @property
    def batches_per_epoch(self):
        return 2 * sum((len(pairs) + width - 1) // width
                       for _, _, pairs, width in self.buckets)

    def start(self, steps, seed):
        self.jobs = schedule(self.buckets, steps, seed)
        # Both observations of each physical task contribute equally. Preserve
        # the total weight of auxiliary supervision relative to human examples.
        self.average = self.examples_per_epoch / steps
        self.totals = {}
        self.seen = Counter()
        self.groups = 0

    def batch(self, scene, objects, pairs, turns):
        key = scene, objects
        if key not in self.views:
            self.views[key] = restricted_map(self.maps.memories[scene], objects)
        m = map_view(self.views[key], turns)
        full = map_view(self.maps.memories[scene], turns)
        # Share only the physical inputs, labels and frozen text prefix.
        # Map features, word refinements and all policy activations stay live.
        if m.index.column is not full.index.column or m.index.graph is not full.index.graph:
            raise ValueError("Mismatched physical index for spatial views")
        starts, sequences, sites, via = [], [], [], []
        for pair in pairs:
            for text, stops in zip(pair["texts"], pair["stops"], strict=True):
                prefix = self.prefix[text]
                sequences.append(prefix)
                starts.append(Start(str(len(starts)), pair["start"], pair["rotation"], prefix[1:-1]))
                sites.append(torch.tensor([m.index.column[u] for u in stops]))
                via.append(m.index.column[pair["via"][0]] if pair["via"] else -1)
        here, dist, depth, _, mask, r = departure(m.index, starts, m.xyz.device, self.budget, include_words=False)
        hidden = pad_sequence(sequences, batch_first=True)
        frozen = (here, dist, depth, hidden, mask, pose_view(r, turns))
        targets = pad_sequence(sites, batch_first=True, padding_value=-1).to(m.xyz.device)
        return (m, full), starts, frozen, targets, torch.tensor(via, device=m.xyz.device)

    def backward(self, net, step, turns, audit):
        """Accumulate the extra examples before the original optimizer update."""
        checks = []
        for scene, objects, pairs in self.jobs[step-1]:
            if not net.training or self.maps.model is not net.map_encoder:
                raise RuntimeError("Spatial training needs the live trainable map")
            views, starts, frozen, sites, via = self.batch(scene, objects, pairs, turns)
            if audit and not torch.equal(views[0].xyz[views[0].rows], views[1].xyz[views[1].rows]):
                raise ValueError("Map reduction changed a physical position")
            for full, base in zip((False, True), views, strict=True):
                self.backward_view(net, base, full, starts, frozen, sites, via, pairs,
                                   objects, turns, checks if audit else None)
                self.groups += 1
        return checks

    def backward_view(self, net, base, full, starts, frozen, sites, via, pairs,
                      objects, turns, checks):
        """Release each view's graph after backward, before encoding its counterpart."""
        n = len(starts)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            native, local = net.map_encoder(base)
            enc = net.encode(replace(base, native=native, local=local))
            words = net.tail(frozen[3], frozen[4].sum(1)+2)
            state = net(enc, starts, frozen=frozen, words=words)
            direct, preference = branch_loss(state.destination, sites)
            # No goal ID, pivot ID or path coordinates are fed to the policy.
            # The route length conditions denoising as in human training.
            owners = torch.arange(n, device=via.device)
            counts = 1 + (via >= 0).long()
            width = 2 if any(p["via"] for p in pairs) else 1
            blank = via.new_full((n, width), -1)
            scores = net.navigation(state, blank, counts, owners, keys=state.keys)
            route, route_preference = branch_loss(scores[owners, counts-1], sites)
            pivot = F.cross_entropy(scores[:, 0].float(), via, ignore_index=-1, reduction="none")
            losses = .5 * (direct + (route+pivot) / counts)
            weight = WEIGHT / self.average
            loss = losses.sum() * weight
        if checks is not None:
            # Verify the auxiliary signal independently from the human gradient.
            gradients = torch.autograd.grad(loss, (state.destination, scores, words, local),
                                            retain_graph=True)
            norms = [float(g.float().norm()) for g in gradients]
            if not all(0. < x < float("inf") for x in norms):
                raise ValueError(f"Missing spatial gradient {norms}")
            if full:
                if not base.regions.numel() or not base.members.any():
                    raise ValueError("Expected region context on the full map")
            elif (base.members.numel() or base.regions.numel() or base.passages.numel()
                    or base.flags.any() or base.descriptions[base.rows].any()
                    or (base.kind > int(objects)).any()):
                raise ValueError("Unexpected semantic signal in reduced input")
            checks.append(dict(scene=base.scene, objects=objects, full=full, pairs=len(pairs),
                               regions=len(base.regions), turns=turns,
                               ids=[p["start"] for p in pairs], kinds=[p["kind"] for p in pairs],
                               texts=[p["texts"] for p in pairs], goals=[p["ends"] for p in pairs],
                               pose=frozen[-1].tolist(), here=state.here.tolist(), via=via.tolist(),
                               sites=sites.tolist(), norms=norms, loss=float(loss.detach()),
                               counts=counts.tolist(), nodes=len(base.rows),
                               instances=int((base.kind == 1).sum())))
        loss.backward()
        group = "objects" if objects else "geometry"
        if full:
            group = "full_" + group
        self.seen[group] += n
        with torch.no_grad():
            stats = torch.stack((losses.sum(), direct.sum(), route.sum(), pivot.sum(),
                                 (preference > 0).sum(), (route_preference > 0).sum(),
                                 (preference.reshape(-1, 2) > 0).all(1).sum(),
                                 (route_preference.reshape(-1, 2) > 0).all(1).sum()))
            if group not in self.totals:
                self.totals[group] = torch.zeros_like(stats)
            self.totals[group] += stats

    def finish(self):
        result = {}
        for name in ("geometry", "objects", "full_geometry", "full_objects"):
            n = self.summary[name.removeprefix("full_")]["examples"]
            if self.seen[name] != n or not torch.isfinite(self.totals[name]).all():
                raise ValueError(f"Incomplete or invalid spatial supervision for {name}")
            values = (self.totals[name] / n).tolist()
            result[name] = dict(examples=n, mean_loss=values[0], direct=values[1], route=values[2],
                                pivot=values[3], prefer=values[4], route_prefer=values[5],
                                both_prefer=2*values[6], both_route_prefer=2*values[7])
        if self.seen.total() != self.examples_per_epoch or self.groups != self.batches_per_epoch:
            raise ValueError("Incomplete or duplicated spatial view")
        print("Spatial examples", self.groups, result, flush=True)
        return result
