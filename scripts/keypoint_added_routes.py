"""Verified training-only demonstrations added without removing a single human batch."""

from collections import Counter
from heapq import heapify, heappop, heappush
import json
from pathlib import Path
import random
from types import SimpleNamespace

import torch

from cognitive_vln.map_policy.config import read
from cognitive_vln.map_policy.rollout import Start
from keypoint_mixed_data import ExpandedMaps
from keypoint_model import KeypointMaps
from keypoint_plan import departure

CYCLE = {"scale": 2, "srdf": 2, "joined": 1, "gemini": 6, "marky": 6}
HM = {"scale", "srdf", "joined"}
WEIGHT = .30


def shard(lines, source, scene, epoch):
    """Without replacement over each full cycle, independent of the training RNG."""
    period = CYCLE[source]
    cycle, offset = divmod(epoch-1, period)
    random.Random(f"173/{source}/{scene}/{cycle}").shuffle(lines)
    return lines[offset::period]


def divide(groups, batches, epoch):
    """Exactly one single-scene auxiliary minibatch per real update."""
    sizes = [1]*len(groups)
    heap = [(-len(rows), i) for i, (_, _, rows) in enumerate(groups)]
    heapify(heap)
    if not len(groups) <= batches <= sum(-n for n, _ in heap):
        raise ValueError("Cannot split nonempty buildings across this many steps")
    for _ in range(batches-len(groups)):
        _, i = heappop(heap)
        sizes[i] += 1
        heappush(heap, (-len(groups[i][2])/sizes[i], i))
    result = []
    for (source, scene, rows), k in zip(groups, sizes, strict=True):
        rows.sort(key=lambda r: len(r["text"]))
        for i in range(k):
            result.append((source, scene, rows[i*len(rows)//k:(i+1)*len(rows)//k]))
    random.Random(173 + epoch).shuffle(result)
    return result


def collate(rows, lengths, device):
    starts, labels, choices, stops = [], [], [], []
    steps = max(len(r["labels"]) for r in rows)
    width = max(len(c) for r in rows for c in r["choices"])
    goals = max(len(r["sites"]) for r in rows)
    for r, n in zip(rows, lengths, strict=True):
        # departure only reads sequence lengths when include_words=False.
        starts.append(Start(r["id"], r["node"], r["rotation"], torch.empty(n-2, 0)))
        y, sites = r["labels"], r["sites"]
        labels.append(y + [-1]*(steps-len(y)))
        choices.append([c + [-1]*(width-len(c)) for c in r["choices"]]
                       + [[-1]*width]*(steps-len(y)))
        stops.append(sites + [-1]*(goals-len(sites)))
    tensors = [torch.tensor(x, dtype=torch.long).to(device, non_blocking=True)
               for x in (labels, choices, stops)]
    return starts, tensors


class AddedRoutes:
    def __init__(self, folder, parent, maps):
        self.folder, self.maps = folder, maps
        info = read(folder / "pool/verified.json")
        joined = read(folder / "joined/verified.json")
        self.scale = Path(info["scale"])
        if (Path(info["parent"]) != parent or info["scale"] != joined["scale"]
                or info["totals"]["scale"]["kept"] != 48134
                or info["totals"]["scale"]["multi"] != 905):
            raise ValueError("Unexpected training catalog")
        self.counts = {**info["totals"], "joined": joined["totals"]}
        self.files = {}
        self.encoder = None
        self.encoded = {}
        self.extra = SimpleNamespace(allowed=set(maps.allowed), unseen=set(maps.unseen),
                                     memories={}, graphs={}, auxiliary={}, device=maps.device,
                                     model=maps.model, training=False)
        link = {r["scene"] for r in read(self.scale / "data/scale/replay.json")["scenes"]}
        for source in CYCLE:
            root = folder / ("joined" if source == "joined" else "pool/" + source)
            for path in sorted(root.glob("*.jsonl")):
                sc = path.stem
                if (sc not in (link if source in HM else maps.allowed)
                        or sc in maps.unseen or sc[6:] in maps.unseen):
                    raise ValueError("Non-training map or missing semantics")
                self.files[source, sc] = path

    def plan(self, epoch, batches):
        groups, counts = [], Counter()
        for (source, sc), path in self.files.items():
            with path.open() as stream:
                lines = list(stream)
            counts[source] += len(lines)
            rows = [json.loads(x) for x in shard(lines, source, sc, epoch)]
            if any(not r["id"].startswith(f"{source}/{sc}/") for r in rows):
                raise ValueError("Mixed-source training shard")
            if rows:
                groups.append((source, sc, rows))
        if counts != {s: c["kept"] for s, c in self.counts.items()}:
            raise ValueError("Missing demonstrations")
        schedule = divide(groups, batches, epoch)
        if max(len(rows) for _, _, rows in schedule) > 64:
            raise ValueError("Unexpected auxiliary batch size")
        return schedule

    @torch.no_grad()
    def inputs(self, ctx, net, item):
        src, sc, rows = item
        if src in HM and sc not in self.encoded:
            ExpandedMaps.add_building(self.extra, self.scale, sc)
            m = KeypointMaps.forward(self.extra, self.extra.memories[sc])
            self.encoded[sc] = net.encode(m)
        encoded = (self.encoded if src in HM else ctx.encoded)[sc]
        m = encoded.memory
        return encoded, *self.token_inputs(net, m, rows)

    def token_inputs(self, net, m, rows):
        tok, lower = self.encoder
        text = tok([r["text"] for r in rows], padding=True, truncation=False,
                   return_tensors="pt", return_special_tokens_mask=True)
        lengths = text.attention_mask.sum(1)
        cols = torch.arange(text.input_ids.size(1))
        mask = text.attention_mask.bool() & ~text.special_tokens_mask.bool()
        if (lower.training or (lengths <= 2).any() or
                not torch.equal(mask, (cols > 0) & (cols < lengths[:, None]-1))):
            raise ValueError("Incorrect tokenization or unfrozen lower encoder")
        starts, targets = collate(rows, lengths.tolist(), m.xyz.device)
        here, distance, depth, _, keep, rotation = departure(
            m.index, starts, m.xyz.device, net.budget, include_words=False)
        tokens = text.input_ids.to(m.xyz.device, non_blocking=True)
        if not hasattr(net, "lower"):
            tokens = lower(input_ids=tokens, attention_mask=text.attention_mask.to(
                m.xyz.device, non_blocking=True)).last_hidden_state
        return starts, targets, (here, distance, depth, tokens, keep, rotation)

    def live_inputs(self, ctx, net, item):
        """Share only raw scene inputs. Every auxiliary batch trains the current map."""
        src, sc, rows = item
        if ctx.maps.model is not net.map_encoder or ctx.encoded is not None or self.encoded:
            raise RuntimeError("A cached or frozen map cannot supervise the rolling policy")
        if src in HM:
            if sc not in self.extra.memories:
                ExpandedMaps.add_building(self.extra, self.scale, sc)
            self.extra.model = net.map_encoder
            self.extra.prepare_frame = getattr(ctx.maps, "prepare_frame", None)
            m = KeypointMaps.forward(self.extra, self.extra.memories[sc])
        else:
            m = ctx.maps(ctx.maps.memories[sc])
        if not m.local.requires_grad:
            raise RuntimeError("Missing auxiliary map gradients")
        return net.encode(m), *self.token_inputs(net, m, rows)

    def backward(self, ctx, net, item, average, audit):
        src, sc, rows = item
        loader = self.live_inputs if getattr(net, "ordered", False) else self.inputs
        encoded, starts, targets, frozen = loader(ctx, net, item)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = net(encoded, starts, frozen=frozen)
            loss, _, evidence = net.objective(state, *targets, audit=audit)
            # Tiny tail batches must not receive the weight of a full batch.
            weighted = loss * (WEIGHT * len(rows) / average)
        weighted.backward()
        if audit:
            if (evidence["here"] != [state.index.column[r["node"]] for r in rows]
                    or not torch.isfinite(loss)):
                raise ValueError("Incorrect auxiliary departure or loss")
            return dict(source=src, scene=sc, ids=[r["id"] for r in rows], loss=float(loss.detach()),
                        weighted=float(weighted.detach()), targets=evidence["clean"],
                        decision=evidence.get("decision"))
        return None
