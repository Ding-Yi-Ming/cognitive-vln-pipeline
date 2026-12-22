"""Mix source-homogeneous batches while keeping the same R2R validation and budget."""

import math
import pickle
import random
from collections import Counter

import torch

from .auxiliary import SOURCES
from .config import directory, read
from .dataset import Segment, collate, pair_starts


class TrainingMix:
    def __init__(self, data):
        if data.split != "train":
            raise ValueError("Auxiliary data is training-only")
        self.root = directory(data.c) / "auxiliary"
        self.data = data
        self.settings = data.c["training"]["auxiliary"]
        inputs = read(self.root / "sources.json")
        aligned = read(self.root / "alignment.json")
        frozen = read(directory(data.c) / "words" / "metadata.json")
        words = read(self.root / "words" / "metadata.json")
        if (
            inputs["seed"] != data.c["seed"]
            or inputs["settings"] != self.settings
            or any(words[k] != frozen[k] for k in ("repo", "revision", "weights"))
            or words["count"]
            != sum(inputs["sources"][k]["counts"]["selected"] for k in SOURCES)
        ):
            raise ValueError("Stale auxiliary data or language features")
        self.shards = aligned["shards"]
        self.totals = Counter()
        keys = {(k, s) for k in SOURCES for s in inputs["sources"][k]["scenes"]}
        for item in self.shards:
            src, scene = item["source"], item["scene"]
            keys.remove((src, scene))
            if (
                scene not in data.memories
                or len(item["epochs"]) != len(self.settings["epoch_parts"])
                or sum(e["routes"] for e in item["epochs"]) != item["aligned"]
                or item["aligned"] + sum(item["failures"].values())
                != inputs["sources"][src]["scenes"][scene]
            ):
                raise ValueError("Invalid training shard")
            self.totals[src] += item["aligned"]
        if keys or self.totals != aligned["totals"]:
            raise ValueError("Incomplete auxiliary map alignment")

    def shards_for(self, epoch):
        if not 1 <= epoch <= len(self.settings["epoch_parts"]):
            return
        for item in self.shards:
            counts = item["epochs"][epoch - 1]
            if counts["routes"]:
                yield item["source"], item["scene"], counts

    def batch_count(self, epoch):
        return sum(
            math.ceil(n["routes"] / self.settings["batch_size"])
            for _, _, n in self.shards_for(epoch)
        )

    def read_shard(self, source, scene, epoch, counts):
        path = self.root / f"{source}-{scene}-{epoch}.pkl"
        with path.open("rb") as f:
            rows = pickle.load(f)
        words = torch.load(
            self.root / "words" / f"{source}-{scene}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        segments = []
        memory = self.data.memories[scene]
        graph = self.data.c["model"]
        for eid, text, trace in rows:
            original, features = words[eid]
            samples, events = trace["samples"], trace["events"]
            if (
                not eid.startswith(source + "/")
                or text != original
                or features.size(-1) != graph["text_dim"]
                or samples[0]["t"] != 0
                or not samples[-1]["label"]["stop"]
                or samples[-1]["t"] + 1 != len(events)
            ):
                raise ValueError(f"Inconsistent demonstration {eid}")
            for x in samples:
                if events[x["t"]][1] != x["node"] or not 0 <= x["node"] < len(
                    memory.ids
                ):
                    raise ValueError("Misaligned history")
            segments.append(Segment(scene, eid, features, events, samples))
        if (
            len(rows) != counts["routes"]
            or sum(len(s.samples) for s in segments) != counts["states"]
        ):
            raise ValueError("Inconsistent auxiliary counts")
        return segments

    def batches(self, epoch, corrections):
        # Load only a few buildings at once. Interleave every auxiliary block
        # with the same human demonstrations, retaining full-prefix histories.
        human = iter(self.data.batches(True, corrections))
        shards = list(self.shards_for(epoch))
        size = self.settings["batch_size"]
        human_size = self.data.c["training"]["segments_per_batch"]
        human_left = sum(
            math.ceil(len(v) / human_size) for v in self.data.segments.values()
        )
        aux_left = self.batch_count(epoch)
        random.shuffle(shards)
        seen = set()
        for offset in range(0, len(shards), 8):
            groups = []
            for source, scene, counts in shards[offset : offset + 8]:
                segs = self.read_shard(source, scene, epoch, counts)
                for seg in segs:
                    if seg.eid in seen:
                        raise ValueError(f"Repeated auxiliary episode {seg.eid}")
                    seen.add(seg.eid)
                rows = pair_starts(segs)
                groups.extend(
                    (source, scene, rows[i : i + size])
                    for i in range(0, len(rows), size)
                )
            random.shuffle(groups)
            for source, scene, items in groups:
                while (
                    human_left and random.randrange(human_left + aux_left) < human_left
                ):
                    yield "r2r", *next(human)
                    human_left -= 1
                yield source, self.data.memories[scene], collate(items, shuffle=True)
                aux_left -= 1
            del groups
        for m, b in human:
            yield "r2r", m, b
            human_left -= 1
        if aux_left or human_left:
            raise ValueError("Source sampling count mismatch")
