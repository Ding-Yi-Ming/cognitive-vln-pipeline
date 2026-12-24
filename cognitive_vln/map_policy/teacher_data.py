"""One pass through verified RxR episodes between R2R-only training epochs."""

import math
import pickle
import random

from .config import directory, read
from .dataset import Segment, collate, supervise_trace
from .geometry_graph import GeometryGraph
from .route_supervision import annotate_traces
from .teacher import command_ids


def rxr_segments(c, scene, records, ids):
    """Use the same full-prefix, outcome and alternative-action rules as R2R."""
    traces = []
    size = c["training"]["segment_steps"]
    tokens = []
    for key, text, trace, hits in records:
        if (
            not key.startswith("rxr/")
            or trace["invalid"]
            or not hits
            or trace["samples"][0]["t"] != 0
            or not trace["samples"][-1]["label"]["stop"]
        ):
            raise ValueError("Unusable RxR example")
        for row in trace["samples"]:
            if (
                trace["events"][row["t"]][1] != row["node"]
                or [ids[j] for j in row["rows"]] != row["candidate_ids"]
            ):
                raise ValueError("Wrong scene or candidate order in RxR replay")
        supervise_trace(trace, hits)
        traces.append(trace["samples"])
        tokens.append(command_ids(c, text))
    annotate_traces(GeometryGraph.load(c, scene), traces)
    result = []
    for (key, _, trace, _), words in zip(records, tokens, strict=True):
        samples = trace["samples"]
        for i in range(0, len(samples), size):
            part = samples[i : i + size]
            result.append(
                Segment(scene, key, words, trace["events"][: part[-1]["t"] + 1], part)
            )
    return result


class ReviewedRoutes:
    def __init__(self, data):
        if data.split != "train":
            raise ValueError("RxR is training-only")
        self.data = data
        self.root = directory(data.c) / "rxr"
        self.meta = read(self.root / "verified.json")
        self.settings = data.c["training"]
        self.size = self.settings["rxr_batch_size"]
        if (
            self.meta["seed"] != data.c["seed"]
            or self.meta["parts"] != self.settings["rxr_parts"]
            or self.meta["segment_steps"] != self.settings["segment_steps"]
            or not self.meta["routes"]
            or not set(self.meta["scenes"]) <= data.memories.keys()
        ):
            raise ValueError("Invalid teacher training manifest")
        keys = [
            key
            for parts in self.meta["scenes"].values()
            for part in parts
            for key in part["ids"]
        ]
        if len(keys) != len(set(keys)) or len(keys) != self.meta["routes"]:
            raise ValueError("Repeated or missing RxR demonstrations")

    def groups(self, epoch):
        index = epoch - self.settings["rxr_start"]
        if not 0 <= index < self.meta["parts"]:
            return {}
        return {
            scene: parts[index]
            for scene, parts in self.meta["scenes"].items()
            if parts[index]["ids"]
        }

    def counts(self, epoch):
        groups = self.groups(epoch)
        return {
            "routes": sum(len(g["ids"]) for g in groups.values()),
            "states": sum(g["states"] for g in groups.values()),
        }

    def batch_count(self, epoch):
        return sum(
            math.ceil(g["segments"] / self.size) for g in self.groups(epoch).values()
        )

    def batches(self, epoch):
        groups = self.groups(epoch)
        scenes = list(groups)
        rng = random.Random(self.meta["seed"] + epoch)
        rng.shuffle(scenes)
        for scene in scenes:
            g = groups[scene]
            with (self.root / f"{scene}.pkl").open("rb") as f:
                all_rows = pickle.load(f)
            lookup = {row[0]: row for row in all_rows}
            memory = self.data.memories[scene]
            rows = rxr_segments(
                self.data.c, scene, [lookup[k] for k in g["ids"]], memory.ids
            )
            if (
                len(rows) != g["segments"]
                or sum(len(s.samples) for s in rows) != g["states"]
            ):
                raise ValueError("Changed RxR supervision")
            rng.shuffle(rows)
            for i in range(0, len(rows), self.size):
                yield memory, collate(rows[i : i + self.size], shuffle=True)

    def mix(self, epoch, base_batches, corrections):
        extra = self.batch_count(epoch)
        schedule = random.Random(self.meta["seed"] - epoch)
        slots = set(schedule.sample(range(base_batches + extra), extra))
        native = iter(self.data.batches(True, corrections))
        supplement = iter(self.batches(epoch))
        for i in range(base_batches + extra):
            if i in slots:
                yield "rxr", *next(supplement)
            else:
                yield "r2r", *next(native)
        if next(native, None) is not None or next(supplement, None) is not None:
            raise ValueError("Unconsumed training batches")
