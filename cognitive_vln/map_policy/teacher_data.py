"""Mixed training with disjoint, preverified shards of navigation demonstrations."""

import math
import pickle
import random

from .config import directory, read
from .dataset import Segment, collate, supervise_trace
from .geometry_graph import GeometryGraph
from .route_supervision import annotate_traces
from .teacher import command_ids


def demonstration_segments(c, scene, records, ids, source="rxr"):
    """Use the same full-prefix, outcome and alternative-action rules as R2R."""
    if source not in ("rxr", "scale"):
        raise ValueError("Unknown navigation data")
    prefix = f"scale/{scene}/" if source == "scale" else "rxr/"
    traces = []
    size = c["training"]["segment_steps"]
    tokens = []
    for key, text, trace, hits in records:
        if (
            not key.startswith(prefix)
            or trace["invalid"]
            or not hits
            or trace["samples"][0]["t"] != 0
            or not trace["samples"][-1]["label"]["stop"]
        ):
            raise ValueError(f"Unusable {source} example")
        for row in trace["samples"]:
            if (
                trace["events"][row["t"]][1] != row["node"]
                or [ids[j] for j in row["rows"]] != row["candidate_ids"]
            ):
                raise ValueError(f"Wrong scene or candidate order in {source} replay")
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
    def __init__(self, data, maps=None):
        if data.split != "train":
            raise ValueError("Auxiliary routes are training-only")
        self.maps = maps
        self.source = "scale" if maps is not None else "rxr"
        self.data = data
        self.root = directory(data.c) / self.source
        self.meta = read(self.root / "verified.json")
        self.settings = data.c["training"]
        self.size = self.settings[self.source + "_batch_size"]
        self.start = 1 if maps is not None else self.settings["rxr_start"]
        allowed = maps.scale if maps is not None else data.memories.keys()
        if (
            self.meta["seed"] != data.c["seed"]
            or self.meta["parts"] != self.settings[self.source + "_parts"]
            or self.meta["segment_steps"] != self.settings["segment_steps"]
            or not self.meta["routes"]
            or not set(self.meta["scenes"]) <= allowed
            or any(
                len(parts) != self.meta["parts"]
                for parts in self.meta["scenes"].values()
            )
        ):
            raise ValueError("Invalid teacher training manifest")
        keys = [
            key
            for parts in self.meta["scenes"].values()
            for part in parts
            for key in part["ids"]
        ]
        if len(keys) != len(set(keys)) or len(keys) != self.meta["routes"]:
            raise ValueError("Repeated or missing demonstrations")

    def groups(self, epoch):
        index = epoch - self.start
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
            if self.maps is not None:
                memory = self.maps.load_scale(scene)
                with (self.root / scene / f"part-{epoch - self.start}.pkl").open(
                    "rb"
                ) as f:
                    records = pickle.load(f)
                if [r[0] for r in records] != g["ids"]:
                    raise ValueError("Wrong ScaleVLN shard")
            else:
                memory = self.data.memories[scene]
                with (self.root / f"{scene}.pkl").open("rb") as f:
                    lookup = {row[0]: row for row in pickle.load(f)}
                records = [lookup[k] for k in g["ids"]]
            rows = demonstration_segments(
                self.data.c, scene, records, memory.ids, self.source
            )
            if (
                len(rows) != g["segments"]
                or sum(len(s.samples) for s in rows) != g["states"]
            ):
                raise ValueError("Changed navigation supervision")
            rng.shuffle(rows)
            for i in range(0, len(rows), self.size):
                yield memory, collate(rows[i : i + self.size], shuffle=True)

    def mix(self, epoch, base_batches, corrections, scale=None):
        streams = {"r2r": iter(self.data.batches(True, corrections))}
        streams[self.source] = iter(self.batches(epoch))
        extra = self.batch_count(epoch)
        schedule = random.Random(self.meta["seed"] - epoch)
        if scale is None:
            # Match the original T1 batch order, including random RxR slots.
            order = ["r2r"] * (base_batches + extra)
            for index in schedule.sample(range(len(order)), extra):
                order[index] = self.source
        else:
            streams[scale.source] = iter(scale.batches(epoch))
            order = (
                ["r2r"] * base_batches
                + [self.source] * extra
                + [scale.source] * scale.batch_count(epoch)
            )
            schedule.shuffle(order)
        for source in order:
            yield source, *next(streams[source])
        if any(next(stream, None) is not None for stream in streams.values()):
            raise ValueError("Unconsumed training batches")


def check_scale_scenes(scenes, split):
    import re

    excluded = {s for group in split.values() for s in group}
    if (
        not scenes
        or any(
            not re.fullmatch(r"[0-9]{5}-[a-zA-Z0-9]+", s)
            or s in excluded
            or s[6:] in excluded
            or int(s[:5]) >= 800
            for s in scenes
        )
        or len({s[6:] for s in scenes}) != len(scenes)
    ):
        raise ValueError("Expected unique, disjoint HM3DSem training buildings")
