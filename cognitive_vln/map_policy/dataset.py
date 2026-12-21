"""Scene-homogeneous segments with a complete physical prefix per instruction."""

import pickle
import random
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn.utils.rnn import pad_sequence

from ..static_map.common import load
from .config import directory, protocol, read
from .memory_adapter import MemoryAdapter


@dataclass
class Segment:
    scene: str
    eid: str
    words: torch.Tensor
    events: list
    samples: list


@dataclass
class Batch:
    scene: str
    inputs: dict
    targets: dict
    records: list

    def to(self, device):
        for group in (self.inputs, self.targets):
            for key, x in group.items():
                group[key] = x.to(device, non_blocking=True)
        return self


class Dataset:
    def __init__(self, c, split, device, small=False):
        out = directory(c)
        if read(out / "ready.json") != protocol(c):
            raise ValueError("Prepare with the current configuration first")
        self.c = c
        self.memories = {}
        self.segments = {}
        self.split = split
        size = c["training"]["segment_steps"]
        for file in sorted(out.glob(split + "-*.pkl")):
            scene = file.stem.split("-")[-1]
            words = load(out / "words" / (file.stem + ".pt"))
            with file.open("rb") as f:
                rows = pickle.load(f)
            if len(rows) != len(words):
                raise ValueError("Stale words")
            segments = []
            seen = set()
            for eid, text, trace in rows:
                original, features = words[eid]
                if text != original:
                    raise ValueError(f"Instruction mismatch {scene}/{eid}")
                xs = trace["samples"]
                if small and (
                    not xs[-1]["label"]["covered"]
                    or id(trace) in seen
                    or len(seen) >= 4
                ):
                    continue
                seen.add(id(trace))
                width = len(xs) if small else size
                for i in range(0, len(xs), width):
                    chunk = xs[i : i + width]
                    events = trace["events"][: chunk[-1]["t"] + 1]
                    segments.append(Segment(scene, eid, features, events, chunk))
            if segments:
                adapter = MemoryAdapter(c, scene)
                ids = adapter.d["node_ids"]
                for segment in segments:
                    for x in segment.samples:
                        if [ids[j] for j in x["rows"]] != x["candidate_ids"]:
                            raise ValueError(f"Stale candidate rows in {scene}")
                self.memories[scene] = adapter.tensors(device)
                self.segments[scene] = segments
                if small:
                    break
        if not self.segments:
            raise ValueError("Empty dataset")

    def batches(self, training=False):
        groups = []
        size = self.c["training"]["segments_per_batch"]
        for scene, segments in self.segments.items():
            rows = segments.copy()
            if training:
                random.shuffle(rows)
            groups.extend(
                (scene, rows[i : i + size]) for i in range(0, len(rows), size)
            )
        if training:
            random.shuffle(groups)
        for scene, segments in groups:
            yield (
                self.memories[scene],
                collate(
                    segments, training and self.c["candidate"]["shuffle_train_order"]
                ),
            )


def collate(segments, shuffle=False):
    scene = segments[0].scene
    if any(s.scene != scene for s in segments):
        raise ValueError("Mixed buildings")
    records = [(s.eid, x) for s in segments for x in s.samples]
    xs = [x for _, x in records]
    n = len(xs)
    k = max(len(x["rows"]) for x in xs)
    t = max(len(s.events) for s in segments)
    r = len(xs[0]["counts"])
    words = pad_sequence([s.words for s in segments], batch_first=True)
    events = np.zeros((len(segments), t, 18), dtype="f")
    anchors = np.full((len(segments), t), -1, dtype="int64")
    for i, s in enumerate(segments):
        e, a = zip(*s.events)
        events[i, : len(e)] = e
        anchors[i, : len(a)] = a
    geometry = np.zeros((n, k, 12), dtype="f")
    valid = np.zeros((n, k), bool)
    positive = np.zeros((n, k + 1), bool)
    regions = np.zeros((n, r), bool)
    next_regions = np.zeros_like(regions)
    for i, x in enumerate(xs):
        m = len(x["rows"])
        perm = np.random.permutation(m) if shuffle else np.arange(m)
        geometry[i, :m] = x["geometry"][perm]
        valid[i, :m] = True
        regions[i, x["rooms"]] = True
        if "label" in x:
            y = x["label"]
            if y["covered"]:
                if y["stop"]:
                    positive[i, -1] = True
                else:
                    mask = np.zeros(m, bool)
                    mask[y["positive"]] = True
                    positive[i, :m] = mask[perm]
                next_regions[i, y["region_target"]] = True
    inputs = dict(
        words=words,
        mask=torch.arange(words.size(1))[None, :]
        < torch.tensor([len(s.words) for s in segments])[:, None],
        episode=torch.tensor([i for i, s in enumerate(segments) for _ in s.samples]),
        step=torch.tensor([x["t"] for x in xs]),
        events=torch.from_numpy(events),
        anchors=torch.from_numpy(anchors),
        position=torch.tensor([x["position"] for x in xs], dtype=torch.float32),
        rotation=torch.from_numpy(
            Rotation.from_quat([x["rotation"] for x in xs]).as_matrix().astype("f")
        ),
        current=torch.from_numpy(regions),
        visits=torch.from_numpy(np.stack([x["counts"] for x in xs])),
        geometry=torch.from_numpy(geometry),
        valid=torch.from_numpy(valid),
    )
    return Batch(
        scene,
        inputs,
        dict(
            positive=torch.from_numpy(positive), region=torch.from_numpy(next_regions)
        ),
        records,
    )
