"""Scene-homogeneous segments with a complete high-level prefix per instruction."""

import pickle
import random
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn.utils.rnn import pad_sequence

from ..static_map.common import load
from .candidates import CANDIDATE_DIM, EVENT_DIM
from .config import SPLITS, directory, protocol, read
from .geometry_graph import GeometryGraph
from .memory_adapter import MemoryAdapter
from .route_supervision import annotate_traces
from .teacher import command_ids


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
                if key != "lengths":  # pack_padded_sequence requires CPU lengths
                    group[key] = x.to(device, non_blocking=True)
        return self


def pair_starts(segments):
    """Keep different routes from one pose together, without repeating any segment."""
    buckets = defaultdict(list)
    blocks = []
    for seg in segments:
        x = seg.samples[0]
        if x["t"]:
            blocks.append([seg])
        else:
            buckets[x["start"], tuple(x["initial_rotation"])].append(seg)
    for starts in buckets.values():
        random.shuffle(starts)
        while starts:
            a = starts.pop()
            block = [a]
            x = a.samples[0]
            targets = {x["rows"][i] for i in x["label"]["positive"]}
            for j, b in enumerate(starts):
                y = b.samples[0]
                if (
                    targets
                    and y["label"]["positive"]
                    and x["label"]["route"][-1] != y["label"]["route"][-1]
                    and targets.isdisjoint(y["rows"][i] for i in y["label"]["positive"])
                ):
                    block.append(starts.pop(j))
                    break
            blocks.append(block)
    random.shuffle(blocks)
    return [seg for block in blocks for seg in block]


def supervise_trace(trace, hits):
    """Certify arrival from the terminal portion of each training demonstration."""
    terminal = frozenset(
        row["node"] for row in trace["samples"] if row["label"]["stop"]
    )
    for row in trace["samples"]:
        t = row["t"]
        label = row["label"]
        if label["stop"] and row["node"] not in hits:
            raise ValueError("STOP target outside training success region")
        arrivals = label.get("destinations")
        label.update(
            repeat_stop=t > trace["first_stop"],
            terminal=(
                terminal
                if arrivals is None
                else frozenset(
                    n for n, j in arrivals.items() if j >= trace["first_stop"]
                )
            ),
            hits=hits,
        )


class Dataset:
    def __init__(self, c, split, device, small=False):
        out = directory(c)
        if read(out / "ready.json") != protocol(c):
            raise ValueError("Prepare with the current configuration first")
        self.c = c
        self.memories = {}
        self.segments = {}
        self.split = split
        self.episodes = self.aligned = 0
        if split not in SPLITS:
            raise ValueError(f"Unknown instruction split: {split}")
        self.held = (
            read(out / "train-instruction-review.json") if split == "train" else {}
        )
        skipped = set()
        size = c["training"]["segment_steps"]
        for file in sorted(out.glob(split + "-*.pkl")):
            scene = file.stem.split("-")[-1]
            words = load(out / "words" / (file.stem + ".pt"))
            with file.open("rb") as f:
                rows = pickle.load(f)
            if len(rows) != len(words):
                raise ValueError("Stale words")
            if split == "train":
                outcomes = read(out / "outcomes" / (scene + ".json"))
                if outcomes.keys() != words.keys():
                    raise ValueError("Stale training outcome table")
            segments = []
            seen = set()
            traces = []
            for eid, text, trace in rows:
                self.episodes += 1
                original, features = words[eid]
                if text != original:
                    raise ValueError(f"Instruction mismatch {scene}/{eid}")
                tokens = command_ids(c, text)
                if len(tokens) != len(features):
                    raise ValueError(f"Command tokenizer mismatch {scene}/{eid}")
                if trace["invalid"]:
                    continue
                if eid in self.held:
                    if scene != self.held[eid]["scene"] or eid in skipped:
                        raise ValueError(f"Stale instruction review for {scene}/{eid}")
                    skipped.add(eid)
                    self.aligned += 1
                    continue
                xs = trace["samples"]
                if split == "train" and "terminal" not in xs[0]["label"]:
                    supervise_trace(trace, frozenset(outcomes[eid]))
                    traces.append(xs)
                if small and (id(trace) in seen or len(seen) >= 4):
                    continue
                seen.add(id(trace))
                self.aligned += 1
                width = len(xs) if small else size
                for i in range(0, len(xs), width):
                    chunk = xs[i : i + width]
                    events = trace["events"][: chunk[-1]["t"] + 1]
                    segments.append(Segment(scene, eid, tokens, events, chunk))
            if segments:
                if traces:
                    annotate_traces(GeometryGraph.load(c, scene), traces)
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
        if not small and skipped != self.held.keys():
            raise ValueError("Instruction review contains unknown training episodes")

    def batches(self, training=False, corrections=None):
        if (training or corrections) and self.split != "train":
            raise ValueError("Cannot train on validation routes")
        groups = []
        size = self.c["training"]["segments_per_batch"]
        for scene, segments in self.segments.items():
            rows = segments.copy()
            if training:
                rows = pair_starts(rows)
            groups.extend(
                (scene, rows[i : i + size]) for i in range(0, len(rows), size)
            )
        if training:
            random.shuffle(groups)
            if corrections:
                # Mix one online history with the demonstrations in a batch.
                queues = {scene: list(items) for scene, items in corrections.items()}
                for items in queues.values():
                    random.shuffle(items)
                for scene, items in groups:
                    if queues.get(scene):
                        items.append(queues[scene].pop())
        for scene, segments in groups:
            yield (
                self.memories[scene],
                collate(
                    segments, training and self.c["candidates"]["shuffle_train_order"]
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
    words = pad_sequence([s.words for s in segments], batch_first=True)
    events = np.zeros((len(segments), t, EVENT_DIM), dtype="f")
    anchors = np.full((len(segments), t), -1, dtype="int64")
    for i, s in enumerate(segments):
        for j, (event, node) in enumerate(s.events):
            events[i, j] = event
            anchors[i, j] = node
    geometry = np.zeros((n, k, CANDIDATE_DIM), dtype="f")
    candidates = np.full((n, k), -1, dtype="int64")
    valid = np.zeros((n, k), bool)
    positive = np.zeros((n, k), bool)
    neutral = np.zeros((n, k), bool)
    optional_stop = np.zeros(n, bool)
    stop = np.zeros(n, bool)
    reliable = np.zeros(n, bool)
    outcomes = np.full((n, k + 1), -1, dtype="f")
    for i, x in enumerate(xs):
        m = len(x["rows"])
        perm = np.random.permutation(m) if shuffle else np.arange(m)
        geometry[i, :m] = x["geometry"][perm]
        candidates[i, :m] = np.asarray(x["rows"], dtype="int64")[perm]
        valid[i, :m] = True
        if "label" in x:
            y = x["label"]
            reliable[i] = True
            stop[i] = y["stop"]
            mask = np.zeros(m, bool)
            mask[y["positive"]] = True
            positive[i, :m] = mask[perm]
            optional_stop[i] = y.get("optional_stop", False)
            if y.get("neutral_moves"):
                neutral[i, :m] = [
                    node in y["neutral_moves"] for node in candidates[i, :m]
                ]
            if "hits" in y:
                # Once STOP is correct there is no demonstrated next action.
                # Only label counterfactual arrivals at a real terminal transition.
                outcomes[i, 0] = y["stop"]
                ids = candidates[i, :m]
                arriving = any(x["rows"][j] in y["terminal"] for j in y["positive"])
                if arriving:
                    for k, node in enumerate(ids):
                        if node not in y["hits"]:
                            outcomes[i, k + 1] = 0
                        elif positive[i, k] and node in y["terminal"]:
                            outcomes[i, k + 1] = 1
    inputs = {
        "words": words,
        "mask": torch.arange(words.size(1))[None, :]
        < torch.tensor([len(s.words) for s in segments])[:, None],
        "episode": torch.tensor([i for i, s in enumerate(segments) for _ in s.samples]),
        "step": torch.tensor([x["t"] for x in xs]),
        "start": torch.tensor([x["start"] for x in xs], dtype=torch.long),
        "initial_rotation": torch.from_numpy(
            Rotation.from_quat([x["initial_rotation"] for x in xs])
            .as_matrix()
            .astype("f")
        ),
        "events": torch.from_numpy(events),
        "lengths": torch.tensor([len(s.events) for s in segments]),
        "anchors": torch.from_numpy(anchors),
        "position": torch.tensor([x["position"] for x in xs], dtype=torch.float32),
        "rotation": torch.from_numpy(
            Rotation.from_quat([x["rotation"] for x in xs]).as_matrix().astype("f")
        ),
        "geometry": torch.from_numpy(geometry),
        "candidates": torch.from_numpy(candidates),
        "valid": torch.from_numpy(valid),
    }
    return Batch(
        scene,
        inputs,
        {
            "outcome": torch.from_numpy(outcomes),
            "positive": torch.from_numpy(positive),
            "neutral": torch.from_numpy(neutral),
            "optional_stop": torch.from_numpy(optional_stop),
            "stop": torch.from_numpy(stop),
            "reliable": torch.from_numpy(reliable),
        },
        records,
    )
