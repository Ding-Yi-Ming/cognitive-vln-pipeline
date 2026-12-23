"""Matched instruction-to-route probes on frozen maps. No policy changes or rollouts.

Use the same center candidates, poses, four route stages, train roster, seeds,
and optimizer for every readout. All conditions include language and geometry.
Only room and object content varies. Scores measure start-state retrieval.
"""

import argparse
import csv
import math
import random
from pathlib import Path

import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from cognitive_vln.map_policy.config import config, directory, protocol, read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.memory_adapter import MemoryAdapter
from cognitive_vln.map_policy.proposals import path_geometry
from cognitive_vln.map_policy.targets import ReferenceRoute, route_targets
from cognitive_vln.static_map.common import load, save
from cognitive_vln.static_map.data import KINDS

VIEWS = ("geometry", "rooms", "objects", "text", "native", "projected")
SEEDS = (173, 451, 809)
EPOCHS = 12


def evidence(m, weights):
    """An identical set of spatial slots for raw, native and projected evidence."""
    near = m.nearby[m.centers]
    active = near >= 0
    if not (m.kind[near[active]] == KINDS.index("object")).all():
        raise ValueError("Invalid object neighbors")
    room = m.center_regions
    if room.size(1) != len(m.regions):
        raise ValueError("Bad room index")
    available = torch.cat([room.any(-1, keepdim=True), active], 1)
    relative = m.xyz[near.clamp_min(0)] - m.xyz[m.centers, None]
    relative = relative.masked_fill(~active[..., None], 0)

    def slots(rooms, objects):
        features = torch.cat([(room @ rooms)[:, None], objects], 1)
        return F.pad(features, (0, 768 - features.size(-1))).half()

    def project(x, key):
        w, b = weights[key]
        return x @ w + b

    rows = near.clamp_min(0)
    regions, objects = m.local[m.regions], m.local[rows]
    return {
        "text": slots(m.descriptions[m.regions], m.descriptions[rows]),
        "native": slots(regions, objects),
        "projected": slots(
            project(regions, "region_content"), project(objects, "local")
        ),
        "available": available,
        "offsets": F.pad(relative, (0, 0, 1, 0)),
    }


def features(item, view):
    mask = item["available"].clone()
    if view == "geometry":
        mask.zero_()
    elif view == "rooms":
        mask[:, 1:] = False
    elif view == "objects":
        mask[:, 0] = False
    source = view if view in ("native", "projected") else "text"
    return item[source].float().masked_fill(~mask[..., None], 0), mask


def scene_data(c, scene, entries, split, weights):
    memory = MemoryAdapter(c, scene).tensors("cpu")
    graph = GeometryGraph.load(c, scene)
    if memory.ids != graph.ids:
        raise ValueError(scene)
    lookup = {key: j for j, key in enumerate(memory.ids)}
    encoded = load(directory(c) / "words" / f"{split}-{scene}.pt")
    ids, text, starts, routes, headings = [], [], [], [], []
    for e, entry in entries:
        if entry["length_m"] is None:
            continue
        i = e["id"]
        nodes = [lookup[key] for key in entry["node_ids"]]
        phrase, words = encoded[i]
        if phrase != e["text"] or entry["start"] != nodes[0] or entry["scene"] != scene:
            raise ValueError("Mismatched route")
        starts.append(nodes[0])
        headings.append(e["rotation"])
        ids.append(i)
        text.append(words.float())
        offsets = ReferenceRoute(graph, nodes).offsets
        routes.append(route_targets(nodes, offsets)[0])
    start = torch.tensor(starts)
    pose = torch.tensor(Rotation.from_quat(headings).as_matrix(), dtype=torch.float32)
    dist = memory.travel[start].float()
    paths = memory.xyz[memory.paths[start]]
    xyz = path_geometry(paths, memory.xyz[start], pose, dist)
    # Everything below in 'target' is training supervision or offline scoring.
    gold = torch.tensor(routes)
    goal = memory.travel[gold[:, -1]].float()
    err = (paths - memory.xyz[gold][:, None]).norm(dim=-1).mean(-1)
    valid = dist.isfinite()
    if not ((valid & goal.isfinite()).any(-1)).all():
        raise ValueError("Missing center")
    words = pad_sequence(text, batch_first=True)
    return dict(
        ids=ids,
        words=words.half(),
        padding=torch.arange(words.size(1))[None]
        >= torch.tensor([len(v) for v in text])[:, None],
        geometry=xyz.flatten(2),
        valid=valid,
        rotation=pose,
        target=torch.stack([goal, err], -1),
        **evidence(memory, weights),
    )


def prepare(c, out):
    d = directory(c)
    maps = Path(c["data"]["memory_root"]).parent
    split = read(maps / "split_manifest.json")
    align = load(maps.parents[1] / "train_alignment.pt")
    if (
        read(d / "ready.json") != protocol(c)
        or align["source"] != protocol(c)["static_source"]["run_id"]
        or sorted(align["scenes"]) != sorted(split["train"])
        or set(split["train"]) & (set(split["val_unseen"]) | set(split["test"]))
    ):
        raise ValueError("Wrong map source or split")
    jobs = read(d / "jobs.json")
    manifest = {}
    for group, expected in (("train", 10176), ("val_unseen", 1812)):
        roster = read(d / f"{group}-episodes.json")
        supplied = {s for s, v in jobs.items() if v.get(group)}
        if supplied != set(split[group]):
            raise ValueError(group)
        counts = {}
        for s in sorted(supplied):
            rows = [(e, roster[e["id"]]) for e in jobs[s][group]]
            item = scene_data(c, s, rows, group, align["mapping"])
            save(out / f"{s}.pt", item)
            counts[s] = len(item["ids"])
            print(
                group,
                s,
                counts[s],
                "center room coverage",
                item["available"][:, 0].float().mean().item(),
                flush=True,
            )
        if sum(counts.values()) != expected:
            raise ValueError("Unexpected number of aligned tasks")
        manifest[group] = counts
    write(out / "roster.json", manifest)


class Readout(nn.Module):
    """A small common reader. No IDs, goal coordinates or future states as inputs."""

    def __init__(self, width=128):
        super().__init__()
        self.language = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, width))
        self.geometry = nn.Sequential(
            nn.Linear(36, width), nn.GELU(), nn.Linear(width, width)
        )
        self.contents = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, width))
        self.location = nn.Linear(4, width)
        self.room = nn.Parameter(torch.zeros(width))
        self.words = nn.MultiheadAttention(width, 4, batch_first=True)
        self.query = nn.Linear(width, width)
        self.combine = nn.Sequential(
            nn.LayerNorm(5 * width), nn.Linear(5 * width, width), nn.GELU()
        )
        self.context = nn.TransformerEncoderLayer(
            width,
            4,
            2 * width,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, words, padding, geometry, valid, rotation, slots, mask, offsets):
        language = self.language(words)
        geom = self.geometry(geometry)
        query = self.words(
            geom, language, language, key_padding_mask=padding, need_weights=False
        )[0]
        local = torch.einsum("nkd,bdh->bnkh", offsets, rotation)
        length = local.norm(dim=-1, keepdim=True)
        xyz = torch.cat([local / (1 + length), length.log1p()], -1)
        candidates = self.contents(slots).unsqueeze(0) + self.location(xyz)
        candidates[:, :, 0] = candidates[:, :, 0] + self.room
        scores = (self.query(query).unsqueeze(2) * candidates).sum(
            -1
        ).float() / math.sqrt(query.size(-1))
        weights = scores.masked_fill(~mask, -1e9).softmax(-1).masked_fill(~mask, 0)
        evidence = (weights.unsqueeze(-1) * candidates).sum(2)
        x = self.combine(
            torch.cat([query, geom, evidence, query * geom, query * evidence], -1)
        )
        x = self.context(x, src_key_padding_mask=~valid)
        return self.score(x).float().masked_fill(~valid[..., None], -torch.inf)


def objective(logits, target):
    # Supervise both the endpoint and the shape of the route to that endpoint.
    reachable = logits.isfinite()
    mass = (-target / target.new_tensor([1.0, 0.5])).masked_fill(~reachable, -torch.inf)
    logp = logits.log_softmax(1).masked_fill(~reachable, 0)
    return -(mass.softmax(1) * logp).sum(1).mean()


def metrics(prediction, target):
    best = prediction.argmax(1)
    at = target[torch.arange(len(best), device=best.device), best]
    nearby = at[:, 0] < 3
    return torch.stack([nearby, nearby & (at[:, 1] < 1.5)], -1)


def run_epoch(net, scenes, view, optimizer, seed, device):
    training = optimizer is not None
    net.train(training)
    batches = []
    rng = random.Random(seed)
    for s, item in scenes.items():
        idx = list(range(len(item["ids"])))
        if training:
            rng.shuffle(idx)
        for i in range(0, len(idx), 32):
            batches.append((s, idx[i : i + 32]))
    if training:
        rng.shuffle(batches)
    total = torch.zeros(4, device=device)
    with torch.set_grad_enabled(training):
        for s, idx in batches:
            item = scenes[s]
            slots, mask = features(item, view)
            rows = torch.tensor(idx, device=device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = net(
                    item["words"][rows].float(),
                    item["padding"][rows],
                    item["geometry"][rows],
                    item["valid"][rows],
                    item["rotation"][rows],
                    slots,
                    mask,
                    item["offsets"],
                )
            target = item["target"][rows]
            loss = objective(logits, target)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
            with torch.no_grad():
                hits = metrics(logits.sum(-1), target)
                total[:2] += hits.sum(0)
                total[2] += loss.detach() * len(idx)
                total[3] += len(idx)
    hit, both, loss, n = total.tolist()
    if not math.isfinite(loss) or not n:
        raise ValueError("Invalid loss or coverage")
    return [int(n), int(hit), int(both), loss / n]


def fit(out):
    torch.cuda.set_per_process_memory_fraction(0.28)
    datasets = {}
    roster = read(out / "roster.json")
    if set(roster["train"]) & set(roster["val_unseen"]):
        raise ValueError("Overlap")
    for group, n in (("train", 10176), ("val_unseen", 1812)):
        data = {}
        for s, k in roster[group].items():
            item = load(out / f"{s}.pt")
            if k != len(item["ids"]):
                raise ValueError(s)
            data[s] = {
                key: v.cuda() if torch.is_tensor(v) else v for key, v in item.items()
            }
        if sum(len(a["ids"]) for a in data.values()) != n:
            raise ValueError(group)
        datasets[group] = data
    for seed in SEEDS:
        for view in VIEWS:
            path = out / f"{view}-{seed}.csv"
            if path.exists():
                continue
            torch.manual_seed(seed)
            model = Readout().cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
            rows = [
                [
                    "seed",
                    "view",
                    "epoch",
                    "train_n",
                    "train_goal",
                    "train_both",
                    "train_loss",
                    "val_n",
                    "val_goal",
                    "val_both",
                    "val_loss",
                ]
            ]
            for epoch in range(1, EPOCHS + 1):
                train = run_epoch(
                    model, datasets["train"], view, opt, seed + epoch, "cuda"
                )
                valid = run_epoch(
                    model, datasets["val_unseen"], view, None, seed + epoch, "cuda"
                )
                print(seed, view, epoch, train, valid, flush=True)
                rows.append([seed, view, epoch, *train, *valid])
            save(path.with_suffix(".pt"), model.state_dict())
            with path.with_suffix(".tmp").open("w", newline="") as stream:
                csv.writer(stream, lineterminator="\n").writerows(rows)
            path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=("prepare", "train"), required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(config(args.config), args.out)
    else:
        fit(args.out)
