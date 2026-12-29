"""Bidirectional checkpoint interventions on the full diffusion navigator.

No optimizer or training writes. Use identical eval batches and scoring draws.
Only the independent scoring process sees held-out goals.
"""

import argparse
import copy
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
import train_joint_endpoints as joint
from keypoint_model import FlatGraph, GeometryGraph, GraphInputs, KeypointMaps
from keypoint_plan import decision_geometry, destination_choice
from keypoint_ranking import EndpointCritic, propose, winners

from cognitive_vln.map_policy.rollout import Start, ValidationRollout

t = joint.t
PARTS = {
    "map": ("map_encoder",),
    "text": ("lower", "tail"),
    "projection": ("reader.language",),
    "reader": ("reader.rounds", "reader.spatial", "reader.pose", "reader.norm"),
    "goal": ("intent", "condition", "navigation.query", "navigation.key"),
    "count": ("navigation.count", "empty"),
    "decode": (
        "navigation.mix",
        "navigation.mask",
        "navigation.position",
        "navigation.to_end",
    ),
    "critic": ("critic",),
}


def partition(net):
    groups = defaultdict(int)
    for name, p in net.named_parameters():
        keys = [
            k
            for k, parts in PARTS.items()
            if any(name == s or name.startswith(s + ".") for s in parts)
        ]
        if len(keys) != 1:
            raise ValueError(f"Ambiguous parameter {name}")
        groups[keys[0]] += p.numel()
    if groups.keys() != PARTS.keys():
        raise ValueError("Incomplete partition")
    return dict(groups)


def swapped(net, donor, paths):
    # Copy the module tree, sharing immutable tensors. Never assign into a
    # shared submodule or use load_state_dict on either original.
    memo = {id(v): v for v in (*net.parameters(), *net.buffers())}
    memo[id(net.bank)] = net.bank
    alt = copy.deepcopy(net, memo)
    for path in paths:
        parent, _, attr = path.rpartition(".")
        setattr(
            alt.get_submodule(parent), attr, getattr(donor.get_submodule(parent), attr)
        )
    old = dict(net.named_parameters())
    new = dict(donor.named_parameters())
    for k, p in alt.named_parameters():
        ref = new if any(k == x or k.startswith(x + ".") for x in paths) else old
        if p is not ref[k]:
            raise ValueError(f"Swap violated module boundary at {k}")
    return alt


def variants(nets):
    for i, net in enumerate(nets):
        side = ("early", "late")[i]
        yield side, i, i, i, net
        for name, paths in PARTS.items():
            if name == "critic":
                continue  # scored twice on exactly the same five trajectories
            alt = swapped(net, nets[1 - i], paths)
            yield (
                side + "_" + name,
                i,
                i ^ int(name == "map"),
                i ^ int(name == "text"),
                alt,
            )


def probes(info, prepared):
    cache = Path((prepared / "cache.path").read_text().strip())
    wanted = {
        i: (src, sc) for src, items in info["diagnostic"].items() for sc, i in items
    }
    inputs = {}
    for b in t.read(prepared / "plan.json"):
        if not set(b["ids"]).intersection(wanted):
            continue
        batch, *_ = torch.load(
            cache / b["file"], weights_only=True, map_location="cpu", mmap=True
        )
        for x in batch:
            i = x["eid"]
            if i not in wanted:
                continue
            if (
                (b["source"], b["scene"]) != wanted[i]
                or i in inputs
                or x["route"][0] != x["node"]
            ):
                raise ValueError("Mismatched training probe")
            inputs[i] = (
                b["scene"],
                Start(i, x["node"], x["rotation"], x["words"].clone()),
            )
    if len(inputs) != 2048 or wanted.keys() != inputs.keys():
        raise ValueError("Incomplete training probes")
    return inputs


def rosters(c, info, inputs, held):
    if held is not None:
        yield (
            "P",
            {
                sc: [inputs[s.eid][1] for s in batch]
                for sc, batch in held.starts.items()
            },
        )
        yield "W", held.starts
    for name, split in (("R", "val_unseen"), ("S", "val_seen")):
        yield name, ValidationRollout(c, split=split).scenes
    for src, name in (("r2r", "T"), ("rxr", "Y")):
        groups = defaultdict(list)
        for sc, i in info["diagnostic"][src]:
            groups[sc].append(inputs[i][1])
        yield name, groups
    rx = t.k.c8_rxr_validation
    groups = defaultdict(list)
    pool = rx.input_pool(c)
    for sc, items in sorted(t.read(pool / "inputs.json").items()):
        words = t.load(pool / "data" / "words" / f"{rx.SPLIT}-{sc}.pt")
        for row in items:
            key = row["id"]
            text, x = words[key]
            if text != row["text"]:
                raise ValueError("RxR text mismatch")
            groups[sc].append(Start(key, row["node"], row["orientation"], x))
    yield "X", groups


def trial(net, state, geom, part, heads):
    groups = propose(net, state, part, geom, None)
    x = EndpointCritic.inputs(state, groups, geom[1], part)
    base = EndpointCritic.coverage_logits(x[-1]).sigmoid()
    scores = [h(*x).sigmoid() for h in heads] + [base]
    choices = torch.stack([winners(s, groups) for s in scores], -1).tolist()
    best = destination_choice(state.destination, geom[1]).tolist()
    confidence = torch.stack([v.max(1).values for v in scores], -1).tolist()
    for group, idx, pred, conf in zip(groups, choices, best, confidence, strict=True):
        yield {
            "plans": [
                (list(q.points), bool(q.complete), int(q.route[-1])) for q in group
            ],
            "choices": idx,
            "goal": int(state.index.rows[pred]),
            "confidence": conf,
        }


@torch.no_grad()
def infer(out, maps, nets, arms, name, scenes, started):
    heads = [v.critic for v in nets]
    n = 0
    ids = set()
    with gzip.open(out / f"{name}.tmp", "wt", compresslevel=1) as f:
        for scene, starts in scenes.items():
            t.exit_if_paused(out)
            if scene not in (maps.unseen if name in ("R", "X") else maps.allowed):
                raise ValueError("Split leak")
            graph = GeometryGraph.load(maps.config, scene)
            base = GraphInputs(maps.config, scene).memory(graph, maps.device)
            maps.memories = {scene: base}
            enc = []
            for v in nets:
                maps.model = v.map_encoder
                enc.append(v.encode(maps(base)))
            geom = decision_geometry(base.index, base.xyz.device, nets[0].radius)
            batches = [starts[i : i + 32] for i in range(0, len(starts), 32)]
            if name not in ("T", "Y", "P", "W"):
                batches[:1] = [starts[:1], starts[1:32]]
            for batch in batches:
                for s in batch:
                    if s.eid in ids:
                        raise ValueError("Repeated episode")
                    ids.add(s.eid)
                part = [s for s in batch if s.node is not None]
                if not part:
                    continue
                records = [
                    {"scene": scene, "id": s.eid, "start": s.node, "variants": {}}
                    for s in part
                ]
                frozen = nets[0].frozen_inputs(enc[0], part)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    words = [v.instruction_words(frozen) for v in nets]
                    for label, side, m, w, net in arms:
                        state = net(enc[m], part, frozen=frozen, words=words[w])
                        state.geometry = geom
                        for row, r in zip(
                            records, trial(net, state, geom, part, heads), strict=True
                        ):
                            row["variants"][label] = r
                        del state
                for row in records:
                    f.write(
                        json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                    )
                n += len(part)
            if name in ("R", "X") or len(ids) % 100 < 20:
                print(
                    name,
                    scene,
                    n,
                    "attached",
                    len(ids),
                    "total",
                    round(time.monotonic() - started, 1),
                    "s",
                    round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    "GiB",
                    flush=True,
                )
    if (
        len(ids)
        != {"R": 1839, "X": 3669, "S": 778, "T": 1024, "Y": 1024, "P": 512, "W": 512}[
            name
        ]
    ):
        raise ValueError("Wrong split size")
    (out / f"{name}.tmp").replace(out / f"{name}.jsonl.gz")
    print("DONE", name, n, len(ids), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("prepared", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, nargs=2, required=True)
    p.add_argument("--splits", default="RSTYX")
    a = p.parse_args()
    started = time.monotonic()
    c = t.read(a.base / "data/config.json")
    info = t.read(a.base / "english.json")
    t.k.seed_all(t.k.SEED)
    torch.cuda.set_per_process_memory_fraction(0.21)
    maps = KeypointMaps.__new__(KeypointMaps)
    torch.nn.Module.__init__(maps)
    maps.device = torch.device("cuda")
    maps.config = c
    maps.load_split()
    maps.eval()
    model = joint.JointPolicy(c).cuda()
    tokenizer, model.lower, model.tail = t.split_encoder(Path(c["data"]["text_root"]))
    model.lower.requires_grad_(True)
    model.map_encoder = FlatGraph(c).cuda()
    model.critic = EndpointCritic(c["model"], t.WIDTHS["endpoint"]).cuda()
    model.eval()
    inputs = probes(info, a.prepared)
    bank = t.InstructionBank()
    held, wording = (
        t.wording_inputs(c, a.base, inputs)
        if set(a.splits) & {"P", "W"}
        else (None, [])
    )
    for label, rows in t.raw_inputs(c, info, inputs, wording):
        if rows and (not set(a.splits) <= {"P", "W"} or label in ("train", "wording")):
            print(label, bank.fill(a.out, rows, tokenizer, model.lower, model.tail))
    model.requires_grad_(False)
    nets = [model, copy.deepcopy(model)]
    for v, side, epoch in zip(nets, ("early", "late"), a.epochs, strict=True):
        snap = torch.load(
            a.out / f"{side}.pt", weights_only=True, map_location="cpu", mmap=True
        )
        if snap["tag"] != f"joint-{epoch:02d}":
            raise ValueError(snap["tag"])
        v.load_state_dict(snap["weights"], strict=True)
        v.bank = bank
        del snap
    print("partition", partition(model))
    arms = list(variants(nets))
    print("variants", [x[0] for x in arms])
    for name, scenes in rosters(c, info, inputs, held):
        if name in a.splits:
            # The paired controls only test the encoder and the cross-modal reader.
            selected = (
                arms
                if name not in ("P", "W")
                else [
                    arm
                    for arm in arms
                    if arm[0].split("_")[-1] in ("early", "late", "reader", "text")
                ]
            )
            infer(a.out, maps, nets, selected, name, scenes, started)


if __name__ == "__main__":
    main()
