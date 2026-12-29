"""Fixed-geometry diagnostics for the selected diffusion checkpoint. Evaluation only."""

import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path

import keypoint_module_swap as swap
import torch
from keypoint_model import GeometryGraph, GraphInputs

from cognitive_vln.static_map.data import KINDS


def shuffled(memory, selected, seed):
    """Permute names/descriptions within this building only. Preserve all locations."""
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(selected), generator=gen).to(selected.device)
    x = memory.descriptions.clone()
    x[selected] = memory.descriptions[selected[order]]
    return replace(memory, descriptions=x)


def append_context(base, extra):
    """Extra contextual evidence has position and text but cannot create an action."""
    before = set(base.ids)
    obj = KINDS.index("object")
    sel = [
        j
        for j, (k, kind) in enumerate(zip(extra.ids, extra.kind.tolist()))
        if kind == obj and k not in before
    ]
    if not sel or not extra.valid[sel].all():
        raise ValueError("Expected localized landmarks")
    added = [extra.ids[j] for j in sel]
    fields = {}
    for name in ("xyz", "kind", "valid", "descriptions"):
        fields[name] = torch.cat([getattr(base, name), getattr(extra, name)[sel]])
    for name in ("members", "flags", "link_counts", "approach"):
        x = getattr(base, name)
        fields[name] = torch.cat([x, x.new_zeros((len(sel), *x.shape[1:]))])
    return replace(base, ids=base.ids + added, **fields)


def inputs(base, extra):
    yield "original", base
    for name in ("object", "region"):
        rows = (base.kind == KINDS.index(name)).nonzero().flatten()
        yield name, shuffled(base, rows, 173)
    more = append_context(base, extra)
    rows = torch.arange(len(base.ids), len(more.ids), device=base.kind.device)
    yield "added", more
    yield "placebo", shuffled(more, rows, 173)


@torch.no_grad()
def infer(out, net, c, complete, name, scenes, allowed):
    n = 0
    with gzip.open(out / (name + ".jsonl.gz"), "wt", compresslevel=1) as f:
        for scene, starts in scenes.items():
            swap.t.exit_if_paused(out)
            if scene not in allowed:
                raise ValueError("Unexpected building")
            graph = GeometryGraph.load(c, scene)
            memory = GraphInputs(c, scene).memory(graph, "cuda")
            extra = GraphInputs(complete, scene).memory(
                GeometryGraph.load(complete, scene), "cuda"
            )
            views = {}
            for k, m in inputs(memory, extra):
                if m.index is not memory.index or m.rows is not memory.rows:
                    raise ValueError("Changed physical graph")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    native, local = net.map_encoder(m)
                views[k] = net.encode(replace(m, native=native, local=local))
            geom = swap.decision_geometry(memory.index, memory.xyz.device, net.radius)
            batches = [starts[i : i + 32] for i in range(0, len(starts), 32)]
            batches[:1] = [starts[:1], starts[1:32]]
            for batch in batches:
                part = [s for s in batch if s.node is not None]
                if not part:
                    continue
                rows = [
                    {"scene": scene, "id": s.eid, "start": s.node, "variants": {}}
                    for s in part
                ]
                frozen = net.frozen_inputs(views["original"], part)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    words = net.instruction_words(frozen)
                    for label, encoded in views.items():
                        state = net(encoded, part, frozen=frozen, words=words)
                        state.geometry = geom
                        for row, r in zip(
                            rows,
                            swap.trial(net, state, geom, part, [net.critic]),
                            strict=True,
                        ):
                            row["variants"][label] = r
                for row in rows:
                    f.write(
                        json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                    )
                n += len(part)
            print(
                name,
                scene,
                n,
                "extra",
                len(views["added"].memory.ids) - len(memory.ids),
                flush=True,
            )
    if n != {"R": 1827, "X": 3567}[name]:
        raise ValueError("Incomplete inference")


def main():
    p = argparse.ArgumentParser()
    for key in ("base", "complete", "checkpoint", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    t = swap.t
    c = t.read(a.base / "data/config.json")
    complete = t.read(a.complete / "data/config.json")
    info = t.read(a.base / "english.json")
    t.k.seed_all(t.k.SEED)
    torch.cuda.set_per_process_memory_fraction(0.20)
    net = swap.joint.JointPolicy(c).cuda()
    tokenizer, net.lower, net.tail = t.split_encoder(Path(c["data"]["text_root"]))
    net.lower.requires_grad_(True)
    net.map_encoder = swap.FlatGraph(c).cuda()
    net.critic = swap.EndpointCritic(c["model"], t.WIDTHS["endpoint"]).cuda()
    net.eval()
    net.bank = t.InstructionBank()
    for label, rows in t.raw_inputs(c, info, {}, []):
        if rows and label != "val_seen":
            print(
                label,
                net.bank.fill(a.out, rows, tokenizer, net.lower, net.tail),
                flush=True,
            )
    snap = torch.load(a.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if snap["tag"] != "joint-01":
        raise ValueError(snap["tag"])
    net.load_state_dict(snap["weights"], strict=True)
    net.eval().requires_grad_(False)
    info["diagnostic"] = {"r2r": [], "rxr": []}
    for name, scenes in swap.rosters(c, info, {}, None):
        if name in ("R", "X"):
            infer(a.out, net, c, complete, name, scenes, set(info["unseen"]))


if __name__ == "__main__":
    main()
