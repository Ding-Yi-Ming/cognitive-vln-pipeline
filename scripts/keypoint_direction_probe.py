"""Diagnostic only. Model input is a text string, initial pose and the full old map."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import keypoint_module_swap as swap
import numpy as np
import torch
from keypoint_direction_cases import probes
from keypoint_plan import departure

from cognitive_vln.map_policy.rollout import Start


def load(base, checkpoint):
    t = swap.t
    c = t.read(base / "data/config.json")
    t.k.seed_all(t.k.SEED)
    torch.cuda.set_per_process_memory_fraction(0.18)
    net = swap.joint.JointPolicy(c).cuda()
    tokenizer, net.lower, net.tail = t.split_encoder(Path(c["data"]["text_root"]))
    net.map_encoder = swap.FlatGraph(c).cuda()
    net.critic = swap.EndpointCritic(c["model"], t.WIDTHS["endpoint"]).cuda()
    snap = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if snap["tag"] != "joint-01":
        raise ValueError("Use selected group 35 checkpoint")
    net.load_state_dict(snap["weights"], strict=True)
    return c, tokenizer, net.eval().requires_grad_(False)


def text_cache(net, tokenizer, texts):
    tok = tokenizer(
        texts, padding=True, return_tensors="pt", return_special_tokens_mask=True
    )
    ids = tok.input_ids.cuda()
    lengths = tok.attention_mask.sum(1)
    if not torch.equal(
        (tok.attention_mask.bool() & ~tok.special_tokens_mask.bool()).sum(1),
        lengths - 2,
    ):
        raise ValueError("Unexpected tokenizer layout")
    mask = torch.arange(ids.size(1) - 2)[None] < lengths[:, None] - 2
    words = net.instruction_words((None, None, None, ids, mask.cuda(), None))
    return {s: words[i, : int(lengths[i]) - 2].cpu() for i, s in enumerate(texts)}


@torch.no_grad()
def infer(base, checkpoint, source, out, wording=False):
    data = json.loads(source.read_text())
    c, tokenizer, net = load(base, checkpoint)
    commands = sorted(
        {
            t
            for rows in data.values()
            for site in rows
            for _, _, _, _, _, t, _, _ in probes(site, wording)
        }
    )
    embeddings = text_cache(net, tokenizer, commands)
    records = []
    for scene, sites in data.items():
        swap.t.exit_if_paused(out)
        graph = swap.GeometryGraph.load(c, scene)
        m = swap.GraphInputs(c, scene).memory(graph, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            native, local = net.map_encoder(m)
            enc = net.encode(replace(m, native=native, local=local))
        geom = swap.decision_geometry(m.index, m.xyz.device, net.radius)
        starts = []
        for i, site in enumerate(sites):
            for kind, flip, arm, node, rotation, text, _, _ in probes(site, wording):
                uid = f"{scene}:{i}:{kind}:{flip}:{arm}"
                starts.append(Start(uid, node, rotation, embeddings[text]))
        probabilities = []
        for j in range(0, len(starts), 28):
            batch = starts[j : j + 28]
            x = departure(m.index, batch, "cuda", net.budget)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                state = net(enc, batch, frozen=x, words=x[3])
                state.geometry = geom
                probabilities.append(state.destination.float().softmax(1).cpu().numpy())
                for s, r in zip(
                    batch,
                    swap.trial(net, state, geom, batch, [net.critic]),
                    strict=True,
                ):
                    records.append({"id": s.eid, "start": s.node, **r})
        np.savez(
            out / (scene + ".npz"),
            rows=m.index.rows,
            probabilities=np.concatenate(probabilities),
        )
        print(scene, len(starts), len(records), flush=True)
    if len(records) != len({r["id"] for r in records}):
        raise ValueError("Duplicate observation")
    (out / "trials.json").write_text(json.dumps(records, allow_nan=False))
    (out / "wording.json").write_text(json.dumps(wording))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "checkpoint", "source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--wording", action="store_true")
    args = p.parse_args()
    infer(args.base, args.checkpoint, args.source, args.out, args.wording)
