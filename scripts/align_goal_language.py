"""Prepare temporary training-only targets for changing the instruction backbone.

Run in the NeoBERT environment. Each row retains character offsets so two
different tokenizers can share a target without assuming matching token IDs.
"""

import argparse
import random
from pathlib import Path

import torch

from cognitive_vln.map_policy.config import read
from keypoint_language import instruction_prefix
from keypoint_wait import exit_if_paused
from train_goal_route import load_parent


def sample_train(inputs, labels, seed, per_source=2048, holdout=128):
    split = read(inputs / "graphs.json")["splits"]
    if set(split["train"]) & set(split["val_unseen"]):
        raise ValueError("Shared training and evaluation scene")
    ids = {s: [] for s in ("r2r", "rxr")}
    selected = {s: {} for s in ids}
    for batch in read(inputs / "roster.json"):
        if batch["scene"] not in split["train"]:
            raise ValueError("Non-training start")
        ids[batch["source"]].extend((batch["scene"], i) for i in batch["ids"])
    rng = random.Random(seed)
    for source, rows in ids.items():
        if len({i for _, i in rows}) != len(rows):
            raise ValueError("Repeated instruction")
        subset = rng.sample(rows, per_source + holdout)
        selected[source] = {pair: j >= per_source for j, pair in enumerate(subset)}
    results = []
    for scene in sorted(split["train"]):
        for eid, r in read(labels / "labels" / f"{scene}.json").items():
            pool = selected[r["source"]]
            if (scene, eid) in pool:
                results.append((eid, scene, r["source"], r["text"], pool.pop((scene, eid))))
    if any(selected.values()):
        raise ValueError("Missing or misassigned training example")
    return sorted(results, key=lambda row: len(row[3]))


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    for k in ("inputs", "labels", "parent", "source", "output"):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    cfg = read(args.inputs / "data/config.json")
    torch.manual_seed(cfg["seed"])
    rows = sample_train(args.inputs, args.labels, cfg["seed"])
    model, tokenizer = load_parent(cfg, args.parent)
    checkpoint = torch.load(args.source, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(checkpoint["weights"], strict=True)
    model.eval()
    targets = []
    for start in range(0, len(rows), 32):
        exit_if_paused(args.output.parent)
        part = rows[start:start+32]
        x = tokenizer([row[3] for row in part], padding=True, truncation=False,
                      return_offsets_mapping=True, return_tensors="pt")
        ids = x.input_ids.to("cuda")
        n = x.attention_mask.sum(1).to(ids.device)
        hidden = instruction_prefix(model.lower, ids, n)
        words = model.tail(hidden, n)
        y = model.reader.language.adapter(words.float()).bfloat16().cpu()
        for j, (eid, scene, src, text, test) in enumerate(part):
            width = int(x.attention_mask[j].sum()) - 2
            offsets = x.offset_mapping[j, 1:width+1]
            if width <= 0 or not (offsets[:, 1] > offsets[:, 0]).all():
                raise ValueError(f"Invalid offsets for {eid}")
            targets.append(dict(eid=eid, scene=scene, source=src, text=text, test=test,
                                offsets=offsets.clone(), values=y[j, :width].clone()))
        if start % 1024 == 0:
            print("Instruction alignment targets", start, len(rows), flush=True)
    torch.save(dict(epoch=checkpoint["epoch"], rows=targets), args.output)
    print("Training-only calibration", len(targets), "including held-out",
          sum(r["test"] for r in targets), "source epoch", checkpoint["epoch"], flush=True)


if __name__ == "__main__":
    main()
