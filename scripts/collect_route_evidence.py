"""Cache real five-way proposals and the frozen walker's per-prefix evidence."""
import argparse
import copy
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from keypoint_verifier import prefix_labels
import train_route_mixture_critic as mix


def words(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def map_names(records):
    """Index only observable map text. No task-specific vocabulary or synonyms."""
    lookup = defaultdict(list)
    for i, record in enumerate(records):
        for line in record.splitlines():
            name, _, text = line.partition(":")
            if name not in ("Name", "Category", "Aliases"):
                continue
            for phrase in re.split("[,;|]", text):
                key = words(phrase)
                if key and i not in lookup[key]:
                    lookup[key].append(i)
    return lookup


def mentions(lookup, texts, nsites):
    """Return whether and where each mapped name occurs in the instruction."""
    features = torch.zeros(len(texts), nsites, 3)
    widths = sorted({len(k) for k in lookup})
    for i, text in enumerate(texts):
        tokens = words(text)
        spans = defaultdict(list)
        for width in widths:
            for start in range(len(tokens) - width + 1):
                for site in lookup.get(tokens[start:start+width], ()):
                    spans[site].append((start, start+width))
        for site, matches in spans.items():
            features[i, site, 0] = 1.
            features[i, site, 1] = min(matches)[0] / len(tokens)
            features[i, site, 2] = max(b for _, b in matches) / len(tokens)
    return features


def walk_inputs(hidden, feats, landmarks, spans):
    """Use the exact local objects of the scorer, with their oriented offsets."""
    columns, ancestors, last = feats[:3]
    motion, offsets, visible = feats[7], feats[9], feats[10]
    if not torch.equal(visible, landmarks >= 0):
        raise ValueError("The recorded objects do not belong to this walk")
    batch = torch.arange(len(columns), device=columns.device)
    ids = landmarks.clamp_min(0)
    matches = spans[batch[:, None, None], ids]
    found = visible & matches[..., 0].bool()
    objects = torch.cat((matches, offsets), -1).masked_fill(~found[..., None], 0.)
    paths = ancestors[batch[:, None], last]
    if not paths.any(2).all() or not paths.gather(2, last[..., None]).all():
        raise ValueError("Invalid causal prefix mask")
    # Padding is shared across the five proposals. Store each prefix only once.
    real = paths.any(1)
    return dict(hidden=hidden[real].cpu(), objects=objects[real].cpu(), motion=motion[real].cpu(),
                paths=paths.cpu(), last=last.cpu())


def walk_labels(index, feats, groups, starts, rows, labels, keep):
    stops = {row["eid"]: set(row["stops"]) for row in rows}
    if [r["eid"] for r in rows] != [s.eid for s in starts]:
        raise ValueError("Labels and instructions out of order")
    y, valid = prefix_labels(index, feats, groups, starts, stops, keep.to(feats[0].device))
    if not torch.equal(y.gather(1, feats[2]).cpu(), labels.bool()):
        raise ValueError("Terminal and prefix targets disagree")
    return dict(prefix=y.cpu(), supervise=valid.cpu())


def save_atomic(data, path):
    scratch = path.with_suffix(".tmp")
    torch.save(data, scratch)
    scratch.replace(path)


@torch.no_grad()
def collect(args):
    split, expected = mix.check_manifest(args.data)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(2)
    mix.t.k.seed_all(4607)
    begin = time.monotonic()
    cfg = mix.t.read(args.base / "data/config.json")
    saved = mix.t.read(args.reference / "decision-audit.json")["episodes"]
    net, tok = mix.read_model(cfg, args.checkpoint, args.out)
    frozen = [(p, p._version) for p in net.parameters()]
    if any(p.requires_grad for p, _ in frozen) or net.training:
        raise RuntimeError("Extraction requires a frozen eval model")
    folder = args.out / "walks"
    folder.mkdir()
    save_atomic(dict(model=cfg["model"], predict=net.critic.predict.state_dict(),
                     calibration=net.selection_weights, width=mix.t.WIDTHS["endpoint"],
                     tag="joint-07"), args.out / "readout.pt")
    totals, scenes, unique = defaultdict(Counter), defaultdict(set), set()
    parts = ("unseen", "calibration", "select", "train")
    batcher = mix.generated_batches(args, net, tok, cfg, split, parts)
    # The original scoring weights and forward pass are untouched.
    # The independent audit pass must not trigger the capture hook.
    replay = copy.deepcopy(net.critic.predict)
    captured = []
    hook = net.critic.predict.register_forward_pre_hook(lambda _, xs: captured.append(xs[0]))
    prev = None
    try:
        for part, scene, m, texts, starts, groups, feats, hits, keep, old, rows in batcher:
            if scene != prev:
                source = mix.swap.GraphInputs(cfg, scene).d
                if list(source["node_ids"]) != list(m.ids):
                    raise ValueError("Different map order")
                aliases = map_names(source["records"]["texts"])
                if not aliases:
                    raise ValueError(f"No local names for {scene}")
                prev = scene
            ids = [s.eid for s in starts]
            keys = {(part == "unseen", k) for k in ids}
            if len(keys) != len(ids) or keys & unique:
                raise ValueError("Repeated task or crossed splits")
            unique.update(keys)
            scenes[part].add(scene)
            if len(captured) != 1:
                raise RuntimeError(f"Expected one scoring pass, got {len(captured)}")
            if any(len(g) != 5 or not all(q.complete for q in g) for g in groups):
                raise RuntimeError("Incomplete candidate group")
            hidden = captured.pop()
            spans = mentions(aliases, [texts[k] for k in ids], len(m.ids)).to(feats[0].device)
            landmarks = m.index._route_observations[1][feats[0]]
            x = walk_inputs(hidden, feats, landmarks, spans)
            truth = dict(labels=hits, keep=keep)
            if part == "train":
                truth.update(walk_labels(m.index, feats, groups, starts, rows, hits, keep))
            if part == "unseen":
                truth["long"] = torch.tensor([saved[k]["long"] for k in ids])
            choices = net.selection_scores(old).argmax(1).cpu()
            c = totals[part]
            c.update(batches=1, n=len(ids), success=int(hits.gather(1, choices[:, None]).sum()),
                     covered=int(hits.any(1).sum()), first=int(hits[:, 0].sum()),
                     mixed=int((hits.bool().any(1) & ~hits.bool().all(1)).sum()),
                     matches=int(x["objects"][..., 0].sum()), prefixes=len(x["hidden"]))
            if part != "unseen":
                c["rxr"] += sum(k.startswith("rxr/") for k in ids)
            if part == "train":
                c["prefix_targets"] += int(truth["supervise"].sum())
            data = dict(x=x, y=truth, scene=scene, ids=ids, initial=old.cpu(), original=choices)
            save_atomic(data, folder / f"{part}-{c['batches']:04}.pt")
            if c["batches"] <= 2 or c["batches"] % 50 == 0:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    replica = replay(hidden).squeeze(-1).float().gather(1, feats[2])
                if not torch.equal(replica, old) or any(p.grad is not None or p._version != v
                                                       for p, v in frozen):
                    raise RuntimeError("Frozen prediction changed")
                print("walks", part, scene, dict(c), "seconds", round(time.monotonic()-begin, 2),
                      "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
                mix.log(args.out / "collection-audit.jsonl",
                        dict(part=part, scene=scene, first_id=ids[0], step=c["batches"],
                             hits=hits[0].tolist(), physical_paths=[list(map(int, q.route)) for q in groups[0]],
                             exact_readout=True, frozen=True))
    finally:
        hook.remove()
    if (sum(map(len, scenes.values())) != len(set().union(*scenes.values()))
            or any(scenes[k] != set(v) for k, v in split.items())
            or any(totals[k]["n"] != n for k, n in
                   dict(unseen=1827, train=expected, calibration=2481, select=2292).items())
            or totals["unseen"]["success"] != 1217 or totals["unseen"]["covered"] != 1482
            or totals["train"]["rxr"] != 14191 or totals["train"]["n"] != 22631):
        raise ValueError(f"Incomplete or contaminated replay {totals}")
    summary = dict(counts=totals, seconds=time.monotonic()-begin,
                   scenes={k: sorted(v) for k, v in scenes.items()})
    (args.out / "collected.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    print("collected", totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "checkpoint", "reference", "data", "out"):
        parser.add_argument(name, type=Path)
    collect(parser.parse_args())
