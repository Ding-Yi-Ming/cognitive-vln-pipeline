"""Paired training, held-out evaluation and unmasked full-graph export."""
import math
import os
from pathlib import Path
import random
import subprocess
import time

import torch
import torch_geometric

from .common import dump, file_info, load, read, save
from .data import PROTOCOL
from .metrics import evaluate, gallery_z, precision, semantic_metrics
from .model import ABLATIONS, D, DEPTH, DROPOUT, HEADS, Encoder, Tasks, inputs, losses, masks
from .text import CHECKPOINTS, DESCRIPTIONS

WEIGHTS = dict(attr=.125, semantic=4., edge=1., relative=4.)


def move(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


class Dataset:
    def __init__(self, root, split, name, device, scenes=None):
        self.device = torch.device(device)
        self.schema = read(root / "schema.json")
        audit = read(root / "audit.json")
        self.scenes = scenes or audit["splits"][split]
        if not set(self.scenes).issubset(audit["splits"][split]):
            raise ValueError("building outside split")
        index = load(root / "text_index.pt")
        cache = load(root / f"{name}.pt")
        self.meta = cache["metadata"]
        if ((self.meta["checkpoint"], self.meta["revision"]) != CHECKPOINTS[name]
                or read(root / "descriptions.json") != DESCRIPTIONS
                or len(index["texts"]) != len(cache["vectors"])
                or self.schema["protocol"] != PROTOCOL):
            raise ValueError("inconsistent text cache")
        self.gallery = cache["gallery"].to(device)
        self.graphs, self.sources, self.ids = {}, {}, {}
        # Evaluation-only labels unseen in training count as errors. Never expand the head.
        self.classes = self.schema["labels"].copy()
        for scene in self.scenes:
            g = load(root / "graphs" / f"{scene}.pt")
            source = g["source"]
            row = index["rows"][scene]
            if (source["split"] != split or source["scene"] != scene
                    or len(g["ids"]) != audit["maps"][scene]["nodes"]
                    or any(source[k] != v for k, v in file_info(source["path"]).items())
                    or row["ids"] != g["ids"] or len(set(g["ids"])) != len(g["ids"])
                    or [index["texts"][j] for j in row["text_index"].tolist()] != g["texts"]):
                raise ValueError(f"stale graph or incorrect row order {scene}")
            self.classes.extend(sorted(set(filter(None, g["labels"])) - set(self.classes)))
            self.ids[scene], self.sources[scene] = g["ids"], source
            batch = inputs(g, self.schema, cache["vectors"][row["text_index"]])
            lookup = {label: j for j, label in enumerate(self.classes)}
            batch["eval_label"] = torch.tensor([lookup.get(k, -1) for k in g["labels"]])
            self.graphs[scene] = batch

    def get(self, scene):
        return move(self.graphs[scene], self.device)


def configuration(train, val, seed, epochs):
    return dict(protocol=PROTOCOL, seed=seed, epochs=epochs, h=D, d=D, depth=DEPTH,
                ffn=2048, heads=HEADS, dropout=DROPOUT, learning_rate=3e-4,
                weight_decay=1e-4, optimizer="AdamW", schedule="5% warmup cosine",
                step="one full building", mask_fields=.20, mask_pairs=.15,
                weights=WEIGHTS, clip_norm=1., validation_folds=5,
                criterion="mean geometry utility, category macro F1, edge macro F1, description MRR",
                train=train.scenes, val_unseen=val.scenes, schema=train.schema,
                text=train.meta, torch=str(torch.__version__), pyg=str(torch_geometric.__version__),
                device=str(train.device), revision=os.environ.get("STATIC_MAP_REVISION") or subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True).strip())


def learning_rate(step, total):
    warmup = max(1, round(total * .05))
    if step <= warmup:
        return 3e-4 * step / warmup
    return 1.5e-4 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))


def step(task, optimizer, g, seed, lr):
    for param in optimizer.param_groups:
        param["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    m = masks(g, seed)
    with precision(g["x"].device):
        z = task.encoder(g, m)
        pred = task.predict(z, g["edge"][:, m["held"]])
    terms = losses(g, m, pred)
    weighted = {k: v * WEIGHTS[k] for k, v in terms.items()}
    gradients = {f"grad_z_{k}": torch.autograd.grad(v, z, retain_graph=True)[0].float().norm()
                 for k, v in weighted.items()}
    total = sum(weighted.values())
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(task.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return {k: v.detach() for k, v in dict(**terms, **gradients, total=total, grad_norm=norm).items()}


def destination(root, name):
    return root / "outputs" / f"{name}_map_encoder"


def train(root, name, device, epochs, seed):
    torch.manual_seed(seed)
    out = destination(root, name)
    out.mkdir(parents=True, exist_ok=True)
    trainset = Dataset(root, "train", name, device)
    val = Dataset(root, "val_unseen", name, device)
    config = configuration(trainset, val, seed, epochs)
    task = Tasks(trainset.schema, trainset.meta["dimension"]).to(device)
    config["trainable"] = sum(p.numel() for p in task.parameters())
    optimizer = torch.optim.AdamW(task.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"], fused=device.type == "cuda")
    history = []
    last = out / "last.pt"
    if (out / "config.json").exists() and read(out / "config.json") != config:
        raise ValueError("changed code or configuration, use a fresh output directory")
    dump(out / "config.json", config)
    if last.exists():
        state = load(last)
        if state["config"] != config:
            raise ValueError("incompatible resume")
        task.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        del state
    if not history:
        baseline = evaluate(task, val)
        dump(out / "initial_validation.json", baseline)
        print(name, "untrained validation", baseline["metrics"]["score"], flush=True)
    count = len(trainset.scenes)
    for epoch in range(len(history), epochs):
        start = time.monotonic()
        task.train()
        order = list(trainset.scenes)
        random.Random(seed + epoch).shuffle(order)
        torch.manual_seed(seed + epoch)
        records = []
        for i, scene in enumerate(order):
            number = epoch * count + i + 1
            lr = learning_rate(number, epochs * count)
            record = step(task, optimizer, trainset.get(scene), seed + number, lr)
            records.append(record)
            if i % 10 == 0:
                print(name, epoch+1, i+1, scene, "loss", float(record["total"]), flush=True)
        metrics = evaluate(task, val)["metrics"]
        score = metrics["score"]
        stats = {k: float(torch.stack([r[k] for r in records]).mean()) for k in records[0]}
        row = dict(epoch=epoch+1, steps=number, score=score, lr=lr, train=stats,
                   validation=metrics, seconds=time.monotonic()-start)
        if not history or score > max(r["score"] for r in history):
            save(out / "best.pt", dict(config=config, model=task.state_dict(), epoch=epoch+1, score=score))
        history.append(row)
        save(last, dict(config=config, model=task.state_dict(), optimizer=optimizer.state_dict(),
                        history=history))
        dump(out / "history.json", history)
        print(name, epoch+1, stats, "validation", score, flush=True)


def best_model(root, name, device):
    out = destination(root, name)
    best = load(out / "best.pt")
    c = best["config"]
    if c != read(out / "config.json") or c["schema"] != read(root / "schema.json"):
        raise ValueError("inconsistent checkpoint")
    history = read(out / "history.json")
    if len(history) != c["epochs"] or best["score"] != max(r["score"] for r in history):
        raise ValueError("incomplete training")
    task = Tasks(c["schema"], c["text"]["dimension"])
    task.load_state_dict(best["model"])
    return task.to(device).eval(), c, best["epoch"]


def test(root, name, device):
    task, config, epoch = best_model(root, name, device)
    dataset = Dataset(root, "test", name, device)
    if config["text"] != dataset.meta:
        raise ValueError("changed teacher")
    results = {}
    for mode in ABLATIONS:
        results[mode] = evaluate(task, dataset, mode)
        print(name, epoch, mode, results[mode]["metrics"]["score"], flush=True)
    dump(destination(root, name) / "test.json", results)


def load_encoder(path, device):
    state = load(path)
    config = state["config"]
    encoder = Encoder(config["schema"], config["text"]["dimension"])
    encoder.load_state_dict(state["encoder"])
    return encoder.to(device).eval(), state


@torch.inference_mode()
def export(root, name, device):
    task, config, epoch = best_model(root, name, device)
    out = destination(root, name)
    directory = out / "embeddings"
    directory.mkdir(exist_ok=True)
    ident = f"{root.name}/{out.name}/epoch-{epoch}@{config['revision']}"
    save(out / "encoder_only.pt", dict(encoder=task.encoder.state_dict(), config=config, id=ident))
    encoder, state = load_encoder(out / "encoder_only.pt", device)
    counts, clean = {}, []
    for split in ("train", "val_unseen", "test"):
        data = Dataset(root, split, name, device)
        if config["text"] != data.meta:
            raise ValueError("changed text cache")
        for scene in data.scenes:
            g = data.get(scene)
            ids = data.ids[scene]
            z = encoder(g).cpu()
            if z.shape != (len(ids), D) or not torch.isfinite(z).all():
                raise ValueError(f"invalid output {scene}")
            path = directory / f"{scene}.pt"
            save(path, dict(embeddings=z, node_ids=ids, source=data.sources[scene],
                            encoder=state["id"], normalization=f"{ident}/{PROTOCOL}",
                            checkpoint=data.meta["checkpoint"], revision=data.meta["revision"]))
            record = load(path)
            if record["node_ids"] != ids or not torch.equal(record["embeddings"], z):
                raise ValueError(f"export row mismatch {scene}")
            counts[scene] = len(ids)
            if split == "test":
                desc = g["desc"].cpu()
                ok = desc >= 0
                clean.append(dict(desc=desc[ok], z=z[ok], scene=torch.full_like(desc[ok], len(clean))))
        print(name, split, sum(counts.values()), "rows exported", flush=True)
    semantic = semantic_metrics({k: torch.cat([r[k] for r in clean]) for k in clean[0]},
                                gallery_z(encoder, data.gallery).cpu())
    dump(out / "export.json", dict(encoder=ident, counts=counts, unmasked_test_semantic=semantic))


@torch.inference_mode()
def infer(path, graph, models, device):
    """Run an exported encoder on a freshly tensorized map, including frozen text."""
    from .text import encode
    encoder, state = load_encoder(Path(path), device)
    config = state["config"]
    name = next(k for k, v in CHECKPOINTS.items() if v[0] == config["text"]["checkpoint"])
    table = {s: i for i, s in enumerate(dict.fromkeys(graph["texts"]))}
    vectors, meta = encode(name, list(table), models, device)
    if meta["revision"] != config["text"]["revision"]:
        raise ValueError("wrong checkpoint")
    g = inputs(graph, config["schema"], vectors[[table[t] for t in graph["texts"]]])
    return graph["ids"], encoder(move(g, device)).cpu()
