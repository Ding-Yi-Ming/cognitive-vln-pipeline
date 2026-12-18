"""Identical held-out fields and independent semantic labels for both systems."""
from contextlib import nullcontext

import torch
from torch.nn import functional as F

from .data import DISCRETE, FIELDS, KINDS, RELATIONS
from .model import masks


def precision(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def classify(y, pred, size):
    counts = torch.bincount(y * size + pred, minlength=size**2).reshape(size, size)
    rows, columns = counts.sum(1), counts.sum(0)
    f1 = 2 * counts.diag() / (rows + columns).clamp_min(1)
    active = rows > 0
    return dict(accuracy=(pred == y).float().mean().item(), n=len(y),
                macro_f1=f1[active].mean().item(), classes=int(active.sum()),
                per_class={str(i): dict(n=int(rows[i]), f1=float(f1[i]))
                           for i in active.nonzero().flatten().tolist()})


def gallery_z(encoder, gallery):
    # Description-only, isolated object nodes. No coordinates, labels or graph shortcuts.
    n = len(gallery)
    device = gallery.device
    data = dict(text=gallery, kind=torch.full((n,), KINDS.index("object"), device=device),
                categorical=torch.zeros(n, len(DISCRETE), dtype=torch.long, device=device),
                x=torch.zeros(n, len(FIELDS), device=device),
                valid=torch.zeros(n, len(FIELDS), dtype=torch.bool, device=device),
                rel=torch.empty(0, dtype=torch.long, device=device))
    z = encoder(data, mode="no_gnn").float()
    return F.normalize(z - z.mean(0), dim=1)


def observations(g, m, z, preds, schema, scene_id):
    fields, held = m["fields"], m["held"]
    supervised = m["sem"] & (g["eval_label"] >= 0)
    query = m["sem"] & (g["desc"] >= 0)
    err = (preds["x"] - g["x"]).abs() * z.new_tensor(schema["x"]["std"], dtype=torch.float32)
    valid = fields & g["valid"]
    dist = (preds["relative"][:, 3] - g["e"][held, 3]).abs() * schema["e"]["std"][3]
    result = dict(coords=err[:, :3][valid[:, :3]], size=err[:, 3:6][valid[:, 3:6]],
                  dist=dist[g["ev"][held, 3]], labels=g["eval_label"][supervised],
                  classes=preds["category"][supervised].argmax(1), rel=g["rel"][held],
                  edges=preds["rel"].argmax(1), valid=g["valid"][fields],
                  detected=preds["valid"][fields] > 0, desc=g["desc"][query],
                  z=z[query].float(), scene=torch.full_like(g["desc"][query], scene_id))
    return {k: v.cpu() for k, v in result.items()}


def summarize(samples, gallery, schema, classes):
    r = {k: torch.cat([s[k] for s in samples]) for k in samples[0]}
    cat = classify(r["labels"], r["classes"], len(classes))
    cat["oov"] = int((r["labels"] >= len(schema["labels"])).sum())
    edge = classify(r["rel"], r["edges"], len(RELATIONS))
    tp = int((r["valid"] & r["detected"]).sum())
    predicted, actual = int(r["detected"].sum()), int(r["valid"].sum())
    valid = dict(precision=tp/max(predicted, 1), recall=tp/max(actual, 1),
                 f1=2*tp/max(predicted + actual, 1), n=len(r["valid"]))
    semantic = semantic_metrics(r, gallery)
    geometry = {k + "_mae_m": float(r[k].mean()) for k in ("coords", "size", "dist")}
    geometry["counts"] = {k: len(r[k]) for k in ("coords", "size", "dist")}
    # Four equally weighted domains. Standardize metre errors with train-only scales.
    scales = schema["x"]["std"]
    geom = sum(scale / (scale + geometry[k + "_mae_m"]) for k, scale in (
        ("coords", sum(scales[:3])/3), ("size", sum(scales[3:6])/3),
        ("dist", schema["e"]["std"][3]))) / 3
    score = (geom + edge["macro_f1"] + cat["macro_f1"] + semantic["mrr"]) / 4
    return dict(category=cat, edge=edge, validity=valid, geometry=geometry,
                semantic=semantic, score=score)


@torch.inference_mode()
def evaluate(task, dataset, mode="full", folds=5):
    task.eval()
    samples, per_map = [], {}
    with precision(dataset.device):
        gallery = gallery_z(task.encoder, dataset.gallery).cpu()
    for i, scene in enumerate(dataset.scenes):
        g = dataset.get(scene)
        rows = []
        for fold in range(folds):
            m = masks(g, 110_000 + i, fold)
            with precision(dataset.device):
                z = task.encoder(g, m, mode)
                pred = task.predict(z, g["edge"][:, m["held"]])
            rows.append(observations(g, m, z, pred, dataset.schema, i))
        if folds == 5:
            per_map[scene] = summarize(rows, gallery, dataset.schema, dataset.classes)
        samples.extend(rows)
    metrics = summarize(samples, gallery, dataset.schema, dataset.classes)
    return dict(metrics=metrics, maps=per_map, classes=dataset.classes, relations=list(RELATIONS))


def semantic_metrics(r, gallery):
    z = F.normalize(r["z"], dim=1)
    scores = z @ gallery.T
    target = scores.gather(1, r["desc"][:, None])
    rank = 1 + (scores > target).sum(1) + .5 * ((scores == target).sum(1) - 1)
    semantic = dict(n=len(z), candidates=len(gallery),
                    top1=float((rank == 1).float().mean()), mrr=float(rank.reciprocal().mean()))
    if len(r["scene"].unique()) > 1:
        different_map = r["scene"][:, None] != r["scene"]
        same = r["desc"][:, None] == r["desc"]
        cosine = z @ z.T
        pos, neg = cosine[different_map & same], cosine[different_map & ~same]
        if len(pos) and len(neg):
            semantic.update(same=float(pos.mean()), different=float(neg.mean()),
                            gap=float(pos.mean() - neg.mean()))
    return semantic
