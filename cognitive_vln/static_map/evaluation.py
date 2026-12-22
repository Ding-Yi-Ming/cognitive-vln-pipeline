"""Fixed candidates and support-aware clean preservation metrics."""

import torch
from contextlib import ExitStack, contextmanager
from collections import defaultdict
from itertools import combinations
from .scoring import ranking, reproducible_encoding
from .data import KINDS, RELATIONS, FIELDS
from .facts import report as fact_report
from .targets import to_device
from .views import clean_view
from .objectives import loss


@contextmanager
def precision(device, mode):
    """Use the same reduction order for validation, export and standalone reads."""
    with ExitStack() as stack:
        if device.type == "cuda":
            if not torch.is_grad_enabled():
                stack.enter_context(reproducible_encoding())
            if mode == "bf16":
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("BF16 unsupported")
                stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
        yield


def ratio(a, b):
    return float(a / b) if b else None


def avg(x):
    return float(x.float().mean()) if x.numel() else None


def classify(y, pred, n):
    conf = torch.bincount(y * n + pred, minlength=n * n).reshape(n, n)
    count, predicted, tp = conf.sum(1), conf.sum(0), conf.diag()
    f1 = 2 * tp / (count + predicted).clamp_min(1)
    recall = tp / count.clamp_min(1)
    return dict(
        n=len(y),
        accuracy=avg(y == pred),
        macro_f1=avg(f1[count > 0]),
        balanced_accuracy=avg(recall[count > 0]),
        all_macro_f1=avg(f1),
        per_class={
            str(i): dict(
                n=int(count[i]), f1=float(f1[i]), recall=ratio(tp[i], count[i])
            )
            for i in range(n)
        },
    )


def content_metrics(logits, log_counts, counts, present, valid, detailed=True):
    truth = counts > 0
    pred = logits > 0
    tp = (truth & pred & present).sum(0)
    support, guessed = (truth & present).sum(0), (pred & present).sum(0)
    f1 = 2 * tp / (support + guessed).clamp_min(1)
    errors = (log_counts.expm1() - counts).abs()
    result = dict(
        n=int(present.any(1).sum()),
        valid_classes=int(present.sum()),
        micro_f1=ratio(2 * tp.sum(), (support + guessed).sum()),
        macro_f1=avg(f1[support > 0]),
        all_macro_f1=avg(f1) if present.any() else None,
        count_n=int(valid.sum()),
        zero_n=int((valid & ~truth).sum()),
        zero_presence_fp_rate=avg(pred[valid & ~truth]),
        zero_count_fp_rate=avg((log_counts.expm1() >= 0.5)[valid & ~truth]),
        nonzero_n=int((valid & truth).sum()),
        count_mae=avg(errors[valid]),
        nonzero_mae=avg(errors[valid & truth]),
        relative_error=ratio(errors[valid].sum(), counts[valid].sum()),
        log_mae=avg((log_counts - counts.log1p()).abs()[valid]),
    )
    if detailed:
        result["per_class"] = {
            str(i): dict(
                n=int(support[i]),
                f1=float(f1[i]),
                count_mae=avg(errors[:, i][valid[:, i]]),
            )
            for i in range(len(f1))
        }
    return result


def geometry(error):
    distance = error.norm(dim=1)
    horizontal = error[:, [0, 2]].norm(dim=1)
    result = dict(
        n=len(error), euclidean_3d_m=avg(distance), horizontal_m=avg(horizontal)
    )
    for label, x in [("horizontal", horizontal), ("3d", distance)]:
        for p in (90, 95):
            result[f"{label}_p{p}_m"] = (
                float(torch.quantile(x, p / 100)) if len(x) else None
            )
    return result


def one(encoder, head, g, index, targets, cfg, weights, device):
    t = to_device(targets, device)
    v = clean_view(to_device(g, device))
    with precision(device, cfg["training"]["precision"]):
        memory = encoder(v, to_device(index, device))
    # Projection is complete. Keep the actual heads and comparisons in FP32.
    with torch.autocast(device.type, enabled=False):
        total, terms, counts, p = loss(head, memory, t, cfg["loss_weights"], weights)
    if not torch.isfinite(total) or any(
        not torch.isfinite(x).all() for x in vars(memory).values()
    ):
        raise FloatingPointError("nonfinite map")
    return (
        memory,
        t,
        total,
        {k: float(v.detach()) if counts[k] else None for k, v in terms.items()},
        {k: int(v) for k, v in counts.items()},
        p,
    )


def predictions(head, m, t, p, g, schema):
    with torch.autocast(m.node_embeddings.device.type, enabled=False):
        (presence, count), top = head.hierarchical(m, t["region_pairs"]["pairs"])
        y = t["local"]
        attrs = torch.stack([a.argmax(1) for a in p["categorical"]], 1)
        error = (p["x"] - y["x"]) * p["x"].new_tensor(schema["x"]["std"])
        pos_ok = y["valid"][:, :3].all(1)
        obj = y["kind"] == KINDS.index("object")
        edges = t["edges"]
        relative = (p["relative"] - y["e"][edges, :4]) * error.new_tensor(
            schema["e"]["std"][:4]
        )
        r = t["region"]
        facts = t["facts"]
        q = facts["questions"]
        c = m.region_content.float()
        region_numeric = head.numeric(c).chunk(2, 1)[0]
        scale = error.new_tensor(schema["x"]["std"])
        region_truth = y["x"][m.region_rows]
        data = dict(
            fact_row=q[:, 0],
            fact_query=q[:, 1:],
            fact_answer=facts["answers"],
            fact_match=facts["comparable"],
            fact_score=head.facts(c, q),
            region_error=(region_numeric - region_truth) * scale,
            region_valid=y["valid"][m.region_rows],
            region_target=region_truth * scale + error.new_tensor(schema["x"]["mean"]),
            region_label=g["eval_label"][m.region_rows.cpu()],
            region_pred=head.category(c).argmax(1),
            label=g["eval_label"],
            known=g["label"] >= 0,
            pred=p["category"].argmax(1),
            obj=g["kind"] == KINDS.index("object"),
            attr=(attrs == y["categorical"])[y["categorical"] >= 2],
            error=error[pos_ok, :3],
            position_kind=y["kind"][pos_ok],
            size_error=error[obj, 3:6],
            size_valid=y["valid"][obj, 3:6],
            relative_error=relative,
            relative_valid=y["ev"][edges, :4],
            relation_total=torch.bincount(y["rel"], minlength=len(RELATIONS))[None],
            sampled_relation=y["rel"][edges],
            sampled_edge_ids=edges,
            presence=presence,
            counts=count,
            truth=r["counts"],
            pv=r["presence_valid"],
            cv=r["count_valid"],
            base=g["base_region"][m.region_rows.cpu()],
            bucket=t["region_pairs"]["bucket"],
            bucket_pred=top.argmax(1),
            kind=p["kind"].argmax(1) == y["kind"],
            edge=p["rel"].argmax(1) == y["rel"][t["edges"]],
        )
        for key in ("random", "hard", "distance", "instance_pairs"):
            a = t[key]
            rel = a.get("relation")
            if rel is None:
                rel = torch.full_like(a["group"], RELATIONS.index("object_approach"))
            else:
                data[key + "_relation"] = y["rel"][a["query"]]
            scores = head.link_score(m.node_embeddings, a["pairs"], rel)
            data[key + "_attempted"] = torch.ones(a["attempted"], dtype=torch.bool)
            data[key + "_width"] = torch.bincount(a["group"])
            ranks = ranking(scores, a["positive"], a["group"]) if len(scores) else {}
            for metric in (
                "strict_top1",
                "expected_top1",
                "tie_rate",
                "mrr_avg_rank",
                "recall_at_1",
                "recall_at_5",
            ):
                data[key + "_" + metric] = ranks.get(metric, torch.empty(0))
    return {k: v.detach().cpu() for k, v in data.items()}


def physical_mae(errors, valid, fields):
    return {
        name: dict(n=int(mask.sum()), mae_m=avg(axis[mask].abs()))
        for name, axis, mask in zip(fields, errors.T, valid.T)
    }


def relation_metrics(x):
    totals = x["relation_total"].sum(0)
    result = {}
    for r, name in enumerate(RELATIONS):
        selected = x["sampled_relation"] == r
        n, total = int(selected.sum()), int(totals[r])
        row = dict(
            total=total,
            sampled=n,
            coverage=ratio(n, total),
            edge_accuracy=avg(x["edge"][selected]),
        )
        for protocol in ("random", "hard", "distance"):
            valid = x[protocol + "_relation"] == r
            count = int(valid.sum())
            row[protocol] = dict(
                n=count,
                coverage=ratio(count, total),
                **{
                    k: avg(x[protocol + "_" + k][valid])
                    for k in (
                        "strict_top1",
                        "expected_top1",
                        "tie_rate",
                        "mrr_avg_rank",
                        "recall_at_1",
                        "recall_at_5",
                    )
                },
            )
        result[name] = row
    return result


def region_fields(x):
    result = {}
    inventories = defaultdict(list)
    for row, ok in enumerate(x["fact_match"].tolist()):
        if ok:
            inventories[tuple(x["truth"][row].tolist())].append(row)
    for j, name in enumerate(FIELDS):
        if name == "floor":
            continue
        mask = x["region_valid"][:, j] & x["base"]
        result[name] = dict(
            n=int(mask.sum()),
            mae=avg(x["region_error"][mask, j].abs()),
            unit="m2" if name == "area_m2" else "m",
        )
        if name in ("area_m2", "size_x", "size_y", "size_z"):
            target = x["region_target"][:, j].tolist()
            estimate = (x["region_target"][:, j] + x["region_error"][:, j]).tolist()
            valid = mask.tolist()
            total = correct = 0
            for rows in inventories.values():
                for a, b in combinations((r for r in rows if valid[r]), 2):
                    diff = target[a] - target[b]
                    if abs(diff) > 1e-5:
                        total += 1
                        correct += int(diff * (estimate[a] - estimate[b]) > 0)
            result[name].update(
                matched_pairs=total, matched_strict_accuracy=ratio(correct, total)
            )
    return result


def merge_predictions(data):
    # Region ordinals restart in each building. Preserve the local IDs on disk.
    offset = 0
    rows = []
    for item in data:
        rows.append(item["fact_row"] + offset)
        offset += len(item["truth"])
    return {
        k: torch.cat(rows if k == "fact_row" else [item[k] for item in data])
        for k in data[0]
    }


def describe(x, classes):
    def semantic(mask):
        valid = mask & (x["label"] >= 0)
        result = classify(x["label"][valid], x["pred"][valid], classes)
        result["vocabulary_coverage"] = avg(x["known"][valid])
        if not valid.any():
            result["all_macro_f1"] = None
        return result

    def directory(mask):
        logits, c, y, p, v = [
            x[k][mask] for k in ("presence", "counts", "truth", "pv", "cv")
        ]
        result = content_metrics(logits, c, y, p, v, False)
        pred = (logits > 0) & p
        truth = (y > 0) & p
        tp = (pred & truth).sum()
        result.update(
            precision=ratio(tp, pred.sum()),
            recall=ratio(tp, truth.sum()),
            predicted_classes=int(pred.sum()),
            true_classes=int(truth.sum()),
            zero_mae=avg(c.expm1().abs()[v & ~truth]),
            regions=len(y),
        )
        return result

    err = x["error"]
    geo = geometry(err)
    geo["axis_mae_m"] = [avg(v.abs()) for v in err.T]
    topology = classify(x["bucket"], x["bucket_pred"], 5)
    if not topology["n"]:
        topology["all_macro_f1"] = None
    result = dict(
        category=semantic(torch.ones_like(x["obj"])),
        object_category=semantic(x["obj"]),
        attribute_accuracy=avg(x["attr"]),
        attribute_n=len(x["attr"]),
        geometry=geo,
        region_fields=region_fields(x),
        region_facts=fact_report(x),
        region_identity=dict(
            n=int((x["base"] & (x["region_label"] >= 0)).sum()),
            accuracy=avg(
                (x["region_label"] == x["region_pred"])[
                    x["base"] & (x["region_label"] >= 0)
                ]
            ),
        ),
        position_by_kind={
            name: geometry(err[x["position_kind"] == j]) for j, name in enumerate(KINDS)
        },
        object_size=physical_mae(x["size_error"], x["size_valid"], ("x", "y", "z")),
        relative_geometry=physical_mae(
            x["relative_error"], x["relative_valid"], ("dx", "dy", "dz", "distance")
        ),
        relative_position=geometry(
            x["relative_error"][x["relative_valid"][:, :3].all(1), :3]
        ),
        edge_sampling=dict(
            total=int(x["relation_total"].sum()),
            sampled=len(x["edge"]),
            coverage=ratio(len(x["edge"]), int(x["relation_total"].sum())),
        ),
        by_relation=relation_metrics(x),
        kind_accuracy=avg(x["kind"]),
        edge_accuracy=avg(x["edge"]),
        content={
            name: directory(mask)
            for name, mask in [
                ("all", torch.ones_like(x["base"])),
                ("base", x["base"]),
                ("group", ~x["base"]),
            ]
        },
        topology=dict(
            base_base=topology,
            group_involved=dict(n=0, accuracy=None, reason="not physical vertices"),
        ),
    )
    for key in ("random", "hard", "distance", "instance_pairs"):
        widths = x[key + "_width"]
        result[key] = dict(
            n=len(widths),
            attempted=len(x[key + "_attempted"]),
            candidate_counts=torch.bincount(widths).tolist(),
            **{
                k: avg(x[key + "_" + k])
                for k in (
                    "strict_top1",
                    "expected_top1",
                    "tie_rate",
                    "mrr_avg_rank",
                    "recall_at_1",
                    "recall_at_5",
                )
            },
        )
    return result


def summarize(rows):
    def mean(seq):
        vals = [v for v in seq if v is not None]
        return sum(vals) / len(vals) if vals else None

    return dict(
        clean_loss=mean(x["total"] for x in rows),
        losses={k: mean(x["losses"][k] for x in rows) for k in rows[0]["losses"]},
        support={k: sum(x["support"][k] for x in rows) for k in rows[0]["support"]},
    )


@torch.no_grad()
def evaluate(enc, head, dataset, cache, cfg, weights, device, output=None):
    from .common import save

    enc.eval()
    head.eval()
    buildings = {}
    data = []
    if output:
        output.mkdir(exist_ok=True)
    for scene in dataset.scenes:
        g = dataset.graphs[scene]
        idx, t = cache[scene]
        mem, target, total, terms, counts, p = one(
            enc, head, g, idx, t, cfg, weights, device
        )
        x = predictions(head, mem, target, p, g, dataset.schema)
        if output:
            save(
                output / (scene + ".pt"),
                dict(scene=scene, node_ids=dataset.ids[scene], values=x),
            )
        data.append(x)
        buildings[scene] = dict(
            total=float(total),
            losses=terms,
            support=counts,
            metrics=describe(x, len(dataset.eval_classes)),
        )
    return dict(
        protocol=cfg["evaluation"]["protocol"],
        classes=dataset.eval_classes,
        **summarize(list(buildings.values())),
        metrics=describe(
            merge_predictions(data),
            len(dataset.eval_classes),
        ),
        buildings=buildings,
    )
