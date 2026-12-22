"""Stop calibration is confined to val_unseen during training."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .config import SPLITS, config, directory, parser, read, write
from .dataset import Dataset
from .export import restore
from .inspect import percentiles


def ratio(a, b):
    return float(a / b) if b else 0.0


def harmonic(a, b):
    return ratio(2 * a * b, a + b)


def calibrate(probabilities, targets, grid):
    p = np.asarray(probabilities)
    t = np.asarray(targets, dtype=bool)
    if not t.any() or t.all():
        raise ValueError("STOP calibration needs both classes")

    def rank(threshold):
        pred = p >= threshold
        return ratio(2 * (pred & t).sum(), pred.sum() + t.sum()), -abs(threshold - 0.5)

    return max(grid, key=rank)


def summary(z):
    precision = ratio(z["tp"], z["tp"] + z["fp"])
    recall = ratio(z["tp"], z["stop"])
    f = harmonic(precision, recall)
    hit = ratio(z["hits"], z["covered"])
    return dict(
        states=z["total"],
        move=z["move"],
        stop=z["stop"],
        covered=z["covered"],
        coverage=ratio(z["covered"], z["move"]),
        move_hits=z["hits"],
        move_top1=hit,
        move_top1_all=ratio(z["hits"], z["move"]),
        move_top3=ratio(z["top3"], z["covered"]),
        correct_continue_and_move=ratio(z["correct_go"], z["move"]),
        stop_precision=precision,
        stop_recall=recall,
        stop_f1=f,
        early_stop=ratio(z["fp"], z["move"]),
        stop_bce=ratio(z["bce"], z["total"]),
        move_nll=ratio(z["nll"], z["covered"]),
        joint_accuracy=ratio(z["correct_go"] + z["tp"], z["total"]),
        score=harmonic(hit, f),
    )


def headline(report):
    return {k: v for k, v in report.items() if k not in ("scene", "episode", "group")}


@torch.inference_mode()
def evaluate(net, data, threshold=None, stream=None):
    net.eval()
    results = []
    times = []
    cached = {}
    for memory, batch in data.batches():
        device = memory.xyz.device
        batch.to(device)
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda" and data.c["training"]["precision"] == "bf16",
        ):
            if memory.scene not in cached:
                cached[memory.scene] = net.encode_map(memory)
            out = net(cached[memory.scene], batch.inputs)
        x = out.move_logits.float()
        y = batch.targets
        stop = out.stop_logit.float()
        p = stop.sigmoid()
        bce = F.binary_cross_entropy_with_logits(
            stop, y["stop"].float(), reduction="none"
        )
        positive = y["positive"]
        good = positive.any(-1)
        nll = (
            x.logsumexp(-1) - x.masked_fill(~positive, -torch.inf).logsumexp(-1)
        ).masked_fill(~good, 0)
        top = x.argsort(-1, descending=True)[:, :3]
        hits = positive.gather(1, top)
        best = hits[:, 0] if hits.size(1) else torch.zeros_like(good)
        scores = torch.stack([p, bce, nll, best, hits.any(-1)], dim=1).cpu().tolist()
        if stream:
            raw = x.cpu().tolist()
        for i, (eid, s) in enumerate(batch.records):
            label = s["label"]
            results.append((memory.scene, eid, label, *scores[i]))
            times.append(s["candidate_ms"])
            if stream:
                record = dict(
                    scene=memory.scene,
                    episode=eid,
                    index=s["t"],
                    node=memory.ids[s["node"]],
                    position=s["position"],
                    rotation=s["rotation"],
                    candidates=s["candidate_ids"],
                    waypoint_features=s["geometry"].tolist(),
                    move_logits=raw[i][: len(s["rows"])],
                    stop_probability=scores[i][0],
                    threshold=threshold,
                    label=label,
                )
                stream.write(
                    json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
                )
    if threshold is None:
        if data.split != "val_unseen" or stream:
            raise ValueError("Only val_unseen can set the STOP threshold")
        threshold = calibrate(
            [r[3] for r in results],
            [r[2]["stop"] for r in results],
            data.c["policy"]["threshold_grid"],
        )
    stats = defaultdict(Counter)
    for scene, eid, label, p, bce, nll, hit, top3 in results:
        stopped = p >= threshold
        z = Counter(total=1, bce=bce)
        if label["stop"]:
            z.update(stop=1, tp=int(stopped))
        else:
            z.update(
                move=1,
                covered=int(bool(label["positive"])),
                hits=int(hit),
                top3=int(top3),
                correct_go=int(hit and not stopped),
                fp=int(stopped),
                nll=nll,
            )
        for key in ["total", "scene/" + scene, "episode/" + eid] + [
            "group/" + t for t in label["tags"]
        ]:
            stats[key].update(z)
    result = summary(stats["total"])
    for kind in ("group", "scene", "episode"):
        result[kind] = {
            k.split("/", 1)[1]: summary(v)
            for k, v in stats.items()
            if k.startswith(kind + "/")
        }
    for group in ("branch", "turn", "straight", "cross_region", "return", "single"):
        result["group"].setdefault(group, summary(Counter()))
    result.update(threshold=threshold, candidate_ms=percentiles(times))
    return result


if __name__ == "__main__":
    p = parser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--split", choices=SPLITS, default="val_unseen")
    args = p.parse_args()
    c = config(args.config)
    net, resolved = restore(args.checkpoint, c, "cuda")
    data = Dataset(c, args.split, "cuda")
    prefix = args.checkpoint.parent / (args.checkpoint.stem + "-" + args.split)
    with gzip.open(str(prefix) + "-predictions.jsonl.gz", "wt", compresslevel=2) as f:
        report = evaluate(net, data, resolved["policy"]["stop_threshold"], f)
    report["alignment"] = read(directory(c) / "coverage.json")[args.split]
    write(Path(str(prefix) + "-teacher.json"), report)
    print(args.split, headline(report))
