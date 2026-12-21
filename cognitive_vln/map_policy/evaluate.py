import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .config import SPLITS, config, parser, write
from .dataset import Dataset
from .export import restore
from .inspect import percentiles
from .policy import Timer, action


def ratio(a, b):
    return a / b if b else 0.0


def summary(z):
    hit = ratio(z["hit"], z["go"])
    p = ratio(z["tp"], z["tp"] + z["fp"])
    r = ratio(z["tp"], z["stop"])
    f = ratio(2 * p * r, p + r)
    return dict(
        states=z["total"],
        valid=z["valid"],
        nonstop=z["go"],
        stop=z["stop"],
        hits=z["hit"],
        hit1=hit,
        hit3=ratio(z["hit3"], z["go"]),
        overall_hit1=ratio(z["hit"], z["all_go"]),
        success_count=z["hit"] + z["tp"],
        overall_accuracy=ratio(z["hit"] + z["tp"], z["total"]),
        coverage=ratio(z["go"], z["all_go"]),
        stop_precision=p,
        stop_recall=r,
        stop_f1=f,
        early_stop=ratio(z["fp"], z["go"]),
        nll=ratio(z["nll"], z["valid"]),
        distance_m=ratio(z["distance"], z["points"]),
        distance_count=z["points"],
        score=ratio(2 * hit * f, hit + f),
    )


class Metrics:
    def __init__(self):
        self.stats = defaultdict(Counter)
        self.times = defaultdict(list)

    def update(self, m, batch, scores, region=None, stream=None):
        scores = scores.float()
        mask = batch.targets["positive"]
        covered = mask.any(-1)
        nll = (
            scores.logsumexp(-1) - scores.masked_fill(~mask, -torch.inf).logsumexp(-1)
        ).masked_fill(~covered, 0)
        top = scores.argsort(dim=-1, descending=True, stable=True)[:, :3]
        hits = mask.gather(1, top)
        results = (
            torch.stack([top[:, 0], hits[:, 0], hits.any(1), nll], -1).cpu().tolist()
        )
        if stream:
            raw = scores.cpu().tolist()
            weights = region.cpu().tolist() if region is not None else None
            xyz = m.xyz.cpu().numpy()
        for i, (eid, x) in enumerate(batch.records):
            y = x["label"]
            choice, hit, hit3, loss = results[i]
            j = int(choice)
            stop = j == scores.shape[1] - 1
            z = Counter(total=1, all_go=int(not y["stop"]))
            if y["covered"]:
                z.update(valid=1, nll=loss)
                if y["stop"]:
                    z.update(stop=1, tp=int(stop))
                else:
                    z.update(go=1, hit=int(hit), hit3=int(hit3), fp=int(stop))
                    if not stop and np.isfinite(y["errors"][j]):
                        z.update(distance=float(y["errors"][j]), points=1)
            for key in ["total", "scene/" + m.scene, "episode/" + eid] + [
                "group/" + t for t in y["tags"]
            ]:
                self.stats[key].update(z)
            self.times["candidate"].append(x["candidate_ms"])
            if stream:
                rows = x["rows"]
                pred = action(x["candidate_ids"], xyz[rows], np.asarray(raw[i]))
                data = dict(
                    scene=m.scene,
                    episode=eid,
                    step=x["t"],
                    position=x["position"],
                    rotation=x["rotation"],
                    candidate_ids=x["candidate_ids"],
                    geometry=x["geometry"].tolist(),
                    xyz=xyz[rows].tolist(),
                    positives=y["positive"],
                    true_stop=y["stop"],
                    scores=raw[i][: len(rows)] + [raw[i][-1]],
                    prediction=pred,
                    region_weights=weights[i] if weights else None,
                    status=x["status"],
                    covered=y["covered"],
                    reason=y["reason"],
                    tags=y["tags"],
                )
                stream.write(
                    json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
                )

    def report(self):
        result = summary(self.stats["total"])
        for kind in ("group", "scene", "episode"):
            result[kind] = {
                k.split("/", 1)[1]: summary(v)
                for k, v in self.stats.items()
                if k.startswith(kind + "/")
            }
        result["latency_ms"] = {k: percentiles(v) for k, v in self.times.items()}
        return result


def continuation(batch, lookahead):
    geo = batch.inputs["geometry"]
    direction = torch.tensor(
        np.stack([x["continuation"] for _, x in batch.records]), device=geo.device
    )
    scores = (geo[:, :, 8:11] * direction[:, None]).sum(-1) - (
        geo[:, :, 7] - lookahead
    ).abs()
    scores = scores.masked_fill(~batch.inputs["valid"], -torch.inf)
    return torch.nn.functional.pad(scores, (0, 1), value=-10.0)


@torch.inference_mode()
def evaluate(net, data, adapt=None, stream=None, direction=False):
    net.eval()
    if adapt:
        adapt.model.eval()
    metrics = Metrics()
    simple = Metrics()
    for memory, batch in data.batches():
        device = memory.xyz.device
        timer = Timer(device, stream is not None)
        batch.to(device)
        timer.mark("transfer")
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda" and data.c["training"]["precision"] == "bf16",
        ):
            m = adapt(memory)[0] if adapt else memory
            out = net(m, batch.inputs, timer)
        for name, value in timer.times.items():
            metrics.times["batch_" + name].append(value)
        metrics.update(m, batch, out.logits, out.diagnostics["region_weights"], stream)
        if direction:
            simple.update(
                m, batch, continuation(batch, data.c["labels"]["lookahead_m"])
            )
    return metrics.report(), simple.report() if direction else None


def headline(report):
    return {
        k: v
        for k, v in report.items()
        if k not in ("scene", "episode", "latency_ms", "group")
    }


if __name__ == "__main__":
    p = parser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--split", choices=SPLITS, default="val_unseen")
    args = p.parse_args()
    c = config(args.config)
    net, adapt = restore(args.checkpoint, c, "cuda")
    data = Dataset(c, args.split, "cuda")
    out = args.checkpoint.parent
    with gzip.open(
        out / f"{args.split}-predictions.jsonl.gz", "wt", compresslevel=2
    ) as f:
        report, baseline = evaluate(net, data, adapt, f, True)
    write(out / f"{args.split}-teacher.json", report)
    write(out / f"{args.split}-direction.json", baseline)
    print(args.split, headline(report), headline(baseline))
