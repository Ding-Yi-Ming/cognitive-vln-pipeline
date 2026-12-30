"""Calibrate landmark reliability on separate HM3D training buildings."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from scale_mask_audit import collect, metrics
from scale_provisional_objects import ALIAS

TAGS = tuple(sorted(set(ALIAS.values())))


def features(obj, detection):
    score = np.clip(obj["score"], .001, .999)
    x1, y1, x2, y2 = detection["box"]
    box = max(1, (x2-x1)*(y2-y1))
    size = np.subtract(detection["high"], detection["low"])
    return [math.log(score/(1-score)), math.log(len(obj["sites"])),
            float(min(x1, y1, 384-x2, 384-y2) <= 2),
            math.log(detection["pixels"]/1000), detection["pixels"]/box,
            detection["distance"], math.log(max(.01, np.linalg.norm(size))),
            *[float(k == obj["category"]) for k in TAGS]]


def fit(rows, y):
    x = np.asarray(rows, dtype=float)
    center, scale = x.mean(0), np.maximum(x.std(0), .25)
    z = np.column_stack((np.ones(len(rows)), (x-center)/scale))
    truth = np.array(y, dtype=float)
    if not 0 < truth.sum() < len(truth):
        raise ValueError("Need both reliable and unreliable examples")

    def criterion(w):
        s = z @ w
        loss = np.logaddexp(0., s).sum()-truth@s+4*w[1:]@w[1:]
        grad = z.T@(expit(s)-truth)
        grad[1:] += 8*w[1:]
        return loss, grad

    r = minimize(criterion, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not r.success:
        raise ValueError(r.message)
    return dict(center=center.tolist(), scale=scale.tolist(), w=r.x.tolist(), categories=TAGS)


def predict(rows, model):
    z = (np.asarray(rows)-model["center"])/model["scale"]
    return expit(model["w"][0] + z @ model["w"][1:])


def raw(proposals, observations):
    result = {}
    for p in sorted(proposals.glob("0*.json")):
        objs = json.loads(p.read_text())["objects"]
        source = {row["mask"]:row for row in json.loads((observations/p.name).read_text())}
        result[p.stem] = {obj["mask"]:features(obj, source[obj["mask"]]) for obj in objs}
    return result


def calibrate(train, images, trial, maps, out):
    old = raw(train, images)
    new = raw(trial/"hypotheses", trial/"observations")
    if old.keys() & new.keys():
        raise ValueError("Calibration overlap")
    examples = json.loads((train/"mask-rows.json").read_text())
    model = fit([old[row["scene"]][row["mask"]] for row in examples], [row["placed"] for row in examples])
    model["training"] = sorted({r["scene"] for r in examples})
    (out/"model.json").write_text(json.dumps(model, indent=2))
    scores = {key:dict(zip(group, predict(list(group.values()), model))) for key, group in new.items()}
    (out/"predictions.json").write_text(json.dumps(scores, indent=2))
    # Read the withheld human masks only after the model and predictions are fixed.
    rows, visible = collect(trial/"hypotheses", trial/"observations", trial/"label", maps)
    for r in rows:
        r["estimate"] = scores[r["scene"]][r["mask"]]
    stats = {}
    for threshold in (.6, .8):
        baseline = [r for r in rows if r["score"] >= threshold]
        fitted = sorted(rows, key=lambda r:-r["estimate"])[:len(baseline)]
        for name, sample in (("raw",baseline), ("fitted",fitted)):
            m = metrics(sample, visible)
            stats[f"{name}-{threshold}"] = m
            print(name, threshold, {k:v for k,v in m.items() if k!="by_class"}, flush=True)
    (out/"results.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "images", "trial", "maps", "out"):
        parser.add_argument(name, type=Path)
    calibrate(**vars(parser.parse_args()))
