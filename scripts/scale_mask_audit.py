"""Audit complete predicted masks with independent, pose-matched instance renders."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scale_provisional_objects import canonical


def assess(landmark, mask, instances, labels, boxes, rooms):
    if not mask.any() or mask.shape != instances.shape:
        raise ValueError("Missing or misaligned mask")
    ids = instances[mask]
    hist = np.bincount(ids.astype(int))
    i = int(hist.argmax())
    tag, region = labels.get(str(i), (None, None))
    overlap = int(hist[i])/int(mask.sum())
    matched = bool(tag and canonical(tag) == landmark["category"] and overlap >= .5)
    box = boxes.get(str(i))
    delta = np.abs(np.subtract(landmark["position"], box[:3])) if box else None
    near = bool(box and np.all(delta <= np.array(box[3:])/2+.2))
    room = rooms.get(str(region))
    vote = landmark.get("room") or {}
    return dict(category=landmark["category"], name=tag, score=landmark["score"], support=len(landmark["sites"]),
                visible=int(i), overlap=overlap, matched=matched, placed=matched and near,
                image=landmark["evidence"][0], mask=landmark["mask"], room=room, vote=vote.get("name"),
                room_margin=vote.get("margin"), room_assessed=bool(matched and near and room and vote),
                room_hit=bool(matched and near and room and vote.get("name")==room))


def collect(proposals, observations, truth, source):
    rows, visible = [], set()
    trained = set(json.loads((proposals/"room-model.json").read_text())["buildings"])
    for folder in sorted(truth.glob("0*")):
        key = folder.name
        if key in trained:
            raise ValueError("Room model saw a reference scene")
        ref = json.loads((source/key/"map.json").read_text())
        objects = json.loads((proposals/(key+".json")).read_text())["objects"]
        images = {p.stem: np.asarray(Image.open(p)) for p in folder.glob("*.png")}
        for frame in images.values():
            for i in np.flatnonzero(np.bincount(frame.ravel().astype(int)) >= 512):
                name = ref["labels"].get(str(i), [""])[0]
                if canonical(name):
                    visible.add((key,int(i)))
        for o in objects:
            mask = np.asarray(Image.open(observations/o["mask"])).astype(bool)
            row = assess(o, mask, images[o["evidence"][0]], ref["labels"], ref["boxes"], ref["rooms"])
            rows.append(dict(scene=key, **row))
    if not rows or not visible:
        raise ValueError("No comparable observations")
    return rows, visible


def metrics(rows, visible):
    classes = Counter(x["category"] for x in rows)
    hits = Counter(x["category"] for x in rows if x["placed"])
    unique = {(r["scene"],r["visible"]) for r in rows if r["placed"]}
    return dict(n=len(rows), mask=sum(r["matched"] for r in rows), placed=sum(hits.values()),
                unique=len(unique), seen=len(visible), recovered=len(unique & visible),
                room_assessed=sum(r["room_assessed"] for r in rows), room_hit=sum(r["room_hit"] for r in rows),
                by_class={k:[hits[k],n] for k,n in classes.most_common()})


def audit(proposals, observations, truth, source, out):
    rows, visible = collect(proposals, observations, truth, source)
    results = dict(all=metrics(rows, visible), high=metrics([r for r in rows if r["score"] >= .60], visible),
                   multi=metrics([r for r in rows if r["support"] >= 2], visible))
    (out/"mask-rows.json").write_text(json.dumps(rows, indent=2))
    (out/"mask-metrics.json").write_text(json.dumps(results, indent=2))
    for key, r in results.items():
        print(key, {k:v for k,v in r.items() if k != "by_class"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("proposals", "observations", "truth", "source", "out"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
