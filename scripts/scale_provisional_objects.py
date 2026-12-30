"""Fuse detector observations. Outputs are hypotheses, never official labels."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from scale_landmark_observations import PROMPTS

# Exact aliases and explicitly declared category groups for comparison to HM3DSem.
GROUPS = {
    "sofa": ("couch", "loveseat"), "bed": ("double bed", "single bed", "bunk bed"),
    "chair": ("dining chair", "office chair", "armchair", "lounge chair"),
    "lamp": ("wall lamp", "ceiling lamp", "table lamp", "floor lamp", "desk lamp"),
    "sink": ("washbasin", "kitchen sink", "bathroom sink"),
    "refrigerator": ("fridge",), "television": ("tv",),
    "table": ("dining table", "coffee table", "side table"),
    "picture": ("photo", "painting", "art frame", "picture frame", "photograph"),
    "potted plant": ("plant", "decorative plant", "houseplant"),
    "cabinet": ("kitchen cabinet", "bathroom cabinet", "kitchen lower cabinet", "display cabinet"),
    "bookshelf": ("bookcase",), "vase": ("flower vase",), "stairs": ("staircase",),
}
ALIAS = {k: k for k in PROMPTS}
ALIAS.update({alias: k for k, group in GROUPS.items() for alias in group})


def canonical(tag):
    return ALIAS.get(tag.lower().strip())


def clusters(records, threshold=.35, radius=.60):
    # Anchor at the most confident surface hit. A second camera direction
    # from the same physical point does not count as independent support.
    proposals = []
    for r in sorted(records, key=lambda row: -row["score"]):
        if r["score"] < threshold:
            continue
        tag = canonical(r["name"])
        if tag is None:
            continue
        nearby = [(math.dist(r["position"], c["position"]), i) for i, c in enumerate(proposals)
                  if c["category"] == tag]
        dist, idx = min(nearby, default=(math.inf, None))
        if dist > radius:
            proposals.append(dict(category=tag, position=r["position"], score=r["score"], mask=r.get("mask"),
                                  evidence=[r["view"]], sites=[r["site"]]))
        else:
            c = proposals[idx]
            c["evidence"].append(r["view"])
            if r["site"] not in c["sites"]:
                c["sites"].append(r["site"])
    return proposals


def learn_room_votes(reference, excluded):
    """Estimate instance-level category/room association outside every evaluation building."""
    distribution = defaultdict(Counter)
    rooms = Counter()
    train = []
    for p in sorted(reference.glob("0*/map.json")):
        if p.parent.name in excluded:
            continue
        row = json.loads(p.read_text())
        if row["scene"] != p.parent.name or row["scene"] in excluded:
            raise ValueError("Held-out building in room vocabulary")
        train.append(row["scene"])
        for tag, room in row["labels"].values():
            category = canonical(tag)
            name = row["rooms"].get(str(room))
            if category and name:
                distribution[category][name] += 1
                rooms[name] += 1
    if not train or not rooms:
        raise ValueError("Need independent training rooms")
    total = sum(rooms.values())
    priors = {name: n/total for name, n in rooms.items()}
    # Shrink sparse co-occurrences toward the base rate.
    likelihood = {tag: {name: math.log((hist[name]+8*prior)/(sum(hist.values())+8)/prior)
                         for name, prior in priors.items()} for tag, hist in distribution.items()}
    return dict(buildings=train, priors=priors, likelihood=likelihood)


def room_votes(obj, objects, model):
    evidence = {}
    for q in objects:
        d = math.dist(q["position"], obj["position"])
        if d <= 2.5 and q["category"] in model["likelihood"]:
            strength = q["score"] * math.exp(-d/1.5)
            key = q["category"]
            evidence[key] = max(evidence.get(key, 0.), strength)
    if not evidence:
        return None
    logits = {room: math.log(prior) + sum(model["likelihood"][tag][room]*weight
                                         for tag, weight in evidence.items())
              for room, prior in model["priors"].items()}
    order = sorted(logits, key=logits.get, reverse=True)
    return dict(name=order[0], margin=logits[order[0]]-logits[order[1]], evidence=list(evidence))


def propose(source, maps, out):
    files = sorted(source.glob("0*.json"))
    if not files:
        raise ValueError("Missing observations")
    model = learn_room_votes(maps, {p.stem for p in files})
    (out/"room-model.json").write_text(json.dumps(model))
    for p in files:
        rows = json.loads(p.read_text())
        objects = clusters(rows)
        for obj in objects:
            obj["room"] = room_votes(obj, objects, model)
        result = dict(scene=p.stem, status="provisional", objects=objects, observations=len(rows))
        (out/p.name).write_text(json.dumps(result, indent=2))
        print(p.stem, len(rows), len(objects), sum(len(o["sites"]) >= 2 for o in objects), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "maps", "out"):
        parser.add_argument(field, type=Path)
    propose(**vars(parser.parse_args()))
