"""Measure where automatic ScaleVLN observations intersect narrated training walks.

These are category co-occurrences. A visible object need not be the intended
instance, and the last object mentioned need not be the goal. No training labels
or episodes are emitted.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from zipfile import ZipFile

from cognitive_vln.map_policy.scale_navigation import NAMES
from index_scale_routes import TRAIN, records
from scale_auto_labels import input_attributes, publish, read
from scale_provisional_objects import ALIAS, canonical


# Match the detector vocabulary. Exclude "step" (a verb as well as a noun)
# and "tv stand" (furniture) from matches for stairs and television.
WORDS = {**NAMES, **ALIAS}
WORDS.update({"step": None, "tv stand": None})
PATTERN = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in sorted(
    WORDS, key=lambda s: (-len(s), s))) + r")\b")


def mentions(text):
    result = []
    for match in PATTERN.finditer(text.lower()):
        name = WORDS[match[0]]
        category = canonical(name) if name else None
        if category:
            result.append(category)
    return result


def observations(sample, rows):
    """Bind each camera to its exact source pose. Never snap through a wall."""
    ground = {}
    for row in rows:
        if row["included"]:
            x, y, z = row["pose"][3:12:4]
            if row["image_id"] in ground:
                raise ValueError("Duplicate graph ID")
            ground[row["image_id"]] = (x, z, -y)
    poses = set(ground.values())
    sites = {}
    for camera in sample["cameras"]:
        p = tuple(camera["ground"])
        if p not in poses or sites.setdefault(camera["site"], p) != p:
            raise ValueError("Observation is not at the stated graph site")
    points = {p: (set(), set()) for p in sites.values()}
    for obj in sample["objects"]:
        for key in obj["sites"]:
            raw, high = points[sites[key]]
            raw.add(obj["category"])
            if obj["reliability"] >= .8:
                high.add(obj["category"])
    return {k: points.get(p) for k, p in ground.items()}


class Overlap:
    def __init__(self):
        self.counts = Counter()
        self.last = Counter()
        self.end = Counter()
        self.hits = Counter()

    def add(self, words, path, level):
        # The four directions at the same site give a single set of names.
        witnessed = [site[level] for site in path if site is not None]
        counts = self.counts
        counts["routes"] += 1
        counts["observed"] += bool(witnessed)
        counts["end_observed"] += path[-1] is not None
        if not words:
            return
        counts["mentioned"] += 1
        counts["overlap"] += any(name in site for site in witnessed for name in words)
        a, b = words[0], words[-1]
        if a != b:
            counts["distinct_boundary"] += 1
            first = [i for i, site in enumerate(witnessed) if a in site]
            last = [i for i, site in enumerate(witnessed) if b in site]
            if first and last:
                forward, reverse = first[0] < last[-1], last[0] < first[-1]
                relation = ("both" if reverse else "forward") if forward else (
                    "reverse" if reverse else "same_site")
                counts[relation] += 1
        if path[-1] is not None:
            counts["end_with_mention"] += 1
            counts["last_at_end"] += b in path[-1][level]
            self.last[b] += 1
            self.hits[b] += int(b in path[-1][level])
            self.end.update(path[-1][level])

    def summary(self):
        # Exact expectation for permuting observed endpoints within this
        # building, preserving category frequency and endpoint popularity.
        n = self.counts["end_with_mention"]
        expected = sum(v*self.end[k] for k, v in self.last.items())/n if n else 0.
        return dict(self.counts, permuted_hits=expected)


def run(source, audit, physical, archive, out):
    cfg = read(source/"settings.json")
    if cfg["inputs"]["archive"] != input_attributes(archive):
        raise ValueError("Archive changed after rendering")
    checked = read(audit/"audit.json")
    keys = set(checked["per_scene"])
    if (not keys or not keys <= set(cfg["scenes"]) or checked["geometry"]["counts"]["outside_box"]
            or len(keys) != checked["geometry"]["scenes"]):
        raise ValueError("Invalid projection audit")
    census = read(physical/"result.json")
    if census["archive_entry"] != TRAIN or census["codes"][0] != "usable_geometry":
        raise ValueError("Wrong source for geometry flags")
    per_scene = {k: [Overlap(), Overlap()] for k in keys}
    totals = {k: Counter() for k in census["scenes"]}
    with ZipFile(archive) as z:
        lookup = {}
        for key in sorted(keys):
            scene = read(source/"provisional"/(key+".json"))
            if (scene["scene"] != key or scene["source"]["sha"] != cfg["revision"]
                    or scene["status"] != "provisional" or scene["hard_targets"] is not False
                    or len(scene["objects"]) != checked["per_scene"][key]["counts"]["landmarks"]):
                raise ValueError("Unverified automatic map")
            rows = json.loads(z.read(f"r2r_preprocess_data/connectivity/{key}_connectivity.json"))
            lookup[key] = observations(scene, rows)
        with z.open(TRAIN) as stream:
            for i, (record, code) in enumerate(zip(records(stream), (physical/"physical.bin").read_bytes(),
                                                    strict=True)):
                if i % 100000 == 0:
                    if (out/"user-paused.json").exists() or (source/"user-paused.json").exists():
                        raise RuntimeError("Paused")
                    print(i, len(keys), flush=True)
                key = record["scan"]
                totals[key][census["codes"][code]] += 1
                if code or key not in lookup:
                    continue
                text, = record["instructions"]
                words = mentions(text)
                path = [lookup[key][node] for node in record["path"]]
                for level, count in enumerate(per_scene[key]):
                    count.add(words, path, level)
    if totals != census["scenes"]:
        raise ValueError("Archive differs from the physical replay")
    report = {}
    for level, name in enumerate(("all", "high")):
        data = {key: counts[level].summary() for key, counts in per_scene.items()}
        total = Counter()
        for key, row in data.items():
            if row["routes"] != totals[key]["usable_geometry"]:
                raise ValueError("Mismatch with building replay")
            total.update(row)
        by_category = {}
        for counts in per_scene.values():
            group = counts[level]
            for word, n in group.last.items():
                by_category.setdefault(word, Counter()).update(
                    observed=n, actual=group.hits[word],
                    permuted_hits=n*group.end[word]/group.counts["end_with_mention"])
        report[name] = dict(total=total, per_scene=data, by_category=by_category)
        print(name, total)
    publish(out/"overlap.json", dict(scenes=len(keys), expected=len(cfg["scenes"]), **report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "audit", "physical", "archive", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
