"""Add unseen public training paths on the same verified MP3D maps.

The original Gemini text and heading come from the author release. Only the
MP3D path projection and navigation labels are computed locally.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
import random
import sys

from cognitive_vln.map_policy.auxiliary import route_key
from cognitive_vln.map_policy.config import read
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from keypoint_augment import normalized
from keypoint_gemini import (ATTRIBUTION, annotations, assess, map_evidence, orientation,
                             spans, tokenizer)
from keypoint_paths import PointIndex
from keypoint_transfer_pool import targets
from keypoint_wait import exit_if_paused
from rxr_fit_pool import jobs


def previous_examples(catalog, scene, index):
    endpoints, identifiers, texts = set(), set(), set()
    for source in ("gemini", "marky"):
        p = catalog / "pool" / source / (scene + ".jsonl")
        if p.is_file():
            with p.open() as stream:
                for row in map(json.loads, stream):
                    endpoints.add((row["node"], int(index.rows[row["labels"][-1]])))
                    identifiers.add(row["id"].split("/")[-1])
                    texts.add(normalized(row["text"]))
    return endpoints, identifiers, texts


def replay(index, output):
    """Check the indices consumed by the trainer against physical node IDs."""
    nodes = [output["node"]]
    for label, choices in zip(output["labels"], output["choices"], strict=True):
        if label not in choices:
            raise ValueError("No legal target")
        nodes.extend(index.path(nodes[-1], int(index.rows[label])))
    if (not 3 <= len(nodes) <= 118 or output["labels"][-1] not in output["sites"]
            or index.column[nodes[0]] in output["sites"]
            or not set(output["choices"][-1]) <= set(output["sites"])):
        raise ValueError("Invalid terminal supervision")
    return nodes


def pack(job):
    out, align, catalog, sc, offsets, reserved, expected = job
    exit_if_paused(out.parent)
    cfg = read(catalog / "base-config.json")
    graph = GeometryGraph.load(cfg, sc)
    index = PointIndex(graph)
    names = map_evidence(cfg, sc, graph)
    known, identifiers, texts = previous_examples(catalog, sc, index)
    commands = jobs(sc)
    humans = {route_key(sc, e["start"], e["goal"]) for _, e in commands}
    texts.update(normalized(e["text"]) for _, e in commands)
    routes = {}
    with (align / (sc + ".jsonl")).open() as f:
        for r in map(json.loads, f):
            path = tuple(r["path"])
            if sc != r["scene"] or path in routes or len(path) != len(r["anchors"]):
                raise ValueError("Invalid panorama assignment")
            routes[path] = r
    if len(routes) != expected:
        raise ValueError("Incomplete projected paths")
    c = Counter()
    cached, evidence, used, examples, unique = {}, Counter(), set(), [], set()
    places, actions = set(), Counter()
    rng = random.Random("panorama/" + sc)
    sample_rng = random.Random("review/" + sc)
    tok = tokenizer()
    with (out / (sc + ".jsonl")).open("x") as dest:
        for x in annotations(sc, offsets):
            c["input"] += 1
            if c["input"] % 1000 == 0:
                exit_if_paused(out.parent)
            path = tuple(x["path"])
            if path not in routes:
                c["no_projection"] += 1
                continue
            r = routes[path]
            nodes = r["nodes"]
            if (x["instr_id"] in identifiers or (nodes[0], nodes[-1]) in known
                    or route_key(sc, r["poses"][0], r["poses"][-1]) in humans):
                c["previous"] += 1
                continue
            if path not in cached:
                cached[path] = targets(index, nodes, r["stops"], rng)
                if cached[path] and replay(index, cached[path]) != nodes:
                    raise ValueError("Physical execution differs from the source path")
            y = cached[path]
            if not y:
                c["changed_path"] += 1
                continue
            text = tok.decode(x["instr_encoding"])
            theta = x["heading"]
            rotation = orientation(theta)
            kind, proof = assess(text, math.degrees(theta), r, r["poses"], graph.xyz, names)
            # New ranking tasks need at least one map-grounded cue.
            if not proof or not proof["landmark_steps"]:
                c["reject_" + kind] += 1
                continue
            if tok.encode(text).ids != x["instr_encoding"]:
                c["reject_roundtrip"] += 1
                continue
            cmd = normalized(text)
            if not cmd or cmd in reserved or cmd in texts:
                c["duplicate_or_reserved"] += 1
                continue
            texts.add(cmd)
            identifiers.add(x["instr_id"])
            item = dict(id=f"panorama/{sc}/" + x["instr_id"], text=text, rotation=rotation, **y)
            print(json.dumps(item, separators=(",", ":")), file=dest)
            c.update(kept=1, multi=int(len(y["labels"]) > 1), points=len(y["labels"]),
                     edges=len(nodes)-1, words=len(text.split()))
            evidence[kind] += 1
            used.add(tuple(nodes))
            unique.add(path)
            places.add((nodes[0], nodes[-1]))
            actions[len(y["labels"])] += 1
            if len(examples) < 3 or sample_rng.randrange(c["kept"]) < 3:
                row = dict(id=item["id"], text=text, nodes=nodes, path=path, kind=kind,
                           heading=theta, landmarks=[(t, sorted(names[nodes[t]]))
                                                       for _, t in proof["landmark_steps"]], **proof)
                if len(examples) < 3:
                    examples.append(row)
                else:
                    examples[sample_rng.randrange(3)] = row
    c.update(routes=len(used), paths=len(unique), endpoints=len(places), scenes=int(bool(used)))
    if c["input"] != sum(v for k, v in c.items() if k.startswith("reject_") or k in
                         ("previous", "no_projection", "changed_path", "duplicate_or_reserved", "kept")):
        raise ValueError("Unaccounted annotations")
    return sc, c, evidence, actions, examples


def prepare(base, catalog, align, out):
    cfg = read(base / "data/config.json")
    roster = read(base / "english-original.json")
    train = set(roster["train"])
    paths = read(align / "alignment.json")
    bounds, n = spans(train)
    if (train & set(roster["unseen"]) or n != paths["input"] or set(bounds) != set(paths["scenes"])
            or cfg != read(catalog / "base-config.json") or cfg["navigation"]["success_m"] != 3
            or cfg["policy"]["edge_budget"] != 117):
        raise ValueError("Wrong training split, source or physical task")
    with gzip.open(Path(cfg["data"]["gt_root"]) / "val_seen/val_seen.json.gz") as stream:
        reserved = {normalized(e["instruction"]["instruction_text"]) for e in json.load(stream)["episodes"]}
    held = set(roster["held_out_rxr"])
    reserved.update(normalized(e["text"]) for sc in train for _, e in jobs(sc) if e["id"] in held)
    reserved.update(normalized(row["text"]) for rows in read(catalog.parent / "scale-ordered/commands.json").values()
                    for row in rows if row["source"] == "heldout")
    out.mkdir()
    tasks = [(out, align, catalog, sc, bounds[sc], reserved, paths["scenes"][sc].get("aligned", 0))
             for sc in sorted(bounds)]
    total, kinds, lengths = Counter(), Counter(), Counter()
    scenes, samples = {}, []
    with ProcessPoolExecutor(3) as pool:
        for scene, counts, proof, hist, some in pool.map(pack, tasks):
            exit_if_paused(out.parent)
            total.update(counts)
            kinds.update(proof)
            lengths.update(hist)
            scenes[scene] = counts
            samples.extend(some)
            print(scene, counts["kept"], counts["routes"], total["kept"], flush=True)
    if total["input"] != n or not total["kept"] or total["kept"] != sum(kinds.values()):
        raise ValueError("Incomplete release")
    info = dict(parent=str(base), catalog=str(catalog), source=ATTRIBUTION, split="train",
                totals=total, evidence=kinds, lengths=lengths, scenes=scenes)
    (out / "samples.json").write_text(json.dumps(samples, indent=1))
    (out / "verified.json").write_text(json.dumps(info, indent=1))
    print(total, kinds, lengths)


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
