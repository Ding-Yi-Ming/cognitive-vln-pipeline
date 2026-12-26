"""Training-only expansion for the same full-map rolling keypoint policy."""
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import replace
from types import SimpleNamespace

import torch

from cognitive_vln.map_policy.config import read
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.rollout import Start
from cognitive_vln.static_map.common import load
from keypoint_alignment import match_batches
from keypoint_model import KeypointMap, KeypointMaps
from keypoint_paths import PointIndex
from keypoint_supervision import prepare
from rxr_scratch_batches import BATCH, Pool, schedule


TURN = re.compile(r"\b(?:turn|take|go|walk|head)(?: to)?(?: a| the| your)? (left|right|around)\b", re.I)


def align_events(row, graph, landmarks):
    """Find one chronological witness for the spoken turns and landmark mentions.

    Landmarks are pairs of text offsets and possible route positions. The earliest
    feasible match leaves the largest suffix for later events. A landmark can
    coincide with a turn, but two spoken turns consume different departures.
    """
    turns = {"left": [], "right": [], "around": []}
    prev = row["heading"]
    for t, (a, b) in enumerate(zip(row["nodes"], row["nodes"][1:])):
        dx, _, dz = graph.xyz[b] - graph.xyz[a]
        angle = math.degrees(math.atan2(dx, -dz))
        turn = (angle - prev + 180) % 360 - 180
        prev = angle
        if -160 <= turn <= -28:
            turns["left"].append(t)
        if 28 <= turn <= 160:
            turns["right"].append(t)
        if abs(turn) >= 125:
            turns["around"].append(t)
    events = [(m.start(), True, turns[m[1].lower()]) for m in TURN.finditer(row["text"])]
    events.extend((offset, False, choices) for offset, choices in landmarks)
    progress, last_turn = 0, -1
    matches = []
    for offset, steering, choices in sorted(events):
        earliest = max(progress, last_turn + 1) if steering else progress
        progress = min((j for j in choices if earliest <= j < len(row["nodes"])), default=None)
        if progress is None or not 0 <= offset < len(row["text"]):
            return None
        if steering:
            last_turn = progress
        else:
            matches.append([offset, progress])
    return matches


class ExpandedMaps(KeypointMaps):
    def __init__(self, c, english, device):
        super().__init__(c, english, device, scratch=True)
        self.auxiliary = {}

    def add_building(self, folder, scene):
        if scene in self.allowed | self.unseen or scene[6:] in self.allowed | self.unseen:
            raise ValueError("Overlapping ScaleVLN building")
        graph = GeometryGraph.load({"run": str(folder)}, scene)
        file = folder / "data/scale" / scene / "map.pt"
        data = load(file)
        m = data["memory"]
        n = len(graph.ids)
        if (data["scene"] != scene or data["ids"][:n] != graph.ids
                or m["flags"][:, 0].nonzero().flatten().tolist() != list(range(n))
                or not torch.equal(m["xyz"][:n], torch.as_tensor(graph.xyz))
                or not torch.equal(m["regions"], data["index"]["region_rows"])
                or not torch.isfinite(m["descriptions"]).all()):
            raise ValueError(f"Geometry and semantic rows disagree in {scene}")
        arcs = m["links"][:, m["link_features"][:, -1] == 0]
        if set(map(tuple, arcs.T.tolist())) != {(i, j) for i, adj in graph.links.items() for j in adj}:
            raise ValueError(f"Wrong geometry edges in {scene}")
        idx = PointIndex(graph)
        # None of the legacy center assignments, encoded maps or labels enter the reader.
        fields = ("xyz", "kind", "valid", "regions", "descriptions", "flags", "links",
                  "link_features", "link_counts", "members")
        tensors = {k: m[k].to(self.device) for k in fields}
        self.memories[scene] = KeypointMap(
            scene=scene, ids=data["ids"], index=idx, rows=torch.as_tensor(idx.rows, device=self.device),
            approach=tensors["flags"][:, 1].bool(), local=None, topology=None, **tensors,
        )
        self.allowed.add(scene)
        self.graphs[scene] = graph
        self.auxiliary[scene] = file

    def map_input(self, scene):
        if scene in self.auxiliary:
            return load(self.auxiliary[scene])
        return super().map_input(scene)


def scale_demo(scene, row, words, graph, cache):
    nodes, stops = row["nodes"], set(row["stops"])
    if (not 3 <= len(nodes) <= 118 or nodes[0] in stops or nodes[-1] not in stops
            or not stops <= graph.links.keys() or not math.isfinite(row["heading"])):
        raise ValueError("Invalid route, heading or terminal set")
    # Only the final contiguous suffix counts as arrival, not an earlier pass.
    t = len(nodes) - 1
    while nodes[t-1] in stops:
        t -= 1
    angle = math.radians(row["heading"]) / 2
    prefix = nodes[:t+1]
    samples = [dict(node=u) for u in prefix]
    samples[0].update(start=nodes[0], label={"route": nodes},
                      initial_rotation=[0., -math.sin(angle), 0., math.cos(angle)])
    seg = SimpleNamespace(scene=scene, eid=row["id"], words=words, samples=samples,
                          events=[(None, u) for u in prefix])
    demo = prepare(seg, graph, cache, nodes)
    if tuple(nodes) != demo.route or demo.terminal_start != t:
        raise ValueError("Executor changed the checked command")
    return demo


def training_words(root, scene, rows):
    words = torch.load(root / "data/words" / f"train-{scene}.pt", map_location="cpu",
                       weights_only=True, mmap=True)
    if len(rows) != len(words):
        raise ValueError("Incorrect cache size")
    for row in rows:
        text, w = words.pop(row["id"])
        if text != row["text"] or not len(w) or w.shape[1] != 768 or w.requires_grad:
            raise ValueError("Text features do not match the checked instruction")
        yield row, w


def shards(items, count, seed):
    """A building contributes each epoch. No repeats until a complete cycle."""
    items = sorted(items)
    random.Random(seed).shuffle(items)
    return [items[i::count] for i in range(count)]


def expansion(folder, core, maps, stops, *, sample=None):
    root = folder if sample is None else sample
    commands = read(root / "commands.json")
    semantics = {r["scene"] for r in read(folder / "data/scale/replay.json")["scenes"]}
    geometry = {r["scene"] for r in read(folder / "data/scale/extra.json")["scenes"]}
    if semantics & geometry or (sample is None and set(commands) != maps.allowed | semantics | geometry):
        raise ValueError("Wrong training buildings")
    variants, held = {}, defaultdict(list)
    tasks, counts = {}, Counter()
    originals = {i: d for p in core.values() for i, d in p.demos.items()}
    for k, (scene, rows) in enumerate(commands.items()):
        extra = scene in semantics | geometry
        if extra:
            maps.add_building(folder, scene)
        cache = {}
        for row, words in training_words(root, scene, rows):
            i, kind = row["id"], row["source"]
            if not i.startswith(kind + "/") or i in stops:
                raise ValueError("Incorrect command ID or collision with another source")
            if extra:
                if (kind not in {"scale", "geometry", "landmarks"}
                        or i.split("/")[1] != scene or (scene in geometry and kind != "geometry")):
                    raise ValueError("Semantic claim on an unlabelled map")
                if kind == "scale":
                    marks = row["landmark_steps"]
                    fixed = [(offset, [t]) for offset, t in marks]
                    if len(marks) < 2 or align_events(row, maps.graphs[scene], fixed) != marks:
                        raise ValueError("ScaleVLN event sequence changed after command review")
                tasks[i] = scale_demo(scene, row, words, maps.graphs[scene], cache)
                stops[i] = set(row["stops"])
            else:
                ref = row["original"]
                if ref not in originals and ref in core["rxr"].over_budget and kind == "rewrite":
                    continue
                d = originals[ref]
                if scene != d.scene or i != kind + "/" + ref:
                    raise ValueError("Paraphrase changed route or scene")
                if kind == "heldout":
                    held[scene].append(Start(ref, d.route[0], d.samples[0]["initial_rotation"], words))
                elif kind == "rewrite":
                    if re.search(r"\b(?:slightly|the|a|first|second|third) make a (?:left|right) turn\b",
                                 row["text"], re.I):
                        continue
                    variants[ref] = replace(d, eid=i, words=words)
                    stops[i] = stops[ref]
                else:
                    raise ValueError("Unknown rewording source")
            counts[kind] += 1
        if k % 100 == 0:
            print("loaded commands", k, dict(counts), flush=True)
    if sample is None:
        paired = set(map(tuple, read(folder / "paired.json")))
        diagnostic = {(s, a.eid) for s, starts in core["r2r"].starts.items() for a in starts}
        if (len(paired) != 512 or not paired <= diagnostic
                or paired != {(s, a.eid) for s, starts in held.items() for a in starts}):
            raise ValueError("Held-out grammar requires matching original training probes")
    return variants, tasks, Pool({}, {}, {}, dict(held)), counts


def epoch_pools(core, variants, tasks, epoch):
    result = {}
    for source, pool in core.items():
        # In addition to every natural instruction, add the same physical labels
        # for one quarter of the distinct rewrites, rotating without replacement.
        extra = {i: variants[i] for i in shards(variants.keys() & pool.demos.keys(), 4, source)[(epoch-1) % 4]}
        demos = {**pool.demos, **{d.eid: d for d in extra.values()}}
        texts = {**pool.texts, **{d.eid: d.words for d in extra.values()}}
        routes = {key: ids + [extra[i].eid for i in ids if i in extra] for key, ids in pool.routes.items()}
        result[source] = Pool(demos, texts, routes, pool.starts)
    by_scene = defaultdict(list)
    for i, d in tasks.items():
        by_scene[d.scene].append(i)
    selected = defaultdict(dict)
    for scene, ids in sorted(by_scene.items()):
        if len(ids) < 8:
            raise ValueError("Insufficient grounded routes for rotation")
        name = "geometry" if all(i.startswith("geometry/") for i in ids) else "semantics"
        for i in shards(ids, 8, scene)[(epoch-1) % 8]:
            selected[name][i] = tasks[i]
    for name, demos in selected.items():
        result[name] = Pool(demos, {i: d.words for i, d in demos.items()}, {}, {})
    return result


def make_plan(pools, seed):
    ordered = []
    for src, pool in pools.items():
        key = f"{seed}/{src}"
        if pool.routes:
            raw = schedule(pool, key)
        else:
            by_scene = defaultdict(list)
            for i, d in pool.demos.items():
                by_scene[d.scene].append(i)
            raw = []
            for ids in by_scene.values():
                n = math.ceil(len(ids) / BATCH)
                raw.extend((ids[j::n], []) for j in range(n))
            random.Random(key).shuffle(raw)
        batches = match_batches(pool, [(src, b) for b in raw], key + "/poses", source=src)
        ordered.extend(((j + .5) / len(batches), s, b) for j, (s, b) in enumerate(batches))
    return [(s, b) for _, s, b in sorted(ordered)]
