"""Training-only expansion for the same full-map rolling keypoint policy."""
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import islice
from types import SimpleNamespace

import torch

from cognitive_vln.map_policy.config import read
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.rollout import Start
from cognitive_vln.static_map.common import load
from keypoint_alignment import align_events, match_batches
from keypoint_long_routes import first_entry_cost, motion_filter
from keypoint_model import KeypointMap, KeypointMaps, room_edges
from keypoint_paths import PointIndex
from keypoint_supervision import prepare
from rxr_scratch_batches import BATCH, Pool, schedule

LONG_SOURCES = {"composed", "envdrop_geometry"}
GEMINI_CYCLE = 4


class ExpandedMaps(KeypointMaps):
    def __init__(self, c, english, device):
        super().__init__(c, english, device)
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
        base = KeypointMap(
            scene=scene, ids=data["ids"], index=idx, rows=torch.as_tensor(idx.rows, device=self.device),
            approach=tensors["flags"][:, 1].bool(), local=None, native=None, passages=room_edges(data["index"], self.device), **tensors,
        )
        self.memories[scene] = base
        self.allowed.add(scene)
        self.graphs[scene] = graph
        self.auxiliary[scene] = file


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


def packed_words(pairs, device):
    """Transfer frozen features sequentially once, without padding or changing dtype."""
    stream = iter(pairs)
    while batch := list(islice(stream, 512)):
        rows, vectors = zip(*batch, strict=True)
        lengths = [len(w) for w in vectors]
        if len({w.dtype for w in vectors}) != 1:
            raise ValueError("Mixed frozen feature precision")
        packed = torch.cat(vectors).to(device)
        yield from zip(rows, packed.split(lengths), strict=True)


def load_gemini(root, base, maps, stops):
    """Bind the independently screened text, yaw and ordered path as one example."""
    verified = read(root / "verified.json")
    coverage = read(root / "coverage.json")
    meta = read(root / "data/words/metadata.json")
    expected = read(base / "data/words/metadata.json")
    if (coverage != verified["coverage"] or coverage["base"] != str(base)
            or coverage["split"] != "train" or coverage["new_buildings"] != 0
            or any(meta[k] != expected[k] for k in ("repo", "revision", "weights"))
            or any((root / name).stat().st_mtime_ns > (root / "verified.json").stat().st_mtime_ns
                   for name in ("commands.json", "coverage.json", "data/words/metadata.json"))):
        raise ValueError("Unverified or changed Gemini dataset")
    result, routes = {}, set()
    commands = read(root / "commands.json")
    totals = Counter()
    buildings = len(commands)
    for scene in list(commands):
        rows = commands.pop(scene)
        if scene not in maps.allowed or scene in maps.unseen or scene in maps.auxiliary:
            raise ValueError("Gemini route outside the reviewed MP3D training split")
        cache, traces = {}, {}
        for row, words in packed_words(training_words(root, scene, rows), maps.device):
            i = row["id"]
            # Paraphrases often share the exact motion. Share only immutable
            # physical supervision, never their text or their example IDs.
            key = tuple(row["nodes"]), row["heading"], tuple(row["stops"])
            if key not in traces:
                demo = scale_demo(scene, row, words, maps.graphs[scene], cache)
                valid = set(row["stops"])
                traces[key] = demo, valid
            else:
                original, valid = traces[key]
                demo = replace(original, eid=i, words=words)
            angle = math.radians(row["heading"]) / 2
            expected_rotation = [0., -math.sin(angle), 0., math.cos(angle)]
            if (row["source"] != "gemini" or row["scene"] != scene or i in stops
                    or not i.startswith(f"gemini/{scene}/") or demo.cost[0] != row["cost"]
                    or first_entry_cost(demo.route, demo.end, valid) != row["entry_cost"]
                    or math.dist(demo.samples[0]["initial_rotation"], row["rotation"]) > 1.e-6
                    or math.dist(expected_rotation, row["rotation"]) > 1.e-6):
                raise ValueError("Mismatched Gemini demonstration")
            result[i], stops[i] = demo, valid
            routes.add((scene, demo.route))
            totals.update(gemini=1, points=demo.cost[0], edges=len(demo.route)-1)
    if (not result or len(result) != meta["count"] or totals != verified["totals"]
            or coverage["counts"] != {"gemini": len(result)}
            or len(routes) != coverage["routes"] or buildings != coverage["buildings"]):
        raise ValueError("Incomplete Gemini training data")
    return result


def gemini_pass(demos, epoch):
    """Distribute each physical route's variants across a full four-epoch rotation."""
    if epoch < 1:
        raise ValueError("Expected a positive training epoch")
    by_scene = defaultdict(lambda: defaultdict(list))
    for i, demo in demos.items():
        by_scene[demo.scene][demo.route].append(i)
    part = (epoch - 1) % GEMINI_CYCLE
    selected = {}
    for scene, groups in sorted(by_scene.items()):
        rng = random.Random("gemini/" + scene)
        # Contiguous groups + striding balances both scene totals and each
        # route's multiplicity, even for several headings of one physical path.
        routes = sorted(groups)
        rng.shuffle(routes)
        ids = []
        for route in routes:
            variants = sorted(groups[route])
            rng.shuffle(variants)
            ids.extend(variants)
        for i in ids[part::GEMINI_CYCLE]:
            selected[i] = demos[i]
    return selected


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


def load_long_routes(root, core, maps, stops, weights):
    """Add supervised routes to existing training maps without adding any map."""
    metadata = read(root / "data/words/metadata.json")
    coverage = read(root / "coverage.json")
    if (metadata["weights"] != weights or coverage["split"] != "train"
            or set(coverage["counts"]) != LONG_SOURCES):
        raise ValueError("Long-route manifest or language model mismatch")
    original = {i: d for p in core.values() for i, d in p.demos.items()}
    result = defaultdict(dict)
    for scene, rows in read(root / "commands.json").items():
        if scene not in maps.allowed or scene in maps.unseen or scene in maps.auxiliary:
            raise ValueError("Long routes require an existing MP3D training map")
        graph = maps.graphs[scene]
        cache = {}
        for row, words in training_words(root, scene, rows):
            i, kind = row["id"], row["source"]
            if (kind not in LONG_SOURCES or not i.startswith(f"{kind}/{scene}/")
                    or i in stops or not math.isfinite(row["geodesic"]) or row["geodesic"] < 12):
                raise ValueError("Unexpected long-route identity, split or distance")
            demo = scale_demo(scene, row, words, graph, cache)
            valid = set(row["stops"])
            required = first_entry_cost(demo.route, demo.end, valid)
            if (required < 2 or required != row["entry_cost"] or row["cost"] != demo.cost[0]
                    or math.dist(demo.samples[0]["initial_rotation"], row["rotation"]) > 1.e-5):
                raise ValueError("Long-route actions or starting pose changed")
            if kind == "composed":
                a, b = original[row["a"]], original[row["b"]]
                # Verify the true arrival bearing. No teleportation or pose
                # reset at the join, and no intermediate STOP supervision.
                qa, qb = a.samples[-1]["rotation"], b.samples[0]["rotation"]
                if (a.scene != scene or b.scene != scene or a.route[-1] != b.route[0]
                        or a.route + b.route[1:] != demo.route or demo.cost[0] < 4
                        or abs(abs(sum(x*y for x, y in zip(qa, qb, strict=True))) - 1) > 1.e-6
                        or math.dist(a.samples[0]["initial_rotation"], row["rotation"]) > 1.e-5
                        or valid != stops[b.eid] or not valid.isdisjoint(a.route)):
                    raise ValueError("Inconsistent English route join")
            elif motion_filter(row, graph, maps.memories[scene].index):
                raise ValueError("Motion no longer requires a verified detour")
            stops[i] = valid
            result[kind][i] = demo
    counts = {kind: len(rows) for kind, rows in result.items()}
    if counts != coverage["counts"] or sum(counts.values()) != metadata["count"]:
        raise ValueError("Long-route count mismatch")
    return dict(result)


def load_via_routes(root, folder, maps, tasks, stops):
    """Bind checked alternatives to existing training slots outside the model."""
    coverage = read(root / "coverage.json")
    verified = read(root / "verified.json")
    meta = read(root / "data/words/metadata.json")
    base = read(folder / "data/words/metadata.json")
    newest = max((root / name).stat().st_mtime_ns for name in
                 ("coverage.json", "commands.json", "data/words/metadata.json"))
    if (verified["coverage"] != coverage or (root / "verified.json").stat().st_mtime_ns < newest
            or coverage["split"] != "train" or coverage["sample"] or coverage["base"] != str(folder)
            or coverage["reviewed"] != len(maps.auxiliary)
            or any(meta[k] != base[k] for k in ("weights", "repo", "revision"))):
        raise ValueError("Wrong training roster or text features for multi-leg tasks")
    rows = read(root / "commands.json")
    result, counts, costs = {}, Counter(), Counter()
    for scene, entries in rows.items():
        if scene not in maps.auxiliary or scene in maps.unseen or scene[6:] in maps.unseen:
            raise ValueError("Expected an expansion training scene")
        graph = maps.graphs[scene]
        cache = {}
        for row, words in training_words(root, scene, entries):
            old, i, src = row["replaces"], row["id"], row["source"]
            if (src not in ("landmarks", "geometry") or not old.startswith(f"{src}/{scene}/")
                    or old not in tasks or old in result or i != old + "/via" or i in stops
                    or tasks[old].scene != scene or tasks[old].cost[0] != 1
                    or tasks[old].route[-1] != row["nodes"][-1] or set(row["stops"]) != stops[old]):
                raise ValueError("Only a single-keypoint synthetic task with the same goal may change")
            demo = scale_demo(scene, row, words, graph, cache)
            needed = first_entry_cost(demo.route, demo.end, stops[old])
            idx = maps.memories[scene].index
            distance = float(idx.tree(demo.route[0])[0][idx.column[demo.route[-1]]])
            if (needed < 2 or needed != row["entry_cost"] or row["cost"] != demo.cost[0]
                    or distance < 12 or not math.isclose(distance, row["geodesic"], abs_tol=1.e-4)):
                raise ValueError("Route distance or effective supervision mismatch")
            stops[i] = stops[old]
            result[old] = demo
            counts[src] += 1
            costs[str(demo.cost[0])] += 1
    if (counts != coverage["counts"] or costs != coverage["costs"]
            or sum(int(k)*n for k, n in costs.items()) != verified["totals"]["points"]
            or len(result) != meta["count"] or len(rows) != coverage["buildings"]):
        raise ValueError("Multi-leg task counts do not match the training manifest")
    return result


def apply_via_routes(pools, plan, replacements):
    """Swap after sharding and batch matching. Preserve source, scene and all other slots."""
    counts, points, scenes = Counter(), Counter(), set()
    for src, (ids, groups) in plan:
        if src not in ("semantics", "geometry"):
            continue
        pool = pools[src]
        for j, old in enumerate(ids):
            if old not in replacements:
                continue
            d = replacements[old]
            if (groups or d.scene != pool.demos[old].scene or d.eid in pool.demos
                    or d.eid != old + "/via" or d.cost[0] < 2):
                raise ValueError("Replacement changed an unrelated training slot")
            del pool.demos[old], pool.texts[old]
            pool.demos[d.eid], pool.texts[d.eid] = d, d.words
            ids[j] = d.eid
            counts[old.split("/")[0]] += 1
            points[str(d.cost[0])] += 1
            scenes.add(d.scene)
    return dict(counts=dict(counts), keypoints=dict(points), buildings=len(scenes))


def epoch_pools(core, variants, tasks, epoch, *, focus=frozenset(), long_routes=None, gemini=None):
    result = {}
    for source, pool in core.items():
        # Preserve every original and its existing rotation. Long, multi-move
        # instructions also appear halfway through the four-epoch cycle.
        parts = shards(variants.keys() & pool.demos.keys(), 4, source)
        ids = parts[(epoch-1) % 4] + [i for i in parts[(epoch+1) % 4] if i in focus]
        extra = {i: variants[i] for i in ids}
        demos = {**pool.demos, **{d.eid: d for d in extra.values()}}
        texts = {**pool.texts, **{d.eid: d.words for d in extra.values()}}
        routes = {key: ids + [extra[i].eid for i in ids if i in extra] for key, ids in pool.routes.items()}
        result[source] = Pool(demos, texts, routes, pool.starts, raw_starts=pool.raw_starts)
    by_scene = defaultdict(list)
    for i, d in tasks.items():
        by_scene[d.scene].append(i)
    selected = defaultdict(dict)
    for scene, ids in sorted(by_scene.items()):
        if len(ids) < 8:
            raise ValueError("Insufficient grounded routes for rotation")
        name = "geometry" if all(i.startswith("geometry/") for i in ids) else "semantics"
        # Keep the original eight-way schedule intact. Cover every audited
        # ScaleVLN instruction in four epochs without doubling geometry templates.
        parts = shards(ids, 8, scene)
        j = (epoch-1) % 8
        for i in parts[j] + [u for u in parts[(j+4) % 8] if u.startswith("scale/")]:
            selected[name][i] = tasks[i]
    for name, demos in (long_routes or {}).items():
        if name not in LONG_SOURCES or not demos:
            raise ValueError("Unknown or empty long-route source")
        selected[name] = demos
    if gemini:
        portion = gemini_pass(gemini, epoch)
        if portion:
            selected["gemini"] = portion
    for name, demos in selected.items():
        result[name] = Pool(demos, {i: d.words for i, d in demos.items()}, {}, {})
    return result


SCALE_BATCH = 16


def load_prefixes(root, base, via, maps, replacements, stops):
    """Bind only verified shorter demonstrations to the already loaded long ones."""
    verified = read(root / "verified.json")
    info = read(root / "coverage.json")
    meta = read(root / "data/words/metadata.json")
    source = read(via / "data/words/metadata.json")
    if (info != verified["coverage"] or info["split"] != "train" or info["base"] != str(base)
            or info["via"] != str(via) or info["reviewed"] != read(via / "coverage.json")["buildings"]
            or any(meta[k] != source[k] for k in ("repo", "revision", "weights"))
            or any((root / name).stat().st_mtime_ns > (root / "verified.json").stat().st_mtime_ns
                   for name in ("commands.json", "coverage.json", "data/words/metadata.json"))):
        raise ValueError("Unverified or changed prefix dataset")
    pairs, counts = {}, Counter()
    for scene, rows in read(root / "commands.json").items():
        if scene not in maps.auxiliary or scene in maps.unseen or scene[6:] in maps.unseen:
            raise ValueError("Not an approved expansion scene")
        cache = {}
        for row, words in training_words(root, scene, rows):
            long = replacements[row["parent"].removesuffix("/via")]
            short = scale_demo(scene, row, words, maps.graphs[scene], cache)
            valid = set(row["stops"])
            if (long.scene != scene or long.eid != row["parent"] or long.eid in pairs
                    or short.eid != long.eid + "/prefix" or short.eid in stops
                    or long.route[:len(short.route)] != short.route
                    or long.samples[0]["initial_rotation"] != short.samples[0]["initial_rotation"]
                    or short.cost[0] != row["cost"] or short.cost[0] >= long.cost[0]
                    or not valid.isdisjoint(stops[long.eid])
                    or not set(short.route).isdisjoint(stops[long.eid])):
                raise ValueError("Ambiguous or mismatched STOP pair")
            stops[short.eid] = valid
            pairs[long.eid] = long, short
            counts[long.eid.split("/")[0]] += 1
    if (not pairs or counts != info["counts"] or len(pairs) != meta["count"]
            or len({d.scene for d, _ in pairs.values()}) != info["buildings"]):
        raise ValueError("Incomplete expansion pair coverage")
    return pairs


def include_prefixes(pools, plan, pairs, seed):
    """Keep every scheduled demo. Add each absent parent and its new prefix once."""
    sources = ("geometry", "semantics")
    blocks, scene_source = defaultdict(list), {}
    scheduled = set()
    for src, (ids, groups) in plan:
        if src not in sources:
            continue
        if groups:
            raise ValueError("Synthetic commands cannot replace human text groups")
        for i in ids:
            scene = pools[src].demos[i].scene
            if scene_source.setdefault(scene, src) != src or i in scheduled:
                raise ValueError("Repeated expansion slot or inconsistent scene")
            scheduled.add(i)
            if i not in pairs:
                blocks[scene].append([i])
    reused = 0
    for parent, (long, short) in pairs.items():
        pool = pools[scene_source[long.scene]]
        if parent != long.eid or long.scene != short.scene or short.eid in pool.demos:
            raise ValueError("Invalid training pair")
        if parent in scheduled:
            if pool.demos[parent] is not long:
                raise ValueError("Scheduled parent changed")
            reused += 1
        else:
            pool.demos[parent] = long
            pool.texts[parent] = long.words
        pool.demos[short.eid] = short
        pool.texts[short.eid] = short.words
        blocks[long.scene].append([parent, short.eid])

    # Repack only the two expansion sources. Distribute pairs first so even
    # when a building fills several batches the two commands stay together.
    rng = random.Random(f"{seed}/prefix")
    grouped = defaultdict(list)
    for scene, items in sorted(blocks.items()):
        rng.shuffle(items)
        n = math.ceil(sum(map(len, items)) / SCALE_BATCH)
        batches = [[] for _ in range(n)]
        for block in sorted(items, key=len, reverse=True):
            min(batches, key=len).extend(block)
        for ids in batches:
            if not 0 < len(ids) <= SCALE_BATCH:
                raise ValueError("Invalid paired batch size")
            rng.shuffle(ids)
            grouped[scene_source[scene]].append((ids, []))
    for src in sources:
        rng.shuffle(grouped[src])
    for src, batch in plan:
        if src not in sources:
            grouped[src].append(batch)
    ordered = sorted(((i+.5)/len(batches), src, batch) for src, batches in grouped.items()
                     for i, batch in enumerate(batches))
    plan[:] = [(src, batch) for _, src, batch in ordered]
    return dict(new_prefixes=len(pairs), additional_parents=len(pairs)-reused,
                already_scheduled=reused, buildings=len({d.scene for d, _ in pairs.values()}))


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
                # Use the natural batch size for multi-decision commands.
                n = math.ceil(len(ids) / (BATCH if src in LONG_SOURCES or src == "gemini" else SCALE_BATCH))
                raw.extend((ids[j::n], []) for j in range(n))
            random.Random(key).shuffle(raw)
        batches = match_batches(pool, [(src, b) for b in raw], key + "/poses", source=src)
        ordered.extend(((j + .5) / len(batches), s, b) for j, (s, b) in enumerate(batches))
    return [(s, b) for _, s, b in sorted(ordered)]
