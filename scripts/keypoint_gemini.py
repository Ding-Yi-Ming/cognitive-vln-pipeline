"""Ground ETP-R1 Gemini instructions on replayed MP3D training routes.

Only the physical path and acceptable STOP set come from the EnvDrop replay.
The instruction and initial bearing belong to the Gemini record. All joins
require the complete ordered panorama path, including repeated visits.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import pickle
import re

import numpy as np
from scipy.spatial import cKDTree

from c8_actions import C8, NAV2
from cognitive_vln.map_policy.auxiliary import route_key
from cognitive_vln.map_policy.config import action_budget, read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.instruction_quality import stair_cue
from cognitive_vln.map_policy.scale_navigation import MENTIONS, ROOMS, canonical, heading_ok
from keypoint_augment import evidence, normalized
from keypoint_long_routes import first_entry_cost
from keypoint_model import GraphInputs, J2
from keypoint_motion import signed
from keypoint_paths import PointIndex, teaching_plan
from rxr_fit_pool import POOL, jobs

ETP = Path("data/etp_r1")
SOURCE = ETP / "R2R_Prevalent_gemini_aug_enc_xlmr.jsonl"
REPLAY = POOL.parent / "scale-full/envdrop-review/motion01"
LONG = POOL.parent / "expanded16/longdata-out"
ATTRIBUTION = dict(
    author="Shuhao Ye", license="CC BY 4.0 (new Gemini instruction annotations only)",
    url="https://huggingface.co/datasets/cepillarskeira/ETP-R1-extra-files",
    revision="fc9f2fe2948c876f0f77b0edc3ae1eb5aabdc78c",
    changes="Decoded XLM-R text, filtered and aligned to training maps. Third-party terms apply.",
)
TURN = re.compile(
    r"\b(?:(?:turn|go|walk|move|head|veer|bear|proceed) (?:to (?:the |your )?)?"
    r"|(?:make|take) (?:a )?)(?:(slight(?:ly)?|sharp(?:ly)?) )?"
    r"(left|right|around|back)\b(?! (?:side|of|hand)\b)"
)
OPEN = re.compile(r"^(?:go|walk|move|head|continue|proceed) (?:straight|forward)\b")
# Restrict rejection to broken commands and instructions which reverse a cue.
# A missing colour, a relative position or an ordinal is not a contradiction.
CONFLICT = re.compile(
    r"\b(?:not|never|avoid|without|ignore|instead|except|unless|maybe|probably|"
    r"through (?:the |a )?(?:dining )?(?:table|sofa|couch|bed|wall|window))\b|"
    r"n['’ ]t\b|<unk>|\ufffd"
)
ARRIVE = re.compile(r"\b(?:enter|into|arrive at|stop (?:in|at)|end (?:in|at)|reach)"
                    r" (?:a |an |the )?$")
FROM = re.compile(r"\bfrom (?:a |an |the )?$")
PAST = re.compile(r"\b(?:leave|exit|past|pass|passing|through|from|beyond) (?:a |an |the )?$")
BEYOND = re.compile(
    r"\b(?:and |then )(?:continue|proceed|go|walk|arrive at|move|head|enter|exit|reach)\b"
)
STAIR_DETAIL = re.compile(
    r"\b(up|down) (?:the |a )?(?:wooden |curved |carpeted |spiral |stone |marble |"
    r"colorful |long |short |wide |narrow )+(?:stairs|staircase|steps|stairway)\b"
)


def directed(match, degrees):
    style, cue = match.groups()
    if cue == "back":
        cue = "around"
    if cue in {"left", "right"} and style:
        angle = degrees if cue == "right" else -degrees
        return 5 <= angle <= 90 if style.startswith("slight") else 45 <= angle <= 180
    return heading_ok(cue, degrees)


def orientation(radians):
    """MP3D clockwise bearing from -Z to Habitat's XYZW quaternion."""
    if not math.isfinite(radians) or abs(radians) > 2 * math.pi + 1.e-6:
        raise ValueError("Invalid Gemini heading in radians")
    return [0., -math.sin(radians / 2), 0., math.cos(radians / 2)]


def bearing(a, b):
    return math.degrees(math.atan2(b[0]-a[0], a[2]-b[2]))


def views(scene, episodes):
    """Identify each EnvDrop reference panorama in the included training connectivity."""
    rows = read(ETP / "connectivity" / (scene + "_connectivity.json"))
    coords = {r["image_id"]: [r["pose"][3], r["pose"][11]-r["height"], -r["pose"][7]]
              for r in rows if r["included"]}
    names, tree = list(coords), cKDTree(list(coords.values()))
    result = {}
    for e in episodes:
        if e["scene"] != scene or e["asset"] != f"mp3d/{scene}/{scene}.glb":
            raise ValueError("Wrong EnvDrop scene")
        distance, indices = tree.query(e["anchors"], k=2)
        if (distance[:, 0].max() > .4 or (distance[:, 1] <= .4).any()):
            continue
        key = tuple(names[j] for j in indices[:, 0])
        # More than one trace for these panoramas could imply different labels.
        result[key] = None if key in result else e
    return result


def map_evidence(cfg, scene, graph):
    """Require the same physical rows, coordinates and semantic records used by training."""
    adapter = GraphInputs(cfg, scene)
    data = adapter.d
    ids = {name: i for i, name in enumerate(graph.ids)}
    keep = adapter.verified_edges()[0].numpy()
    if (data["node_ids"] != graph.ids or set(np.where(keep)[0]) != set(graph.links)
            or not np.array_equal(data["coordinates"].numpy()[keep], graph.xyz[keep])):
        raise ValueError("Map and navigation graph differ in " + scene)
    raw = read(Path(cfg["data"]["map_root"]) / "train" / scene / "map.json")
    sem = raw["semantic"]
    geom = raw["geometry"]["nodes"]
    rooms = sem["regions"]
    owners = [None] * len(ids)
    for i in graph.links:
        node = geom[graph.ids[i]]
        if math.dist(node["position"], graph.xyz[i]) > 1.e-4:
            raise ValueError("Changed map position")
        if len(node["regions"]) == 1:
            room = node["regions"][0]
            if graph.ids[i] not in rooms[room]["nodes"]:
                raise ValueError("Conflicting room membership")
            owners[i] = room
    texts = data["records"]["texts"]
    objects, votes = [], {}
    for name, r in rooms.items():
        label = r.get("category")
        if label in ROOMS and label in texts[ids[name]].lower():
            votes[name] = label
    for name, obj in sem["entities"].items():
        label = obj.get("category")
        room = obj.get("region")
        if label and room in rooms and obj.get("position") and label in texts[ids[name]].lower():
            objects.append((name, label, room, obj["position"]))
    return evidence(graph, dict(owners=owners, votes=votes, objects=objects))


def transitions(heading, points):
    """Bearings at consecutive panorama arrivals, including departure."""
    angles = []
    for a, b in zip(points, points[1:]):
        angle = bearing(a, b)
        angles.append(signed(angle - heading))
        heading = angle
    return angles


def assess(text, heading, route, anchors, xyz, names):
    """Find positive route evidence. Unmapped incidental nouns do not veto a match."""
    low = text.lower()
    if not 6 <= len(low.split()) <= 180 or CONFLICT.search(low):
        return "language", None
    nodes, steps = route["nodes"], route["anchors"]
    if len(steps) != len(anchors) or len(set(steps)) != len(steps):
        return "anchors", None
    first = next((xyz[u] for u in nodes[1:] if math.dist(xyz[nodes[0]], xyz[u]) >= .8), None)
    if first is None:
        return "motion", None
    turns = [m for m in TURN.finditer(low)
             if m[2] != "around" or m[0].startswith("turn")]
    opening = turns and turns[0].start() == 0
    forward = OPEN.match(low)
    points = [xyz[nodes[t]] for t in steps]
    angles = list(zip(steps[:-1], transitions(heading, anchors), transitions(heading, points), strict=True))
    initial = [*angles[0][1:], signed(bearing(xyz[nodes[0]], first) - heading)]
    if ((opening and not all(directed(turns[0], a) for a in initial))
            or (forward and not all(heading_ok("forward", a) for a in initial))):
        return "heading", None
    steering = []
    last = 0 if forward else -1
    for turn in turns:
        t = next((t for t, angle, mapped in angles if t > last and directed(turn, angle)
                  and directed(turn, mapped)), None)
        if t is None:
            return "turn", None
        steering.append([turn.start(), t])
        last = t

    stairs = stair_cue(STAIR_DETAIL.sub(r"\1 stairs", low))
    if stairs:
        # An instruction can refer to an intermediate flight, not just net altitude.
        sign = 1 if stairs == "up" else -1
        for track in (anchors, points):
            heights = [sign * pt[1] for pt in track]
            if max(y - min(heights[:j+1]) for j, y in enumerate(heights)) < .75:
                return "stairs", None

    marks = list(MENTIONS.finditer(low))
    proof, matched = [], set()
    end = False
    finish = route["suffix"]
    progress = 0
    for j, mark in enumerate(marks):
        word, prefix = canonical(mark[0]), low[:mark.start()]
        where = [t for t, u in enumerate(nodes) if word in names[u]]
        final = j == len(marks) - 1
        near = any(t >= finish for t in where)
        if not j and FROM.search(prefix) and where and where[0] != 0:
            return "start", None
        if final and ARRIVE.search(prefix) and not near:
            return "destination", None
        if final and where and where[0] >= finish and (
                PAST.search(prefix) or BEYOND.search(low[mark.end():])):
            return "past_goal", None
        if word in ROOMS and ARRIVE.search(prefix) and where:
            where = [t for t in where if t and word not in names[nodes[t-1]]]
            if not where:
                return "room", None
        if not where:
            continue
        # Only a verified ordered subsequence counts. Other landmarks may be
        # visible across a doorway or missing from the semantic annotation.
        t = next((t for t in where if t >= progress), None)
        if t is None:
            continue
        if final and near and not PAST.search(prefix):
            t = where[-1]
            end = True
        proof.append([mark.start(), t])
        matched.add(word)
        progress = t

    # Require positional support or independent turns, never repeated words.
    spread = len(matched) >= 2 and proof[0][1] < proof[-1][1]
    motion = len(steering) + int(bool(forward)) + int(bool(stairs))
    if spread:
        kind = "ordered"
    elif (end and len(matched) == 1 and proof[-1][1] > 0
          and matched - {"door", "window", "picture", "stairs"}):
        kind = "terminal"
    elif proof and motion and (progress > 0 or last > 0 or stairs):
        kind = "motion_landmark"
    elif motion >= 2 and (opening or forward or stairs) and (last > 0 or stairs):
        kind = "motion"
    else:
        return "insufficient", None
    return kind, dict(landmark_steps=proof, turn_steps=steering, evidence=kind,
                      forward=bool(forward), stairs=stairs, terminal_match=end)


def checked_route(e, route, graph):
    p, stops, times = route["nodes"], set(route["stops"]), route["anchors"]
    if (route["id"] != e["id"] or route["source"] != "envdrop_route"
            or any(route[k] != e[k] for k in ("start", "goal", "rotation"))
            or not 3 <= len(p) <= 118 or p[0] in stops or p[-1] not in stops
            or not stops <= graph.links.keys() or len(stops) != len(route["stops"])
            or times != sorted(times) or times[0] != 0 or times[-1] != len(p)-1
            or len(times) != len(e["anchors"]) or route["suffix"] != 1 + max(
                t for t, u in enumerate(p) if u not in stops)
            or not math.isfinite(route["geodesic"]) or route["geodesic"] < 3
            or any(math.dist(graph.xyz[u], e["goal"]) >= 3.001 for u in stops)):
        raise ValueError("Unverified source route " + e["id"])
    path, end, cost = teaching_plan(graph, tuple(p))
    meters = sum(graph.edge(a, b).length for a, b in zip(p, p[1:]))
    if (path != tuple(p) or len(route["optimal"]) != cost[0]
            or not math.isclose(meters, route["meters"], abs_tol=.001)):
        raise ValueError("Physical replay changed " + e["id"])
    return dict(nodes=p, stops=sorted(stops), cost=cost[0], entry_cost=first_entry_cost(p, end, stops),
                original_id=e["id"], envdrop_rotation=e["rotation"], meters=meters,
                geodesic=route["geodesic"])


def spans(allowed):
    """Index byte ranges to stream the source by training building without copying it."""
    ranges = defaultdict(list)
    previous, start, pos, n = None, 0, 0, 0
    scan = re.compile(rb'"scan":\s*"([A-Za-z0-9]+)"')
    with SOURCE.open("rb") as stream:
        for line in stream:
            scene = scan.search(line)[1].decode("ascii")
            if scene not in allowed:
                raise ValueError("Gemini source outside approved training buildings")
            if scene != previous:
                if previous is not None:
                    ranges[previous].append((start, pos))
                start, previous = pos, scene
            pos += len(line)
            n += 1
    if not n or n != read(Path("runs/vln_paper_data/gemini-audit.json"))["stats"]["raw"]:
        raise ValueError("Incomplete Gemini source")
    ranges[previous].append((start, pos))
    return ranges, n


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(ETP / "tokenizer/tokenizer.json"))


def annotations(scene, ranges):
    with SOURCE.open("rb") as f:
        for begin, end in ranges:
            f.seek(begin)
            while f.tell() < end:
                x = json.loads(f.readline())
                if (x["scan"] != scene or x["task_type_encoding"] != 3
                        or not re.fullmatch(r"Prevalent_gemini_\d+_\d+", x["instr_id"])):
                    raise ValueError("Mismatched Gemini source record")
                yield x


def select(job):
    cfg, scene, ranges, meta, excluded, held = job
    graph = GeometryGraph.load({"run": str(J2)}, scene)
    names = map_evidence(cfg, scene, graph)
    source = read(REPLAY / "geo" / (scene + ".json"))
    if meta != source["meta"] or len(source["records"]) != meta["verified"]:
        raise ValueError("Incomplete Habitat replay")
    records = {r["id"]: r for r in source["records"]}
    with (C8 / "data/auxiliary" / f"envdrop-{scene}.job").open("rb") as stream:
        env = pickle.load(stream)
    paths = views(scene, [e for e in env if e["id"] in records])
    if len(env) != meta["raw"] or not records.keys() <= {e["id"] for e in env}:
        raise ValueError("Replayed EnvDrop IDs differ")
    known = {route_key(scene, e["start"], e["goal"]) for _, e in jobs(scene)}
    raw_held, mapped_held = held
    known.update(raw_held)
    used = {tuple(n) for n in excluded}
    candidates, meta_by_id = [], {}
    counts = Counter()
    for x in annotations(scene, ranges):
        counts["raw"] += 1
        e = paths.get(tuple(x["path"]))
        if e is None:
            continue
        counts["joined"] += 1
        route = records[e["id"]]
        p = route["nodes"]
        if (route_key(scene, e["start"], e["goal"]) in known or tuple(p) in used
                or (graph.ids[p[0]], graph.ids[p[-1]]) in mapped_held):
            continue
        counts["novel"] += 1
        angle = x["heading"]
        heading = math.degrees(angle)
        text = tokenizer().decode(x["instr_encoding"])
        reason, proof = assess(text, heading, route, e["anchors"], graph.xyz, names)
        if not proof:
            counts["reject_" + reason] += 1
            continue
        if tokenizer().encode(text).ids != x["instr_encoding"]:
            counts["reject_roundtrip"] += 1
            continue
        key = e["id"]
        if key not in meta_by_id:
            meta_by_id[key] = checked_route(e, route, graph)
        instr = x["instr_id"]
        candidates.append(dict(id=f"gemini/{scene}/{instr}", scene=scene, source="gemini",
                               text=text, instr_id=instr, heading=heading, rotation=orientation(angle),
                               **meta_by_id[key], **proof))
    return scene, candidates, counts


def inputs(base):
    cfg = read(base / "config.json")
    split = read(NAV2 / "split_manifest.json")
    info = read(base / "english-pool/english.json")
    scenes = set(info["train"])
    if (scenes != set(split["train"]) or scenes & (set(split["val_unseen"]) | set(split["test"]))
            or set(info["unseen"]) != set(split["val_unseen"]) or action_budget(cfg) != 117
            or cfg["navigation"]["success_m"] != 3
            or any(read(REPLAY / f"{k}.exit") != 0 for k in ("done", "raw", "motion_replay"))):
        raise ValueError("Unverified training map split or motion source")
    audited = read(REPLAY / "geo-summary.json")["scenes"]
    if not set(audited) <= scenes:
        raise ValueError("Invalid EnvDrop training set")
    ranges, n = spans(audited)
    previous = read(LONG / "commands.json")
    excluded = defaultdict(list)
    for s, rows in read(POOL.parent / "keypoint-anchor-routes.json").items():
        for row in rows.values():
            if "nodes" in row:
                excluded[s].append(row["nodes"])
            if row.get("alternative"):
                excluded[s].append(row["alternative"]["nodes"])
    for scene, rows in previous.items():
        excluded[scene].extend(row["nodes"] for row in rows)
    known = {normalized(r["text"]) for source in (previous, read(base / "commands.json"))
             for rows in source.values() for r in rows}
    for s in scenes:
        known.update(normalized(e["text"]) for _, e in jobs(s))
    # Only use the seen split to exclude potential leakage, never as a source.
    held = defaultdict(lambda: (set(), set()))
    episodes = read(C8 / "data/val_seen-episodes.json")
    with gzip.open(Path(cfg["data"]["gt_root"]) / "val_seen/val_seen.json.gz") as f:
        seen = json.load(f)["episodes"]
    if len(seen) != 778 or len(episodes) != len(seen):
        raise ValueError("Incomplete seen exclusion list")
    for e in seen:
        row = episodes[str(e["episode_id"])]
        s = row["scene"]
        if s not in scenes or s != Path(e["scene_id"]).stem:
            raise ValueError("Invalid seen exclusion record")
        known.add(normalized(e["instruction"]["instruction_text"]))
        held[s][0].add(route_key(s, e["start_position"], e["goals"][0]["position"]))
        nodes = row["node_ids"]
        if nodes:
            held[s][1].add((nodes[0], nodes[-1]))
    tasks = [(cfg, s, ranges[s], audited[s], excluded[s], held[s]) for s in sorted(ranges)]
    return known, tasks, n


def screened(base, workers):
    known, tasks, n = inputs(base)
    commands, counts = {}, Counter()
    used = set()
    routes = Counter()
    with ProcessPoolExecutor(workers) as pool:
        for j, (scene, rows, stats) in enumerate(pool.map(select, tasks), 1):
            counts.update(stats)
            accepted = []
            for row in rows:
                i = row["instr_id"]
                if i in used:
                    raise ValueError("Repeated Gemini instruction ID")
                used.add(i)
                text = normalized(row["text"])
                key = scene, tuple(row["nodes"])
                if text in known:
                    counts["duplicate_text"] += 1
                    continue
                known.add(text)
                routes[key] += 1
                accepted.append(row)
            if accepted:
                commands[scene] = accepted
            if j % 10 == 0:
                print("Reviewed", j, len(tasks), counts, "kept", sum(routes.values()), flush=True)
    data = [r for rows in commands.values() for r in rows]
    if not data or counts["raw"] != n:
        raise ValueError("Empty or incomplete external language audit")
    coverage = dict(base=str(base), split="train", counts={"gemini": len(data)},
                    routes=len(routes), buildings=len(commands), new_buildings=0,
                    reviewed=len(tasks), source=dict(counts), eligible=len(used),
                    evidence=dict(Counter(r["evidence"] for r in data)),
                    terminal_match=sum(r["terminal_match"] for r in data),
                    attribution=ATTRIBUTION, multi=sum(r["cost"] >= 2 for r in data),
                    multi_entry=sum(r["entry_cost"] >= 2 for r in data),
                    long=sum(r["meters"] >= 12 for r in data),
                    long_routes=len({(r["scene"], tuple(r["nodes"])) for r in data if r["meters"] >= 12}),
                    same_heading=sum(abs(signed(r["heading"] + math.degrees(2 * math.atan2(
                        r["envdrop_rotation"][1], r["envdrop_rotation"][3])))) < .01 for r in data))
    return commands, coverage


def generate(base, out, workers):
    commands, coverage = screened(base, workers)
    out.mkdir()
    write(out / "config.json", dict(read(base / "config.json"), run=str(out)))
    # Avoid building millions of indented fragments in memory for a full corpus.
    with (out / "commands.json").open("x") as stream:
        json.dump(commands, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    write(out / "coverage.json", coverage)
    print("Selected", coverage, flush=True)


def verify_building(task):
    import torch
    from keypoint_mixed_data import scale_demo, training_words
    from keypoint_plan_train import waypoint_sets
    from keypoint_supervision import training_decisions

    directory, scene, rows = task
    graph = GeometryGraph.load({"run": str(J2)}, scene)
    index = PointIndex(graph)
    cache, totals = {}, Counter()
    for row, words in training_words(directory, scene, rows):
        if not torch.isfinite(words).all() or words.count_nonzero().item() == 0:
            raise ValueError("Invalid Gemini text features")
        demo = scale_demo(scene, row, words, graph, cache)
        seg = training_decisions(demo)
        times = [s["t"] for s in seg.samples]
        choices = waypoint_sets(demo, times, index, set(row["stops"]), 117)
        path = [demo.route[0]]
        for t, group in zip(times[1:], choices, strict=True):
            node = demo.route[t]
            if index.column[node] not in group:
                raise ValueError("Gemini waypoint missing from loss")
            path.extend(index.path(path[-1], node))
        if (path != row["nodes"] or len(times)-1 != row["cost"]
                or math.dist(seg.samples[0]["initial_rotation"], row["rotation"]) > 1.e-6):
            raise ValueError("Gemini replay or initial bearing differs")
        totals.update(gemini=1, points=len(times)-1, edges=len(path)-1)
    return totals


def verify(base, out, workers):
    meta = read(out / "data/words/metadata.json")
    expected = read(base / "data/words/metadata.json")
    if (any(meta[k] != expected[k] for k in ("repo", "weights", "revision"))
            or read(out / "config.json") != dict(read(base / "config.json"), run=str(out))):
        raise ValueError("Gemini config or frozen text encoder changed")
    commands, coverage = screened(base, workers)
    if (commands != read(out / "commands.json") or coverage != read(out / "coverage.json")
            or meta["count"] != coverage["counts"]["gemini"]):
        raise ValueError("Gemini instructions, eligibility or labels changed")
    totals = Counter()
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(verify_building, [(out, s, rows) for s, rows in commands.items()]):
            totals.update(result)
    if totals["gemini"] != meta["count"]:
        raise ValueError("Incomplete Gemini replay")
    write(out / "verified.json", dict(coverage=coverage, totals=dict(totals)))
    print("Verified", totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "verify"))
    parser.add_argument("base", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    action = generate if args.action == "generate" else verify
    action(args.base.resolve(), args.destination.resolve(), args.workers)
