"""Ground English navigation tasks on training graphs. No validation inputs."""
import math
import pickle
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.scale_navigation import LANDMARKS, MENTIONS, ROOMS, canonical, source_routes
from keypoint_paths import teaching_plan
from rxr_fit_pool import POOL, jobs

# Local substitutions keep the original clause order, qualifiers and landmarks.
# The separate diagnostic grammar never generates training instructions.
TRAIN = {
    "turn left": "make a left turn", "turn right": "make a right turn",
    "take a left turn": "turn left", "take a right turn": "turn right",
    "turn to your left": "turn left", "turn to your right": "turn right",
    "walk forward": "move forward", "move forward": "go straight ahead",
    "go straight": "proceed straight", "walk straight": "continue straight",
    "walk through": "go through", "go through": "walk through",
    "walk past": "go past", "go past": "walk past",
    "walk towards": "head towards", "walk toward": "head toward",
    "walk into": "go into", "go into": "walk into",
    "exit the": "leave the", "stop near": "stop close to",
    "stop next to": "stop beside", "stop beside": "stop next to",
    "on your left": "on the left", "on your right": "on the right",
    "walk down": "go down", "walk up": "go up",
}
PROBE = {
    "turn left": "turn to the left", "turn right": "turn to the right",
    "walk forward": "advance forward", "walk straight": "head straight",
    "walk through": "proceed through", "go through": "proceed through",
    "walk past": "continue past", "go past": "continue past",
    "walk towards": "proceed towards", "walk toward": "proceed toward",
    "walk into": "proceed into", "go into": "proceed into",
    "walk down": "proceed down", "walk up": "proceed up",
    "stop at": "come to a stop at", "stop in": "come to a stop in",
    "stop next to": "come to a stop next to", "stop near": "come to a stop near",
}
PROTECTED = re.compile(r"\b(left|right|first|second|third|last|before|after|up|down|\d+)\b", re.I)


def normalized(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def rewrite(text, grammar):
    pattern = r"\b(?:" + "|".join(sorted(grammar, key=len, reverse=True)) + r")\b"

    def change(match):
        phrase = match[0]
        value = grammar[phrase.lower()]
        if phrase[0].isupper():
            value = value.capitalize()
        return value

    out = re.sub(pattern, change, text, flags=re.I)
    if PROTECTED.findall(text.lower()) != PROTECTED.findall(out.lower()):
        raise ValueError("Changed spatial information")
    return out


def familiar(folder):
    info = read(Path("runs/v3_research/rxr-scratch-checks/en/english.json"))
    if set(info["train"]) & set(info["unseen"]):
        raise ValueError("Training split overlap")
    known = {normalized(row["text"]) for s in info["train"] for _, row in jobs(s)}
    candidates, probes = defaultdict(list), []
    from keypoint_train_probes import expanded_manifest
    train = expanded_manifest(info, read(POOL / "roster.json"), 1024)
    probe_ids = set(map(tuple, train["diagnostic"]["r2r"]))
    for scene in info["train"]:
        with (POOL / "traces" / (scene + ".pkl")).open("rb") as f:
            records = pickle.load(f)
        for source, eid, text, trace, _ in records:
            if len(trace["nodes"]) > 118:
                continue
            cmd = rewrite(text, TRAIN)
            if normalized(cmd) not in known:
                candidates[scene].append(dict(source="rewrite", id="rewrite/" + eid, original=eid, text=cmd))
                known.add(normalized(cmd))
            if (scene, eid) in probe_ids:
                cmd = rewrite(text, PROBE)
                if normalized(cmd) != normalized(text):
                    probes.append((scene, dict(source="heldout", id="heldout/" + eid, original=eid, text=cmd)))
    random.Random(173).shuffle(probes)
    chosen = []
    for scene, row in probes:
        key = normalized(row["text"])
        if key not in known:
            known.add(key)
            chosen.append((scene, row["original"]))
            candidates[scene].append(row)
            if len(chosen) == 512:
                break
    if len(chosen) != 512:
        raise ValueError("Not enough distinct paired rewordings")
    write(folder / "paired.json", chosen)
    return candidates, known


def bearing(a, b):
    return math.degrees(math.atan2(b[0] - a[0], a[2] - b[2]))


def signed(angle):
    return (angle + 180) % 360 - 180


def instruction(legs, variant):
    steps = []
    for turn, length in legs:
        side = "right" if turn > 0 else "left"
        if not turn:
            phrase = "Continue straight" if steps else "Walk forward"
        elif abs(turn) == 180:
            phrase = "Turn around and walk"
        elif variant:
            phrase = f"Turn {abs(turn)} degrees to the {side} and move forward"
        else:
            phrase = f"Turn {side} about {abs(turn)} degrees and walk"
        steps.append(f"{phrase} {length:.1f} meters.")
    return " ".join(steps + ["Stop there."])


def geometry(graph, nodes, heading):
    """Collapse near-straight runs, check that the rounded words retrace them."""
    xyz = graph.xyz
    if np.ptp(xyz[nodes, 1]) > 0.55:
        return None
    points = [xyz[nodes[0]]]
    for a, b in zip(nodes, nodes[1:]):
        points.extend(graph.edge(a, b).path[1:])
    p = np.array(points)[:, [0, 2]]
    origin = p[0].copy()
    angle = heading
    legs, i = [], 0
    while i < len(p) - 1:
        j = i + 1
        while j + 1 < len(p):
            line = p[j + 1] - p[i]
            width = np.linalg.norm(line)
            if width < .01:
                break
            delta = p[i:j + 2] - p[i]
            along = delta @ line / width
            if (np.min(np.diff(along)) < -.01
                    or np.max(np.linalg.norm(delta - along[:, None] * line / width, axis=1)) > .28):
                break
            j += 1
        d = p[j] - p[i]
        length = round(float(np.linalg.norm(d)), 1)
        if length < .5:
            return None
        target = math.degrees(math.atan2(d[0], -d[1]))
        turn = round(signed(target - angle) / 5) * 5
        angle += turn
        rad = math.radians(angle)
        origin += length * np.array([math.sin(rad), -math.cos(rad)])
        if np.linalg.norm(origin - p[j]) > .6:
            return None
        legs.append([turn, length])
        i = j
    return legs if 1 <= len(legs) <= 6 else None


def evidence(graph, layout):
    # The same-room restriction prevents a nearby item through a wall from
    # explaining a destination in the next room. Prefer named, anchored items.
    from scipy.spatial import cKDTree

    index = cKDTree(graph.xyz)
    names = [dict() for _ in graph.xyz]
    for i, (_, name, room, box) in enumerate(layout["objects"]):
        if name not in LANDMARKS or name in ROOMS:
            continue
        for j in index.query_ball_point(box[:3], 2.4):
            if layout["owners"][j] == room:
                k = canonical(name)
                distance = math.dist(graph.xyz[j], box[:3])
                names[j][k] = min(names[j].get(k, math.inf), distance)
    for j, owner in enumerate(layout["owners"]):
        room = layout["votes"].get(str(owner))
        if room:
            names[j][room] = 0.
    return names


def raw_ok(text, nodes, names):
    # Original synthetic narration is retained only with a distinct earlier
    # landmark and a supported final clause. Avoid ambiguous repetition.
    mentions = [canonical(x) for x in MENTIONS.findall(text.lower())]
    if len(set(mentions)) < 2 or max(Counter(mentions).values()) > 2:
        return False
    if (names[nodes[-1]].get(mentions[-1], math.inf) > 2.2
            or not any(k in names[u] for k in mentions[:-1] if k != mentions[-1] for u in nodes[:-2])):
        return False
    if any(k not in set().union(*(names[u].keys() for u in nodes)) for k in mentions):
        return False
    return not re.search(r"\b(?:first|second|third|last|fourth|[0-9]+|red|green|blue|white|black)\b", text)


def landmark_command(graph, nodes, names, heading, rng):
    if np.ptp(graph.xyz[nodes, 1]) > .9:
        return None
    last = nodes[-1]
    avoid = ROOMS | {"stairs", "door", "railing", "window", "carpet"}
    ends = sorted(k for k, d in names[last].items() if d < 1.9 and k not in avoid
                  and k not in names[nodes[0]])
    rng.shuffle(ends)
    for end in ends:
        options = []
        for t, u in enumerate(nodes[1:-2], 1):
            if (math.dist(graph.xyz[u], graph.xyz[last]) < 3.0
                    or any(end in names[p] for p in nodes[:t+1])):
                continue
            for mid, d in names[u].items():
                if (mid not in avoid and d < 1.9 and mid not in names[last]
                        and mid not in names[nodes[0]]):
                    options.append((mid, t))
        if not options:
            continue
        mid, t = rng.choice(sorted(options))
        delta = signed(bearing(graph.xyz[nodes[0]], graph.xyz[nodes[1]]) - heading)
        if abs(delta) <= 18:
            first = "Start by walking forward."
        elif 45 <= abs(delta) <= 130:
            first = "Head to the " + ("left." if delta < 0 else "right.")
        elif abs(delta) >= 155:
            first = "Start by turning around."
        else:
            first = ""
        text = rng.choice([f"Go past the {mid}, then stop near the {end}.",
                           f"Walk to the {mid} first. Continue to the {end} and stop there.",
                           f"Pass the {mid} on your way to the {end}. Stop by the {end}."])
        return (first + " " + text).strip(), [mid, t, end]


def grounded_steps(row, graph, names):
    """Use the same room and distance evidence for order as for presence."""
    from keypoint_mixed_data import align_events

    mentions = []
    for m in MENTIONS.finditer(row["text"].lower()):
        name = canonical(m[0])
        possible = [t for t, u in enumerate(row["nodes"]) if name in names[u]]
        mentions.append((m.start(), possible))
    return align_events(row, graph, mentions)


def scale(job):
    folder, scene, labelled = job
    c = read(folder / "config.json")
    g = GeometryGraph.load(c, scene)
    path = folder / "data/scale" / scene
    if not (path / "map.pt").exists():
        raise ValueError(f"No map for {scene}")
    rng = random.Random("commands/" + scene)
    out = []
    rejected = Counter()
    if labelled:
        names = evidence(g, read(path / "layout.json"))
        with (path / "traces.pkl").open("rb") as f:
            traces = pickle.load(f)
        origin = folder / "source" / scene / "episodes.jsonl"
        originals = {k: (p, h, t) for k, p, h, t in source_routes(origin, scene)}
        source = []
        for (key, text, trace, hit), (key2, proof, h, expected) in zip(
                traces, read(path / "proof.json"), strict=True):
            nodes = trace["nodes"]
            if (key != key2 or text != expected or originals.pop(key, None) != (proof, h, text) or
                    [g.ids[u][5:] for u in nodes if g.ids[u].startswith("view/")] != proof):
                raise ValueError("Incorrect ScaleVLN path or text")
            source.append((key, nodes, sorted(hit), text, h))
    else:
        source = [(f"geometry/{scene}/{i}", nodes, hit, "", 0)
                  for i, (nodes, hit) in enumerate(read(path / "geometry.json"))]
    for key, nodes, hit, text, h in source:
        if nodes[0] in hit or nodes[-1] not in hit or any(u not in g.links for u in hit):
            raise ValueError("Invalid terminal set")
        actual = teaching_plan(g, tuple(nodes))[0]
        if list(actual) != nodes:
            rejected["changed_path"] += 1
            continue
        heading = random.Random(f"{scene}/{nodes[0]}").randrange(360)
        row = dict(nodes=nodes, stops=hit, heading=heading)
        if labelled:
            original = dict(row, source="scale", id=key, text=text, heading=math.degrees(h))
            if not raw_ok(text, nodes, names):
                rejected["landmarks_or_wording"] += 1
            else:
                steps = grounded_steps(original, g, names)
                if steps is None:
                    rejected["event_order"] += 1
                else:
                    out.append(dict(original, landmark_steps=steps))
            command = landmark_command(g, nodes, names, heading, rng)
            if command:
                out.append(dict(row, source="landmarks", id=key.replace("scale/", "landmarks/", 1),
                                text=command[0], evidence=command[1]))
        else:
            legs = geometry(g, nodes, heading)
            if legs:
                out.append(dict(row, source="geometry", id=key, text=instruction(legs, rng.randrange(2)), legs=legs))
            else:
                rejected["geometry_replay"] += 1
    return scene, out, len(source), rejected


def select_commands(rows, known, synthetic_count, rejected):
    """Compare inputs within one building. Synthetic templates have a separate budget."""
    originals, templates = defaultdict(list), defaultdict(list)
    for row in rows:
        cmd = normalized(row["text"])
        if cmd in known:
            rejected["reserved_text"] += 1
            continue
        if row["source"] == "scale":
            originals[cmd, row["nodes"][0], row["heading"] % 360].append(row)
        else:
            templates[cmd].append(row)
    selected = []
    for group in originals.values():
        if len({tuple(r["nodes"]) for r in group}) > 1:
            rejected["conflicting_routes"] += len(group)
            continue
        selected.append(group[0])
        rejected["duplicate_input"] += len(group) - 1
    raw_texts = {cmd for cmd, _, _ in originals}
    for cmd, group in templates.items():
        if cmd not in raw_texts and synthetic_count[cmd] < 3:
            selected.append(group[0])
            synthetic_count[cmd] += 1
            rejected["template_limit"] += len(group) - 1
        else:
            rejected["template_limit"] += len(group)
    return selected


def generate(folder):
    groups, known = familiar(folder)
    meta = folder / "data/scale"
    tasks = [(folder, row["scene"], name == "replay") for name in ("replay", "extra")
             for row in read(meta / (name + ".json"))["scenes"] if row["routes"]]
    if set(groups) & {s for _, s, _ in tasks} or len(set(s for _, s, _ in tasks)) != len(tasks):
        raise ValueError("Repeated training building")
    count, audits = Counter(), {}
    with ProcessPoolExecutor(4) as pool:
        for j, (scene, rows, routes, rejected) in enumerate(pool.map(scale, tasks)):
            selected = select_commands(rows, known, count, rejected)
            generated = sum(r["source"] == "landmarks" for r in rows)
            if routes + generated != sum(rejected.values()) + len(selected):
                raise ValueError(f"Lost ScaleVLN commands in {scene}")
            audits[scene] = dict(routes=routes, generated=generated, rejected=rejected,
                                 kept=Counter(r["source"] for r in selected))
            if selected:
                groups[scene] = selected
            if j % 50 == 0:
                print("checked commands", j, scene, len(selected))
    result = Counter(r["source"] for rows in groups.values() for r in rows)
    write(folder / "commands.json", groups)
    write(folder / "command-audit.json", audits)
    stats = dict(total=dict(result), scenes=len(groups), scale=len(groups.keys() & audits.keys()),
                 training_tasks=len(tasks), templates=len(count))
    write(folder / "commands-summary.json", stats)
    print(stats)


def encode(folder):
    from unittest.mock import patch
    import torch
    from cognitive_vln.map_policy import language

    torch.cuda.set_per_process_memory_fraction(.09)
    groups = read(folder / "commands.json")
    with patch.object(language, "corpus", lambda _: {"train": groups}):
        language.cache(read(folder / "config.json"))
    meta = read(folder / "data/words/metadata.json")
    ref = read(POOL / "data/words/metadata.json")
    if any(meta[k] != ref[k] for k in ("repo", "revision", "weights")):
        raise ValueError("Changed frozen NeoBERT revision")
    print("frozen word features", meta["count"])


if __name__ == "__main__":
    {"generate": generate, "encode": encode}[sys.argv[1]](Path(sys.argv[2]))
