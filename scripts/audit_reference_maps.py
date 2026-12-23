"""Read-only checks after the maps and all splits have been frozen.

Run in Habitat's Python environment with the generated data/config.json.
No instruction or goal enters the map builder. Terminal noun coverage is
conditional on a matching raw instance within 3 m in 3D Euclidean distance.
"""

import re
import sys
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

from cognitive_vln.map_policy.config import directory, read, write
from cognitive_vln.semantic.official_training_map import landmark_facts, read_house

TERMINAL = re.compile(
    r"\b(?:stop|wait|stand|pause|halt|stay)\s+(?:(?:right|just|directly) )?"
    r"(?:near|by|beside|at|on|under|behind|next to|in front of|in front of the|"
    r"alongside|close to|to the left of|to the right of) (?:the |a |an )?([a-z ]+)$"
)
COLORS = set(
    "black white blue green red yellow grey gray orange brown purple pink silver beige gold maroon tan".split()
)


def phrase(value):
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def audit_scene(data, house, episodes):
    sem = data["semantic"]
    context, physical = data["context_landmarks"], sem["entities"]
    if context.keys() & physical.keys():
        raise ValueError("Repeated instance")
    names = defaultdict(dict)
    counts = Counter(
        buildings=1,
        entities=len(physical),
        context=len(context),
        portals=len(sem["portals"]),
        regions=len(sem["regions"]),
    )
    objects = physical | context
    for i, obj in house["objects"].items():
        raw, coarse = house["categories"].get(obj["category"], ("", ""))
        key = f"s{i:05d}"
        if raw == "door":
            counts["raw_door"] += 1
            if key not in objects or objects[key]["name"] != "door":
                raise ValueError(f"Missing door {key}")
            counts["retained_door"] += 1
        facts = landmark_facts(raw, coarse)
        for noun in [raw] + ([facts[0], *facts[1]] if facts else []):
            if len(phrase(noun)) >= 3:
                names[phrase(noun)][key] = obj["center"]
        if key in objects and dist(obj["center"], objects[key]["position"]) > 1e-5:
            raise ValueError(f"Misplaced landmark {key}")
    nodes = data["geometry"]["nodes"]
    for ident, portal in sem["portals"].items():
        sides = set(portal["connections"])
        a, b = portal["anchors"]
        edges = portal["geometry_edges"]
        if (
            len(sides) != 2
            or sides != {nodes[a]["regions"][0], nodes[b]["regions"][0]}
            or not {f"{a}>{b}", f"{b}>{a}"} <= set(edges)
            or not set(edges) <= data["geometry"]["edges"].keys()
            or any(ident not in sem["regions"][r]["portals"] for r in sides)
        ):
            raise ValueError(f"Unwitnessed crossing {ident}")
    absent = []
    for e in episodes:
        counts["episodes"] += 1
        words = set(phrase(e["text"]).split())
        counts["mentions_color"] += bool(words & COLORS)
        counts["mentions_door"] += bool(
            words & {"door", "doors", "doorway", "doorways", "doorframe", "doorframes"}
        )
        last = re.split(r"[.!?]+", e["text"].strip().strip(".!? "))[-1]
        match = TERMINAL.search(phrase(last))
        if not match:
            continue
        noun = match[1]
        if noun not in names and noun.split()[0] in COLORS:
            noun = " ".join(noun.split()[1:])
        near = {
            key for key, pos in names.get(noun, {}).items() if dist(pos, e["goal"]) < 3
        }
        if not near:
            continue
        counts["eligible"] += 1
        matched = [
            key
            for key in near & objects.keys()
            if noun
            in {
                phrase(w)
                for w in [
                    objects[key]["name"],
                    objects[key]["category"],
                    *objects[key]["aliases"],
                ]
            }
        ]
        counts["near_named_instance"] += bool(matched)
        if not matched:
            absent.append(dict(episode=e["id"], noun=noun, ids=sorted(near)))
    return dict(counts=dict(counts), missing=absent)


def audit(c):
    jobs = read(directory(c) / "jobs.json")
    results = {}
    for split, folder in (
        ("train", "train"),
        ("val_unseen", "reference_only/val_unseen"),
    ):
        total = Counter()
        by_scene = {}
        for scene, groups in jobs.items():
            if split not in groups:
                continue
            house = read_house(
                Path(c["data"]["scene_root"]) / "mp3d" / scene / f"{scene}.house"
            )
            data = read(Path(c["data"]["map_root"]) / folder / scene / "map.json")
            if house["name"] != scene or data["source"]["dataset_split"] != split:
                raise ValueError("Building mismatch")
            by_scene[scene] = audit_scene(data, house, groups[split])
            total.update(by_scene[scene]["counts"])
        results[split] = dict(counts=dict(total), buildings=by_scene)
        print(split, dict(total), flush=True)
    write(Path(c["run"]) / "reference_audit.json", results)


if __name__ == "__main__":
    audit(read(Path(sys.argv[1])))
