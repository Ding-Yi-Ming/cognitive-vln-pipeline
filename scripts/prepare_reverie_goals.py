r"""Align human REVERIE train object IDs with the current training maps.

From the project root, set GOALS to the goal-route directory and OUT to a fresh
run directory. The two files come directly from the authors' repository.
V2 supplies all target instructions. V1's low-level text verifies R2R joins.

    mkdir -p "$OUT"
    base=https://raw.githubusercontent.com/YuankaiQi/REVERIE/master/tasks/REVERIE
    curl -fsSL "$base/data/REVERIE_train.json" -o "$OUT/REVERIE_train.json"
    curl -fsSL "$base/data_v2/REVERIE_train.json" -o "$OUT/rev-v2.json"
    PYTHONPATH=. .model/bin/python -B scripts/prepare_reverie_goals.py \
        --inputs "$GOALS/inputs" --labels "$GOALS/freedata08/labels" --out "$OUT"

Use --sources to reuse downloaded files. All writes stay in --out. This command
only prepares annotations. It does not launch navigation, training or inference.

reverie-ready.jsonl requires a named target with a same-category alternative.
reverie-grounded.jsonl further requires a close, unshared, physically reachable
binding in the object's original room. The selected training pool also requires
stronger_cue and excludes point_room_category == "room". These are heuristics.
Only the object ID is human labelled. Neither the point nor a rival constitutes
an official action label, especially for commands about handling the object.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import json
import math
from pathlib import Path
import pickle
import re
from tempfile import TemporaryDirectory

import torch

from cognitive_vln.semantic.navigation_protocol import OFFICIAL_PROTOCOL
from cognitive_vln.semantic.official_training_map import habitat_xyz, read_house
from cognitive_vln.static_map.data import RELATIONS


# Camera centers are above the floor. Compare only XZ against the CE pose.
MAX_PANO_OFFSET_M = .5
MAX_CONTEXT_RANGE_M = 2.
ROOM_ALIASES = {
    "bathroom": ["bath room", "restroom", "washroom", "powder room"],
    "bedroom": ["bed room"], "kitchen": ["kitchenette"],
    "dining room": ["diningroom", "dining area"],
    "living room": ["livingroom", "family room", "familyroom"],
    "family room": ["familyroom", "living room", "livingroom"],
    "hallway": ["hall", "corridor"], "laundry room": ["laundryroom"],
    "office": ["study"], "entryway": ["entrance", "foyer", "entry way"],
    "foyer": ["entryway", "entrance", "entry way"],
}
VISUAL = re.compile(
    r"\b(?:black|whit\w*|yellow\w*|red|orange|pink|purpl\w*|green\w*|cream|brown|blue\w*|"
    r"gr[ea]y\w*|gold\w*|silver|tan|beige|peach|burgundy|aqua|teal|maroon|lime|turquoise|"
    r"cyan|magenta|color\w*|colour\w*|wood\w*|leather|cloth|fabric|stainless|ceramic|"
    r"velvet|glas[sy]\w*|metal\w*|steel|brass|plastic|tile\w*|carpeted|wicker|marble|"
    r"stone|brick|floral|striped|stripe\w*|pattern\w*|print\w*|upholster\w*|light colored|"
    r"dark\w*|painted|multicolored|picture of|photo of|painting of|image of|depicting|"
    r"written|lettered|sign (?:saying|that)|number \d+|room \d{3,})\b")
RELATION = re.compile(
    r"\b(?:next to|beside|near|by|closest to|close to|adjacent to|underneath|on top of|"
    r"just above|under|above|below|beneath|directly above|directly below)\s+"
    r"(?:(?:the|this|a|an|large|small|big|long|tall|short|main|double|round|first|"
    r"kitchen|only|middle|open)\s+){0,3}(?P<noun>[a-z]+(?: [a-z]+)?)")
ACTION = re.compile(
    r"\b(?:sit|touch|pick|put|move|turn (?:off|on)|switch|dust|remove|clean|close|open|"
    r"wipe|dry|bring|wash|hang|grab|push|pull|take|place|set|throw|return|rearrange|"
    r"lift|adjust|straighten|check|turn it|replace|fix|empty|flip|fold|unplug|plug|lay|"
    r"change|unlock|lock|fill|press|turn the|turn that|turn a|turn down|turn up|shut|"
    r"organize|tidy|inspect|look|read|paint|knock|operate|play|flush|find out|use|"
    r"tell me|stand on)\b")


def read(path):
    with path.open("rb") as f:
        return json.load(f)


def normalize(text):
    return " ".join(re.findall("[a-z0-9]+", text.casefold()))


def mentions(text, phrase):
    return f" {phrase} " in f" {text} "


def noun_forms(names):
    result = set()
    for name in names:
        n = normalize(name)
        if len(n) < 2 or n in {"object", "objects", "other", "misc", "unlabeled", "unknown",
                               "stuff", "miscellaneous", "item", "items"}:
            continue
        result.update((n, n + "s"))
        if n.endswith(("ch", "sh", "s", "x")):
            result.add(n + "es")
        if n.endswith("y"):
            result.add(n[:-1] + "ies")
        if n.endswith("f"):
            result.add(n[:-1] + "ves")
    return result


def room_names(category):
    if not category:
        return set()
    name = normalize(category)
    return {name, *ROOM_ALIASES.get(name, ())}


def room_id(key):
    match = re.fullmatch(r"mp3d_r(\d+)_f\d+", key or "")
    return int(match[1]) if match else None


def path_id(ep):
    return Path(ep["scene_id"]).stem, str(ep["trajectory_id"])


def route_id(ep):
    poses = ep["start_position"], ep["goals"][0]["position"]
    return (path_id(ep)[0], *(round(x, 2) for p in poses for x in p))


def episodes(root, split):
    path = root / "r2r/R2R_VLNCE_v1-3" / split / f"{split}.json.gz"
    with gzip.open(path) as f:
        return json.load(f)["episodes"]


def connected(start, graph):
    seen, todo = {start}, [start]
    for i in todo:
        for j in graph.links[i]:
            if j not in seen:
                todo.append(j)
                seen.add(j)
    return seen


def memory_bindings(path, graph):
    d = torch.load(path, map_location="cpu", weights_only=True)
    if list(d["node_ids"]) != list(graph.ids):
        raise ValueError(f"Map row order mismatch in {path}")
    owner = {approach: obj for obj, approach in d["object_approach_index"].T.tolist()}
    ref = d["edge_references"]
    edges = ref["edge"][:, ref["rel"] == RELATIONS.index("approach_geometry")]
    bindings = defaultdict(set)
    for approach, node in edges.T.tolist():
        bindings[owner[approach]].add(node)
    return bindings


class Building:
    """Join MP3D object numbers to the physical geometry rows used by the reader."""

    def __init__(self, args, scene, record):
        if (record["split"] != "train" or record["scene"] != scene
                or record["protocol"] != OFFICIAL_PROTOCOL):
            raise ValueError(f"Not a training map under the current protocol: {scene}")
        self.labels = read(args.labels / f"{scene}.json")
        self.semantic = read(Path(record["path"]))["semantic"]
        self.entities = self.semantic["entities"]
        self.regions = self.semantic["regions"]
        self.members = defaultdict(set)
        for key, region in self.regions.items():
            for node in region["nodes"]:
                self.members[node].add(key)
        with (args.inputs / "data" / f"{scene}.graph").open("rb") as f:
            self.graph = pickle.load(f)  # Trusted project graph cache, never upstream data.
        self.loc = {name: i for i, name in enumerate(self.graph.ids)}
        self.reachable = {}
        bindings = memory_bindings(args.inputs / "memory" / f"{scene}.pt", self.graph)
        path = args.data / "scene_datasets/mp3d" / scene / f"{scene}.house"
        house = read_house(path)
        self.panos = {}
        with path.open() as stream:
            for line in stream:
                t = line.split()
                if len(t) == 13 and t[0] == "P":  # 15-field P records are portals.
                    self.panos[t[1]] = habitat_xyz(t[5:8])
        self.objects, self.classes, self.names = {}, defaultdict(list), defaultdict(set)
        for eid, entity in self.entities.items():
            for name in [entity["category"], *entity.get("aliases", ())]:
                if normalize(name):
                    self.names[normalize(name)].add(eid)
            if not re.fullmatch(r"s\d+", eid):
                continue
            obj = house["objects"].get(int(eid[1:]))
            if not obj or obj["category"] not in house["categories"] or not entity["targets"]:
                continue
            row = self.loc[eid]
            targets = {self.loc[t["node"]] for t in entity["targets"]}
            if (targets != bindings[row] or not targets <= self.graph.links.keys()
                    or math.dist(obj["center"], entity["position"]) >= 1e-4
                    or math.dist(obj["center"], self.graph.xyz[row]) >= 1e-3):
                raise ValueError(f"MP3D, map and memory disagree for {scene}/{eid}")
            raw, coarse = house["categories"][obj["category"]]
            item = dict(entity=eid, object_row=row, category=entity["category"],
                        raw_category=raw, mpcat40=coarse, room=obj["region"],
                        region=entity["region"], bound_nodes=sorted(targets))
            self.objects[eid] = item
            self.classes[normalize(item["category"])].append(item)

    def join(self, row, prior, training, held_ids, held_routes):
        """Return an auditable object target or a single exclusion reason."""
        key = row["scan"], str(row["path_id"])
        entity = f"s{int(row['objId']):05d}"
        if any(row[k] != prior[k] for k in ("objId", "scan", "path_id")):
            raise ValueError(f"Conflicting REVERIE releases for {row['id']}")
        if key in held_ids:
            return "excluded_val_seen_path"
        if key not in training:
            return "no_official_r2r_ce_train_path"
        if entity not in self.objects:
            return "no_bound_map_instance"
        path = row["path"]
        if not path or path[0] not in self.panos or path[-1] not in self.panos:
            return "missing_raw_panorama"
        texts = set(map(normalize, prior["instructions_l"]))
        ep = next((e for e in training[key] if route_id(e) not in held_routes
                   and normalize(e["instruction"]["instruction_text"]) in texts
                   and str(e["episode_id"]) in self.labels), None)
        if ep is None:
            return "no_verified_r2r_demo"
        ref_id = str(ep["episode_id"])
        label = self.labels[ref_id]
        if (label["source"] != "r2r" or label["trajectory"] != key[1]
                or normalize(label["text"]) != normalize(ep["instruction"]["instruction_text"])
                or math.dist(label["rotation"], ep["start_rotation"]) > 1e-4):
            raise ValueError(f"Incorrect demonstration for {row['id']}")
        start, end = label["route"][0], label["route"][-1]
        goal = ep["goals"][0]["position"]
        errors = [math.dist(self.panos[p][::2], q[::2])
                  for p, q in [(path[0], ep["start_position"]), (path[-1], goal)]]
        if max(errors) > MAX_PANO_OFFSET_M:
            return "panorama_endpoint_mismatch"
        if start not in self.reachable:
            self.reachable[start] = connected(start, self.graph)
        allowed = self.reachable[start]
        obj = self.objects[entity]
        bound, stops = set(obj["bound_nodes"]), set(label["stops"])
        if not bound & allowed:
            return "unreachable_target"
        if not bound & allowed & stops:
            return "no_demonstration_stop_binding"
        shared, rivals = set(), []
        for other in self.classes[normalize(obj["category"])]:
            if other["entity"] == entity:
                continue
            nodes = set(other["bound_nodes"])
            overlap, near, reachable = nodes & bound, nodes & stops, nodes & allowed
            shared.update(overlap)
            rivals.append(dict(**other, overlap=sorted(overlap), near_demo_stop=sorted(near),
                               reachable_nodes=sorted(reachable),
                               same_room=other["room"] == obj["room"] and obj["room"] >= 0,
                               disjoint_outside_demo=bool(reachable and not overlap and not near)))
        valid = (bound & allowed & stops) - shared
        if not valid:
            return "only_ambiguous_stops"
        if start in valid or start == end:
            return "trivial_start"
        target = min(valid, key=lambda i: (math.dist(self.graph.xyz[i], goal), i))
        points = []
        for p in self.entities[entity]["targets"]:
            i = self.loc[p["node"]]
            points.append(dict(row=i, node_id=p["node"], quality=p.get("approach_quality"),
                               object_range_m=p.get("object_range_m"), shared=i in shared,
                               in_demonstration_stops=i in stops, reachable=i in allowed))
        return dict(
            scene=key[0], source="reverie", source_release="train_v2", source_id=row["id"],
            ref_id=ref_id, path_id=row["path_id"], rotation=label["rotation"], start=start,
            stops=sorted(valid), target=target, **obj, aliases=self.entities[entity].get("aliases", []),
            points=points, source_path=path, rivals=rivals, shared=sorted(shared),
            same_room=sum(v["same_room"] for v in rivals),
            other_room=sum(v["room"] >= 0 and obj["room"] >= 0 and not v["same_room"] for v in rivals),
            disjoint_outside_demo=sum(v["disjoint_outside_demo"] for v in rivals),
            demonstration_end=end, demonstration_target_distance_m=round(math.dist(self.graph.xyz[target], goal), 4),
            start_pano_xz_error_m=round(errors[0], 4), end_pano_xz_error_m=round(errors[1], 4),
            v1_path_unchanged=path == prior["path"],
            instance_source="REVERIE-v2 scan+objId -> MP3D .house O -> sXXXXX",
            point_source="v9 bound geometry intersect reachable R2R train demonstration stop set, remove same-category shared nodes",
            rotation_source="R2R VLNCE train path", point_is_official=False, action_supervision=False,
            supervision="object_location_only")

    def nearby(self, record, region, text):
        """Check proximity only. This never labels a relation or selects a negative."""
        obj = self.entities[record["entity"]]
        for word in record["match"]:
            target = re.search(r"\b" + re.escape(word) + r"\b", text)
            relation = RELATION.match(text[target.end():].strip())
            if not relation:
                continue
            name = relation["noun"]
            if name not in self.names:
                name = name.split()[0]
            matches = []
            for anchor in sorted(self.names[name]):
                other = self.entities[anchor]
                if normalize(other["category"]) == normalize(obj["category"]):
                    continue
                if not any(region in self.members[p["node"]] for p in other.get("targets", ())):
                    continue
                distance = math.dist(obj["position"], other["position"])
                if distance <= MAX_CONTEXT_RANGE_M:
                    matches.append(dict(anchor=anchor, word=name, category=other["category"],
                                        distance_m=round(distance, 3)))
            if matches:
                return matches
        return []

    def ground(self, record, text):
        # The primary anchor can be in another room. Check the actual geometric
        # landing against the .house room, even for non-primary binding points.
        x = deepcopy(record)
        for p in x["points"]:
            p["regions"] = sorted(self.members[p["node_id"]])
            p["same_official_room"] = x["room"] >= 0 and any(
                room_id(k) == x["room"] for k in p["regions"])
        points = {p["row"]: p for p in x["points"]}
        x["stops"] = [i for i in x["stops"] if points[i]["same_official_room"]
                      and points[i]["quality"] == "near"]
        if not x["stops"]:
            return "no_near_official_room_stop"
        if x["target"] not in x["stops"]:
            return "previous_recommended_stop_outside_room"
        x["point_source"] += "; only near points in original MP3D object room"
        region = next(k for k in points[x["target"]]["regions"] if room_id(k) == x["room"])
        x["point_region"] = region
        x["point_room_category"] = self.regions[region]["category"]
        names = room_names(x["point_room_category"])
        x["primary_room_consistent"] = room_id(x["region"]) == x["room"]
        x["room_cues"] = sorted(w for w in names if mentions(text, w))
        x["visual_cues"] = sorted(set(VISUAL.findall(text)))
        x["contrast_rooms"] = []
        for rival in x["rivals"]:
            inside, categories = set(), set()
            for i in rival["reachable_nodes"]:
                for key in self.members[self.graph.ids[i]]:
                    if rival["room"] >= 0 and room_id(key) == rival["room"]:
                        inside.add(i)
                        categories.add(self.regions[key]["category"])
            rival["room_categories"] = sorted(categories)
            rival["reachable_in_room"] = sorted(inside)
            if (x["room_cues"] and rival["disjoint_outside_demo"] and inside
                    and not rival["same_room"] and all(not room_names(c) & names for c in categories)):
                x["contrast_rooms"].append(rival["entity"])
        x["near_cues"] = self.nearby(x, region, text)
        x["map_cue"] = bool((x["room_cues"] or x["near_cues"]) and not x["visual_cues"])
        x["stronger_cue"] = bool(x["map_cue"] and x["primary_room_consistent"]
                                 and (x["near_cues"] or x["contrast_rooms"]))
        x["point_reliability"] = (
            "reachable and unique same-category binding in demonstration stop set, close, official object room")
        return x


def summary(rows):
    return dict(
        instructions=len(rows), tasks=len({x["source_id"] for x in rows}),
        scenes=len({x["scene"] for x in rows}), objects=len({(x["scene"], x["entity"]) for x in rows}),
        paths=len({(x["scene"], x["path_id"]) for x in rows}),
        same_room=sum(bool(x["same_room"]) for x in rows),
        other_room=sum(bool(x["other_room"]) for x in rows),
        action_or_inspection=sum(x["instruction_kind"] == "action_or_inspection" for x in rows),
        categories=Counter(x["category"] for x in rows).most_common(18))


def write_jsonl(folder, name, records):
    with (folder / f"reverie-{name}.jsonl").open("w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("reverie-*.json*")):
        raise FileExistsError("Use an unused output directory. Reuse existing annotations via --sources.")
    sources = args.sources or args.out
    rows = read(sources / "rev-v2.json")
    prior = {r["id"]: r for r in read(sources / "REVERIE_train.json")}
    maps = read(args.inputs / "graphs.json")
    train = defaultdict(list)
    for ep in episodes(args.data, "train"):
        train[path_id(ep)].append(ep)
    held = episodes(args.data, "val_seen")
    held_ids = set(map(path_id, held))
    held_routes = set(map(route_id, held))
    by_scene, assignments = defaultdict(list), defaultdict(set)
    for row in rows:
        scene = row["scan"]
        if (scene not in maps["splits"]["train"] or scene in maps["splits"]["val_unseen"]
                or not row["path"] or not row["instructions"]):
            raise ValueError(f"Invalid training row {row['id']}")
        by_scene[scene].append(row)
        for text in row["instructions"]:
            assignments[scene, row["path"][0], normalize(text)].add(row["objId"])

    excluded, counts, quality = {}, Counter(), Counter()
    ready, other, grounded = [], [], []
    for scene, group in sorted(by_scene.items()):
        building = Building(args, scene, maps["maps"][scene])
        for row in group:
            item = building.join(row, prior[row["id"]], train, held_ids, held_routes)
            if isinstance(item, str):
                counts[item] += len(row["instructions"])
                excluded[row["id"]] = item
                continue
            counts["verified_binding"] += len(row["instructions"])
            forms = noun_forms([item["category"], item["raw_category"], *item["aliases"]])
            seen = set()
            for j, text in enumerate(row["instructions"]):
                normalized = normalize(text)
                if not normalized or normalized in seen:
                    counts["empty_or_duplicate_instruction"] += 1
                    continue
                seen.add(normalized)
                if len(assignments[scene, row["path"][0], normalized]) > 1:
                    counts["multiple_labels_for_same_input"] += 1
                    continue
                matched = sorted((n for n in forms if mentions(normalized, n)), key=lambda n: (-len(n), n))
                strict = bool(matched and item["disjoint_outside_demo"] and not item["shared"])
                kind = "action_or_inspection" if ACTION.search(normalized) else "unclassified_grounding"
                record = dict(item, id=f"{row['id']}_{j}", text=text, match=matched, strict=strict,
                              instruction_kind=kind, explicit_name=bool(matched))
                if not matched or not item["rivals"]:
                    other.append(record)
                    continue
                ready.append(record)
                if strict:
                    result = building.ground(record, normalized)
                    if isinstance(result, str):
                        quality[result] += 1
                    else:
                        grounded.append(result)
        print(f"{scene}  ready {len(ready)}  grounded {len(grounded)}", flush=True)
    if not rows or len({r["id"] for r in ready + other}) != len(ready) + len(other):
        raise ValueError("Empty source or duplicate REVERIE instruction IDs")
    strict = [r for r in ready if r["strict"]]
    selected = [r for r in grounded if r["stronger_cue"] and r["point_room_category"] != "room"]
    counts.update(strict=len(strict), rivals_explicit_name=len(ready))
    stats = dict(official=dict(scenes=len(by_scene), tasks=len(rows),
                               instructions=sum(len(r["instructions"]) for r in rows)),
                 counts=counts, all_verified=summary(ready + other), ready=summary(ready), strict=summary(strict))
    detail = dict(before=len(strict), quality=quality, in_room=summary(grounded),
                  map_cue=summary([x for x in grounded if x["map_cue"]]),
                  stronger_cue=summary([x for x in grounded if x["stronger_cue"]]),
                  selected=summary(selected))
    # Reject existing outputs, and never publish a partially written manifest.
    with TemporaryDirectory(dir=args.out) as tmp:
        folder = Path(tmp)
        write_jsonl(folder, "ready", ready)
        write_jsonl(folder, "other", other)
        write_jsonl(folder, "grounded", grounded)
        for name, data in [("summary", stats), ("excludes", excluded), ("grounded-summary", detail)]:
            (folder / f"reverie-{name}.json").write_text(json.dumps(data, indent=2) + "\n")
        for path in folder.iterdir():
            path.rename(args.out / path.name)
    print(json.dumps(detail["selected"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="Destination run directory")
    p.add_argument("--sources", type=Path, help="Author-provided train JSONs, defaults to --out")
    p.add_argument("--inputs", type=Path, required=True, help="Project graphs.json, memory/ and data/")
    p.add_argument("--labels", type=Path, required=True, help="Per-scene training labels")
    p.add_argument("--data", type=Path, default=Path("data"), help="Root containing r2r/ and scene_datasets/")
    torch.set_num_threads(1)
    prepare(p.parse_args())
