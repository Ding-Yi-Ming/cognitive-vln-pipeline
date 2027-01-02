"""Independent ScaleVLN and REVERIE training inputs for the fusion policy."""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from cognitive_vln.map_policy.config import read
from cognitive_vln.map_policy.memory_adapter import text_table
from goal_route_referents import attach_landmarks
from goal_route_scale import approved_rows, unambiguous, verify
from keypoint_wait import exit_if_paused
from prepare_goal_precision import TRAIN_SUCCESS_M


def scale_landmark_index(index):
    """Only adapt the metadata for training labels. Keep the actual map tokens intact."""
    texts = []
    for text in index["texts"]:
        if text.startswith("Node type: object.\nName: "):
            text = text.replace("\nName: ", "\nCategory: ", 1)
        texts.append(text)
    return dict(index, texts=texts)


def load_release(base, human, old, extra):
    """The two exports may cover the same buildings, never the same source row."""
    spec = read(base / "expanded/graphs.json")
    buildings = spec["maps"]
    cfg = read(base / "expanded/data/config.json")
    other = read(human / "graphs.json")["maps"]
    human_cfg = read(human / "data/config.json")
    if (set(spec["splits"]) != {"train"} or set(spec["splits"]["train"]) != buildings.keys()
            or any(sc.split("-", 1)[-1] in other for sc in buildings)
            or cfg["data"]["surface_protocol"] != "scalevln-training-surface-1"
            or cfg["model"] != human_cfg["model"]
            or cfg["data"]["text_root"] != human_cfg["data"]["text_root"]
            or Path(cfg["run"]) != (base / "expanded").resolve()
            or any(read(base / part / "done.exit") for part in ("expanded", "confirm", "replay", "candidates"))):
        raise ValueError("Unverified training map release")
    stats = [read(d / "inventory.json") for d in (old, extra)]
    source = read(base / "route-index.json")["source"]
    for prev, folder, item in zip((True, False), (old, extra), stats, strict=True):
        if (read(folder / "done.exit") or read(folder / "prepare.exit")
                or item.get("previous", False) != prev or item["source"] != source
                or item["scenes"].keys() != buildings.keys()):
            raise ValueError("Invalid prior or extra training export")
    return cfg, buildings, stats


def scale_scene(scene, kind, folders, menus, approved, memory, verified):
    idx = memory.index
    if verified["scene"] != scene or verified["mode"] not in ("path", "surface"):
        raise ValueError("Unverified training stops")
    rows = {}
    for tag, folder, menu in zip(("prior", "extra"), folders, menus, strict=True):
        count = 0
        with (folder / "rows" / (scene + ".jsonl")).open() as stream:
            for r in map(json.loads, stream):
                key = r["row"]
                if (key in rows or (key in approved) != (tag == "prior") or not r["cues"]
                        or not 0 <= r["anchor_m"] <= 2.8 or not 1 <= len(r["points"]) <= 117):
                    raise ValueError(f"Unverified ScaleVLN ID or label {scene}/{key}")
                tier = "ordered" if r["ordered"] else "endpoint_only"
                if r.setdefault("tier", tier) != tier:
                    raise ValueError("Mismatched route labels")
                verify(r, scene, kind, None, idx, approved=approved if tag == "prior" else {key})
                # 3 m approach sets may exclude false landmark rivals, never define a hit.
                end = r["route"][-1]
                positive = verified["stops"][str(end)]
                if end not in positive or len(positive) != len(set(positive)):
                    raise ValueError("Missing exact stop or repeated approach")
                r["context_stops"] = sorted(set(r["stops"]).union(positive))
                r["stops"] = positive
                r["labels"] = [int(idx.column[v]) for v in r["points"]]
                r["group"] = "scale_" + tag
                r["start"] = r["route"][0]
                r["id"] = "scale_" + str(key)
                rows[key] = r
                count += 1
        if count != menu["scenes"][scene].get("selected", 0):
            raise ValueError("Missing ScaleVLN rows")
    # Collapse duplicate model inputs and reject conflicting goals across both exports.
    return {r["row"]: r for r in unambiguous(rows.values())}


def reverie_rows(folder, allowed):
    """Check official REVERIE commands and use their own continuous initial heading."""
    raw = {r["id"]: r for r in read(folder / "rev-v2.json")}
    scenes = defaultdict(dict)
    seen = set()
    with (folder / "reverie-grounded.jsonl").open() as stream:
        for r in map(json.loads, stream):
            if r["source"] != "reverie" or r["source_release"] != "train_v2":
                raise ValueError("Expected official REVERIE commands")
            if not r["stronger_cue"] or r["point_room_category"] == "room":
                continue
            sites = precise_objects(r)
            if not sites:
                continue
            original = raw[r["source_id"]]
            sc, key = r["scene"], r["id"]
            h = original["heading"]
            identity = sc, r["start"], h, " ".join(r["text"].lower().split())
            if (sc not in allowed or key in seen or identity in seen or not math.isfinite(h)
                    or original["scan"] != sc or original["path"] != r["source_path"]
                    or r["text"] not in original["instructions"] or original["path_id"] != r["path_id"]
                    or not r["strict"] or not r["explicit_name"] or r["visual_cues"]
                    or r["action_supervision"] or r["supervision"] != "object_location_only"
                    or not r["disjoint_outside_demo"] or r["start"] in sites or not r["rivals"]):
                raise ValueError("Unverified object task")
            seen.update((identity, key))
            # No guide route, segment, or action label is passed on.
            row = {k: r[k] for k in ("id", "scene", "source", "text", "start", "object_row",
                                     "entity", "category", "source_id")}
            spans = {m.span() for word in r["match"] for m in
                     re.finditer(r"\b" + re.escape(word) + r"\b", r["text"], re.I)}
            row.update(group="reverie", stops=sites, rotation=[0., -math.sin(h/2), 0., math.cos(h/2)],
                       rivals=[v["object_row"] for v in r["rivals"]], cues=[])
            if len(spans) == 1:
                row["cues"].append(dict(kind="object", name=r["category"], span=list(spans.pop()), step=0))
            scenes[sc][key] = row
    return scenes


def precise_objects(r):
    return sorted({p["row"] for p in r["points"] if p["row"] in r["stops"]
                   and p["quality"] == "near" and p["same_official_room"] and p["reachable"]
                   and not p["shared"] and 0 <= p["object_range_m"] < TRAIN_SUCCESS_M})


def verify_objects(memory, rows):
    links = defaultdict(set)
    for obj, node in memory.links[:, memory.link_features[:, -1].bool()].T.tolist():
        links[obj].add(node)
    idx = memory.index
    valid = memory.valid.tolist()
    for r in rows.values():
        obj, accepted = r["object_row"], set(r["stops"])
        costs = idx.tree(r["start"])[0]
        if (r["scene"] != memory.scene or not valid[obj] or memory.ids[obj] != r["entity"]
                or not accepted <= links[obj] or any(accepted & links[u] for u in r["rivals"])
                or not all(math.isfinite(costs[idx.column[p]]) for p in accepted)):
            raise ValueError("Unreachable or ambiguous object")
        for cue in r["cues"]:
            cue["sites"] = [int(idx.column[p]) for p in r["stops"]]


def load_external(g, base, folders, out, cfg, tokenizer, read_map):
    human = g / "fusion09/inputs"
    scfg, maps, menus = load_release(base, human, *folders)
    roster = approved_rows(read(g / "scale01/scale-05.json"))
    targets = g / "fusion10/expand16-sites"
    if (read(targets / "done.exit") or read(targets / "prepare.exit")
            or read(targets / "inventory.json")["radius"] != TRAIN_SUCCESS_M):
        raise ValueError("Missing precise alternative sites")
    texts = scale_landmark_index(text_table(scfg["data"]["map_text"])[0])
    pool, memory, counts, seen = {}, {}, Counter(), set()
    for j, (sc, spec) in enumerate(sorted(maps.items()), 1):
        exit_if_paused(out)
        if spec["split"] != "train" or spec["scene"] != sc or spec["kind"] not in ("manual", "auto"):
            raise ValueError("Unexpected training scene")
        approved = roster.pop(sc, set())
        if len(approved) != menus[0]["scenes"][sc].get("previous", 0):
            raise ValueError("ScaleVLN training inventory changed")
        if not any(m["scenes"][sc].get("selected") for m in menus):
            continue
        m = read_map(scfg, sc)[1]
        verified = read(targets / "sites" / (sc + ".json"))
        rows = scale_scene(sc, spec["kind"], folders, menus, approved, m, verified)
        if not rows or not seen.isdisjoint(rows):
            raise ValueError("Repeated or empty scene inventory")
        seen.update(rows)
        memory[sc], pool[sc] = m, rows
        attach_landmarks(memory, {k: (sc, r) for k, r in rows.items()}, texts, tokenizer)
        counts.update(r["group"] for r in rows.values())
        counts[spec["kind"]] += len(rows)
        counts[verified["mode"]] += len(rows)
        counts["scale_multiple_stops"] += sum(len(r["stops"]) > 1 for r in rows.values())
        counts["scale_buildings"] += 1
        if j % 100 == 0:
            print("Verified maps", j, counts, flush=True)
    if roster:
        raise ValueError("Unknown ScaleVLN training maps")
    counts["duplicate_or_conflict"] = sum(m["counts"]["selected"] for m in menus) - len(seen)
    split = read(human / "graphs.json")["splits"]
    reverie = reverie_rows(g / "fusion10/object-sources", set(split["train"]) - set(split["val_unseen"]))
    for sc, rows in reverie.items():
        exit_if_paused(out)
        memory[sc] = read_map(cfg, sc)[1]
        verify_objects(memory[sc], rows)
        pool[sc] = rows
        counts["reverie"] += len(rows)
        counts["reverie_buildings"] += 1
    counts.update(r2r=0, rxr=0, segment=0, total=sum(map(len, pool.values())))
    counts["landmarks"] = sum("landmark" in r for rows in pool.values() for r in rows.values())
    counts["object_nouns"] = sum(bool(r["cues"]) for rows in reverie.values() for r in rows.values())
    counts["cues"] = sum(len(r["cues"]) for rows in pool.values() for r in rows.values())
    if (not all(counts[k] for k in ("scale_prior", "scale_extra", "reverie", "landmarks", "cues"))
            or counts["total"] != counts["scale_prior"] + counts["scale_extra"] + counts["reverie"]):
        raise ValueError("Missing independent training data")
    return pool, memory, counts
