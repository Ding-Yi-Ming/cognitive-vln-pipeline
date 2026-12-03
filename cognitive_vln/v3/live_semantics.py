"""Task-conditioned, online semantic supplements. No archive or oracle access."""
from math import dist
from pathlib import Path
import re

import numpy as np
from PIL import Image

from ..io import write_json
from ..pipeline.world import World
from ..v2.semantic import ALIASES
from .annotation import approach_nodes


def target_phrase(instruction):
    # Conservative extraction: do not turn an intermediate landmark or a generic
    # single shared word into a confirmed target. The ranker still sees all text.
    clauses = re.split(r"[.!?;]|\bthen\b|,", instruction.lower())
    clauses = [c.strip() for c in clauses if c.strip() and c.strip() not in {"stop", "and stop"}]
    if not clauses:
        return None
    match = re.search(r"\b(?:stop|wait|stand|end up|go|walk|navigate|move|head)\s+(?:next to|in front of|near|beside|by|at|to|towards|into)\s+(?:the |a |an )?(.+)$", clauses[-1])
    if not match:
        return None
    phrase = re.split(r"\s+(?:and stop|on your (?:left|right)|to your (?:left|right))\b", match[1])[0].strip()
    return phrase if 0 < len(phrase.split()) <= 6 else None


def normalized(label):
    return ' '.join(re.findall(r"[a-z0-9]+", label.lower()))


def matches_target(query, entity):
    if not query or entity.get("status") == "rejected":
        return False
    labels=[normalized(label) for label in [entity["name"],entity["category"],*entity.get("aliases",[])]]
    query=normalized(query)
    if any(f" {query} " in f" {label} " for label in labels): return True
    if any(query in synonyms and any(label in synonyms for label in labels) for synonyms in ALIASES.values()):
        return True
    # Match qualifiers only in conjunction with the object noun or a synonym.
    base=list(labels)
    for synonyms in ALIASES.values():
        if any(label in synonyms for label in labels):
            base.extend(synonyms)
    values=[normalized(v) for v in entity.get("attributes",{}).values()]
    return any(f" {label} " in f" {query} " and
               (any(query==f"{value} {label}" for value in values) or
                query==" ".join([*values,label])) for label in base)



class LiveSemantic:
    def __init__(self, planner, cfg, instruction, detector, root):
        self.planner, self.cfg, self.detector = planner, cfg, detector
        self.root = Path(root) if root is not None else None
        self.query = target_phrase(instruction)
        self.settings = cfg.get("live_semantics", {})
        self.enabled = self.settings.get("enabled", True) and detector is not None and self.root is not None
        self.views = []
        self.log = []
        self.visible = []
        self.error = None
        self.new_ids = set()

    def grounded(self):
        return [eid for eid, e in self.planner.entities.items()
                if matches_target(self.query, e) and e.get("targets")]

    def state(self):
        if not self.query:
            return None
        found = self.grounded()
        return {"query": self.query, "state": "mapped_or_live_approach" if found else "not_yet_grounded",
                "matching_entities": found, "live_visible": self.visible,
                "detector": "error" if self.error else "available" if self.enabled else "unavailable_or_disabled",
                "guidance": "Missing label is not evidence of absence. Navigate to relevant mapped regions and inspect actual views; only stop when the full instruction is satisfied."}

    def can_scan(self, point):
        return bool(self.query and self.enabled and not self.error and not self.grounded() and
                    sum(dist(point, p) < .35 for p, _, _ in self.views) < self.cfg["execution"].get("max_scans_without_motion", 5)+1)

    def inspect(self, live):
        if not self.query or not self.enabled or self.error or self.grounded():
            return False
        point = live.position
        anchors = [n for _, n in self.planner.anchor_list(point, live.local)]
        if not anchors:
            return False
        current_visible=[]
        scanned=False
        for view, item in live.last_views.items():
            camera = item["camera"]
            rotation = np.asarray(camera["rotation_xyzw"])
            if any(view == old_view and dist(point, past) < self.settings.get("min_translation_m", .75)
                   and abs(float(np.dot(rotation, previous))) > .9659 for past, previous, old_view in self.views):
                continue
            scanned=True
            serial = len(self.log)
            ref = f"live:{serial:05d}:{view}"
            self.root.mkdir(parents=True, exist_ok=True)
            rgb_path = self.root / f"{serial:05d}_{view}.png"
            depth_path = self.root / f"{serial:05d}_{view}.npz"
            Image.fromarray(np.asarray(item["rgb"])[...,:3]).convert("RGB").save(rgb_path)
            np.savez_compressed(depth_path, depth=item["depth"])
            receipt = {"ref": ref, "position": list(point), "camera": camera, "rgb": str(rgb_path),
                       "depth": str(depth_path), "query": self.query, "added": []}
            self.log.append(receipt)
            self.views.append((list(point), rotation, view))
            try:
                response = self.detector.call({"image": str(rgb_path), "imgsz": self.settings.get("imgsz", 640),
                                               "classes": [self.query] if self.settings.get("text_prompt_weights") else None})
                receipt["detections"] = response["detections"]
                world = World("live", self.cfg["mapping"], self.cfg["sensors"])
                world.detect(response, ref, item["depth"], camera, anchors[0])
                for obj in world.entities.values():
                    label, pos = obj["category"], obj["position"]
                    if not matches_target(self.query, {"name": label, "category": label}):
                        continue
                    current_visible.append({"name": label, "evidence_ref": ref, "confidence": obj["confidence"],
                                         "depth_localized": pos is not None})
                    if pos is None or dist((pos[0],pos[2]),(point[0],point[2])) > self.settings.get("max_object_range_m", 2.5):
                        continue
                    # Only the already connected map can provide landing points.
                    targets = approach_nodes(self.planner.nodes, self.planner.floors, pos, anchors)
                    if not targets:
                        continue
                    eid = f"live_entity_{len(self.new_ids):04d}"
                    region = next(iter(self.planner.nodes[targets[0]]["regions"]), None)
                    self.planner.entities[eid] = {"name":label, "category":label, "aliases":[], "region":region,
                        "position":pos, "anchor":targets[0], "views":[{"node":anchors[0],"frame":ref}],
                        "targets":[{"node":n,"kind":"near_live_landmark","status":"verified_landing_near_observed_object"} for n in targets],
                        "threshold":None,"connections":[],"evidence_refs":[ref],"source":"live_rgbd_detector",
                        "status":"live_single_view_unconfirmed","confidence":obj["confidence"],"attributes":{},
                        "detections":obj["attributes"]}
                    for n in targets:
                        self.planner.targets.setdefault(n,[]).append((eid,"near_live_landmark"))
                    self.new_ids.add(eid)
                    receipt["added"].append(eid)
            except (ValueError, RuntimeError, TimeoutError, OSError, KeyError) as error:
                self.error = str(error)
                receipt["error"] = self.error
            write_json(self.root / f"{serial:05d}.json",receipt)
        if scanned: self.visible=current_visible
        return bool(self.grounded())

    def report(self):
        return {"target_query": self.query, "enabled": self.enabled, "detector_error": self.error,
                "scans": self.log, "entities": {k:self.planner.entities[k] for k in sorted(self.new_ids)},
                "frozen_map_modified": False}
