"""Task-conditioned, online semantic supplements. No archive or oracle access."""
from math import dist
from pathlib import Path

import numpy as np
from PIL import Image

from ..io import write_json
from ..pipeline.world import World
from .task_query import matches_target
from .annotation import approach_nodes, approach_fact


class LiveSemantic:
    def __init__(self, planner, cfg, detector, root, *, search=None):
        self.planner, self.cfg, self.detector = planner, cfg, detector
        self.root = Path(root) if root is not None else None
        self.query = None
        self.search = search
        self.settings = cfg.get("live_semantics", {})
        self.enabled = self.settings.get("enabled", True) and detector is not None and self.root is not None
        self.views = []
        self.log = []
        self.visible = []
        self.error = None
        self.new_ids = set()

    def set_goal(self, queries):
        # Keep the existing missing-destination-hint trigger; this is not continuous detection.
        self.query=next((q for q in queries if q["kind"]=="object"),None)

    def grounded(self):
        return [eid for eid, e in self.planner.entities.items()
                if self.query and matches_target(self.query, e, self.planner.regions) and e["targets"]]

    def state(self):
        if not self.query:
            return None
        found = self.grounded()
        return {"query": self.query, "state": "mapped_or_live_approach" if found else "not_yet_grounded",
                "matching_entities": found, "live_visible": self.visible,
                "detector": "error" if self.error else "available" if self.enabled else "unavailable_or_disabled",
                "guidance": "This is a retrieved destination hint, not a confirmed goal. Missing label is not evidence of absence. Navigate to relevant mapped regions and inspect actual views; only stop when the full instruction is satisfied."}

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
                prompt = " ".join([*self.query["attributes"].values(),self.query["category"]])
                response = self.detector.call({"image": str(rgb_path), "imgsz": self.settings.get("imgsz", 640),
                                               "classes": [prompt] if self.settings.get("text_prompt_weights") else None})
                receipt["detections"] = response["detections"]
                world = World("live", self.cfg["mapping"], self.cfg["sensors"])
                world.detect(response, ref, item["depth"], camera, anchors[0])
                labels = sorted({obj["category"] for obj in world.entities.values()})
                scores = self.search.label_similarity(self.query, labels) if self.search is not None else {}
                receipt["label_similarity"] = scores
                for obj in world.entities.values():
                    label, pos = obj["category"], obj["position"]
                    # Detector observations without the requested attributes are only category evidence.
                    if self.settings.get("text_prompt_weights") and label.casefold()==prompt.casefold():
                        label=self.query["category"]
                    exact = matches_target(self.query, {"name": label, "category": label}, relaxed=True)
                    similarity = scores.get(obj["category"])
                    semantic_match = (not exact and similarity is not None and
                                      similarity >= self.settings.get("min_label_similarity", .82))
                    if not exact and not semantic_match:
                        continue
                    current_visible.append({"name": label, "evidence_ref": ref, "confidence": obj["confidence"],
                                         "depth_localized": pos is not None,
                                         "label_match": "category" if exact else "embedding_hint",
                                         "semantic_similarity": similarity})
                    if pos is None or dist((pos[0],pos[2]),(point[0],point[2])) > self.settings.get("max_object_range_m", 2.5):
                        continue
                    # Only the already connected map can provide landing points.
                    targets = approach_nodes(self.planner.nodes, self.planner.floors, pos, anchors)
                    if not targets:
                        continue
                    if any(e.get("position") is not None and dist(pos,e["position"])<.20 and
                           matches_target(self.query,e,self.planner.regions,relaxed=True)
                           for k,e in self.planner.entities.items() if k in self.new_ids):
                        continue
                    eid = f"live_entity_{len(self.new_ids):04d}"
                    region = next(iter(self.planner.nodes[targets[0]]["regions"]), None)
                    self.planner.entities[eid] = {"name":label, "category":label, "aliases":[self.query["category"]] if semantic_match else [], "region":region,
                        "label_match":"category" if exact else "embedding_hint", "semantic_similarity":similarity,
                        "position":pos, "anchor":targets[0], "views":[{"node":anchors[0],"frame":ref}],
                        "targets":[approach_fact(self.planner.nodes,pos,n,"near_live_landmark") for n in targets],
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
