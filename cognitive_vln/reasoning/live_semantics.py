"""Instruction-wide online semantic observations and per-episode graph supplements."""
from math import dist
from pathlib import Path

import numpy as np
from PIL import Image

from ..io import write_json
from ..pipeline.world import World
from ..pipeline.object_fusion import geometry_match, summarize_observations, supported, detector_status
from ..mapping.object_vocabulary import filter_detections, detector_prompt_candidates
from ..mapping.geometry import graph_distances
from ..mapping.navigation import line_checked
from .task_query import matches_target, canonical_object, category_matches
from .annotation import approach_nodes, approach_fact
from .object_regions import ObjectRegionIndex, PROTOCOL as REGION_BINDING_PROTOCOL


def same_instance(obj, entity, merge_m, *, same_label=True, policy=None):
    """Conservative 3-D association. A shared class or waypoint is not identity."""
    if (obj.get("localization_mode") == "semantic_point_only_v1" or
            entity.get("localization_mode") == "semantic_point_only_v1"):
        return False  # A coarse point is not evidence of 3-D instance identity.
    if obj["position"] is None or entity.get("position") is None:
        return False
    now=[a["values"] for a in obj["attributes"] if a["values"].get("bounds_xyz")]
    past=[a["values"] for a in entity.get("detections",[])
          if a.get("values",{}).get("bounds_xyz")]
    if not now or not past:
        return same_label and dist(obj["position"],entity["position"]) < merge_m
    return any((same_label or (policy is not None and supported(a,policy) and supported(b,policy)))
               and geometry_match(obj["position"],a["bounds_xyz"],entity["position"],b["bounds_xyz"],
                                  same_label=same_label,merge_m=merge_m) is not None
               for a in now for b in past)


class LiveSemantic:
    def __init__(self, planner, cfg, detector, root, *, search=None):
        self.planner, self.cfg, self.detector = planner, cfg, detector
        self.root = Path(root) if root is not None else None
        self.queries = []
        self.search = search
        self.settings = cfg.get("live_semantics", {})
        self.enabled = self.settings.get("enabled", True) and detector is not None and self.root is not None
        self.views = []
        self.log = []
        self.visible = []
        self.error = None
        self.new_ids = set()
        self.new_nodes = set()
        self.supplemented_ids = set()

    def set_queries(self, queries):
        # Include every instruction-retrieved object, not merely the destination hint.
        self.queries=[]
        for q in queries:
            if q["kind"]=="object" and q not in self.queries:
                self.queries.append(q)

    def grounded(self, query):
        return [eid for eid,e in self.planner.entities.items()
                if matches_target(query,e,self.planner.regions) and e["targets"]]

    def state(self):
        if not self.queries:
            return None
        missing=[q for q in self.queries if not self.grounded(q)]
        return {"state":"not_yet_grounded" if missing else "mapped_or_live_approach",
                "tracked_categories":list(dict.fromkeys(q["category"] for q in self.queries))[:10],
                "tracked_query_count":len(self.queries),"missing_query_count":len(missing),
                "missing_queries":missing[:3],
                "live_visible":self.visible[:8],
                "last_scan_ref":self.log[-1]["ref"] if self.log else None,
                "detector":"error" if self.error else "available" if self.enabled else "unavailable_or_disabled",
                "guidance":"Last scanned view, not current visibility or task completion. Existing instances do not prove all instances are mapped."}

    def can_scan(self, point):
        # Keep explicit extra SCAN options limited to missing cues. Ordinary movement
        # and view changes are observed even when every class already has a match.
        return bool(self.queries and self.enabled and not self.error and
                    any(not self.grounded(q) for q in self.queries) and
                    sum(dist(point,p)<.35 for p,_,_ in self.views)<self.cfg["execution"].get("max_scans_without_motion",5)+1)

    def inspect(self, live):
        if not self.queries or not self.enabled or self.error:
            return False
        point=live.position
        anchors=[n for _,n in self.planner.anchor_list(point,live.local)]
        # Still sense from mid-edge/unanchored poses. A more distant anchor is
        # usable only with a directly verified, obstacle-checked connection.
        if not anchors:
            floor=self.planner.floor(point)
            if floor is not None:
                anchors=[n for d,n in self.planner.nearby_nodes(point,self.planner.nodes)
                         if d<=2.5 and line_checked(floor,point,self.planner.nodes[n]["position"]) and
                         self.planner.steerable(point,self.planner.nodes[n]["position"],live.local)][:3]
        current_visible=[]
        scanned=changed=False
        categories=list(dict.fromkeys(q["category"] for q in self.queries))
        for view,item in live.last_views.items():
            camera=item["camera"]
            rotation=np.asarray(camera["rotation_xyzw"])
            # Low-frequency continuous perception: translation or new view, no
            # repeat at the same pose. Revisit after intervening observations.
            previous=next(((p,r) for p,r,v in reversed(self.views) if v==view),None)
            if previous and dist(point,previous[0])<self.settings.get("min_translation_m",.75) and abs(float(np.dot(rotation,previous[1])))>.9659:
                continue
            scanned=True
            serial=len(self.log)
            ref=f"live:{serial:05d}:{view}"
            self.root.mkdir(parents=True,exist_ok=True)
            rgb_path=self.root/f"{serial:05d}_{view}.png"
            depth_path=self.root/f"{serial:05d}_{view}.npz"
            Image.fromarray(np.asarray(item["rgb"])[...,:3]).convert("RGB").save(rgb_path)
            np.savez_compressed(depth_path,depth=item["depth"])
            receipt={"ref":ref,"position":list(point),"camera":camera,"rgb":str(rgb_path),"depth":str(depth_path),
                     "categories":categories,"added":[],"matched":[],"added_nodes":[],"supplemented":[],"unanchored":[]}
            self.log.append(receipt)
            self.views.append((list(point),rotation,view))
            try:
                prompts=list(dict.fromkeys(p for cat in categories for p in detector_prompt_candidates(cat)))
                if not prompts:
                    receipt["skipped"] = "no verified official prompt for queried categories"
                    write_json(self.root/f"{serial:05d}.json",receipt)
                    continue
                receipt["prompt_classes"] = prompts
                response=self.detector.call({"image":str(rgb_path),"classes":prompts})
                receipt["detections"]=response["detections"]
                world=World("live",self.cfg["mapping"],self.cfg["sensors"])
                active, excluded = filter_detections(response, prompts)
                receipt["excluded_detections"] = excluded
                # Transient visual hints are not persistent map landmarks. The
                # existing live range/anchor checks below still gate graph edits.
                world.detect(active,ref,item["depth"],camera,anchors[0] if anchors else None,
                             mapping_admission=False)
                labels=sorted({obj["category"] for obj in world.entities.values()})
                scores={cat:self.search.label_similarity({"category":cat},labels) for cat in categories} if self.search is not None else {}
                receipt["label_similarity"]=scores
                used=set()
                for obj in world.entities.values():
                    label,pos=obj["category"],obj["position"]
                    observed = {"name":label,"category":label}
                    relevant = [q for q in self.queries if matches_target(q,observed,relaxed=True)]
                    exact = [q for q in relevant if category_matches(q,observed)]
                    semantic=[(scores.get(cat,{}).get(label,0.),cat) for cat in categories]
                    best,category=max(semantic,default=(0.,label))
                    if not relevant and best<self.settings.get("min_label_similarity",.82):
                        continue
                    aliases=[] if relevant else [category]
                    matched_categories=list(dict.fromkeys(q["category"] for q in relevant)) or aliases
                    similarity=max((scores.get(cat,{}).get(label,0.) for cat in matched_categories),default=0.) if scores else None
                    visible={"name":label,"evidence_ref":ref,"confidence":obj["confidence"],
                             "depth_localized":pos is not None,"label_match":"category" if exact else "category_family_hint" if relevant else "embedding_hint",
                             "semantic_similarity":similarity}
                    current_visible.append(visible)
                    if pos is None or dist((pos[0],pos[2]),(point[0],point[2]))>self.settings.get("max_object_range_m",2.5):
                        continue
                    # Match known map AND earlier live instances, one-to-one per image.
                    # Do not use semantic similarity alone to merge adjacent distinct objects.
                    duplicates=[]
                    for eid,e in self.planner.entities.items():
                        if eid in used or e.get("status")=="rejected":
                            continue
                        same_label=canonical_object(label)==canonical_object(e["category"])
                        if same_instance(obj,e,self.settings.get("instance_merge_m",.15),
                                         same_label=same_label,policy=world.object_policy):
                            duplicates.append((dist(pos,e["position"]),not same_label,eid))
                    match=min(duplicates,default=None)
                    matched=match[2] if match else None
                    if matched:
                        used.add(matched)
                        visible["entity"]=matched
                        receipt["matched"].append({"entity":matched,"label":label,"position":pos,
                                                   "label_conflict":match[1]})
                        e=self.planner.entities[matched]
                        # Existing frozen labels are never overwritten by a live observation.
                        # A conflicting detection is evidence only, not a new alias or target.
                        e.setdefault("live_detections",[]).extend(obj["attributes"])
                        if match[1]:
                            visible["label_match"]="geometry_match_label_conflict"
                            continue
                        if e.get("source")=="live_rgbd_detector":
                            e["detections"].extend(obj["attributes"])
                            _,e["confidence"],e["detector_evidence"]=summarize_observations(
                                e["detections"],world.object_policy)
                            e["status"]=detector_status(e["detector_evidence"])
                        if e["targets"]:
                            continue
                    if not matched:
                        region,region_binding=ObjectRegionIndex(self.planner.regions,self.planner.floors).locate(pos)
                        if (region is None and self.planner.data.get("source",{}).get("object_region_binding_protocol")in {REGION_BINDING_PROTOCOL,"object_position_region_cells_v3","object_position_region_cells_v4"}
                                and self.planner.data.get("semantic_observation_audit",{}).get("object_region_binding",{}).get("require_bound")):
                            # Runtime does not call GPT for new objects: keep transient
                            # observations only, without adding an unbound graph entity.
                            receipt["unanchored"].append({"label":label,"position":pos,"reason":"offline_region_review_required",
                                                         "region_binding":region_binding})
                            continue
                    if not anchors:
                        receipt["unanchored"].append({"label":label,"position":pos,"reason":"no verified observation anchor"})
                        continue
                    targets=approach_nodes(self.planner.nodes,self.planner.floors,pos,anchors)
                    # Existing approach must also be reachable without blocked graph edges and
                    # must not currently be observed occupied.
                    reachable=set()
                    for anchor in anchors:
                        reachable.update(graph_distances(self.planner.nodes,self.planner.edges,anchor,self.planner.blocked)[0])
                    targets=[n for n in targets if n in reachable and
                             live.local.key(self.planner.nodes[n]["position"]) not in self.planner.live_occupied and
                             live.local.key(self.planner.nodes[n]["position"]) not in self.planner.collisions]
                    if not targets:
                        new_node=self.planner.add_live_approach(pos,anchors,live.local,ref)
                        if new_node:
                            targets=[new_node]
                            self.new_nodes.add(new_node)
                            receipt["added_nodes"].append(new_node)
                    if not targets:
                        receipt["unanchored"].append({"label":label,"position":pos,"reason":"no verified connected landing"})
                        continue
                    if matched:
                        e=self.planner.entities[matched]
                        e["targets"].extend(approach_fact(self.planner.nodes,pos,n,"near_live_landmark",evidence_ref=ref) for n in targets)
                        e["views"].append({"node":anchors[0],"frame":ref})
                        e["evidence_refs"].append(ref)
                        self.supplemented_ids.add(matched)
                        receipt["supplemented"].append(matched)
                        eid=matched
                    else:
                        eid=f"live_entity_{len(self.new_ids):04d}"
                        self.planner.entities[eid]={"name":label,"category":label,"aliases":aliases,"region":region,"region_binding":region_binding,
                            "label_match":visible["label_match"],"semantic_similarity":similarity,
                            "position":pos,"anchor":targets[0],"views":[{"node":anchors[0],"frame":ref}],
                            "targets":[approach_fact(self.planner.nodes,pos,n,"near_live_landmark",evidence_ref=ref) for n in targets],
                            "threshold":None,"connections":[],"evidence_refs":[ref],"source":"live_rgbd_detector",
                            "status":"live_single_view_unconfirmed","confidence":obj["confidence"],"attributes":{},
                            "detections":obj["attributes"],"detector_evidence":obj["detector_evidence"]}
                        self.new_ids.add(eid)
                        receipt["added"].append(eid)
                    used.add(eid)
                    visible["entity"]=eid
                    for n in targets:
                        self.planner.targets.setdefault(n,[]).append((eid,"near_live_landmark"))
                    for n in dict.fromkeys([anchors[0],*targets]):
                        node=self.planner.nodes[n]
                        if eid not in node["entities"]:
                            self.planner.nodes[n]={**node,"entities":[*node["entities"],eid]}
                    changed=True
            except (ValueError,RuntimeError,TimeoutError,OSError,KeyError) as error:
                self.error=str(error)
                receipt["error"]=self.error
            write_json(self.root/f"{serial:05d}.json",receipt)
        if scanned:
            self.visible=current_visible
        return changed

    def report(self):
        return {"target_queries":self.queries,"enabled":self.enabled,"detector_error":self.error,
                "scans":self.log,"entities":{k:self.planner.entities[k] for k in sorted(self.new_ids)},
                "supplemented_entities":{k:self.planner.entities[k] for k in sorted(self.supplemented_ids)},
                "nodes":{k:self.planner.nodes[k] for k in sorted(self.new_nodes)},
                "edges":{k:e for k,e in self.planner.edges.items() if e["from"] in self.new_nodes or e["to"] in self.new_nodes},
                "frozen_map_modified":False}
