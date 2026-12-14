"""Regression guards for audited map-quality failure modes."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from PIL import Image

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic import portal_review as portals
from cognitive_vln.semantic import targeted_object_review as review
from cognitive_vln.semantic.evidence_trust import object_trust
from cognitive_vln.semantic.map import route_evidence
from cognitive_vln.semantic.object_regions import bind_object_regions, record_region_fallback
from cognitive_vln.semantic.region_footprints import validated_ownership
def row(label, x, prefix, *, status="multi_view_detection"):
    refs=[f"{prefix}0:front",f"{prefix}1:front"]
    pos=[x+.5,.5,.4]
    return {"category":label,"name":label,"source":"sam31_depth","position":pos,
            "confidence":.85,"status":status,"region":"room","evidence_refs":refs,
            "views":[{"frame":ref,"node":"n"} for ref in refs],"targets":[],
            "detections":[{"frame":ref,"values":{"center_xyz":pos,
                "bounds_xyz":[[x,.1,0],[x+1,.8,.8]],
                "category":label,"confidence":.85,"depth_supported_pixels":100,
                "mask_pixels":120,"polygon":[[.1,.1],[.7,.1],[.7,.7],[.1,.7]],
                "camera_xyz":[x,1.5,2]}} for ref in refs],
            "detector_evidence":{"tier":"reliable"}}



def leaf(nav, name):
    return {"floor":0,"category":name,"label":name,"cells":np.argwhere(nav).tolist(),
            "evidence_refs":["f:front"],"anchors":[],"nodes":[]}


def ray_obj(category, pos, camera_positions):
    return {"category":category,"position":pos,"status":"multi_view_detection",
            "evidence_refs":["f:front"],"detector_evidence":{"tier":"reliable"},
            "detections":[{"frame":"f:front","values":{"confidence":.9,
                "depth_supported_pixels":100,"mask_pixels":120,"camera_xyz":p,
                "center_xyz":pos}} for p in camera_positions]}


class QualityTests(TestCase):
    def test_audited_reliable_core_classes_wait_for_confirmation(self):
        rows={cat:row(cat,i*3,cat) for i,cat in enumerate(
                         (*sorted(review.CORE_RISK_REVIEW),"picture"))}
        selected,reasons=review.review_candidates(rows,"sam31",review.DEFAULTS)
        self.assertEqual(set(selected),review.CORE_RISK_REVIEW)
        for cat in selected:
            self.assertIn("audited_reliable_core_error",reasons[cat])
            self.assertEqual(object_trust(rows[cat]),"possible")
        self.assertEqual(object_trust(rows["picture"]),"reliable")
        yolo={c:row(c,i*3,c) for i,c in enumerate(review.CORE_RISK_REVIEW)}
        self.assertEqual(review.review_candidates(yolo,"yoloe",review.DEFAULTS)[0],[])

    def test_wall_side_rays_make_wrong_exclusive_owner_reviewable(self):
        nav=np.zeros((20,8),bool);nav[:5,:]=True;nav[15:,:]=True
        occupied=~nav
        floor=Floor(0,0,.1,(0,0),nav.copy(),occupied,np.ones_like(nav,float),nav)
        x=np.indices(nav.shape)[0]
        regions={"left":leaf(nav&(x<5),"left"),"right":leaf(nav&(x>=15),"right")}
        # centre closer to right, but visible surface independently measured
        # from the left side. A camera-only or single-pose rule must not flip it.
        pos=[1.25,1.2,.35]
        obj=ray_obj("mirror",pos,[[.25,1.32,.25],[.35,1.32,.55]])
        data={"source":{},"semantic":{"regions":regions,"entities":{"m":obj}},
              "frames":{"f":{"views":{"front":{}}}}}
        bind_object_regions(data,[floor])
        self.assertIsNone(obj["region"])
        self.assertEqual(obj["region_binding"]["method"],"ambiguous")
        self.assertEqual({r["region"] for r in obj["region_binding"]["review_candidates"]},
                         {"left","right"})
        audit=data["semantic_observation_audit"]["region_physical_footprints"]
        self.assertEqual(audit["observation_side_conflicts"][0]["entity_ids"],["m"])
        self.assertEqual(audit["observation_side_conflicts"][0]["observed_regions"],["left"])
        original=deepcopy(floor.dictionary())
        other=ray_obj("picture",pos,[[1.65,1.32,.25],[1.75,1.32,.55]])
        data["semantic"]["entities"]["p"]=other
        bind_object_regions(data,[floor])
        groups=data["semantic_observation_audit"]["region_physical_footprints"]["boundary_groups"]
        group=next(g for g in groups.values() if [12,3] in g["cells"])
        self.assertIn([12,3],group["dual_face_cells"])
        with self.assertRaises(ValueError):
            validated_ownership(group,{"left":[[12,3]]})
        record_region_fallback(obj,{"region_id":"left","evidence_refs":["f:front"]})
        record_region_fallback(other,{"region_id":"right","evidence_refs":["f:front"]})
        bind_object_regions(data,[floor],require_bound=True)
        self.assertEqual((obj["region"],other["region"]),("left","right"))
        self.assertEqual(floor.dictionary(),original)

    def test_single_pose_does_not_contest_room(self):
        nav=np.zeros((20,8),bool);nav[:5,:]=True;nav[15:,:]=True
        floor=Floor(0,0,.1,(0,0),nav.copy(),~nav,np.ones_like(nav,float),nav)
        x=np.indices(nav.shape)[0]
        obj=ray_obj("mirror",[1.25,1.2,.35],[[.25,1.32,.25]]*5)
        data={"source":{},"semantic":{"regions":{"left":leaf(nav&(x<5),"left"),
               "right":leaf(nav&(x>=15),"right")},"entities":{"m":obj}}}
        bind_object_regions(data,[floor])
        self.assertEqual(obj["region"],"right")
        self.assertFalse(data["semantic_observation_audit"]["region_physical_footprints"]["observation_side_conflicts"])

    def test_verified_portal_on_actual_crossing_and_no_invented_edges(self):
        nav=np.ones((12,6),bool)
        floor=Floor(0,0,.1,(0,0),nav.copy(),~nav,np.ones_like(nav,float),nav)
        x=np.indices(nav.shape)[0]
        left,right=leaf(x<6,"bedroom"),leaf(x>=6,"hallway")
        a,b=[.25,0,.25],[.95,0,.25]
        nodes={"a":{"position":a,"floor":0,"regions":["left"]},
               "b":{"position":b,"floor":0,"regions":["right"]}}
        edges={"a>b":{"from":"a","to":"b","path":[a,b],"length_m":.7},
               "b>a":{"from":"b","to":"a","path":[b,a],"length_m":.7}}
        data={"source":{"scene":"test"},"floor_maps":[floor.dictionary()],
              "semantic":{"regions":{"left":left,"right":right},"entities":{},"relations":{}},
              "geometry":{"nodes":nodes,"edges":edges},
              "frames":{"f":{"views":{"front":{"camera":{"position":[.25,1.3,.25],
                  "rotation_xyzw":[0,0,0,1]},"rgb":"actual.jpg"}}}}}
        original=deepcopy(data["geometry"])
        candidates=portals.crossing_candidates(data)
        self.assertEqual(len(candidates),1)
        ident,g=next(iter(candidates.items()))
        self.assertEqual(set(g["edges"]),set(edges))
        with TemporaryDirectory() as tmp:
            image=Path(tmp)/"actual.jpg";Image.new("RGB",(180,180),"gray").save(image)
            def response(prompt,context,images):
                self.assertEqual(len(images),1)
                return {"portals":{ident:{"kind":"doorway","edge":"a>b","evidence_refs":["f:front"]}}}
            with patch.object(portals,"MappingTeacher") as teacher:
                teacher.return_value.json_request.side_effect=response
                audit=portals.run_portal_review(data,tmp,{"review":{"max_output_tokens":1000}},
                    Path(tmp)/"review",image_paths={"f:front":image})
            self.assertEqual(audit["status"],"completed")
        self.assertEqual(portals.bind_structural_portals(data),["a","b"])
        self.assertEqual(data["geometry"],original)
        self.assertEqual(data["semantic"]["portals"][ident]["kind"],"doorway")
        self.assertEqual(data["semantic"]["entities"],{})
        events=route_evidence(data,[a,b],["a","b"],["a>b"])
        self.assertEqual([e["portal"] for e in events if e["type"]=="cross_portal"],[ident])
        self.assertFalse(any(e["type"]=="cross_portal" for e in route_evidence(data,[a,b],["a","b"],[])))
        with self.assertRaises(ValueError):
            portals._validate({"kind":"door","edge":"invented","evidence_refs":["f:front"]},
                              {**g,"views":[{"ref":"f:front"}]})
        data["semantic"]["portal_reviews"][ident]["edge"]="invented"
        self.assertEqual(portals.bind_structural_portals(data),[])
        self.assertFalse(data["semantic"]["portals"])

    def test_same_room_shower_door_has_real_sides_without_a_region_self_loop(self):
        from cognitive_vln.semantic.navigation import executed_portal_events
        from cognitive_vln.semantic.review_frozen_portals import apply_portal_overlay

        nav = np.ones((12,6),bool)
        floor = Floor(0,0,.1,(0,0),nav.copy(),~nav,np.ones_like(nav,float),nav)
        a,b = [.25,0,.25],[.95,0,.25]
        edges = {"a>b":{"from":"a","to":"b","path":[a,b]},
                 "b>a":{"from":"b","to":"a","path":[b,a]}}
        data = {"floor_maps":[floor.dictionary()],
                "geometry":{"nodes":{"a":{"floor":0,"regions":["bath"],"position":a},
                                     "b":{"floor":0,"regions":["bath"],"position":b}},"edges":edges},
                "semantic":{"regions":{"bath":leaf(nav,"bathroom")},
                            "entities":{"fixture":{"status":"confirmed","category":"shower",
                                                   "region":"bath","position":b}},"relations":{}},
                "decision_graph":{"nodes":["a"],"edges":{}},
                "frames":{"f":{"views":{"front":{}}}}}
        candidates = portals.crossing_candidates(data)
        self.assertEqual(len(candidates),1)
        ident,g = next(iter(candidates.items()))
        self.assertEqual(g["scope"],"within_region")
        decision = {"kind":"door","motion":"sliding","material":"glass","edge":"a>b",
                    "evidence_refs":["f:front"]}
        shown = {**g,"views":[{"ref":"f:front"}]}
        data["semantic"]["portal_reviews"] = {ident:portals._validate(decision,shown)}
        summary = apply_portal_overlay(data)
        self.assertEqual(summary["within_region"],1)
        record = data["semantic"]["portals"][ident]
        self.assertEqual(record["connections"],["bath"])
        self.assertEqual(data["semantic"]["relations"],{})
        self.assertEqual(record["sides"]["a"]["node"],"a")
        self.assertEqual(record["sides"]["b"]["node"],"b")
        self.assertEqual(record["directions"]["b>a"]["heading_xz"],[-1.,0.])
        self.assertEqual(edges["a>b"]["events"][0]["label"],"sliding glass door")
        self.assertEqual(edges["b>a"]["events"][0]["from_side"],"b")
        center=record["position"]
        history=executed_portal_events(data,[a,center,b],[("a",0),("b",.7)])
        self.assertEqual([event["to_side"] for event in history],["b"])
        self.assertEqual(executed_portal_events(data,[a,center,a],[("a",0)]),[])
        data["semantic"]["portal_reviews"][ident] = portals._validate({**decision,"edge":None},shown)
        summary = apply_portal_overlay(data)
        self.assertEqual(summary["visual_only"],1)
        self.assertEqual(edges["b>a"]["events"],[])
        self.assertNotIn(ident,data["semantic"]["regions"]["bath"]["portals"])

    def test_unrestricted_replay_batches_every_candidate_and_retries_missing_reply(self):
        nav = np.ones((8,6),bool)
        floor = Floor(0,0,.1,(0,0),nav.copy(),~nav,np.ones_like(nav,float),nav)
        point = [.25,0,.25]
        data = {"source":{"scene":"test"},"semantic":{},
                "geometry":{"edges":{"a>b":{"path":[point,[.65,0,.25]]}}},
                "floor_maps":[floor.dictionary()]}
        cases = {f"p{i:02d}":{"floor":0,"candidates":["bath"],"scope":"within_region",
                             "edges":{"a>b":point}} for i in range(13)}
        def response(prompt,context,images):
            shown = context["crossings"]
            omitted = "p00" if "validation_feedback" not in context else None
            return {"portals":{ident:{"kind":"open_passage","edge":"a>b","evidence_refs":["f:front"]}
                               for ident in shown if ident!=omitted}}
        with TemporaryDirectory() as tmp, \
             patch.object(portals,"crossing_candidates",return_value=cases), \
             patch("cognitive_vln.semantic.region_boundary_review._view_info",return_value=[True]), \
             patch("cognitive_vln.semantic.region_boundary_review._render",return_value={"views":[{"ref":"f:front"}]}), \
             patch.object(portals,"MappingTeacher") as teacher:
            teacher.return_value.json_request.side_effect=response
            audit = portals.run_portal_review(data,tmp,{"review":{}, "portal_review":{"batch_size":6}},tmp)
        self.assertEqual(audit["status"],"completed")
        self.assertEqual(set(audit["updates"]),set(cases))
        self.assertEqual(audit["requests"],3)
        self.assertEqual(audit["unreviewed"],[])
