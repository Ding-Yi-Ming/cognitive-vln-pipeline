"""CPU regression coverage for the SAM mapping repair (no model/API required)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from cognitive_vln.pipeline.object_fusion import evidence_policy, summarize_observations
from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.pipeline.world import World
from cognitive_vln.mapping.object_vocabulary import sam31_mapping_detections
from cognitive_vln.reasoning import targeted_object_review as targeted
from cognitive_vln.reasoning.annotation import GLOBAL_REGION_PROTOCOL
from cognitive_vln.reasoning.review import run_review
from cognitive_vln.reasoning.semantic_keyframes import SemanticKeyframes


def polygon(x1, x2, y1=.4, y2=.6):
    return [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]


def entity(category, x, frame, bounds, poly):
    v = {"category": category, "confidence": .85, "center_xyz":[x,1,0],
         "bounds_xyz": bounds, "camera_xyz":[0,1,2],
         "polygon":poly, "depth_supported_pixels":80, "mask_pixels":100}
    return {"source":"sam31_rgbd","kind":"landmark","category":category,
            "position":[x,1,0],"confidence":.85,"views":[frame],"evidence_refs":[frame],
            "anchors":[],"attributes":[{"frame":frame,"values":v}]}


def chair(x, frame, poly):
    return entity("chair", x, frame, [[x-.06,.8,-.06],[x+.06,1.2,.06]], poly)


def sofa(x, frame):
    return entity("sofa", x, frame, [[x-.65,.1,-.4],[x+.65,.8,.4]], polygon(.1,.8))


def review_obj(cat, ref="f:front"):
    return {"category":cat,"confidence":.92,"status":"multi_view_detection",
            "position":[0,1,1],"targets":[{"node":"n"}],"evidence_refs":[ref],
            "detector_evidence":{"tier":"reliable"},
            "detections":[{"frame":ref,"values":{"category":cat,"confidence":.92,
                 "polygon":polygon(.2,.8),"depth_supported_pixels":60,"mask_pixels":80}}]}


class MappingRepairs(unittest.TestCase):
    def test_40cm_distance_alone_does_not_merge(self):
        rows={"a":chair(0,"f0",polygon(.1,.3)), "b":chair(.35,"f1",polygon(.1,.3))}
        a=consolidate_mask_graph(rows,evidence_policy({}))
        self.assertEqual(a["removed_entities"],0)

    def test_contradictory_same_frame_masks_not_merged(self):
        rows={"a":chair(0,"f0",polygon(.1,.3)), "b":chair(.30,"f0",polygon(.5,.7))}
        a=consolidate_mask_graph(rows,evidence_policy({}))
        self.assertEqual(len(rows),2)
        self.assertEqual(a["surface_merge_count"],0)

    def test_transitive_merge_cannot_bypass_distinct_evidence(self):
        rows={"a":chair(0,"f0",polygon(.1,.3)), "b":chair(.30,"f0",polygon(.5,.7)),
              "c":chair(.15,"f1",polygon(.2,.5))}
        a=consolidate_mask_graph(rows,evidence_policy({}))
        self.assertEqual(len(rows),3)
        self.assertEqual(a["surface_merge_count"],0)

    def test_large_overlapping_boxes_without_surfaces_do_not_merge(self):
        rows={"a":sofa(0,"f0"),"b":sofa(.55,"f1"),"c":sofa(1.10,"f2")}
        a=consolidate_mask_graph(rows,evidence_policy({}))
        self.assertEqual(a["surface_merge_count"],0)
        self.assertEqual(len(rows),3)

    def test_large_nearby_nonoverlapping_objects_remain_separate(self):
        a,b=sofa(0,"f0"),sofa(.55,"f1")
        b["attributes"][0]["values"]["bounds_xyz"]=[[.2,.1,1.],[1.5,.8,1.8]]
        rows={"a":a,"b":b}
        self.assertEqual(consolidate_mask_graph(rows,evidence_policy({}))["removed_entities"],0)

    def test_suppressed_alternative_not_an_independent_vote_and_blocks_reliability(self):
        a=sofa(0,"f0")["attributes"][0]
        a["values"]["alternative_categories"]=[{"category":"bed","confidence":.9}]
        b=sofa(0,"f1")["attributes"][0]
        b["values"]["camera_xyz"]=[2,1,0]
        winner,_,e=summarize_observations([a,b],evidence_policy({}))
        self.assertEqual(winner,"sofa")
        self.assertEqual(e["alternative_labels"],["bed"])
        self.assertEqual(e["severe_conflicts"],["bed"])
        self.assertEqual(set(e["label_weights"]),{"sofa"})
        self.assertEqual(e["tier"],"candidate")

    def test_conflicting_nonrisk_label_prioritized_and_conflict_view_shown(self):
        sofa_row=review_obj("sofa")
        obj=review_obj("picture")
        obj["evidence_refs"].append("g:front")
        obj["detections"].append({"frame":"g:front","values":{"category":"mirror",
                                  "polygon":polygon(.2,.8),"confidence":.95}})
        rows={"ordinary":sofa_row,"conflicting":obj}
        order,reasons=targeted.review_candidates(rows,"sam31",targeted.DEFAULTS)
        self.assertEqual(order[0],"conflicting")
        self.assertTrue(obj["requires_gpt_confirmation"])
        self.assertIn("cross_category_conflict",reasons["conflicting"])
        self.assertEqual({lab for _,_,lab in targeted.select_observations(obj,2)},{"picture","mirror"})

    def test_full_mapping_routes_to_native_mask_review_and_preserves_regions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            native=root/"native.jpg"
            Image.new("RGB",(1008,1008),"#aaccbb").save(native)
            candidate=review_obj("sofa")
            candidate.update(status="unconfirmed_detection",detector_evidence={"tier":"candidate","reasons":["insufficient_independent_views"]})
            data={"source":{"scene":"test","object_label_source":"sam31_fixed",
                            "region_partition_protocol":GLOBAL_REGION_PROTOCOL},
                  "semantic":{"entities":{"a":candidate},"regions":{"r":{"category":"bedroom"}}},
                  "frames":{"f":{"views":{"front":{"rgb":"absent.jpg"}}}}}
            cfg={"review":{"max_output_tokens":1000},"targeted_object_review":{"max_calls":1,"batch_size":1}}
            def respond(prompt, context, images):
                self.assertEqual(set(context["entities"]),{"a"})
                with Image.open(images[0]) as im:
                    self.assertGreaterEqual(im.width,768)
                return {"entity_updates":{"a":{"status":"rejected","evidence_refs":["f:front"]}}}
            with patch.object(targeted,"MappingTeacher") as teacher:
                teacher.return_value.json_request.side_effect=respond
                result=run_review(data,root,[],root/"review",cfg,image_paths={"f:front":native})
            self.assertEqual(result["entity_updates"]["a"]["status"],"rejected")
            self.assertEqual(result["region_updates"],{})
            self.assertIn("a",data["semantic"]["entities"])
            self.assertEqual(data["semantic"]["regions"]["r"]["category"],"bedroom")
            request=json.loads((root/"review"/"review_request.json").read_text())["input"]
            self.assertEqual(request["native_image_refs"],["f:front"])

    def test_unresolved_conflict_not_advertised_as_route_landmark(self):
        from cognitive_vln.reasoning.map import route_evidence
        obj={"category":"sofa","name":"sofa","position":[1.,0.,.1],
             "status":"multi_view_detection","detector_evidence":{"tier":"reliable"},
             "requires_gpt_confirmation":True,"views":[],"targets":[]}
        data={"geometry":{"nodes":{},"edges":{}},"semantic":{"entities":{"a":obj},"regions":{}}}
        path=[[0.,0.,0.],[2.,0.,0.]]
        self.assertEqual(route_evidence(data,path,[]),[])
        obj["status"]="confirmed"
        self.assertEqual(route_evidence(data,path,[])[0]["entity"],"a")

    def test_overflow_is_available_for_mapping_only(self):
        raw={"detections":[{"category":"chair"}],"max_detections_excluded":[{"category":"bed"}]}
        active,excluded=sam31_mapping_detections(raw,["chair","bed"])
        self.assertFalse(excluded)
        self.assertEqual(len(raw["detections"]),1)
        self.assertEqual(active["detections"][1]["category"],"bed")
        self.assertTrue(active["detections"][1]["from_detection_cap"])

    def test_small_local_visual_change_retains_keyframe(self):
        sampler=SemanticKeyframes()
        cam={"position":[0,1.25,0],"rotation_xyzw":[0,0,0,1]}
        depth=np.ones((32,32))*2
        rgb=np.zeros((32,32,3))
        self.assertTrue(sampler.keep(cam,depth,rgb))
        noisy=rgb.copy(); noisy[4,4]=1
        self.assertFalse(sampler.keep(cam,depth,noisy))
        changed=rgb.copy();changed[4:6,4:6]=1
        self.assertTrue(sampler.keep(cam,depth,changed))

    def test_partial_large_continuous_surface_vs_occluder(self):
        camera={"position":[0,1.25,0],"rotation_xyzw":[0,0,0,1],
                "cx":49.5,"cy":49.5,"fx":500.,"fy":500.}
        response={"detections":[{"category":"bed","polygon":polygon(.2,.8,.2,.8),"confidence":.92}]}
        def run(depth):
            w=World("test",{"cell_m":.1,"floor_bin_m":.5},{"radius_m":.1,"depth_max_m":10.})
            return w,w.detect(response,"f",depth,camera,None,rgb_size=(100,100))
        depth=np.full((100,100),3.10)
        depth[20:81,20:30]=2.95
        w,out=run(depth)
        self.assertEqual(out["accepted_categories"],["bed"])
        self.assertEqual(w.sam31_range_report()["counts"]["accepted"],1)
        self.assertEqual(next(iter(w.entities.values()))["detector_evidence"]["tier"],"candidate")
        depth[20:81,20:30]=1.7
        w,out=run(depth)
        self.assertEqual(out["accepted_categories"],["bed"])
        self.assertLess(next(iter(w.entities.values()))["position"][2],-3.)

    def test_mirror_containment_flags_physical_review(self):
        camera={"position":[0,1.25,0],"rotation_xyzw":[0,0,0,1],
                "cx":49.5,"cy":49.5,"fx":50.,"fy":50.}
        w=World("test",{"cell_m":.1,"floor_bin_m":.5},{"radius_m":.1,"depth_max_m":10.})
        w.detect({"detections":[{"category":"mirror","polygon":polygon(.2,.8,.2,.8),"confidence":.9},
                                {"category":"chair","polygon":polygon(.4,.6),"confidence":.95}]},
                 "f",np.ones((100,100))*1.8,camera,None,rgb_size=(100,100))
        chair=next(r for r in w.entities.values() if r["category"]=="chair")
        self.assertTrue(chair["detector_evidence"]["possible_reflection"])
        self.assertEqual(chair["detector_evidence"]["tier"],"candidate")


if __name__=="__main__":
    unittest.main()
