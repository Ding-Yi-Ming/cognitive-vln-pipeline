"""Focused offline regressions for RGB, semantic trust and review efficiency."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from PIL import Image

from cognitive_vln.io import read_json, write_json
from cognitive_vln.mapping.teacher_mapping import MappingTeacher
from cognitive_vln.semantic import targeted_object_review as review, global_regions as regions
from cognitive_vln.semantic.evidence_trust import object_trust, semantic_hint
from cognitive_vln.semantic.map_only_policy import matched_target_ids, rank
from cognitive_vln.semantic.map_only_retrieval import scoped_events
from cognitive_vln.semantic.review_cache import review_settings
from test_map_review_recall import entity, scene


class ReviewEfficiency(unittest.TestCase):
    def test_missing_image_backfill_and_partial_response(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);Image.new("RGB",(128,128)).save(root/"f.jpg")
            missing=entity("desk","armchair")
            # Highest priority but rival image is absent; next candidate fills slot.
            weak={c:entity(c) for c in ("sofa","shelf")}
            for row in weak.values():
                row.update(status="unconfirmed_detection",detector_evidence={"tier":"candidate","reasons":["insufficient_independent_views"]})
            data=scene({"bad":missing,**weak})
            cfg={"review":{"max_output_tokens":1000},"targeted_object_review":{"max_calls":1,"batch_size":2}}
            with patch.object(review,"MappingTeacher") as teacher:
                teacher.return_value.json_request.return_value={"entity_updates":{
                    "sofa":{"status":"confirmed","evidence_refs":["f:front"]},
                    "shelf":{"status":[],"evidence_refs":["f:front"]}}}
                audit=review.run_targeted_review(data,root,cfg,root/"review","sam31")
                self.assertEqual(set(teacher.return_value.json_request.call_args.args[1]["entities"]),{"sofa","shelf"})
                teacher.return_value.reject_review.assert_called_once()
                teacher.return_value.accept_review.assert_not_called()
            self.assertEqual(audit["selected_count"],2)
            self.assertEqual(audit["not_presented"],["bad"])
            self.assertEqual(audit["reviewed_count"],1)
            self.assertEqual(audit["status"],"partial")
            self.assertEqual(data["semantic"]["entities"]["sofa"]["status"],"confirmed")
            self.assertTrue(data["semantic"]["entities"]["shelf"]["requires_gpt_confirmation"])

    def test_reliable_risky_sam_sofa_is_mandatory_but_yolo_unchanged(self):
        from math import cos, sin, pi
        from cognitive_vln.pipeline.object_fusion import evidence_policy, summarize_observations
        sofa=entity("sofa")
        for i in range(5):
            angle=i*pi/4
            ref=f"station{i}:front"
            if i==0:sofa["detections"]=[]
            sofa["detections"].append({"frame":ref,"values":{
                "category":"sofa","confidence":.90,"camera_xyz":[2*cos(angle),1,2*sin(angle)],
                "center_xyz":[0,1,0],"bounds_xyz":[[-1,0,-.5],[1,2,.5]],
                "depth_supported_pixels":90,"mask_pixels":100}})
        sofa["evidence_refs"]=[o["frame"] for o in sofa["detections"]]
        _,sofa["confidence"],sofa["detector_evidence"]=summarize_observations(sofa["detections"],evidence_policy({}))
        self.assertEqual(sofa["detector_evidence"]["independent_winner_views"],5)
        self.assertEqual(object_trust(sofa),"reliable")
        for backend in ("sam31","yoloe"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as d, patch.object(review,"MappingTeacher") as teacher:
                candidate=deepcopy(sofa)
                audit=review.run_targeted_review(scene({"sofa":candidate}),d,
                    {"review":{"max_output_tokens":1000}},Path(d)/"review",backend)
                self.assertEqual(audit["requests"],0) # no real mask files in fixture
                if backend=="sam31":
                    self.assertEqual(audit["eligible"],1)
                    self.assertEqual(audit["mandatory_core_review"]["missing_image_ids"],["sofa"])
                    teacher.return_value.json_request.assert_not_called()
                    self.assertEqual(object_trust(candidate),"possible")
                else:
                    self.assertEqual(audit["eligible"],0)
                    teacher.assert_not_called()
                    self.assertEqual(object_trust(candidate),"reliable")
        # Actual ambiguity still triggers review even with a reliable fused tier.
        conflicted=deepcopy(sofa)
        conflicted["detections"][0]["values"]["category"]="bed"
        reflected=deepcopy(sofa)
        reflected["detections"][0]["values"]["possible_reflection"]=True
        weak=deepcopy(sofa)
        weak.update(status="unconfirmed_detection",detector_evidence={"tier":"candidate","reasons":["insufficient_independent_views"]})
        rows={"conflict":conflicted,"reflection":reflected,"weak":weak,"good":sofa}
        ids,reasons=review.review_candidates(rows,"sam31",review.DEFAULTS)
        self.assertEqual(set(ids),{"conflict","reflection","weak","good"})
        self.assertTrue(conflicted["requires_gpt_confirmation"])
        self.assertTrue(reflected["requires_gpt_confirmation"])
        self.assertFalse(weak.get("requires_gpt_confirmation"))
        self.assertEqual(object_trust(weak),"possible")
        self.assertEqual(object_trust(sofa),"possible")

    def test_semantic_trust_and_no_image_fallback(self):
        rows={"sink":dict(name="sink",status="unconfirmed_detection",detector_evidence={"tier":"candidate"}),
              "sofa":dict(name="sofa",status="multi_view_detection",detector_evidence={"tier":"reliable"}),
              "desk":dict(name="desk",status="multi_view_detection",detector_evidence={"tier":"reliable"},requires_gpt_confirmation=True),
              "bed":dict(name="bed",status="confirmed"),"fake":dict(name="sink",status="rejected")}
        self.assertEqual([object_trust(r) for r in rows.values()],["possible","reliable","possible","verified","rejected"])
        self.assertEqual(matched_target_ids(rows,"Walk past the sofa and stop by the sink."),{"sofa","sink"})
        self.assertTrue(semantic_hint(rows["sink"])["requires_visual_confirmation"])
        for row in ({"name":"sink"}, {"name":"sink","status":"mapped"},
                    {"name":"sink","status":"multi_view_detection"}):
            self.assertEqual(object_trust(row),"possible")
            self.assertTrue(semantic_hint(row)["requires_visual_confirmation"])
        events=[{"type":"approach_landmark","entity":eid} for eid in rows]
        self.assertEqual([e["entity"] for e in scoped_events(SimpleNamespace(entities=rows,layered_landmarks=False),events)],["sofa","bed"])
        worker=MagicMock()
        with self.assertRaisesRegex(ValueError,"current RGB"):
            rank(worker,{},[{"id":"A"}],None)
        worker.call.assert_not_called()

    def test_region_review_selects_sol_without_changing_object_review(self):
        with tempfile.TemporaryDirectory() as d, patch.dict("os.environ", {"MAP_LLM_INTERACTIVE_DIR": d}):
            root = Path(d)
            for profile in ("main", "gpt_only"):
                cfg = read_json(Path("configs") / f"{profile}.json")["review"]
                with patch.dict("os.environ", {"MAP_LLM_MODEL": "gpt-6.1-terra"}):
                    ordinary = MappingTeacher("gpt", review_settings(cfg, root), root / "objects")
                    region = MappingTeacher("gpt", review_settings(cfg, root, region=True), root / "regions")
                self.assertEqual(ordinary.request_settings({}), {"model": "gpt-6.1-terra", "reasoning_effort": "medium"})
                self.assertEqual(region.request_settings({}), {"model": "gpt-6.2-sol", "reasoning_effort": "medium"})
                self.assertNotEqual(ordinary.request_hash("review", {}, []), region.request_hash("review", {}, []))

    def test_shared_only_validated_exact_request(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);capture=root/"capture";capture.mkdir()
            image=capture/"image.jpg";Image.new("RGB",(8,8)).save(image)
            cfg=review_settings({"model":"fixture","max_calls_total":4,"max_output_tokens":1000},capture)
            with patch.dict("os.environ",{"MAP_LLM_API_KEY":"fixture","MAP_LLM_INTERACTIVE_DIR":""}):
                a=MappingTeacher("gpt",cfg,root/"a")
                b=MappingTeacher("gpt",cfg,root/"b")
                raw={"entity_updates":{}}
                key=a.request_hash("prompt",{"scene":"fixture"},[image])
                write_json(a.cache/f"{key}.json",raw)
                self.assertFalse((Path(cfg["shared_cache_dir"])/f"{key}.json").exists())
                a.accept_review("prompt",{"scene":"fixture"},[image],raw)
                with patch.object(b,"reserve",side_effect=AssertionError("unexpected API call")):
                    self.assertEqual(b.json_request("prompt",{"scene":"fixture"},[image]),raw)
                self.assertEqual(b.cache_hits,1)
                self.assertEqual(b.calls,0)
                self.assertNotEqual(key,b.request_hash("new prompt",{"scene":"fixture"},[image]))
                self.assertNotEqual(key,b.request_hash("prompt",{"scene":"other"},[image]))
                a.reject_review("prompt",{"scene":"fixture"},[image])
                self.assertFalse((Path(cfg["shared_cache_dir"])/f"{key}.json").exists())
                self.assertFalse((a.cache/f"{key}.json").exists())

    def test_region_retry_keeps_accepted_scope_and_uses_local_images(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);frames={};nodes={};index={};scopes={}
            for sid in ("a","b"):
                frame=f"frame_{sid}";ref=f"{frame}:front";n=f"node_{sid}"
                Image.new("RGB",(64,64)).save(root/f"{frame}.jpg")
                frames[frame]={"views":{"front":{"rgb":f"{frame}.jpg"}}}
                nodes[n]={"position":[0,0,0],"adjacent":[]}
                scopes[sid]={"nodes":[n],"evidence_refs":[ref],"floor":0}
                index[ref]=n
            data={"source":{"scene":"fixture"},"semantic":{"regions":scopes},"geometry":{"nodes":nodes,"edges":{}},"floor_maps":[],"frames":frames}
            accepted={"regions":[{"category":"kitchen"}]}
            broken={"regions":[]};corrected={"regions":[{"category":"bathroom"}]}
            initial={"scene":"fixture","regions":{sid:{} for sid in scopes},"selected_view_refs":list(index)}
            outputs=[{"scene":"fixture","scopes":{"a":accepted,"b":broken}},
                     {"scene":"fixture","scopes":{"b":corrected}}]
            teacher=MagicMock(cache_hits=0,calls=2)
            teacher.json_request.side_effect=outputs
            def validate(sid,scope,tree,*args):
                if tree==broken:raise regions.RegionPatchError("bad tree",["frame_b:front"])
                return {},{}
            with patch.object(regions,"scope_map",return_value=data), \
                 patch.object(regions,"prepare",return_value=(initial,[],index)), \
                 patch.object(regions,"MappingTeacher",return_value=teacher), \
                 patch.object(regions,"_partition_scope",side_effect=validate), \
                 patch.object(regions,"apply_global_review",return_value={"source":{},"region_refinement":{},"region_connectivity_audit":{}}) as apply:
                result=regions.run_global_review(data,root,[],root/"review",{"max_calls_total":3,"max_visual_review_views":72})
            _,request,images=teacher.json_request.call_args.args
            self.assertEqual(set(request["scopes"]),{"b"})
            self.assertEqual(request["selected_view_refs"],["frame_b:front"])
            self.assertEqual(len(images),1)
            self.assertEqual(apply.call_args.args[2]["scopes"],{"a":accepted,"b":corrected})
            self.assertEqual(result["region_refinement"]["local_repair_requests"],1)
            teacher.reject_review.assert_called_once()
            teacher.accept_review.assert_called_once()


if __name__=="__main__":
    unittest.main()
