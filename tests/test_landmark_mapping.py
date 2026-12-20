"""CPU-only discovery-first landmark mapping regressions (no model downloads)."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from PIL import Image

from cognitive_vln.pipeline.object_fusion import landmark_hint_conflict
from cognitive_vln.pipeline.teacher import TeacherError
from cognitive_vln.mapping.landmark_tiers import CORE_OBJECTS
from cognitive_vln.semantic.evidence_trust import object_trust
from cognitive_vln.semantic.instance_labeler import apply_labels, freeze_instances, load_frozen, annotation_settings_sha256
from cognitive_vln.semantic.landmark_mapping import (
    AUDIT_PROMPT, VALIDATION_PROMPT, DISCOVERY_PROMPT, DISCOVERY_PROTOCOL, PHYSICAL_OBJECT_RULES, LANDMARK_PROTOCOL, attach_discovery, annotate_landmarks,
    landmark_extent, prepare_discovery, prompts_for_view, validate_discovery, parse_discovery, decode_json, validation_image_refs, validate_visual_batch, validation_response_schema, VALIDATION_REASON_MAX_CHARS, proposed_label_evidence, gpt_review_reasons, compact_validation_context,
    validate_batch,
)
from test_instance_labeler import row as raw_row

def row(eid, label="chair"):
    r=raw_row(eid)
    r["attributes"][0]["values"].update(proposal_source="text",proposal_hint=label,discovery_category=label)
    return r

def checks(category="chair", mask=True, instance=True, suspects=()):
    return {"reason":"Visible target and outlines inspected.","category":category,"mask_correct":mask,"instance_consistent":instance,"suspect_refs":list(suspects)}


def verdict(refs, category, issues=()):
    return {"status":"confirmed", "category":category,
            "object_type":"independent_object", "alternative_categories":[],
            "evidence_refs":refs, "visual_cues":{r:"visible physical object" for r in refs},
            "issues":list(issues)}


class Local:
    seen = []
    def __init__(self, python, kind, model, log, timeout):
        self.meta = {"model":Path(model).name}
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def call(self, request):
        context = json.loads(request["prompt"][len(VALIDATION_PROMPT)+1:].split("\nReturn every")[0])
        self.seen.extend(context)
        return {"text":json.dumps({"objects":{eid:checks(instance=eid!="b") for eid in context}})}


class External:
    def __init__(self, kind, config, dest):
        self.model=config["model"]; self.calls=0; self.cache_hits=0
    def json_request(self, prompt, context, images):
        self.calls+=1
        assert all(not {"qwen_suspect_refs","review_reasons","local_checks","proposed_category","reason"}&set(info)
                   for info in context["entities"].values())
        return {"objects":{eid:verdict(info["allowed_refs"],"sofa" if eid=="a" else "chair",
                   ["mixed_instances"] if eid=="b" else []) for eid,info in context["entities"].items()}}
    def accept_review(self,*args): pass
    def reject_review(self,*args): pass


class LandmarkMappingTests(unittest.TestCase):
    def test_gpt_can_reject_indistinct_pixels_only_with_clean_cited_evidence(self):
        from cognitive_vln.semantic.landmark_mapping import validate_batch
        refs = {"a": ["f:front"]}
        row = dict(verdict(["f:front"], None), status="rejected", object_type="unclear",
                   visual_cues={"f:front": "Blurred outline only."}, remove_refs={})
        def check(record, repair=True):
            return validate_batch({"objects": {"a": record}}, refs, allow_repair=repair)
        valid, errors = check(row)
        self.assertEqual(errors, {})
        self.assertEqual(valid["a"]["status"], "rejected")
        self.assertIsNone(valid["a"]["category"])
        for change in ({"category": "chair"}, {"issues": ["weak_evidence"]},
                       {"visual_cues": {}}, {"evidence_refs": ["wrong:ref"]},
                       {"alternative_categories": ["chair"]}, {"remove_refs": {"f:front": "blur"}},
                       {"object_type": "mixed"}, {"suspect_refs": ["f:front"]}):
            self.assertIn("a", check({**row, **change})[1])
        row.pop("remove_refs")
        self.assertIn("a", check(row)[1])
        self.assertIn("a", check(row, repair=False)[1])

    def test_fixed_detection_core_completion_preserves_full_allowed_vocabulary(self):
        from cognitive_vln.semantic import landmark_mapping as lm
        from cognitive_vln.pipeline.material_risk import active_material_prompts
        from cognitive_vln.mapping.object_vocabulary import BASE_OBJECTS
        from unittest.mock import patch
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            class Images:
                closed=False
                def path(self, frame, view, record): return root/"rgb.jpg"
                def __exit__(self,*args): self.closed=True
            images=Images()
            camera={"position":[0,0,0],"rotation_xyzw":[0,0,0,1]}
            frames={eid:{"id":eid,"views":{"front":{"camera":camera}}} for eid in ("a","b")}
            cfg={"mapping":{"sam31_mode":"hybrid","detector_vocabulary_tier":"core",
                            "detector_expand_observed_cues":True,"detector_classes":["chair"]},
                 "instance_labeling":{"strategy":"landmark"}}
            lm.configure_fixed_landmark_mapping(cfg["mapping"])
            self.assertEqual(cfg["mapping"]["detector_vocabulary_tier"],"full")
            self.assertNotIn("detector_classes", cfg["mapping"])
            self.assertFalse(cfg["mapping"]["detector_expand_observed_cues"])
            with patch.object(lm,"prepare_discovery",side_effect=AssertionError("unexpected discovery")):
                paths=lm.prepare_fixed_detection(cfg,frames,images,root,root,dense=True,depth_loader=None)
            self.assertTrue(images.closed)
            self.assertEqual(set(paths),{"a:front"})
            from cognitive_vln.semantic.navigation_attachment_policy import ATTRIBUTE_ONLY_PROMPTS
            base = set(BASE_OBJECTS) - ATTRIBUTE_ONLY_PROMPTS
            expected_prompts = base | set(active_material_prompts(base))
            self.assertEqual(set(lm.fixed_landmark_prompts(include_attribute_only=True)),
                             set(BASE_OBJECTS) | set(active_material_prompts(BASE_OBJECTS)))
            self.assertCountEqual(lm.fixed_landmark_prompts(), expected_prompts)
            audit=json.loads((root/"vlm_discovery.json").read_text())
            self.assertEqual(audit["qwen_discovery_calls"],0)
            self.assertEqual(audit["status"],"disabled")
            self.assertEqual(audit["prompt_classes"],lm.full_offline_prompts())
            self.assertTrue(set(BASE_OBJECTS)<=set(audit["prompt_classes"]))
            raw={"detections":[{"proposal_hint":"sink"},{"proposal_hint":"pillow"}]}
            active=lm.mark_fixed_proposals(raw)
            self.assertTrue(all(v["landmark_proposal"] and "discovery_category" not in v for v in active["detections"]))
            candidate=row("a", "chair")
            for obs in candidate["attributes"]:
                obs["values"].pop("discovery_category",None)
            self.assertEqual(lm.proposed_label_evidence(candidate)["proposed_category"],"chair")

    def test_discovery_prepass_deduplicates_poses_and_releases_renderer(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            image=root/"rgb.jpg";Image.new("RGB",(100,100),"white").save(image)
            class Images:
                closed=False
                def path(self, frame, view, record): return image
                def __exit__(self,*args): self.closed=True
            images=Images()
            class Discovery(Local):
                calls=0
                def __enter__(self):
                    assert images.closed
                    return self
                def call(self, request):
                    Discovery.calls+=1
                    assert request["max_new_tokens"] == 128
                    assert request["enable_thinking"] is False
                    return {"text":json.dumps(["chair", "chair"])}
            camera={"position":[0,0,0],"rotation_xyzw":[0,0,0,1]}
            frames={eid:{"id":eid,"views":{"front":{"camera":camera}}} for eid in ("a","b")}
            cfg={"mapping":{"sam31_mode":"hybrid"},"instance_labeling":{"strategy":"landmark"}}
            out=root/"run";out.mkdir()
            paths, found=prepare_discovery(cfg,frames,images,root,out,dense=True,
                depth_loader=None,worker_factory=Discovery)
            self.assertEqual(set(paths),{"a:front"})
            self.assertEqual(found["a:front"],["chair"])
            self.assertEqual(Discovery.calls,1)
            out2=root/"run2";out2.mkdir()
            prepare_discovery(cfg,frames,images,root,out2,dense=True,
                depth_loader=None,worker_factory=Discovery)
            self.assertEqual(Discovery.calls,1)

    def test_physical_scene_rules_preserve_open_vocabulary_and_revision(self):
        for prompt in (DISCOVERY_PROMPT, AUDIT_PROMPT):
            self.assertIn(PHYSICAL_OBJECT_RULES, prompt)
        self.assertIn("depicted on it or seen only in reflections", DISCOVERY_PROMPT)
        self.assertIn("including partly visible ones", DISCOVERY_PROMPT)
        self.assertIn("Return only a compact JSON array", DISCOVERY_PROMPT)
        # Context-sensitive errors are not a blanket category blacklist.
        self.assertEqual(parse_discovery('["painting","camera","fan","person","fish","rug","light switch","wall"]'),
                         ["painting", "camera", "fan", "person", "fish", "rug", "light switch"])
        cfg = {"instance_labeling": {"strategy": "landmark"}}
        current = annotation_settings_sha256(cfg)
        baseline = annotation_settings_sha256({})
        with patch("cognitive_vln.semantic.landmark_mapping.DISCOVERY_PROMPT", "old prompt"):
            self.assertEqual(current, annotation_settings_sha256(cfg))
            self.assertEqual(baseline, annotation_settings_sha256({}))
        with patch("cognitive_vln.semantic.landmark_mapping.FIXED_DETECTION_PROTOCOL", "old policy"):
            self.assertNotEqual(current, annotation_settings_sha256(cfg))
        self.assertEqual(DISCOVERY_PROTOCOL, "vlm_category_inventory_v9_precision_first_core_sam")
        self.assertIn("Precision is more important than recall", DISCOVERY_PROMPT)
        self.assertNotIn(", ".join(CORE_OBJECTS), DISCOVERY_PROMPT)
        self.assertNotIn("Mandatory core-landmark retention", DISCOVERY_PROMPT)
        self.assertIn("Reject visual evidence corrupted by reconstruction/rendering artifacts", DISCOVERY_PROMPT)
        self.assertIn("distorted\npart of one object as a different object", DISCOVERY_PROMPT)
        self.assertIn("image has reliable visual evidence, return []", DISCOVERY_PROMPT)
        self.assertIn("Do not reject a photo solely", DISCOVERY_PROMPT)
        self.assertIn("a corrupted region must not veto clear objects elsewhere", DISCOVERY_PROMPT)
        self.assertIn("Keep partial objects with recognizable", DISCOVERY_PROMPT)
        self.assertIn("otherwise empty wall still counts", " ".join(DISCOVERY_PROMPT.split()))
        self.assertIn("Do not impose minimum size or distance", DISCOVERY_PROMPT)
        self.assertIn("Output a category only when the visible", DISCOVERY_PROMPT)
        self.assertIn("If the object category\nitself is unclear, omit", DISCOVERY_PROMPT)
        self.assertIn('use "table" if a table is clear', DISCOVERY_PROMPT)
        self.assertIn('do not guess or use generic placeholders', DISCOVERY_PROMPT)
        self.assertNotIn("Use a broader ordinary noun", DISCOVERY_PROMPT)
        self.assertIn("Use a broader ordinary noun", AUDIT_PROMPT)

    def test_visual_admission_keeps_all_rgb_paths_and_nonempty_inventories(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"run"; out.mkdir()
            inventories={"blank":[], "unusable_render":[], "switch":["light switch"],
                         "partial":["sofa"], "mixed":["television","pillow"],
                         "distorted_bedside_table_clear_bed":["bed"]}
            images={}
            for i,ref in enumerate(inventories):
                images[ref]=root/f"{ref}.jpg"
                Image.new("RGB",(8,8),(i*40,0,0)).save(images[ref])
            class Images:
                def path(self,frame,*args): return images[frame["id"]]
                def __exit__(self,*args): pass
            class Worker(Local):
                def call(self,request):
                    return {"text":json.dumps(inventories[Path(request["images"][0]).stem])}
            frames={ref:{"id":ref,"views":{"front":{"camera":{
                "position":[i,0,0],"rotation_xyzw":[0,0,0,1]}}}}
                for i,ref in enumerate(inventories)}
            cfg={"mapping":{"sam31_mode":"hybrid"},"instance_labeling":{"strategy":"landmark"}}
            paths,found=prepare_discovery(cfg,frames,Images(),root,out,dense=True,
                depth_loader=None,worker_factory=Worker)
            self.assertEqual(set(paths),{f"{ref}:front" for ref in inventories})
            self.assertEqual(found,{f"{ref}:front":cats for ref,cats in inventories.items()})
            for ref,cats in found.items():
                self.assertEqual(set(prompts_for_view(["bed","sofa"],cats)),set(CORE_OBJECTS)|set(cats))
            audit=json.loads((out/"vlm_discovery.json").read_text())
            self.assertEqual(audit["empty_inventory_views"],2)
            self.assertEqual(audit["failed_views"],0)
            self.assertEqual(audit["valid_views"],6)
            self.assertEqual(prompts_for_view(["bed", "trash can", "table"],
                found["distorted_bedside_table_clear_bed:front"]), list(CORE_OBJECTS))
            self.assertEqual(prompts_for_view(["bed", "trash can", "table"],
                found["unusable_render:front"]), list(CORE_OBJECTS))

    def test_core_prompt_union_does_not_invent_qwen_corroboration(self):
        # User-facing core policy is driven exclusively by the shared training
        # vocabulary. Secondary categories require actual discovery.
        prompts = prompts_for_view(["pillow", "towel", "chair"], ["chair", "pillow", "novel fixture"])
        self.assertEqual(prompts, [*CORE_OBJECTS, "pillow", "novel fixture"])
        self.assertNotIn("towel", prompts)
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertTrue({"shower", "sink", "chair", "lamp", "toilet"} <= set(prompts))
        raw = {"detections":[{"proposal_hint":"shower"},
                              {"proposal_hint":"chair"},{"proposal_hint":"pillow"}]}
        result, unmatched = attach_discovery(raw, ["chair", "pillow", "novel fixture"])
        self.assertNotIn("discovery_category", result["detections"][0])
        self.assertTrue(result["detections"][0]["landmark_proposal"])
        self.assertEqual(result["detections"][0]["proposal_hint"],"shower")
        self.assertEqual(result["detections"][1]["discovery_category"],"chair")
        self.assertEqual(unmatched,["novel fixture"])
        self.assertNotIn("discovery_category",raw["detections"][1])

    def test_discovery_category_only_and_unmatched(self):
        categories = parse_discovery('["chair","chair","table","tv","television","wall"]')
        self.assertEqual(categories, ["chair","table","television"])
        self.assertEqual(parse_discovery("chair, table, chair"), ["chair","table"])
        self.assertEqual(parse_discovery('```json\n["chair"]\n```'), ["chair"])
        self.assertEqual(validate_discovery({"categories":["chair","chair"]}), ["chair"])
        self.assertEqual(parse_discovery("[]"), [])
        for invalid in ('[{"category":"chair","bbox":[0,0,1,1]}]',
                        '["chair",', "There is a chair", "Objects include: chair"):
            with self.assertRaises(ValueError):
                parse_discovery(invalid)
        response = {"detections":[{"proposal_hint":"chair","polygon":[[.1,.1],[.4,.1],[.4,.5],[.1,.5]]},
                                  {"proposal_hint":"chair","polygon":[[.6,.1],[.9,.1],[.9,.5],[.6,.5]]},
                                  {"proposal_source":"automatic","polygon":[[.3,.1],[.4,.1],[.4,.2],[.3,.2]]}]}
        out, unmatched = attach_discovery(response, categories)
        a,b,auto = out["detections"]
        self.assertEqual([a["discovery_category"],b["discovery_category"]], ["chair","chair"])
        self.assertNotIn("discovery_instance", a)
        self.assertNotIn("discovery_category", auto)
        self.assertEqual(unmatched, ["table","television"])
        self.assertEqual(len(out["detections"]),3)
        self.assertEqual(prompts_for_view(["chair","sofa"],categories),list(CORE_OBJECTS))
        self.assertEqual(prompts_for_view(["sofa","chair"],["chair","sofa"]), list(CORE_OBJECTS))

    def test_all_discovery_failures_halt_and_individual_missing_inventories_keep_core_prompts(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"run"; out.mkdir()
            image=root/"rgb.jpg"; Image.new("RGB",(8,8)).save(image)
            class Images:
                def path(self,*args): return image
                def __exit__(self,*args): pass
            class Malformed(Local):
                calls=0
                def call(self,request):
                    Malformed.calls+=1
                    assert request["max_new_tokens"] == 256
                    return {"text":'["chair",', "reached_token_cap":True}
            camera={"position":[0,0,0],"rotation_xyzw":[0,0,0,1]}
            frames={"a":{"id":"a","views":{"front":{"camera":camera}}}}
            cfg={"mapping":{"sam31_mode":"hybrid"},"instance_labeling":{"strategy":"landmark","discovery_max_new_tokens":4096}}
            with self.assertRaisesRegex(RuntimeError,"failed for all views"):
                prepare_discovery(cfg,frames,Images(),root,out,dense=True,
                                  depth_loader=None,worker_factory=Malformed)
            self.assertEqual(Malformed.calls,2)
            self.assertEqual(prompts_for_view(["chair"],[]),list(CORE_OBJECTS))
            self.assertEqual(prompts_for_view(["chair"],None),list(CORE_OBJECTS))
            audit=json.loads((out/"vlm_discovery.json").read_text())
            self.assertEqual(audit["fallback_views"],0)
            self.assertEqual(audit["failed_views"],1)
            self.assertEqual(audit["empty_inventory_views"],0)
            self.assertEqual(audit["stats"]["discovery_token_cap"],2)

    def test_validation_migrates_old_configs_retries_only_failed_ids(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for eid,color in zip(("a","b","c"),("white","gray","black")):
                Image.new("RGB",(100,100),color).save(root/f"{eid}.jpg")
            manifest=freeze_instances({eid:row(eid,"television") for eid in ("a","b","c")},
                lambda ref:root/f"{ref.split(':')[0]}.jpg",root,{},identity={"scene":"test"},metadata={})
            class Worker(Local):
                calls=[]
                def call(self,request):
                    context=json.loads(request["prompt"][len(VALIDATION_PROMPT)+1:].split("\nReturn every")[0])
                    assert all("proposed_category" not in x for x in context.values())
                    self.calls.append(list(context))
                    schema=request["json_schema"]
                    self_ids=list(context)
                    assert schema["required"]==self_ids
                    assert schema["additionalProperties"] is False
                    assert all(schema["properties"][eid]["required"][0]=="reason" for eid in self_ids)
                    payload={"a":checks("television"),"b":checks("curtain"),
                             "c":{**checks("television"),"category_correct":True} if len(self.calls)==1 else checks("television",mask=None)}
                    return {"text":json.dumps({"objects":{eid:payload[eid] for eid in context}})}
            config={"instance_labeling":{"strategy":"landmark","landmark_local_response":"choice","landmark_gpt_review":False}}
            audit=annotate_landmarks(manifest,root/"review",config,worker_factory=Worker)
            self.assertEqual(audit["local_response"],"validate")
            self.assertFalse(audit["errors"])
            self.assertEqual(Worker.calls,[["a","b","c"],["c"]])
            self.assertEqual(audit["objects"]["a"]["category"],"television")
            self.assertEqual(audit["primary_local_verdicts"]["a"]["reason"],checks()["reason"])
            self.assertEqual(audit["local_category_agreement_counts"],{"exact":2,"mismatch":1})
            self.assertIsNone(audit["objects"]["b"]["category"])
            self.assertIsNone(audit["objects"]["c"]["category"])
            self.assertIn("qwen_validation:category_correct:false",audit["gpt_required_reasons"]["b"])
            self.assertIn("qwen_validation:mask_correct:uncertain",audit["gpt_required_reasons"]["c"])
            replay=annotate_landmarks(manifest,root/"review",config,worker_factory=Worker)
            self.assertEqual(replay["cache_hits"],2)
            self.assertEqual(replay["objects"],audit["objects"])

    def test_shared_source_photo_keeps_masks_and_validation_independent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "room.jpg"
            Image.new("RGB", (128,128),"white").save(photo)
            a, b = row("a","pillow"), row("b","pillow")
            for entity, poly, xyz in ((a,[[.1,.1],[.3,.1],[.3,.3],[.1,.3]],[.101,0,.2]),
                                       (b,[[.6,.6],[.9,.6],[.9,.9],[.6,.9]],[.75,0,.8])):
                entity["views"] = ["shared:front"]
                entity["evidence_refs"] = ["shared:front"]
                entity["position"] = xyz
                entity["attributes"][0]["frame"] = "shared:front"
                entity["attributes"][0]["values"]["polygon"] = poly
            manifest = freeze_instances({"a":a,"b":b}, lambda ref:photo,root,{},
                                        identity={"scene":"test"},metadata={})
            class Worker(Local):
                def call(self,request):
                    ctx = json.loads(request["prompt"][len(VALIDATION_PROMPT)+1:])
                    assert set(ctx) == {"a","b"}
                    assert all("proposed_category" not in x for x in ctx.values())
                    a_pair,b_pair = ctx["a"]["view_pairs"][0],ctx["b"]["view_pairs"][0]
                    assert a_pair[0] == b_pair[0] == "shared:front"
                    assert len(set(a_pair[1:]+b_pair[1:])) == 4
                    assert len(request["images"]) == 4
                    assert all(set(record) == {"view_pairs"} for record in ctx.values())
                    return {"text":json.dumps({"objects":{"a":checks("pillow"),
                                "b":checks("pillow",mask=False,suspects=["shared:front"])}})}
            audit = annotate_landmarks(manifest,root/"review",
                         {"instance_labeling":{"strategy":"landmark","landmark_gpt_review":False}},worker_factory=Worker)
            self.assertEqual(audit["objects"]["a"]["category"],"pillow")
            self.assertTrue(audit["objects"]["a"]["local_validation_passed"])
            self.assertEqual(audit["gpt_required_ids"],["b"])
            self.assertEqual(audit["local_verdicts"]["a"]["suspect_refs"],[])
            self.assertEqual(audit["local_verdicts"]["b"]["suspect_refs"],["shared:front"])
            self.assertIsNone(audit["objects"]["b"]["category"])

    def test_compact_validation_extent_is_coarse_observed_and_missing_is_null(self):
        info={"position":[1.1234,2.,3.],"allowed_refs":["f:front"],
              "image_layout":[{"role":"context","ref":"f:front","image":1},
                              {"role":"outlined_crop","ref":"f:front","image":2}],
              "observation_surface_evidence":{}}
        extent={"bounds_xyz":[[1.1234,2.,3.],[1.2478,2.5,3.]],"size_xyz_m":[.1244,.5,0.]}
        def context(e):
            return compact_validation_context({"x":{**info,"extent":e}})["x"]
        self.assertEqual(context(extent)["bounds_xyz_m"],[[1.12,2.,3.],[1.25,2.5,3.]])
        self.assertEqual(context(extent)["size_xyz_m"],[.12,.5,0.])
        self.assertEqual(context(extent)["aabb_volume_m3"],0.)
        self.assertIsNone(context(None)["bounds_xyz_m"])
        self.assertIsNone(context(None)["size_xyz_m"])
        self.assertIsNone(context(None)["aabb_volume_m3"])
        self.assertEqual(context(None)["view_pairs"],[["f:front",1,2]])

    def test_blind_request_is_identical_for_different_sam_hypotheses(self):
        from cognitive_vln.semantic.local_category_agreement import REVIEW_CLASSES
        from cognitive_vln.semantic.landmark_mapping import review_landmark_batches
        from cognitive_vln.semantic.instance_labeler import settings
        from collections import Counter
        with TemporaryDirectory() as tmp:
            root=Path(tmp); image=root/"rgb.jpg"
            Image.new("RGB",(120,120),"gray").save(image)
            path=freeze_instances({"a":row("a","chair")},lambda _:image,root,{},
                                  identity={},metadata={})
            frozen=load_frozen(path)
            cfg=settings({"instance_labeling":{"strategy":"landmark"}})
            seen=[]
            def call(_worker, request, cache, stats):
                seen.append(request)
                return {"text":json.dumps({"a":checks("chair")})}
            outcomes=[]
            with patch("cognitive_vln.semantic.landmark_mapping.cached_call",side_effect=call):
                for label in ("chair","sofa"):
                    local, errors={},{}
                    review_landmark_batches(None,path,frozen,["a"],cfg,root,Counter(),root,
                                            local,errors,{"a":{"proposed_category":label}})
                    self.assertFalse(errors)
                    outcomes.append(local["a"])
            self.assertEqual(seen[0],seen[1])
            schema=seen[0]["json_schema"]["properties"]["a"]["properties"]
            self.assertEqual(schema["category"]["enum"],[*REVIEW_CLASSES,None])
            self.assertNotIn("category_correct",schema)
            self.assertEqual(outcomes[0]["status"],"confirmed")
            self.assertEqual(outcomes[1]["status"],"uncertain")
            self.assertEqual(outcomes[1]["qwen_category"],"chair")
            self.assertFalse(outcomes[1]["checks"]["category_correct"])

    def test_independent_category_agreement_is_not_exact_string_or_blind_approval(self):
        from cognitive_vln.semantic.local_category_agreement import REVIEW_CLASSES
        self.assertEqual(len(REVIEW_CLASSES),240)
        cases=[("television","tv","television",True),
               ("sofa","couch","sofa",True),
               ("picture","painting","painting",True),
               ("table","coffee table","coffee table",True),
               ("pillow","cushion","cushion",True),
               ("chair","armchair","armchair",True),
               ("chair","stool",None,False),
               ("chair","sofa",None,False),
               ("picture","picture frame",None,False),
               ("coffee table","dining table",None,False),
               ("chair",None,None,None)]
        for sam,qwen,category,agrees in cases:
            with self.subTest(sam=sam,qwen=qwen):
                result,errors=validate_visual_batch({"a":checks(qwen)},{"a":["a:front"]},{"a":sam})
                self.assertFalse(errors)
                self.assertEqual(result["a"]["category"],category)
                self.assertIs(result["a"]["checks"]["category_correct"],agrees)
                if not agrees:
                    self.assertEqual(result["a"]["status"],"uncertain")
        for bad in (checks("unlisted magic object"),checks(True),
                    {**checks("television"),"category_correct":True},
                    checks(suspects=["fake:front"]),{"mask_correct":True,"instance_consistent":True}):
            records,errors=validate_visual_batch({"a":bad,"b":checks("mirror"),"fake":checks()},
                {"a":["a:front"],"b":["b:front"]},{"a":"television","b":"mirror"})
            self.assertEqual(set(records),{"b"})
            self.assertIn("a",errors);self.assertIn("_unexpected_ids",errors)

    def test_blind_category_agreement_downstream_trust_and_risk(self):
        from cognitive_vln.mapping.landmark_tiers import local_visual_confirmation, gpt_visual_confirmation
        from cognitive_vln.semantic.instance_labeler import settings
        r=row("a","picture")
        refs=r["views"]
        v,_=validate_visual_batch({"a":checks("painting")},{"a":refs},{"a":"picture"})
        ann={**v["a"],"review_stage":"qwen","local_validation_passed":True,
             "requires_external_review":False}
        obj={"category":"painting","status":"confirmed","evidence_refs":refs,"review_evidence":refs,
             "vlm_annotation":ann}
        self.assertTrue(local_visual_confirmation(obj))
        self.assertFalse(gpt_visual_confirmation(obj))
        ann["qwen_category"]="sofa"
        self.assertFalse(local_visual_confirmation(obj))
        cfg=settings({"instance_labeling":{"strategy":"landmark","require_gpt_core_review":False}})
        v,_=validate_visual_batch({"a":checks("mirror")},{"a":refs},{"a":"picture"})
        self.assertIn("mandatory_risk_category",gpt_review_reasons(r,v["a"],cfg))

    def test_reason_schema_exact_ids_checks_and_refs(self):
        refs={"a":["f:front","g:right"],"b":["h:left"]}
        schema=validation_response_schema(refs)
        self.assertEqual(schema["required"],["a","b"])
        self.assertFalse(schema["additionalProperties"])
        for eid in refs:
            row=schema["properties"][eid]
            self.assertFalse(row["additionalProperties"])
            self.assertEqual(row["required"],["reason","category","mask_correct","instance_consistent","suspect_refs"])
            self.assertEqual(row["properties"]["reason"]["maxLength"],VALIDATION_REASON_MAX_CHARS)
            self.assertEqual(row["properties"]["mask_correct"]["type"],["boolean","null"])
            self.assertEqual(row["properties"]["suspect_refs"]["items"]["enum"],refs[eid])
        valid=checks("sofa",mask=False,suspects=["f:front"])
        parsed,bad=validate_visual_batch({"a":valid},{"a":refs["a"]},{"a":"sofa"},require_reason=True)
        self.assertFalse(bad)
        self.assertEqual(parsed["a"]["reason"],valid["reason"])
        self.assertIsNone(parsed["a"]["category"])
        for reason in (None,""," ","x"*(VALIDATION_REASON_MAX_CHARS+1),"line one\nline two",True):
            parsed,bad=validate_visual_batch({"a":{**valid,"reason":reason}},{"a":refs["a"]},{"a":"sofa"},require_reason=True)
            self.assertFalse(parsed);self.assertIn("a",bad)
        del valid["reason"]
        self.assertFalse(validate_visual_batch({"a":valid},{"a":refs["a"]},{"a":"sofa"},require_reason=True)[0])
        self.assertTrue(validate_visual_batch({"a":valid},{"a":refs["a"]},{"a":"sofa"})[0])

    def test_json_format_recovery_is_not_semantic_repair(self):
        self.assertEqual(decode_json('\ufeff ```JSON\n{"x":true}}\n```'), {"x":True})
        for invalid in ('{"x":true', '{"x":true,"x":false}', '{"x":true}{"x":false}',
                        'answer: {"x":true}', '{"x":true} trailing'):
            with self.assertRaises(ValueError):
                decode_json(invalid)

    def test_numeric_suspects_resolve_only_within_presented_id(self):
        context={"a":{"view_pairs":[["f:front",1,2]],"survey_pages":[[3,["g:left","h:right"]]]},
                 "b":{"view_pairs":[["j:front",4,5]]}}
        refs={"a":["f:front","g:left","h:right"],"b":["j:front"]}
        proposed={"a":"chair","b":"table"}
        image_refs=validation_image_refs(context)
        records,errors=validate_visual_batch({"a":checks("chair",mask=False,suspects=[1,"2",3]),"b":checks("table")},
                                             refs,proposed,image_refs=image_refs)
        self.assertFalse(errors)
        self.assertEqual(records["a"]["suspect_refs"],["f:front","g:left","h:right"])
        self.assertEqual(records["a"]["status"],"uncertain")
        self.assertEqual(records["b"]["status"],"confirmed")
        for bad in (4,True,99,"fake:front"):
            records,errors=validate_visual_batch({"a":checks(suspects=[bad]),"b":checks("table")},
                                                 refs,proposed,image_refs=image_refs)
            self.assertIn("a",errors)
            self.assertEqual(set(records),{"b"})

    def test_routing_strong_core_and_conflicting_or_weak_evidence(self):
        from copy import deepcopy
        from cognitive_vln.semantic.instance_labeler import settings
        from cognitive_vln.mapping.landmark_tiers import core_risk_needs_visual_review, gpt_visual_confirmation
        r=row("a","television")
        for i in range(1,4):
            q=deepcopy(r["attributes"][0]);q["frame"]=f"f{i}:front";q["values"]["camera_xyz"]=[.2*i,0,1]
            r["attributes"].append(q);r["views"].append(q["frame"])
        refs=r["views"]; cfg=settings({"instance_labeling":{"strategy":"landmark"}})
        def check(value=checks("television")):
            v,_=validate_visual_batch({"a":value},{"a":refs},{"a":"television"})
            return v["a"]
        v=check()
        self.assertEqual(proposed_label_evidence(r)["independent_positions"],4)
        self.assertEqual(gpt_review_reasons(r,v,cfg),[])
        # Local validation is NOT a GPT review, but downstream core override is allowed.
        annotated={"category":"television","status":"confirmed","source":"sam31_rgbd","evidence_refs":refs,
            "review_evidence":refs,"vlm_annotation":{**v,"review_stage":"qwen","local_validation_passed":True,
            "requires_external_review":False}}
        self.assertFalse(core_risk_needs_visual_review(annotated))
        self.assertFalse(gpt_visual_confirmation(annotated))
        self.assertIn("qwen_validation:mask_correct:false",gpt_review_reasons(r,check(checks("television",mask=False)),cfg))
        r["attributes"][-1]["values"].update(proposal_hint="curtain",discovery_category="curtain")
        self.assertIn("discovery_label_conflict",gpt_review_reasons(r,v,cfg))
        r["attributes"][-1]["values"].update(proposal_hint="television",discovery_category="television",possible_reflection_hint=True)
        self.assertIn("reflection_hint",gpt_review_reasons(r,v,cfg))
        for o in r["attributes"]:o["values"]["camera_xyz"]=[0,0,1]
        self.assertNotIn("single_view",gpt_review_reasons(r,v,cfg))
        self.assertIn("weak_core_evidence",gpt_review_reasons(r,v,cfg))

    def test_mandatory_risk_review_overrides_strong_local_checks_but_not_sofa(self):
        from copy import deepcopy
        from cognitive_vln.semantic.instance_labeler import settings
        from cognitive_vln.mapping.landmark_tiers import mandatory_gpt_category, core_risk_needs_visual_review
        cfg=settings({"instance_labeling":{"strategy":"landmark","require_gpt_core_review":False}})
        for label in ("curtain","mirror","blind","glass table","cabinet","table","sofa"):
            r=row("a",label)
            for i in range(1,4):
                o=deepcopy(r["attributes"][0]);o["frame"]=f"f{i}:front";o["values"]["camera_xyz"]=[i*.3,0.,1.]
                r["attributes"].append(o);r["views"].append(o["frame"])
            proposed=proposed_label_evidence(r)["proposed_category"]
            refs=r["views"]
            vs,errs=validate_visual_batch({"a":checks(proposed)},{"a":refs},{"a":proposed})
            self.assertFalse(errs)
            v=vs["a"]
            self.assertEqual("mandatory_risk_category" in gpt_review_reasons(r,v,cfg),label!="sofa")
            obj={"category":proposed,"source":"sam31_rgbd","status":"confirmed","evidence_refs":refs,
                 "review_evidence":refs,"vlm_annotation":{**v,"review_stage":"qwen","local_validation_passed":True,
                                                          "requires_external_review":False}}
            self.assertFalse(core_risk_needs_visual_review(obj)) # legacy export stays readable
            obj["vlm_annotation"]["mandatory_gpt_required"]=mandatory_gpt_category(proposed)
            self.assertEqual(core_risk_needs_visual_review(obj),label!="sofa")
            ordinary_reasons=gpt_review_reasons(r,v,cfg)
            # Area admission is audit metadata only, not a GPT routing rule.
            for o in r["attributes"]:
                o["values"]["core_small_mask"]=True
            r["small_core_recovery"]={"raw_ids":["f0","f1"]}  # historical metadata
            self.assertEqual(gpt_review_reasons(r,v,cfg),ordinary_reasons)

    def test_single_position_is_not_a_standalone_gpt_reason(self):
        from cognitive_vln.semantic.instance_labeler import settings
        cfg = settings({"instance_labeling":{"strategy":"landmark"}})
        r = row("a", "pillow")
        refs = r["views"]
        self.assertEqual(proposed_label_evidence(r)["independent_positions"], 1)

        def verdict_for(value):
            verdicts, errors = validate_visual_batch({"a":value}, {"a":refs}, {"a":"pillow"})
            self.assertFalse(errors)
            return verdicts["a"]

        self.assertEqual(gpt_review_reasons(r, verdict_for(checks("pillow")), cfg), [])
        self.assertIn("qwen_validation:category_correct:false",
                      gpt_review_reasons(r, verdict_for(checks("sofa")), cfg))
        self.assertIn("qwen_validation:mask_correct:uncertain",
                      gpt_review_reasons(r, verdict_for(checks("pillow",mask=None)), cfg))
        self.assertIn("qwen_validation:instance_consistent:false",
                      gpt_review_reasons(r, verdict_for(checks("pillow",instance=False)), cfg))
        self.assertIn("qwen_suspect_observation",
                      gpt_review_reasons(r, verdict_for(checks("pillow",suspects=refs)), cfg))
        self.assertIn("missing_or_invalid_qwen_verdict", gpt_review_reasons(r, None, cfg))
        r["experimental_geometry_pending"] = True
        self.assertIn("geometry_pending", gpt_review_reasons(r, verdict_for(checks("pillow")), cfg))
        r["experimental_geometry_pending"] = False
        r["attributes"][0]["values"]["possible_reflection_hint"] = True
        self.assertIn("reflection_hint", gpt_review_reasons(r, verdict_for(checks("pillow")), cfg))

    def test_single_position_validated_noncore_accepted_without_gpt(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb = root / "rgb.jpg"
            Image.new("RGB", (100,100), "white").save(rgb)
            manifest = freeze_instances({"a":row("a","pillow")}, lambda ref:rgb, root, {},
                                        identity={"scene":"test"}, metadata={})
            config = {"instance_labeling":{"strategy":"landmark"}}
            class ForbiddenTeacher:
                def __init__(self,*args,**kwargs):
                    raise AssertionError("single position must not trigger GPT")
            class PillowWorker(Local):
                def call(self, request):
                    return {"text":json.dumps({"a":checks("pillow")})}
            result = annotate_landmarks(manifest,root/"review",config,worker_factory=PillowWorker,
                                        teacher_factory=ForbiddenTeacher)
            self.assertEqual(result["gpt_required_count"],0)
            self.assertEqual(result["gpt_status"],"not_needed")
            self.assertEqual(result["objects"]["a"]["category"],"pillow")
            self.assertTrue(result["objects"]["a"]["local_validation_passed"])
            self.assertFalse(result["objects"]["a"]["requires_external_review"])
            self.assertIn("a",apply_labels(load_frozen(manifest),result))
            self.assertIn("no_single_view_gate",result["gpt_routing_protocol"])

    def test_discovery_truncated_retry_expands_only_retry(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/"run";out.mkdir();image=root/"rgb.jpg"
            Image.new("RGB",(8,8)).save(image)
            class Images:
                def path(self,*a):return image
                def __exit__(self,*a):pass
            class Worker(Local):
                caps=[]
                def call(self,request):
                    self.caps.append(request["max_new_tokens"])
                    return {"text":'["chair",',"reached_token_cap":True} if len(self.caps)==1 else {"text":'["chair","television"]'}
            camera={"position":[0,0,0],"rotation_xyzw":[0,0,0,1]}
            frames={"a":{"id":"a","views":{"front":{"camera":camera}}}}
            cfg={"mapping":{"sam31_mode":"hybrid"},"instance_labeling":{"strategy":"landmark"}}
            _,found=prepare_discovery(cfg,frames,Images(),root,out,dense=True,depth_loader=None,worker_factory=Worker)
            self.assertEqual(Worker.caps,[128,256])
            self.assertEqual(found["a:front"],["chair","television"])

    def test_exported_map_extent_uses_actual_detection_observations(self):
        raw=row("a")
        exported={"attributes":{}, "detections":raw["attributes"]}
        self.assertEqual(landmark_extent(exported),landmark_extent(raw))
        self.assertEqual(landmark_extent(exported)["footprint_xz"],[[0.,0.],[.1,.1]])

    def test_confirmed_qwen_skips_gpt_even_for_weak_core_evidence(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            image=root/"rgb.jpg"
            Image.new("RGB",(100,100),"white").save(image)
            manifest=freeze_instances({"a":row("a")},lambda ref:image,root,{},
                                      identity={"scene":"test"},metadata={})
            config={"instance_labeling":{"strategy":"landmark","require_gpt_core_review":True,
                                         "landmark_local_response":"json","landmark_gpt_review":True}}
            def forbidden(*args,**kwargs):
                self.fail("confirmed Qwen verdict opened a GPT reviewer")
            audit=annotate_landmarks(manifest,root/"review",config,worker_factory=Local,teacher_factory=forbidden)
            self.assertEqual(audit["gpt_required_ids"],[])
            self.assertEqual(audit["gpt_required_reasons"],{})
            self.assertEqual(audit["objects"]["a"]["status"],"confirmed")
            self.assertTrue(audit["objects"]["a"]["local_validation_passed"])
            self.assertFalse(audit["objects"]["a"]["requires_external_review"])

    def test_audit_all_candidates_external_correction_and_pending(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            image=root/"rgb.jpg";Image.new("RGB",(100,100),"white").save(image)
            # Force a genuine category mismatch so GPT correction is still exercised.
            raw={"a":row("a","table"),"b":row("b"),"c":row("c")}
            def image_for(ref):
                if ref.startswith("c"): raise KeyError(ref)
                return image
            manifest=freeze_instances(raw,image_for,
                                      root,{},identity={"scene":"test"},metadata={})
            config={"instance_labeling":{"strategy":"landmark","batch_size":4,"landmark_local_batch_size":1,"landmark_local_response":"json"}}
            Local.seen=[]
            audit=annotate_landmarks(manifest,root/"review",config,worker_factory=Local,teacher_factory=External)
            self.assertEqual(set(Local.seen),{"a","b"})
            self.assertEqual(audit["validation_instances_max"],1)
            self.assertGreaterEqual(audit["validation_requests_planned"],2)
            self.assertGreater(audit["validation_images_max"],0)
            self.assertEqual(audit["gpt_reviewed_count"],2)
            self.assertEqual(audit["objects"]["a"]["category"],"sofa")
            self.assertEqual(audit["objects"]["b"]["status"],"uncertain")
            self.assertEqual(audit["unresolved"],["b","c"])
            active=apply_labels(load_frozen(manifest),audit)
            self.assertEqual(list(active),["a"])
            self.assertEqual(active["a"]["position"],raw["a"]["position"])
            self.assertEqual(active["a"]["gpt_object_review"],"confirmed")
            self.assertEqual(landmark_extent(active["a"])["footprint_xz"],[[0.,0.],[.1,.1]])
            pending=json.loads((root/"review"/"pending_landmarks.json").read_text())
            self.assertEqual(set(pending["instances"]),{"b","c"})
            config["instance_labeling"]["landmark_gpt_review"]=False
            skipped=annotate_landmarks(manifest,root/"skip",config,worker_factory=Local)
            self.assertTrue(skipped["objects"]["a"]["requires_external_review"])
            self.assertIn("a",skipped["unresolved"])
            self.assertNotIn("a",apply_labels(load_frozen(manifest),skipped))
            pending=json.loads((root/"skip"/"pending_landmarks.json").read_text())
            self.assertEqual(pending["verdicts"]["a"]["status"],"uncertain")
            self.assertIn("wrong_label",pending["verdicts"]["a"]["issues"])

    def test_large_gpt_batch_profiles_keep_local_review_unchanged(self):
        from cognitive_vln.semantic.instance_labeler import settings
        configs = Path(__file__).resolve().parents[1] / "configs"
        hybrid_raw = json.loads((configs / "main.json").read_text())
        pure_raw = json.loads((configs / "gpt_only.json").read_text())
        hybrid, pure = settings(hybrid_raw), settings(pure_raw)
        self.assertEqual(hybrid["landmark_reviewer"], "qwen_then_gpt")
        self.assertEqual(pure["landmark_reviewer"], "gpt")
        for profile, cfg in ((hybrid_raw, hybrid), (pure_raw, pure)):
            self.assertEqual(cfg["landmark_gpt_model"], "gpt-6.1-terra")
            for stage in ("teacher", "review"):
                self.assertEqual(profile[stage]["default_model"], cfg["landmark_gpt_model"])
            self.assertEqual(profile["codex_reviewer"], {"reasoning_effort": "medium"})
            self.assertEqual(profile["teacher"]["mapping_supplement"], {
                "model": "gpt-6.2-sol", "reasoning_effort": "medium",
            })
            self.assertEqual(cfg["batch_size"], 12)
            self.assertEqual(cfg["landmark_local_batch_size"], 4)
            self.assertEqual(cfg["landmark_audit_max_new_tokens"], 4096)
            self.assertEqual(cfg["landmark_gpt_max_new_tokens"], 12288)
            self.assertEqual(cfg["landmark_gpt_timeout_s"], 300)
            self.assertEqual(cfg["arbitration_views"], 5)
        pure_raw["instance_labeling"]["landmark_reviewer"] = "qwen_then_gpt"
        # GPT-only navigation separately enables directional approach bindings.
        self.assertIs(pure_raw["mapping"].pop("directional_bindings"), True)
        self.assertEqual(pure_raw, hybrid_raw)
        self.assertEqual(settings({})["landmark_gpt_model"], "gpt-6.1-terra")
        self.assertIsNone(settings({})["landmark_gpt_max_new_tokens"])
        self.assertEqual(settings({})["landmark_gpt_timeout_s"], 180)
        for key in ("landmark_gpt_max_new_tokens", "landmark_gpt_timeout_s"):
            with self.assertRaisesRegex(ValueError, key):
                settings({"instance_labeling": {key: 0}})

    def test_first_pass_structure_and_mixed_verdicts(self):
        refs = ["f00059:right"]
        structure = dict(verdict(refs, None), status="rejected", object_type="structure",
                         suspect_refs=[], remove_refs={})
        mixed = dict(structure, status="uncertain", object_type="mixed", issues=["mixed_instances"])
        rows = {"door": structure, "cabinet_and_appliances": mixed,
                "invalid": dict(mixed, status="rejected")}
        valid, errors = validate_batch({"objects": rows}, dict.fromkeys(rows, refs), allow_repair=True)
        self.assertEqual(set(valid), {"door", "cabinet_and_appliances"})
        self.assertEqual(set(errors), {"invalid"})

    def test_gpt_only_routes_every_evidenced_instance_without_opening_qwen(self):
        def forbidden_worker(*args, **kwargs):
            self.fail("GPT-only mode opened a local model")

        class CompleteReview(External):
            def json_request(self, prompt, context, images):
                result=super().json_request(prompt, context, images)
                for item in result["objects"].values():
                    item["remove_refs"]={}
                if context["phase"] == "landmark_final_review":
                    if context["attempt"] == 0:
                        test.assertIn("status=rejected with object_type=structure", prompt)
                        test.assertIn("status=uncertain with object_type=mixed", " ".join(prompt.split()))
                        result["objects"]["a"]["alternative_categories"] = ["structural wall fragment"]
                    else:
                        test.assertEqual(set(context["entities"]), {"a"})
                        test.assertEqual(context["validation_feedback"], {"a": "invalid alternative categories"})
                        test.assertIn("The detector vocabulary is not a whitelist", prompt)
                        test.assertIn("object_type=unclear", prompt)
                        test.assertIn("object_type=structure", prompt)
                return result

        test = self
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            image=root/"rgb.jpg"
            Image.new("RGB",(100,100),"white").save(image)
            manifest=freeze_instances({eid:row(eid) for eid in ("a","b")},lambda ref:image,
                                      root,{},identity={"scene":"test"},metadata={})
            config={"instance_labeling":{"strategy":"landmark","landmark_reviewer":"gpt"}}
            audit=annotate_landmarks(manifest,root/"gpt",config,
                                     worker_factory=forbidden_worker,teacher_factory=CompleteReview)
            self.assertEqual(audit["gpt_required_ids"],["a","b"])
            self.assertEqual(audit["gpt_unreviewed_ids"],[])
            self.assertEqual(audit["local_reviewed_count"],0)
            self.assertEqual(audit["model"],audit["gpt_model_actual"])
            self.assertEqual(audit["objects"]["a"]["review_stage"],"gpt")
            self.assertIn("a",apply_labels(load_frozen(manifest),audit))

            with self.assertRaisesRegex(TeacherError,"GPT review incomplete for 2 evidenced landmarks"):
                annotate_landmarks(manifest,root/"incomplete",config,
                                   worker_factory=forbidden_worker,teacher_factory=External)
            incomplete=json.loads((root/"incomplete"/"annotation_audit.json").read_text())
            self.assertEqual(incomplete["gpt_unreviewed_ids"],["a","b"])

    def test_gpt_review_batches_overlap_and_retry_only_the_invalid_instance(self):
        first_attempts = Barrier(2)

        class ConcurrentReview(External):
            def json_request(self, prompt, context, images):
                result = super().json_request(prompt, context, images)
                eid, item = next(iter(result["objects"].items()))
                item.update(issues=[], remove_refs={})
                if context["attempt"] == 0:
                    first_attempts.wait(timeout=5)
                    if eid == "a":
                        item["alternative_categories"] = ["structural wall fragment"]
                else:
                    assert eid == "a"
                    assert context["validation_feedback"] == {"a": "invalid alternative categories"}
                return result

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "rgb.jpg"
            Image.new("RGB", (100, 100), "white").save(image)
            manifest = freeze_instances({eid: row(eid) for eid in ("a", "b")}, lambda ref: image,
                                        root, {}, identity={"scene": "test"}, metadata={})
            config = {"instance_labeling": {"strategy": "landmark", "landmark_reviewer": "gpt", "batch_size": 1},
                      "review": {"landmark_workers": 2}}
            audit = annotate_landmarks(manifest, root / "review", config, teacher_factory=ConcurrentReview)
            self.assertEqual(audit["gpt_review_workers"], 2)
            self.assertEqual(audit["gpt_calls"], 3)
            self.assertEqual(audit["gpt_unreviewed_ids"], [])
            self.assertEqual(list(audit["gpt_verdicts"]), ["a", "b"])


if __name__=="__main__":
    unittest.main()
