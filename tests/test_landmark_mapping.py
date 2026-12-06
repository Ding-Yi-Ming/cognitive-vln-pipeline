"""CPU-only discovery-first landmark mapping regressions (no model downloads)."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from cognitive_vln.pipeline.object_fusion import landmark_hint_conflict
from cognitive_vln.v3.evidence_trust import object_trust
from cognitive_vln.v3.instance_labeler import apply_labels, freeze_instances, load_frozen, annotation_settings_sha256
from cognitive_vln.v3.landmark_mapping import (
    AUDIT_PROMPT, COMPACT_AUDIT_PROMPT, DISCOVERY_PROMPT, DISCOVERY_PROTOCOL, PHYSICAL_OBJECT_RULES, LANDMARK_PROTOCOL, attach_discovery, annotate_landmarks,
    landmark_extent, prepare_discovery, prompts_for_view, validate_discovery, parse_discovery, validate_compact_batch,
)
from cognitive_vln.v3.large_instance_review import validate_partition, _discovery_distinct
from test_instance_labeler import row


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
        context = json.loads(request["prompt"][len(AUDIT_PROMPT)+1:].split("\nReturn every")[0])
        self.seen.extend(context)
        return {"text":json.dumps({"objects":{eid:verdict(info["allowed_refs"],"chair",
                    ["mixed_instances"] if eid=="b" else []) for eid,info in context.items()}})}


class External:
    def __init__(self, kind, config, dest):
        self.model=config["model"]; self.calls=0; self.cache_hits=0
    def json_request(self, prompt, context, images):
        self.calls+=1
        return {"objects":{eid:verdict(info["allowed_refs"],"sofa" if eid=="a" else "chair",
                   ["mixed_instances"] if eid=="b" else []) for eid,info in context["entities"].items()}}
    def accept_review(self,*args): pass
    def reject_review(self,*args): pass


class LandmarkMappingTests(unittest.TestCase):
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
        for prompt in (DISCOVERY_PROMPT, COMPACT_AUDIT_PROMPT, AUDIT_PROMPT):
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
        with patch("cognitive_vln.v3.landmark_mapping.DISCOVERY_PROMPT", "old prompt"):
            self.assertNotEqual(current, annotation_settings_sha256(cfg))
            self.assertEqual(baseline, annotation_settings_sha256({}))
        self.assertEqual(DISCOVERY_PROTOCOL, "vlm_category_inventory_v2")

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
        self.assertEqual(prompts_for_view(["chair","sofa"],categories),["chair","table","television"])
        self.assertEqual(prompts_for_view(["sofa","chair"],["chair","sofa"]), ["sofa","chair"])
        # Two SAM masks of the same category in a single image remain
        # distinct when measured 2D and 3D support separates them.
        a["bounds_xyz"] = [[0,0,0],[.1,.1,.1]]
        b["bounds_xyz"] = [[.3,0,0],[.4,.1,.1]]
        ar = {"detections":[{"frame":"f:front","values":a}]}
        br = {"detections":[{"frame":"f:front","values":b}]}
        self.assertTrue(_discovery_distinct(ar,br))
        # Nested or overlapping masks are not declared distinct by label alone.
        br["detections"][0]["values"] = dict(a)
        self.assertFalse(_discovery_distinct(ar,br))

    def test_discovery_failure_never_adds_unobserved_sam_prompts(self):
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
            self.assertEqual(prompts_for_view(["chair"],[]),[])
            self.assertEqual(prompts_for_view(["chair"],None),[])
            audit=json.loads((out/"vlm_discovery.json").read_text())
            self.assertEqual(audit["fallback_views"],0)
            self.assertEqual(audit["failed_views"],1)
            self.assertEqual(audit["empty_inventory_views"],0)
            self.assertEqual(audit["stats"]["discovery_token_cap"],2)

    def test_compact_audit_migrates_old_configs_retries_only_failed_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for eid, color in zip(("a", "b", "c"), ("white", "gray", "black")):
                Image.new("RGB", (100, 100), color).save(root / f"{eid}.jpg")
            manifest = freeze_instances({eid: row(eid) for eid in ("a", "b", "c")},
                                        lambda ref: root / f"{ref.split(':')[0]}.jpg",
                                        root, {}, identity={"scene": "test"}, metadata={})

            class CompactWorker(Local):
                calls=[]
                def call(self, request):
                    assert "review_choices" not in request
                    assert request["max_new_tokens"] <= 288
                    context = json.loads(request["prompt"][len(COMPACT_AUDIT_PROMPT)+1:].split("\nReturn every")[0])
                    assert all("position" in x and x["extent"] for x in context.values())
                    self.calls.append(list(context))
                    payload = {"a":{"category":"chair","object_type":"independent_object","issues":[]},
                               "b":{"category":None,"object_type":"component","issues":[]},
                               "c":{"category":"one recognizable independent physical object",
                                    "object_type":"independent_object","issues":[]}}
                    if len(self.calls)>1:
                        payload["c"]={"category":None,"object_type":"unclear","issues":[]}
                    return {"text":json.dumps({"objects":{eid:payload[eid] for eid in context}})}

            # A saved historical 'choice' config is silently migrated to compact open naming.
            config = {"instance_labeling": {"strategy": "landmark", "landmark_local_response": "choice",
                                            "landmark_gpt_review": False}}
            out = root / "review"
            audit = annotate_landmarks(manifest, out, config, worker_factory=CompactWorker)
            self.assertEqual(audit["local_response"], "compact")
            self.assertFalse(audit["errors"])
            self.assertEqual(CompactWorker.calls,[["a","b","c"],["c"]])
            self.assertEqual(audit["counts"], {"confirmed": 1, "rejected": 1, "uncertain": 1})
            self.assertEqual(audit["objects"]["a"]["category"], "chair")
            self.assertIsNone(audit["objects"]["c"]["category"])
            replay = annotate_landmarks(manifest, out, config, worker_factory=CompactWorker)
            self.assertEqual(replay["cache_hits"], 2)
            self.assertEqual(replay["objects"], audit["objects"])

    def test_compact_rejects_generic_labels_and_unexpected_ids(self):
        records, errors = validate_compact_batch({"objects":{
            "a":{"category":"one recognizable independent physical object","object_type":"independent_object","issues":[]},
            "b":{"category":"bathrobe","object_type":"partial_object","issues":[]},
            "fake":{"category":"chair","object_type":"independent_object","issues":[]}
        }},{"a":["a:front"],"b":["b:front"]})
        self.assertEqual(set(records),{"b"})
        self.assertEqual(records["b"]["category"],"bathrobe")
        self.assertIn("a",errors)
        self.assertIn("_unexpected_ids",errors)

    def test_compact_envelope_recovery_does_not_relax_records(self):
        from cognitive_vln.v3.landmark_mapping import validate_compact_batch
        row={"category":"sofa","object_type":"independent_object","issues":[]}
        records,errors=validate_compact_batch({"a":row},{"a":["f:front"]})
        self.assertEqual(records["a"]["category"],"sofa")
        self.assertFalse(errors)
        with self.assertRaises(ValueError):
            validate_compact_batch({"fake":row},{"a":["f:front"]})
        records,errors=validate_compact_batch({"a":{**row,"issues":["not_allowed"]}},{"a":["f:front"]})
        self.assertFalse(records)
        self.assertIn("a",errors)

    def test_exported_map_extent_uses_actual_detection_observations(self):
        raw=row("a")
        exported={"attributes":{}, "detections":raw["attributes"]}
        self.assertEqual(landmark_extent(exported),landmark_extent(raw))
        self.assertEqual(landmark_extent(exported)["footprint_xz"],[[0.,0.],[.1,.1]])

    def test_audit_all_candidates_external_correction_and_pending(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            image=root/"rgb.jpg";Image.new("RGB",(100,100),"white").save(image)
            raw={eid:row(eid) for eid in ("a","b","c")}
            def image_for(ref):
                if ref.startswith("c"): raise KeyError(ref)
                return image
            manifest=freeze_instances(raw,image_for,
                                      root,{},identity={"scene":"test"},metadata={})
            config={"instance_labeling":{"strategy":"landmark","batch_size":1,"landmark_local_response":"json"}}
            Local.seen=[]
            audit=annotate_landmarks(manifest,root/"review",config,worker_factory=Local,teacher_factory=External)
            self.assertEqual(set(Local.seen),{"a","b"})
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
            pending_obj=apply_labels(load_frozen(manifest),skipped)["a"]
            self.assertEqual(object_trust({**pending_obj,"status":"confirmed"},apply_core_policy=False),"possible")
            self.assertEqual(pending_obj["vlm_annotation"]["protocol"],LANDMARK_PROTOCOL)

    def test_group_review_cannot_merge_distinct_discovery_ids(self):
        context={"g":{"members":{"a":{"category":"chair","views":["v1"]},
                                  "b":{"category":"chair","views":["v2"]}},
                      "edges":[{"a":"a","b":"b"}],"cannot_link":[["a","b"]]}}
        response={"groups":{"g":[{"action":"merge","members":["a","b"],"category":"chair",
                                   "evidence_refs":{"a":["v1"],"b":["v2"]}}]}}
        with self.assertRaisesRegex(ValueError,"distinct co-visible"):
            validate_partition(response,context)


if __name__=="__main__":
    unittest.main()
