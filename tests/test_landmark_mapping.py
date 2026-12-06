"""CPU-only discovery-first landmark mapping regressions (no model downloads)."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from cognitive_vln.pipeline.object_fusion import landmark_hint_conflict
from cognitive_vln.v3.evidence_trust import object_trust
from cognitive_vln.v3.instance_labeler import apply_labels, freeze_instances, load_frozen
from cognitive_vln.v3.landmark_mapping import (
    AUDIT_PROMPT, LANDMARK_PROTOCOL, attach_discovery, annotate_landmarks,
    landmark_extent, prepare_discovery, prompts_for_view, validate_discovery,
)
from cognitive_vln.v3.large_instance_review import validate_partition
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
                    return {"text":json.dumps({"objects":[{"category":"chair","bbox":[100,100,800,800]}]})}
            camera={"position":[0,0,0],"rotation_xyzw":[0,0,0,1]}
            frames={eid:{"id":eid,"views":{"front":{"camera":camera}}} for eid in ("a","b")}
            cfg={"mapping":{"sam31_mode":"hybrid"},"instance_labeling":{"strategy":"landmark"}}
            out=root/"run";out.mkdir()
            paths, found=prepare_discovery(cfg,frames,images,root,out,dense=True,
                depth_loader=None,worker_factory=Discovery)
            self.assertEqual(set(paths),{"a:front"})
            self.assertEqual(found["a:front"][0]["category"],"chair")
            self.assertEqual(Discovery.calls,1)
            out2=root/"run2";out2.mkdir()
            prepare_discovery(cfg,frames,images,root,out2,dense=True,
                depth_loader=None,worker_factory=Discovery)
            self.assertEqual(Discovery.calls,1)

    def test_discovery_distinct_and_unmatched(self):
        rows=validate_discovery({"objects":[{"category":"chair","bbox":[100,100,400,500]},
            {"category":"chair","bbox":[600,100,900,500]},
            {"category":"table","bbox":[200,600,800,900]}]})
        response={"detections":[{"polygon":[[.1,.1],[.4,.1],[.4,.5],[.1,.5]]},
                                {"polygon":[[.6,.1],[.9,.1],[.9,.5],[.6,.5]]}]}
        out,unmatched=attach_discovery(response,rows)
        a,b=out["detections"]
        self.assertEqual([a["discovery_instance"],b["discovery_instance"]],[0,1])
        self.assertTrue(landmark_hint_conflict(a,b,same_view=True))
        self.assertFalse(landmark_hint_conflict(a,b,same_view=False))
        self.assertEqual([r["category"] for r in unmatched],["table"])
        self.assertEqual(prompts_for_view(["chair","sofa"],rows),["chair","table","sofa"])
        with self.assertRaises(ValueError):
            validate_discovery({"objects":[{"category":"chair","bbox":[100,100,0,0]}]})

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
            config={"instance_labeling":{"strategy":"landmark","batch_size":1}}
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
