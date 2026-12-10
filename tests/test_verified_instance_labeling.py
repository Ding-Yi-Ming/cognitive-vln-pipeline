"""Offline CPU contracts for visual evidence, arbitration, provenance and trust."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from cognitive_vln.sam31_detector import UNLABELED, hybrid_proposals
from cognitive_vln.pipeline.world import World
from cognitive_vln.pipeline.surface_voxels import observed_voxels, encode_surface, FIELD
from cognitive_vln.instance_label_worker import decode_final_answer
from cognitive_vln.reasoning.large_instance_review import candidate_groups
from test_large_instance_review import row as review_row
from cognitive_vln.reasoning.instance_labeler import (freeze_instances, load_frozen, annotate,
    apply_labels, representative_observations, annotation_settings_sha256, MODELS)
from cognitive_vln.reasoning.verified_instance_labeling import (
    validate_verdict, resolve, needs_arbitration, sam_evidence, ROLES,
)
from cognitive_vln.mapping.landmark_tiers import gpt_visual_confirmation
from cognitive_vln.reasoning.evidence_trust import object_trust
from cognitive_vln.reasoning.targeted_object_review import mandatory_core_review
from test_instance_labeler import row
from test_sam31_area_range_policy import CAM as CAMERA


def verdict(category, refs=("f:front",), *, kind="independent_object", status="confirmed"):
    return {"status":status,"category":category,"object_type":kind,
            "alternative_categories":[],"evidence_refs":list(refs),
            "visual_cues":{ref:"Visible rectangular screen and thin black frame" for ref in refs}}


def mask(category, lo, hi, **kw):
    return {"category":category,"polygon":[[lo,lo],[hi,lo],[hi,hi],[lo,hi]],
            "confidence":.9, **kw}


class VerifiedLabelingTests(unittest.TestCase):
    def test_sam_hypotheses_survive_rgbd_without_semantic_votes(self):
        text={"detections":[mask("mirror",.2,.8,alternative_categories=[
            {"category":"picture","confidence":.6}])]}
        auto={"detections":[mask(UNLABELED,.4,.6)]}
        proposals=hybrid_proposals(text,auto)
        self.assertEqual(proposals["detections"][0]["proposal_alternatives"][0]["category"],"picture")
        self.assertNotIn("alternative_categories",proposals["detections"][0])
        world=World("test",{"cell_m":.1,"floor_bin_m":.48},{"radius_m":.1,"depth_max_m":10.})
        world.detect(proposals,"f:front",np.full((100,100),1.5),CAMERA,None,rgb_size=(100,100))
        self.assertEqual(len(world.entities),2)
        values=[r["attributes"][0]["values"] for r in world.entities.values()]
        text_values=next(v for v in values if v.get("proposal_hint")=="mirror")
        other=next(v for v in values if v.get("proposal_source")=="automatic")
        self.assertTrue(all(r["category"]==UNLABELED for r in world.entities.values()))
        self.assertEqual(text_values["proposal_alternatives"][0]["category"],"picture")
        self.assertEqual(text_values["alternative_categories"],[])
        self.assertTrue(other["possible_reflection_hint"])
        self.assertFalse(other["possible_reflection"])
        self.assertTrue(observed_voxels(other))  # hint never erases geometry
        self.assertFalse(text_values["possible_reflection_hint"])

    def test_invalid_schema_and_grounding(self):
        self.assertEqual(validate_verdict(verdict("tv"),["f:front"])["category"],"television")
        invalid=[
            verdict("sofa",("unseen:front",)),
            verdict("wall"),
            verdict("sofa",kind="mixed"),
            verdict(None,kind="unclear",status="rejected"),
            {**verdict("sofa"),"visual_cues":{"wrong:front":"wrong"}},
            {**verdict("sofa"),"alternative_categories":["wall"]},
            {**verdict("sofa"),"position":[0,0,0]},
        ]
        for value in invalid:
            with self.subTest(value=value),self.assertRaises(ValueError):
                validate_verdict(value,["f:front"])

    def test_conflicts_fail_closed_and_arbitration_recovers(self):
        first=verdict("chair")
        review=verdict("television")
        self.assertTrue(needs_arbitration(first,review,[],["f:front"]))
        kw={"arbitration_required":True,"require_gpt_core_review":True}
        corrected=resolve(first,review,verdict("television"),[],**kw)
        self.assertEqual(corrected["category"],"television")
        self.assertEqual(corrected["supporting_passes"],["review","arbitration"])
        self.assertTrue(corrected["requires_external_review"])
        for arb in (None,verdict("sofa"),verdict(None,status="uncertain",kind="mixed")):
            result=resolve(first,review,arb,[],**kw)
            self.assertEqual(result["status"],"uncertain")
            self.assertIsNone(result["category"])
            self.assertIn("chair",result["candidate_categories"])
        hints=[{"ref":"f:front","candidates":[{"category":"mirror","role":"primary","score":.99}],
                "possible_reflection":False}]
        self.assertTrue(needs_arbitration(review,review,hints,["f:front"]))
        self.assertEqual(resolve(review,review,None,hints,**kw)["status"],"uncertain")
        nonobject=verdict(None,kind="reflection",status="rejected")
        self.assertEqual(resolve(nonobject,nonobject,None,[],arbitration_required=False,
                      require_gpt_core_review=True)["status"],"rejected")
        self.assertIsNone(resolve(None,None,None,[],**kw))

    def test_view_quality_and_fingerprint(self):
        r=row("a")
        weak=r["attributes"][0]
        weak["values"].update(proposal_source="text",proposal_hint="chair",depth_supported_pixels=5,mask_pixels=60)
        strong=deepcopy(weak); strong["frame"]="b:front"
        strong["values"].update(proposal_source="automatic",depth_supported_pixels=3000,mask_pixels=3500)
        r["views"].append("b:front");r["attributes"].append(strong)
        self.assertEqual(representative_observations(r)[0][0],"b:front")
        self.assertNotEqual(annotation_settings_sha256({}),
            annotation_settings_sha256({"instance_labeling":{"strategy":"single_pass"}}))

    def test_full_mock_pipeline_corrects_and_caches_verified_results(self):
        calls=[]; active=[]
        class Worker:
            def __init__(self,python,kind,model,log,timeout):
                self.meta={"model":Path(model).name}
            def __enter__(self):
                assert not active
                active.append(self.meta["model"]);return self
            def __exit__(self,*args): active.pop()
            def call(self, request):
                prompt, payload=request["prompt"].split("Evidence layout and hypotheses: ",1)
                ctx=json.JSONDecoder().raw_decode(payload)[0]
                eid,refs=ctx["instance_id"],ctx["allowed_refs"]
                stage="primary" if "Pass 1:" in prompt else "review" if "Pass 2:" in prompt else "arbitration"
                calls.append((eid,stage,self.meta["model"],request["enable_thinking"]))
                self.assert_images(request,ctx)
                if stage=="primary":
                    assert "sam_hypotheses" not in ctx and "prior_verdicts" not in ctx
                    ans=verdict("chair",refs)
                elif eid=="b":
                    # All three passes disagree => retain candidates only.
                    ans=verdict("sofa" if stage=="review" else "bed",refs)
                else:
                    assert ctx["sam_hypotheses"][0]["candidates"][0]["category"]=="television"
                    ans=verdict("television",refs)
                return {"text":json.dumps(ans),"input_tokens":20,"output_tokens":10,"seconds":.1}
            @staticmethod
            def assert_images(request,ctx):
                assert len(request["images"])==len(ctx["allowed_refs"])*3
                assert all(Path(p).is_file() for p in request["images"])
                assert [x["role"] for x in ctx["image_layout"][:3]]==list(ROLES)
        with TemporaryDirectory() as tmp:
            root=Path(tmp); image=root/"source.jpg";Image.new("RGB",(96,96),"gray").save(image)
            entities={k:row(k) for k in ("a","b","missing")}
            entities["a"]["attributes"][0]["values"].update(
                proposal_source="text",proposal_hint="television",proposal_alternatives=[{"category":"mirror","confidence":.7}])
            def image_for(ref):
                if ref.startswith("missing"): raise KeyError(ref)
                return image
            cfg={"instance_labeling":{"review_model":MODELS[1],"context_resolution":96,"crop_resolution":128}}
            path=freeze_instances(entities,image_for,root,cfg,identity={"scene":"test"},metadata={})
            frozen=load_frozen(path)
            self.assertEqual(frozen["evidence"]["a"]["view_images"]["a:front"]["native_pixels"],[96,96])
            audit=annotate(path,root/"out",cfg,worker_factory=Worker)
            self.assertEqual(audit["counts"],{"confirmed":1,"uncertain":1})
            self.assertEqual(audit["missing_images"],["missing"])
            self.assertEqual(audit["coverage"]["sam_hint_instances"],1)
            self.assertEqual(audit["calls"],6)
            self.assertEqual(audit["input_tokens"],120)
            self.assertEqual(audit["stage_stats"]["arbitration"]["valid"],2)
            self.assertTrue(all(c[3] for c in calls if c[1]=="arbitration"))
            self.assertTrue(all(c[2]==MODELS[0] for c in calls if c[1]=="primary"))
            self.assertTrue(all(c[2]==MODELS[1] for c in calls if c[1]!="primary"))
            label=apply_labels(frozen,audit)
            self.assertEqual(set(label),{"a"})
            self.assertEqual(label["a"]["position"],entities["a"]["position"])
            self.assertEqual(label["a"]["attributes"][0]["values"]["proposal_hint"],"television")
            self.assertEqual(label["a"]["vlm_annotation"]["review_model"],MODELS[1])
            self.assertEqual(frozen["instances"],entities)
            calls.clear()
            cached=annotate(path,root/"out",cfg,worker_factory=Worker)
            self.assertFalse(calls)
            self.assertEqual(cached["cache_hits"],6)
            self.assertEqual(cached["input_tokens"],0)
            self.assertEqual(cached["objects"],audit["objects"])
            target=root/frozen["evidence"]["a"]["view_images"]["a:front"]["images"]["context"]["path"]
            target.write_bytes(b"tampered")
            with self.assertRaises(ValueError):load_frozen(path)

    def test_old_frozen_sheet_replays_and_invalid_response_retries(self):
        from cognitive_vln.io import write_json
        calls=[]
        class Worker:
            def __init__(self,*args,**kwargs): self.meta={"model":"test"}
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def call(self,request):
                calls.append(request)
                context=json.JSONDecoder().raw_decode(request["prompt"].split("Evidence layout and hypotheses: ")[1])[0]
                self_ref=context["allowed_refs"][0]
                assert context["image_layout"][0]["role"]=="legacy_sheet"
                assert len(request["images"])==1
                if "Pass 1:" in request["prompt"] and "previous reply failed" not in request["prompt"]:
                    answer=verdict("television",("bad:view",))
                else:
                    answer=verdict("television",(self_ref,))
                return {"text":json.dumps(answer),"input_tokens":5,"output_tokens":3,"seconds":.1}
        with TemporaryDirectory() as tmp:
            root=Path(tmp); image=root/"rgb.jpg";Image.new("RGB",(32,32)).save(image)
            cfg={"instance_labeling":{"context_resolution":64,"crop_resolution":64}}
            path=freeze_instances({"a":row("a")},lambda _:image,root,cfg,identity={},metadata={})
            frozen=load_frozen(path)
            frozen["evidence_style"]="context_and_mask_dimmed_crop_v1"
            del frozen["evidence"]["a"]["view_images"]
            write_json(path,frozen)
            audit=annotate(path,root/"out",cfg,worker_factory=Worker)
            self.assertEqual(audit["counts"],{"confirmed":1})
            self.assertEqual(audit["calls"],3)
            self.assertEqual(audit["coverage"]["legacy_sheet_instances"],1)
            self.assertEqual(audit["stage_errors"]["primary"],{})
            calls.clear()
            again=annotate(path,root/"out",cfg,worker_factory=Worker)
            self.assertEqual(again["cache_hits"],3)
            self.assertEqual(calls,[])

    def test_cross_family_candidates_schedule_only_with_measured_surface_support(self):
        a,b=review_row("television",0,"a"),review_row("picture",0,"b")
        for r in (a,b):
            r["vlm_annotation"]={"candidate_categories":["television","picture"]}
        data={"semantic":{"entities":{"a":a,"b":b},"regions":{"room":{"floor":"f"}}}}
        self.assertEqual(candidate_groups(data),{})
        cells=encode_surface([[i*.051,1.,1.] for i in range(30)])
        for r in (a,b):
            for d in r["detections"]:
                d["values"][FIELD]=cells
        groups=candidate_groups(data)
        self.assertEqual(len(groups),1)
        self.assertEqual(next(iter(groups.values()))["members"],["a","b"])
        self.assertEqual(set(data["semantic"]["entities"]),{"a","b"})

    def test_thinking_decode_does_not_parse_reasoning(self):
        class Tokenizer:
            unk_token_id=0
            def convert_tokens_to_ids(self,t):return 2
        class Processor:
            tokenizer=Tokenizer()
            def decode(self,ids,skip_special_tokens):
                vocab={1:"<think>",2:"</think>",3:'{"status":"wrong"}',4:'{"status":"confirmed"}',5:"reasoning"}
                return "".join(vocab[i] for i in ids if not skip_special_tokens or i not in {1,2})
        proc=Processor()
        self.assertEqual(decode_final_answer(proc,[1,3,2,4],True),'{"status":"confirmed"}')
        self.assertEqual(decode_final_answer(proc,[1,3],True),"")
        self.assertEqual(decode_final_answer(proc,[5,3],True),"")
        self.assertEqual(decode_final_answer(proc,[4],True),'{"status":"confirmed"}')

    def test_required_external_review_never_bypassed_by_local_consensus(self):
        row={"category":"picture","source":"sam31_depth","position":[1,1,1],
             "status":"confirmed","evidence_refs":["f:front"],"review_evidence":["f:front"],
             "vlm_annotation":{"requires_external_review":True}}
        self.assertFalse(gpt_visual_confirmation(row))
        self.assertTrue(mandatory_core_review(row,"sam31"))
        self.assertEqual(object_trust(row),"possible")
        row["gpt_object_review"]="confirmed"
        self.assertTrue(gpt_visual_confirmation(row))
        self.assertEqual(object_trust(row),"verified")

if __name__=="__main__": unittest.main()
