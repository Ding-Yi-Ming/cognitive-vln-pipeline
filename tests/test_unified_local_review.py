"""Contracts for independent SAM verification and batched inference."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from cognitive_vln.semantic.instance_labeler import freeze_instances, load_frozen
from cognitive_vln.semantic.landmark_mapping import annotate_landmarks
from cognitive_vln.semantic.unified_local_review import (
    OBJECT_PROMPT, CHECKS, object_schema, parse_verdict, reflection_context, resolve_decisions,
)
from cognitive_vln.mapping.landmark_tiers import local_visual_confirmation
from test_cross_category_review import make


def verdict(**changes):
    return {"clarity":"clear",**dict.fromkeys(CHECKS,"correct"),"corrected_category":None,"invalid_views":[],**changes}


def fixture(root):
    pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(24) for y in range(24)])
    poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
    rows={"small":make("small","sofa",pts[:400],poly),
          "large":make("large","sofa",pts,poly),
          "separate":make("separate","chair",pts+[3,0,0],poly)}
    rows["separate"]["attributes"][0]["values"].update(
        possible_reflection_hint=True, reflection_sources=["glass", "mirror"])
    photo=root/"photo.jpg"
    Image.new("RGB",(128,128),"white").save(photo)
    config={"instance_labeling":{"strategy":"landmark","require_gpt_core_review":False,
        "landmark_gpt_review":False,"unified_local_review":True,
        "landmark_local_batch_size":4,"landmark_local_max_images":24}}
    path=freeze_instances(rows,lambda _:photo,root,config,identity={},metadata={})
    return path,config,rows


def test_one_target_per_conversation_including_overlapping_instances():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        path,config,_=fixture(root)
        calls=[]
        class Local:
            def __init__(self,*a,**kw): self.meta={}
            def __enter__(self): return self
            def __exit__(self,*a): pass
            def call(self,req):
                requests=req["independent_reviews"]
                calls.append(len(requests))
                results=[]
                for r in requests:
                    assert r["json_schema"]==object_schema()
                    assert r["prompt"].startswith(OBJECT_PROMPT)
                    ctx=json.loads(r["prompt"][len(OBJECT_PROMPT):])
                    assert set(ctx)=={"proposed_category","views"}
                    assert ctx["proposed_category"] in {"chair","sofa"}
                    if ctx["proposed_category"] == "chair":
                        assert ctx["views"]["possible_reflectors_by_view"] == {"shared:front": ["glass", "mirror"]}
                        assert "through glass" in ctx["views"]["reflection_check"]
                    else:
                        assert "possible_reflectors_by_view" not in ctx["views"]
                    assert ctx["views"]["view_pairs"]
                    assert all(1<=n<=len(r["images"]) for _,*idx in ctx["views"]["view_pairs"] for n in idx)
                    v=verdict() if ctx["proposed_category"]=="sofa" else verdict(
                        category_correct="incorrect",corrected_category="armchair")
                    results.append({"text":json.dumps(v)})
                return {"responses":results}
        with patch("cognitive_vln.semantic.cross_category_review.review_pairs",side_effect=AssertionError):
            audit=annotate_landmarks(path,root/"review",config,worker_factory=Local)
        assert calls==[3]
        assert audit["validation_instances_max"]==1
        assert audit["review_gpu_batch_max"]==3
        assert not audit["gpt_required_ids"]
        assert audit["objects"]["small"]["duplicate_of"]=="large"
        assert audit["primary_local_verdicts"]["large"]["category"]=="sofa"
        v=audit["objects"]["separate"]
        assert v["category"]=="armchair" and v["proposed_category"]=="chair"
        assert v["checks"]=={"category_correct":False,"mask_correct":True,"instance_consistent":True}
        assert local_visual_confirmation({"category":"armchair","vlm_annotation":v,"views":v["evidence_refs"]})


def test_reflection_review_only_marks_visible_evidence():
    instance = {"attributes": [
        {"frame": "a", "values": {"possible_reflection_hint": True, "reflection_sources": ["glass"]}},
        {"frame": "b", "values": {"possible_reflection": True, "reflection_sources": ["mirror"]}},
        {"frame": "c", "values": {"possible_reflection_hint": False}},
    ]}
    assert reflection_context(instance, ["a", "c"])["possible_reflectors_by_view"] == {"a": ["glass"]}
    assert not reflection_context(instance, ["c"])


def test_uncertainty_never_retries_or_gets_overwritten_by_guessed_name():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        path,config,_=fixture(root)
        calls=[]
        class Local:
            def __init__(self,*a,**kw): self.meta={}
            def __enter__(self): return self
            def __exit__(self,*a): pass
            def call(self,req):
                calls.append(len(req["independent_reviews"]))
                return {"responses":[{"text":json.dumps(verdict(**{field:"uncertain"},corrected_category="chair"))}
                                     for field in CHECKS]}
        audit=annotate_landmarks(path,root/"review",config,worker_factory=Local)
        assert calls==[3]
        assert set(audit["gpt_required_ids"])=={"small","large","separate"}
        for k in audit["gpt_required_ids"]:
            assert audit["gpt_required_reasons"][k]==["qwen_uncertain"]
            assert audit["objects"][k]["category"] is None
            assert audit["objects"][k]["requires_external_review"]


def test_invalid_correction_and_conflicting_views_are_not_accepted():
    for v in [verdict(category_correct="incorrect"),verdict(corrected_category="chair"),
              verdict(instance_consistent="incorrect"),verdict(mask_correct="incorrect"),
              verdict(mask_correct="incorrect",invalid_views=["unseen"]),
              verdict(mask_correct="incorrect",invalid_views=["only"])]:
        assert parse_verdict(v,"desk",["only"])["status"]=="uncertain"
    assert parse_verdict(verdict(category_correct="non_object",mask_correct="incorrect"),
                         "desk",["only"])["status"]=="rejected"
    assert "sofa" not in OBJECT_PROMPT and "chair" not in OBJECT_PROMPT


def test_repair_removes_only_exact_reviewed_view():
    with TemporaryDirectory() as tmp:
        path,config,_=fixture(Path(tmp))
        frozen=load_frozen(path)
        eid="separate"
        original=frozen["instances"][eid]["attributes"][0]
        from copy import deepcopy
        from cognitive_vln.semantic.observation_repair import observation_key
        bad=deepcopy(original)
        bad["frame"]="other:front"
        attrs=frozen["instances"][eid]["attributes"]
        index=len(attrs)
        attrs.append(bad)
        frozen["evidence"][eid]["view_images"][bad["frame"]]={
            "observation_index":index,"observation_key":observation_key(bad)}
        refs=[original["frame"],bad["frame"]]
        local={eid:parse_verdict(verdict(mask_correct="incorrect",invalid_views=[bad["frame"]]),"chair",refs)}
        repairs={}
        reasons=resolve_decisions(frozen,local,[eid],repairs)
        assert not reasons[eid]
        assert local[eid]["checks"]["mask_correct"] is False
        assert [x["index"] for x in repairs[eid]["removed"]]==[index]
        assert local[eid]["evidence_refs"]==[original["frame"]]


def test_worker_batches_conversations_not_prompts():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from cognitive_vln.instance_label_worker import InstanceLabelWorker
    class Inputs(dict):
        def to(self, device): return self
    class Processor:
        tokenizer=SimpleNamespace(padding_side="right")
        def apply_chat_template(self,chats,**kwargs):
            assert kwargs["padding"] and self.tokenizer.padding_side=="left"
            assert [len(c[0]["content"]) for c in chats]==[2,3]
            assert [c[0]["content"][-1]["text"] for c in chats]==["one","two"]
            return Inputs(input_ids=np.array([[0,1],[1,2]]),attention_mask=np.array([[0,1],[1,1]]),
                          pixel_values=np.ones(3))
        def decode(self,ids,**kwargs):return str(ids)
    def generate(**kwargs):
        assert kwargs["use_cache"] and not kwargs["do_sample"]
        assert kwargs["logits_processor"]==["grammar"]
        return np.array([[0,1,7,9,0],[1,2,8,8,9]])
    worker=object.__new__(InstanceLabelWorker)
    worker.processor=Processor()
    worker.torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None),inference_mode=nullcontext)
    worker.model=SimpleNamespace(device="cpu",generate=generate,generation_config=SimpleNamespace(eos_token_id=9))
    worker._json_logits_processor=lambda schema:"grammar"
    requests=[dict(images=["img"]*n,prompt=p,max_new_tokens=3,json_schema=object_schema())
              for n,p in enumerate(["one","two"],1)]
    result=worker.infer({"independent_reviews":requests})["responses"]
    assert [r["text"] for r in result]==["[7, 9]","[8, 8, 9]"]
    assert [r["input_tokens"] for r in result]==[1,2]
    assert worker.processor.tokenizer.padding_side=="right"


def test_clarity_is_additional_and_independent():
    from cognitive_vln.semantic.unified_local_review import max_mask_fraction
    assert list(object_schema()["properties"])[:4] == ["clarity", *CHECKS]
    area = max_mask_fraction({"attributes":[{"values":{"mask_rgb_area_fraction":.01}},
        {"values":{"rgb_width":100,"rgb_height":100,"mask_rgb_pixels":1000}}]})
    assert area == .1
    answer = verdict(clarity="unclear", category_correct="uncertain",
                     mask_correct="incorrect", instance_consistent="correct")
    for fraction, status in [(.0999,"rejected"), (area,"uncertain"), (None,"uncertain")]:
        v = parse_verdict(answer,"desk",["r"],area=fraction)
        assert v["status"] == status and v["category"] is None
        assert v["checks"] == dict(category_correct=None, mask_correct=False, instance_consistent=True)
    v = parse_verdict(verdict(clarity="uncertain"),"desk",["r"],area=.01)
    assert v["status"] == "uncertain"
    assert parse_verdict(verdict(category_correct="uncertain"),"desk",["r"],area=.01)["status"] == "uncertain"


def test_unclear_rejects_locally_except_large_mask(tmp_path):
    _,config,rows=fixture(tmp_path)
    for eid,row in rows.items():
        row["attributes"][0]["values"]["mask_rgb_area_fraction"] = .10 if eid=="large" else .03
    path=freeze_instances(rows,lambda _:tmp_path/"photo.jpg",tmp_path,config,identity={},metadata={})
    calls=[]
    class Local:
        def __init__(self,*args,**kwargs): self.meta={}
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def call(self,req):
            calls.append(len(req["independent_reviews"]))
            answer=verdict(clarity="unclear",**dict.fromkeys(CHECKS,"uncertain"))
            return {"responses":[{"text":json.dumps(answer)} for _ in req["independent_reviews"]]}
    audit=annotate_landmarks(path,tmp_path/"review",config,worker_factory=Local)
    assert calls==[3]
    assert audit["gpt_required_reasons"]=={"large":["large_unclear_mask"]}
    assert audit["unresolved"]==["large"]
    for eid in ("small","separate"):
        v=audit["objects"][eid]
        assert v["status"]=="rejected" and v["quality_action"]=="unrecognizable"
        assert not v["requires_external_review"] and v["category"] is None
