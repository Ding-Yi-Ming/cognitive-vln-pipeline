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
    OBJECT_PROMPT, CHECKS, object_schema, parse_verdict, resolve_decisions,
)
from cognitive_vln.mapping.landmark_tiers import local_visual_confirmation
from test_cross_category_review import make


def verdict(**changes):
    return {**dict.fromkeys(CHECKS,"correct"),"corrected_category":None,"invalid_views":[],**changes}


def fixture(root):
    pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(24) for y in range(24)])
    poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
    rows={"small":make("small","sofa",pts[:400],poly),
          "large":make("large","sofa",pts,poly),
          "separate":make("separate","chair",pts+[3,0,0],poly)}
    photo=root/"photo.jpg"
    Image.new("RGB",(128,128),"white").save(photo)
    config={"instance_labeling":{"strategy":"landmark","require_gpt_core_review":False,
        "landmark_gpt_review":False,"unified_local_review":True,
        "landmark_local_batch_size":4,"landmark_local_max_images":24}}
    path=freeze_instances(rows,lambda _:photo,root,config,identity={},metadata={})
    return path,config,rows


def test_review_subset_keeps_siglip_crops(tmp_path):
    from cognitive_vln.semantic.native_incremental import write_subset
    from cognitive_vln.semantic.siglip_worker import crops

    path, _, _ = fixture(tmp_path)
    frozen = load_frozen(path)
    subset = write_subset(frozen, ["large"], path, tmp_path / "rendered")
    evidence = load_frozen(subset)["evidence"]
    assert set(evidence) == {"large"}
    views = evidence["large"]["view_images"]
    assert views
    for view in views.values():
        crop = view["semantic_crop"]
        images = list(crops({**crop, "path": subset.parent / crop["path"]}))
        assert len(images) == 3 and all(np.asarray(im).min() == 255 for im in images)


def fake_encoder(cmd, check):
    from cognitive_vln.semantic.siglip_worker import crops
    job = Path(cmd[-1])
    args = json.loads(job.read_text())
    text = np.eye(len(args["labels"]))
    features = []
    for views in args["views"].values():
        for item in views.values():
            rgb = list(crops(item))
            assert len(rgb) == 3 and rgb[0].width < rgb[-1].width
            assert all(np.asarray(c).min() == 255 for c in rgb)
            features.append([text[args["labels"].index("sofa")]]*3)
    np.savez(job.with_suffix(".npz"), text=text, features=features, weights="{}")


@patch("cognitive_vln.semantic.siglip_review.run", new=fake_encoder)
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


@patch("cognitive_vln.semantic.siglip_review.run", new=fake_encoder)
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


def test_siglip_gate():
    from cognitive_vln.semantic.siglip_review import assess, DEFAULTS
    labels = ["chair", "table", "sofa"]
    text = np.eye(3)
    def score(ids, name="chair", risk=False):
        return assess(text[ids, None, :], text, list(map(str, range(len(ids)))),
                      name, DEFAULTS, risk=risk, labels=labels)
    assert score([0, 0])["route"] == "accept"
    assert score([0, 0], "armchair")["route"] == "accept"
    assert score([0, 0], "table")["route"] == "qwen"
    assert score([0, 0], risk=True)["route"] == "qwen"
    assert score([0])["route"] == "qwen"
    assert "view_disagreement" in score([0, 0, 1])["reasons"]
    assert "weak_semantics" in score([0, 1])["reasons"]
    with np.testing.assert_raises_regex(ValueError, "view count mismatch"):
        assess(text[:2, None, :], text, ["one"], "chair", DEFAULTS, labels=labels)


@patch("cognitive_vln.semantic.siglip_review.run", new=fake_encoder)
def test_siglip_only_skips_worker_and_never_claims_mask_or_gpt_checks(tmp_path):
    from copy import deepcopy
    from cognitive_vln.mapping.landmark_tiers import gpt_visual_confirmation
    _, config, rows = fixture(tmp_path)
    row = rows["large"]
    first = row["attributes"][0]
    from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
    xyz = np.array([[i*.08, j*.08, k*.08] for i in range(25) for j in range(10) for k in range(12)])
    first["values"][GRAPH_FIELD] = encode_surface(xyz, GRAPH_VOXEL_M)
    first["values"]["camera_xyz"] = [0,0,0]
    second = deepcopy(first)
    second["frame"] = "next:front"
    second["values"]["camera_xyz"] = [1,0,0]
    row["attributes"].append(second)
    row["views"].append(second["frame"])
    path = freeze_instances({"large": row}, lambda _: tmp_path/"photo.jpg",
                            tmp_path, config, identity={}, metadata={})
    def forbidden(*args, **kw):
        raise AssertionError("unexpected Qwen call")
    audit = annotate_landmarks(path, tmp_path/"review", config, worker_factory=forbidden)
    assert audit["siglip2_accepted"] == 1 and not audit["gpt_required_ids"]
    v = audit["objects"]["large"]
    assert v["review_stage"] == "siglip2" and v["checks"]["mask_correct"] is None
    obj = dict(category="sofa", status="confirmed", vlm_annotation=v,
               evidence_refs=v["evidence_refs"], review_evidence=v["evidence_refs"])
    assert local_visual_confirmation(obj) and not gpt_visual_confirmation(obj)
