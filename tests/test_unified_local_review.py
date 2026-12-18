"""One request classifies identity neighbors, then program applies existing gates."""
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from cognitive_vln.semantic.instance_labeler import freeze_instances, load_frozen, settings
from cognitive_vln.semantic.landmark_mapping import annotate_landmarks, proposed_label_evidence
from cognitive_vln.semantic.cross_category_review import find_conflicts
from cognitive_vln.semantic.unified_local_review import (
    OBJECT_PROMPT, RELATION_PROMPT, parse_objects, resolve_decisions, evidence_for_pairs, review_unified, parse_relations, pair_rows,
)
from test_cross_category_review import make


def checks(category):
    return {"status":"valid","category":category,"invalid_views":[]}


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


def test_joint_request_covers_identity_once_and_does_not_repeat_categories():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        path,config,rows=fixture(root)
        calls=[]
        class Local:
            def __init__(self,*a,**kw):self.meta={}
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def call(self,req):
                prompt=OBJECT_PROMPT+"\n"+RELATION_PROMPT
                if req["prompt"].startswith(prompt):
                    ctx=json.loads(req["prompt"][len(prompt)+1:])
                    calls.append((ctx["review_ids"],list(ctx["pairs"])))
                    assert set(ctx["review_ids"])=={"small","large"}
                    assert all(set(x)=={"view_pairs"} for x in ctx["candidates"].values())
                    assert all(1<=n<=len(req["images"]) for x in ctx["candidates"].values()
                               for _,*ns in x["view_pairs"] for n in ns)
                    return {"text":json.dumps({"objects":{eid:checks("sofa") for eid in ctx["review_ids"]},
                        "pairs":{pid:"same_object"
                                 for pid in ctx["pairs"]}})}
                ctx=json.loads(req["prompt"][len(OBJECT_PROMPT)+1:])
                calls.append((list(ctx),[]))
                assert set(ctx)=={"separate"}
                return {"text":json.dumps({"separate":checks("armchair")})}
        with patch("cognitive_vln.semantic.cross_category_review.review_pairs",
                   side_effect=AssertionError("legacy second pass must not run")):
            audit=annotate_landmarks(path,root/"review",config,worker_factory=Local)
        assert len(calls)==2
        assert Counter(eid for ids,_ in calls for eid in ids)=={"small":1,"large":1,"separate":1}
        assert audit["unified_local_review"]
        assert audit["objects"]["separate"]["category"]=="armchair"
        assert audit["objects"]["separate"]["local_validation_passed"]
        assert audit["gpt_required_ids"]==[]
        assert audit["objects"]["small"]["duplicate_of"]=="large"
        review=audit["cross_category_review"]
        assert review["performance_scope"]=="unified_category_and_identity"
        assert len(review["verdicts"])==1
        assert next(iter(review["coverage"].values()))=={
            "complete_target_evidence":True,"paired_high_resolution":True}
        assert audit["primary_local_verdicts"]["small"]["category"]=="sofa"


def test_retry_only_missing_relation_not_already_classified_objects():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        path,config,rows=fixture(root)
        frozen=load_frozen(path)
        proposals={eid:proposed_label_evidence(row) for eid,row in frozen["instances"].items()}
        pairs=find_conflicts(frozen,proposals,["small","large"])
        pending=["small","large"]
        cache=root/"cache";cache.mkdir()
        stats=Counter()
        local,errors={},{}
        seen=[]
        class Local:
            meta={}
            def call(self,req):
                prefix=OBJECT_PROMPT+"\n"+RELATION_PROMPT
                ctx=json.loads(req["prompt"][len(prefix)+1:])
                seen.append(ctx["review_ids"])
                return {"text":json.dumps({
                    "objects":{eid:checks("sofa") for eid in ctx["review_ids"]},
                    "pairs":{} if len(seen)==1 else {pid:"distinct" for pid in ctx["pairs"]}})}
        result=review_unified(Local(),path,frozen,pending,pairs,settings(config),proposals,
                              local,cache,stats,root,errors)
        assert seen==[["large","small"],[]]
        assert len(result["verdicts"])==1
        assert not result["errors"] and not errors


def test_invalid_relation_and_missing_object_do_not_authorize_merge():
    good,bad=parse_relations({"p":{"relation":"distinct","category":"chair","evidence":"separate"}},{"p":{}})
    assert not good and "p" in bad
    raw={"p":"same_object"}
    assert pair_rows(raw,{"p":{"target":"a","reference":"b"}},{"a":{"qwen_category":"chair"}})=={}
    assert pair_rows(raw,{}, {})=={}


def test_compact_decisions_are_independent_of_detector_names():
    ids=["a","b","c","d"]
    refs={eid:["frame"] for eid in ids}
    data={"a":checks("chair"),"b":{"status":"invalid","category":None,"invalid_views":[]},
          "c":{"status":"uncertain","category":None,"invalid_views":[]},
          "d":{**checks("lamp"),"invalid_views":["unseen"]}}
    local,bad=parse_objects(data,refs,dict.fromkeys(ids,"desk"))
    assert set(bad)=={"d"}
    review={"pairs":{},"coverage":{},"verdicts":{}}
    reasons,_,_=resolve_decisions({"instances":{}},local,ids,review,{})
    assert local["a"]["category"]=="chair" and local["b"]["status"]=="rejected"
    assert {k for k in reasons if reasons[k]}=={"c","d"}


def test_component_and_distinct_are_decisions_not_label_conflicts():
    for relation in ("component","distinct","uncertain"):
        refs={"a":["x"],"b":["y"]}
        local,bad=parse_objects({"a":checks("cushion"),"b":checks("chair")},refs,dict.fromkeys(refs,"desk"))
        assert not bad
        pairs={"p":{"target":"a","reference":"b","reference_voxels":5}}
        review={"pairs":pairs,"coverage":{"p":{"complete_target_evidence":True}},
                "verdicts":pair_rows({"p":relation},pairs,local)}
        reasons,parts,_=resolve_decisions({"instances":{"a":{},"b":{}}},local,refs,review,{})
        assert parts==({"a":"b"} if relation=="component" else {})
        assert bool(reasons["a"])==(relation=="uncertain")
        assert local["b"]["status"]=="confirmed"


def test_no_merge_into_an_unresolved_carrier():
    ids=["a","b","c"]
    local,_=parse_objects({eid:checks("chair") for eid in ids},dict.fromkeys(ids,["x"]),
                          dict.fromkeys(ids,"chair"))
    pairs={"p":{"target":"a","reference":"b","reference_voxels":5},
           "q":{"target":"b","reference":"c","reference_voxels":6}}
    review={"pairs":pairs,"coverage":dict.fromkeys(pairs,{"complete_target_evidence":True}),
            "verdicts":pair_rows({"p":"same_object","q":"uncertain"},pairs,local)}
    reasons,parts,merges=resolve_decisions({"instances":{eid:{"attributes":[]} for eid in ids}},
                                           local,ids,review,{})
    assert not parts and not merges
    assert {eid for eid in ids if reasons[eid]}=={"a","b"}
    assert local["c"]["status"]=="confirmed"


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
        data={eid:{**checks("chair"),"invalid_views":[bad["frame"]]}}
        local,errors=parse_objects(data,{eid:refs},{eid:"desk"})
        assert not errors
        local[eid]["judged_refs"]=refs
        review={"pairs":{},"coverage":{},"verdicts":{}}
        repairs={}
        reasons,_,_=resolve_decisions(frozen,local,[eid],review,repairs)
        assert not reasons[eid]
        assert [x["index"] for x in repairs[eid]["removed"]]==[index]
        assert local[eid]["evidence_refs"]==[original["frame"]]
