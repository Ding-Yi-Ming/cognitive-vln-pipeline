"""One request classifies identity neighbors, then program applies existing gates."""
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from cognitive_vln.semantic.instance_labeler import freeze_instances, load_frozen, settings
from cognitive_vln.semantic.landmark_mapping import annotate_landmarks, proposed_label_evidence, VALIDATION_PROMPT
from cognitive_vln.semantic.cross_category_review import find_conflicts
from cognitive_vln.semantic.unified_local_review import (
    RELATION_PROMPT, evidence_for_pairs, review_unified, parse_relations, legacy_pair_rows,
)
from test_cross_category_review import make
from test_landmark_mapping import checks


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
                prompt=VALIDATION_PROMPT+"\n"+RELATION_PROMPT
                if req["prompt"].startswith(prompt):
                    ctx=json.loads(req["prompt"][len(prompt)+1:])
                    calls.append((ctx["review_ids"],list(ctx["pairs"])))
                    assert set(ctx["review_ids"])=={"small","large"}
                    assert all(set(x)=={"view_pairs"} for x in ctx["candidates"].values())
                    assert all(1<=n<=len(req["images"]) for x in ctx["candidates"].values()
                               for _,*ns in x["view_pairs"] for n in ns)
                    return {"text":json.dumps({"objects":{eid:checks("sofa") for eid in ctx["review_ids"]},
                        "pairs":{pid:{"relation":"same_object","category":"sofa","evidence":"same sofa"}
                                 for pid in ctx["pairs"]}})}
                ctx=json.loads(req["prompt"][len(VALIDATION_PROMPT)+1:])
                calls.append((list(ctx),[]))
                assert set(ctx)=={"separate"}
                return {"text":json.dumps({"separate":checks("chair")})}
        with patch("cognitive_vln.semantic.cross_category_review.review_pairs",
                   side_effect=AssertionError("legacy second pass must not run")):
            audit=annotate_landmarks(path,root/"review",config,worker_factory=Local)
        assert len(calls)==2
        assert Counter(eid for ids,_ in calls for eid in ids)=={"small":1,"large":1,"separate":1}
        assert audit["unified_local_review"]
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
                prefix=VALIDATION_PROMPT+"\n"+RELATION_PROMPT
                ctx=json.loads(req["prompt"][len(prefix)+1:])
                seen.append(ctx["review_ids"])
                return {"text":json.dumps({
                    "objects":{eid:checks("sofa") for eid in ctx["review_ids"]},
                    "pairs":{} if len(seen)==1 else {pid:{"relation":"distinct","category":None,
                        "evidence":"separate seats"} for pid in ctx["pairs"]}})}
        result=review_unified(Local(),path,frozen,pending,pairs,settings(config),proposals,
                              local,cache,stats,root,errors)
        assert seen==[["large","small"],[]]
        assert len(result["verdicts"])==1
        assert not result["errors"] and not errors


def test_invalid_relation_and_missing_object_do_not_authorize_merge():
    good,bad=parse_relations({"p":{"relation":"distinct","category":"chair","evidence":"separate"}},{"p":{}})
    assert not good and "p" in bad
    raw={"p":{"relation":"same_object","category":"chair","evidence":"same"}}
    assert legacy_pair_rows(raw,{"p":{"target":"a","reference":"b"}},{"a":{"qwen_category":"chair"}})=={}
    assert legacy_pair_rows(raw,{}, {})=={}
