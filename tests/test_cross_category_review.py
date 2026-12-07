"""Cross-category conflicts require visual evidence; never merge or edit masks."""
import json
import unittest
from copy import deepcopy
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from cognitive_vln.v3.instance_labeler import freeze_instances, load_frozen, apply_labels
from cognitive_vln.v3.landmark_mapping import annotate_landmarks, proposed_label_evidence, VALIDATION_PROMPT
from cognitive_vln.v3.cross_category_review import find_conflicts, PROMPT, pair_request, apply_pair_verdicts, validate_pair_verdicts, review_pairs
from cognitive_vln.v3.instance_labeler import settings
from test_landmark_mapping import row, checks


def make(eid, category, points, polygon, ref="shared:front"):
    r=row(eid,category)
    r["views"]=[ref]
    r["attributes"][0]["frame"]=ref
    r["attributes"][0]["values"].update({GRAPH_FIELD:encode_surface(points,GRAPH_VOXEL_M),
                                              "polygon":polygon})
    return r


class CrossCategoryTests(unittest.TestCase):
    def test_visual_component_suppressed_but_touching_cushion_kept_and_no_merge(self):
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(24) for y in range(24)])
        rows={
            "screen_fragment":make("screen_fragment","pillow",pts[:24],[[.1,.1],[.2,.1],[.2,.4],[.1,.4]]),
            "tv":make("tv","television",pts,[[.08,.08],[.9,.08],[.9,.9],[.08,.9]]),
            "cushion":make("cushion","pillow",(pts+3.)[:48],[[.1,.1],[.2,.1],[.2,.4],[.1,.4]],"sofa:front"),
            "sofa":make("sofa","sofa",pts+3.,[[.08,.08],[.9,.08],[.9,.9],[.08,.9]],"sofa:front"),
            "nearby":make("nearby","chair",pts+[1.,0.,0.],[[.91,.1],[.99,.1],[.99,.8],[.91,.8]]),
        }
        original=deepcopy(rows)
        with TemporaryDirectory() as tmp:
            root=Path(tmp);photo=root/"photo.jpg";Image.new("RGB",(128,128),"white").save(photo)
            cfg={"instance_labeling":{"strategy":"landmark","require_gpt_core_review":False,
                                       "landmark_gpt_review":False,"batch_size":4}}
            path=freeze_instances(rows,lambda _:photo,root,cfg,identity={},metadata={})
            frozen=load_frozen(path)
            proposals={k:proposed_label_evidence(v) for k,v in rows.items()}
            pairs=find_conflicts(frozen,proposals,list(rows))
            self.assertEqual({p["target"] for p in pairs.values()},{"screen_fragment","cushion"})
            class Local:
                def __init__(self,*a,**kw):self.meta={}
                def __enter__(self):return self
                def __exit__(self,*a):pass
                def call(self,request):
                    if request["prompt"].startswith(VALIDATION_PROMPT):
                        context=json.loads(request["prompt"][len(VALIDATION_PROMPT)+1:])
                        answer={"objects":{eid:checks() for eid in context}}
                    else:
                        assert request["prompt"].startswith(PROMPT)
                        context=json.loads(request["prompt"][len(PROMPT)+1:])
                        answer={}
                        for pid,p in context.items():
                            assert p["target"]["view_pairs"][0][0]==p["reference"]["view_pairs"][0][0]
                            for side in ("target","reference"):
                                assert all(1<=n<=len(request["images"]) for _,*ns in p[side]["view_pairs"] for n in ns)
                            is_fragment=p["target_id"]=="screen_fragment"
                            answer[pid]={"relation":"component" if is_fragment else "distinct",
                                "target_category_correct":not is_fragment,"reference_category_correct":True,
                                "evidence":"flat screen within TV" if is_fragment else "loose cushion on sofa"}
                    return {"text":json.dumps(answer),"input_tokens":10,"output_tokens":10}
            audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local)
            self.assertEqual(audit["cross_category_review"]["suppressed_components"],{"screen_fragment":"tv"})
            self.assertEqual(audit["primary_local_verdicts"]["screen_fragment"]["status"],"confirmed")
            self.assertEqual(audit["objects"]["screen_fragment"]["status"],"rejected")
            self.assertEqual(audit["objects"]["screen_fragment"]["component_of"],"tv")
            self.assertNotIn("screen_fragment",audit["gpt_required_ids"])
            self.assertNotIn("screen_fragment",audit["unresolved"])
            self.assertEqual(audit["objects"]["cushion"]["status"],"confirmed")
            self.assertEqual(set(apply_labels(frozen,audit)),{"tv","cushion","sofa","nearby"})
            self.assertEqual(frozen["instances"],original)
            self.assertEqual(audit["observation_repairs"],{})
            self.assertEqual(audit["cross_category_review"]["performance"]["calls"],1)

    def test_unresolved_pair_gpt_sees_evidence_not_qwen_verdict(self):
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(24) for y in range(24)])
        rows={"fragment":make("fragment","pillow",pts[:24],[[.1,.1],[.2,.1],[.2,.4],[.1,.4]]),
              "tv":make("tv","television",pts,[[.08,.08],[.9,.08],[.9,.9],[.08,.9]])}
        with TemporaryDirectory() as tmp:
            root=Path(tmp);photo=root/"photo.jpg";Image.new("RGB",(128,128),"white").save(photo)
            cfg={"instance_labeling":{"strategy":"landmark","require_gpt_core_review":False,
                                     "landmark_gpt_review":True,"batch_size":4}}
            path=freeze_instances(rows,lambda _:photo,root,cfg,identity={},metadata={})
            class Local:
                def __init__(self,*a,**kw):self.meta={}
                def __enter__(self):return self
                def __exit__(self,*a):pass
                def call(self,req):
                    if req["prompt"].startswith(VALIDATION_PROMPT):
                        ctx=json.loads(req["prompt"][len(VALIDATION_PROMPT)+1:])
                        result={eid:checks() for eid in ctx}
                    else:
                        ctx=json.loads(req["prompt"][len(PROMPT)+1:])
                        result={pid:{"relation":"uncertain","target_category_correct":None,
                                     "reference_category_correct":True,"evidence":"unclear"} for pid in ctx}
                    return {"text":json.dumps(result)}
            class Teacher:
                def __init__(self,*a,**kw): self.calls=0;self.cache_hits=0
                def json_request(self,prompt,ctx,images):
                    self.calls+=1
                    assert set(ctx["entities"])=={"fragment"}
                    info=ctx["entities"]["fragment"]
                    assert not {"qwen_suspect_refs","local_checks","review_reasons","proposed_category"}&set(info)
                    pair=info["identity_conflicts"][0]
                    assert pair["reference_id"]=="tv"
                    assert not {"local_relation","reference_category"}&set(pair)
                    assert pair["surface_fractions"][0]==1
                    assert all(1<=i["image"]<=len(images) for i in pair["reference_image_layout"])
                    ref=info["allowed_refs"][0]
                    return {"objects":{"fragment":{"status":"rejected","category":None,
                        "object_type":"component","alternative_categories":[],"evidence_refs":[ref],
                        "visual_cues":{ref:"screen fragment"},"issues":[],"remove_refs":{}}}}
                def accept_review(self,*a):pass
                def reject_review(self,*a):pass
            audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local,teacher_factory=Teacher)
            self.assertEqual(audit["gpt_reviewed_count"],1,audit)
            self.assertIn("cross_category_identity_unresolved",audit["gpt_required_reasons"]["fragment"])
            self.assertEqual(audit["objects"]["fragment"]["status"],"rejected")
            self.assertEqual(audit["cross_category_review"]["verdicts"]["p00001"]["relation"],"uncertain")

    def test_incomplete_evidence_or_invalid_parent_never_suppresses(self):
        l={"small":{"status":"confirmed","category":"pillow"},"large":{"status":"confirmed","category":"television"}}
        p={"target":"small","reference":"large","target_voxels":12}
        v={"relation":"component","target_category_correct":False,"reference_category_correct":True,"evidence":"screen"}
        review={"pairs":{"p":p},"verdicts":{"p":v},"coverage":{"p":{"complete_target_evidence":False,"paired_high_resolution":True}}}
        effective,suppressed=apply_pair_verdicts(l,review)
        self.assertEqual(suppressed,{})
        self.assertEqual(effective["small"]["status"],"uncertain")
        review["coverage"]["p"]["complete_target_evidence"]=True
        l["large"]["status"]="uncertain"
        effective,suppressed=apply_pair_verdicts(l,review)
        self.assertEqual(suppressed,{})
        self.assertEqual(effective["small"]["status"],"uncertain")
        l["large"]["status"]="confirmed"
        review["verdicts"]["p"]={**v,"relation":"same_object"}
        effective,suppressed=apply_pair_verdicts(l,review)
        self.assertEqual(suppressed,{})
        self.assertEqual(effective["small"]["issues"],["duplicate"])
        self.assertEqual(l["small"]["status"],"confirmed")

    def test_same_category_duplicate_requires_exact_support_and_paired_proof(self):
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(24) for y in range(24)])
        poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
        rows={"small":make("small","sofa",pts[:400],poly),
              "large":make("large","sofa",pts,poly),
              "adjacent":make("adjacent","sofa",pts+[1.,0.,0.],poly)}
        frozen={"instances":rows,"evidence":{k:{"views":r["views"],"view_images":{r["views"][0]:{}}}
                    for k,r in rows.items()}}
        proposals={k:proposed_label_evidence(v) for k,v in rows.items()}
        pairs=find_conflicts(frozen,proposals,list(rows))
        self.assertEqual(len(pairs),1)
        pid,pair=next(iter(pairs.items()))
        self.assertTrue(pair["same_category"])
        self.assertEqual((pair["target"],pair["reference"]),("small","large"))
        local={k:{"status":"confirmed","category":"sofa"} for k in rows}
        verdict={"relation":"same_object","target_category_correct":True,
                 "reference_category_correct":True,"evidence":"same visible sofa"}
        review={"pairs":pairs,"verdicts":{pid:verdict},
                "coverage":{pid:{"complete_target_evidence":True,"paired_high_resolution":True}}}
        effective,suppressed=apply_pair_verdicts(local,review)
        self.assertEqual(suppressed,{"small":"large"})
        self.assertEqual(effective["small"]["duplicate_of"],"large")
        self.assertEqual(local["small"]["status"],"confirmed")
        # Even a single non-contained surface forbids automatic suppression.
        pair["shared_voxels"]-=1
        effective,suppressed=apply_pair_verdicts(local,review)
        self.assertFalse(suppressed)
        self.assertEqual(effective["small"]["status"],"uncertain")
        # Visual proof of distinct adjacent objects always wins over overlap.
        verdict["relation"]="distinct"
        effective,suppressed=apply_pair_verdicts(local,review)
        self.assertFalse(suppressed)
        self.assertEqual(effective["small"]["status"],"confirmed")

    def test_schema_rejects_invented_categories_and_missing_verdicts(self):
        record={"relation":"distinct","target_category_correct":True,"reference_category_correct":True,"evidence":"separate item"}
        valid,errors=validate_pair_verdicts({"pairs":{"a":record,"b":{**record,"category":"chair"},"invented":record}},{"a","b","c"})
        self.assertEqual(set(valid),{"a"})
        self.assertEqual(set(errors),{"b","c","_unexpected_pairs"})

    def test_direct_pair_map_retains_good_rows_and_flags_unknown_ids(self):
        record={"relation":"distinct","target_category_correct":True,
                "reference_category_correct":True,"evidence":"separate item"}
        valid,errors=validate_pair_verdicts({"p1":record,"p2":{**record,"relation":"maybe"},"invented":record},
                                           {"p1","p2","p3"})
        self.assertEqual(set(valid),{"p1"})
        self.assertEqual(set(errors),{"p2","p3","_unexpected_pairs"})
        with self.assertRaises(ValueError):
            validate_pair_verdicts({"pairs":{"p1":record},"p1":record},{"p1"})

    def test_invalid_batch_retries_only_missing_pair(self):
        from collections import Counter
        pairs={"p1":{"target":"a"},"p2":{"target":"b"}}
        local={k:{"status":"confirmed"} for k in ("a","b")}
        record={"relation":"distinct","target_category_correct":True,
                "reference_category_correct":True,"evidence":"separate objects"}
        seen=[]
        def pair_request_fake(frozen,path,remaining,cfg,proposals):
            seen.append(set(remaining))
            return [],remaining,{}
        def call_fake(worker,request,cache,stats):
            if len(seen)==1:
                return {"text":json.dumps({"p1":record})}
            return {"text":json.dumps({"pairs":{"p2":record}})}
        with patch("cognitive_vln.v3.cross_category_review.pair_request",side_effect=pair_request_fake), \
             patch("cognitive_vln.v3.landmark_mapping.cached_call",side_effect=call_fake):
            result=review_pairs(None,None,None,pairs,{"batch_size":4,"landmark_audit_max_new_tokens":576},
                                {},local,None,Counter())
        self.assertEqual(seen,[{"p1","p2"},{"p2"}])
        self.assertEqual(set(result["verdicts"]),{"p1","p2"})
        self.assertFalse(result["errors"])

    def test_failed_qwen_categories_keep_conflicts_and_gpt_relabels_cannot_publish_duplicate_tv(self):
        """Replay the two real TV pair surface counts, with no shared camera."""
        from cognitive_vln.v3.cross_category_review import FINAL_IDENTITY_PROMPT
        from test_landmark_mapping import verdict
        poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(50) for y in range(40)])
        # Log p00026: 518/518 vs 518/1900, p00039: 1162/1165 vs 1162/1893.
        # Different camera refs are intentional; these were filtered by local
        # review_pairs because Qwen failed the candidate category check.
        rows={
            "tv_one":make("tv_one","television",pts[:1900],poly,"tv1:front"),
            "sofa_fragment":make("sofa_fragment","sofa",pts[:518],poly,"fragment1:front"),
            "tv_two":make("tv_two","television",pts[:1893]+[4,0,0],poly,"tv2:front"),
            "painting_fragment":make("painting_fragment","picture",
                np.vstack([pts[:1162],pts[1900:1903]])+[4,0,0],poly,"fragment2:front"),
            "reverse_screen":make("reverse_screen","television",pts[:1800]+[4,0,.15],poly,"reverse:front"),
        }
        old={"tv_one","tv_two","reverse_screen"}
        fragments={"sofa_fragment","painting_fragment"}
        with TemporaryDirectory() as tmp:
            root=Path(tmp);photo=root/"photo.jpg";Image.new("RGB",(128,128),"white").save(photo)
            cfg={"instance_labeling":{"strategy":"landmark","require_gpt_core_review":False,
                                     "landmark_gpt_review":True,"batch_size":4}}
            path=freeze_instances(rows,lambda _:photo,root,cfg,identity={},metadata={})
            class Local:
                def __init__(self,*a,**kw):self.meta={}
                def __enter__(self):return self
                def __exit__(self,*a):pass
                def call(self,req):
                    assert req["prompt"].startswith(VALIDATION_PROMPT), "failed targets are not Qwen pair approvals"
                    ctx=json.loads(req["prompt"][len(VALIDATION_PROMPT)+1:])
                    return {"text":json.dumps({eid:checks(category=eid not in fragments) for eid in ctx})}
            class Teacher:
                seen=[]
                def __init__(self,*a,**kw):self.calls=0;self.cache_hits=0
                def json_request(self,prompt,ctx,images):
                    self.calls+=1
                    self.seen.append(ctx["phase"])
                    if ctx["phase"]=="landmark_final_review":
                        assert set(ctx["entities"])==fragments
                        out={}
                        for eid,info in ctx["entities"].items():
                            conflict=info["identity_conflicts"][0]
                            assert conflict["reference_id"] == ("tv_one" if eid=="sofa_fragment" else "tv_two")
                            assert conflict["surface_fractions"][0]>=.997
                            assert conflict["reference_extent"]
                            assert "reference_category" not in conflict
                            assert all(1<=i["image"]<=len(images) for i in conflict["reference_image_layout"])
                            out[eid]={**verdict([info["primary_refs"][0]],"television"),"remove_refs":{},
                                      "object_type":"partial_object"}
                        return {"objects":out}
                    assert prompt==FINAL_IDENTITY_PROMPT
                    assert ctx["phase"]=="landmark_final_identity_review"
                    assert len(ctx["pairs"])==2
                    for p in ctx["pairs"].values():
                        assert p["target"]["proposed_category"]==p["reference"]["proposed_category"]=="television"
                        assert p["shared_view_ref"] is None
                    return {pid:{"relation":"same_object","target_category_correct":True,
                                 "reference_category_correct":True,"evidence":"same marked screen"}
                            for pid in ctx["pairs"]}
                def accept_review(self,*a):pass
                def reject_review(self,*a):pass
            audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local,teacher_factory=Teacher)
            self.assertEqual(audit["cross_category_review"]["pairs"],{})
            geometrical=audit["cross_category_review"]["geometric_candidates"]
            self.assertEqual({(p["shared_voxels"],p["target_voxels"],p["reference_voxels"])
                              for p in geometrical.values()},{(518,518,1900),(1162,1165,1893)})
            self.assertEqual(audit["gpt_reviewed_count"],2)
            self.assertEqual(audit["gpt_calls"],2)
            self.assertEqual(audit["post_gpt_identity_review"]["suppressed_duplicates"],
                             {"sofa_fragment":"tv_one","painting_fragment":"tv_two"})
            self.assertEqual(set(apply_labels(load_frozen(path),audit)),old)
            self.assertEqual(audit["gpt_verdicts"]["sofa_fragment"]["status"],"confirmed")
            for eid in fragments:
                self.assertEqual(audit["objects"][eid]["status"],"rejected")
                self.assertNotIn(eid,audit["unresolved"])
            self.assertEqual(Teacher.seen,["landmark_final_review","landmark_final_identity_review"])

    def test_final_identity_holds_missing_or_uncertain_and_keeps_distinct(self):
        from cognitive_vln.v3.cross_category_review import apply_final_identity
        result={k:{"status":"confirmed","category":"television","issues":[],"requires_external_review":False}
                for k in ("new","old")}
        pair={"target":"new","reference":"old","same_category":True,"target_voxels":518,
              "target_surface_fraction":1.0}
        coverage={"complete_target_evidence":True,"reference_outline":True,"paired_high_resolution":False}
        base={"pairs":{"p":pair},"verdicts":{},"coverage":{"p":coverage}}
        for relation in (None,"uncertain","distinct","same_object"):
            v={"relation":relation,"target_category_correct":True,"reference_category_correct":True,"evidence":"visible"}
            review={**base,"verdicts":{"p":v} if relation is not None else {}}
            effective,suppressed,held=apply_final_identity(result,review,{"new"})
            self.assertEqual(effective["old"]["status"],"confirmed")
            if relation=="distinct":
                self.assertEqual(effective["new"]["status"],"confirmed")
                self.assertFalse(held)
            elif relation=="same_object":
                self.assertEqual(suppressed,{"new":"old"})
                self.assertEqual(effective["new"]["status"],"rejected")
            else:
                self.assertEqual(effective["new"]["status"],"uncertain")
                self.assertTrue(effective["new"]["requires_external_review"])
                self.assertEqual(held,{"new":["p"]})
            self.assertEqual(result["new"]["status"],"confirmed")
        # Insufficient pair evidence is not a positive distinct/same-object verdict.
        review={**base,"coverage":{"p":{**coverage,"reference_outline":False}},"verdicts":{"p":v}}
        effective,suppressed,held=apply_final_identity(result,review,{"new"})
        self.assertFalse(suppressed)
        self.assertTrue(held)
        # When the previously accepted candidate is smaller, ambiguity must
        # hold the new larger candidate, not discard the existing landmark.
        reverse={**base,"pairs":{"p":{**pair,"target":"old","reference":"new"}}}
        effective,_,held=apply_final_identity(result,reverse,{"new"})
        self.assertEqual(effective["old"]["status"],"confirmed")
        self.assertEqual(held,{"new":["p"]})

    def test_final_identity_rechecks_asymmetric_same_label_even_if_initial_pair_absent(self):
        from cognitive_vln.v3.cross_category_review import final_identity_candidates
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(24) for y in range(24)])
        poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
        rows={"new":make("new","television",pts[:160],poly,"new:front"),
              "old":make("old","television",pts,poly,"old:front")}
        frozen={"instances":rows,"evidence":{k:{"views":r["views"],"view_images":{r["views"][0]:{}}}
                    for k,r in rows.items()}}
        proposals={k:proposed_label_evidence(v) for k,v in rows.items()}
        self.assertEqual(find_conflicts(frozen,proposals,list(rows)),{})
        result={k:{"status":"confirmed","category":"television","requires_external_review":False} for k in rows}
        _,_,pairs=final_identity_candidates(frozen,result,{},{"new"})
        self.assertEqual(len(pairs),1)
        self.assertEqual(next(iter(pairs.values()))["target_surface_fraction"],1.)
