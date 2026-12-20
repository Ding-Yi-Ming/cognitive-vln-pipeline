"""Cross-category review and conservative measured duplicate consolidation."""
import json
import unittest
from copy import deepcopy
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from cognitive_vln.semantic.instance_labeler import freeze_instances, load_frozen, apply_labels
from cognitive_vln.semantic.landmark_mapping import annotate_landmarks, proposed_label_evidence, VALIDATION_PROMPT
from cognitive_vln.semantic.cross_category_review import find_conflicts, PROMPT, pair_request, apply_pair_verdicts, validate_pair_verdicts, review_pairs
from cognitive_vln.semantic.instance_labeler import settings
from test_landmark_mapping import row, checks


def make(eid, category, points, polygon, ref="shared:front"):
    r=row(eid,category)
    r["views"]=[ref]
    r["attributes"][0]["frame"]=ref
    r["attributes"][0]["values"].update({GRAPH_FIELD:encode_surface(points,GRAPH_VOXEL_M),
                                              "polygon":polygon})
    return r


def seat_surface(width=24, samples=24):
    # Seat and backrest form an L. Keep each sample distinct for exact overlap counts.
    mid = samples // 2
    return np.array([[x, max(0, i-mid), max(0, mid-i)]
                     for x in range(width) for i in range(samples)]) * GRAPH_VOXEL_M + .01


class CrossCategoryTests(unittest.TestCase):
    def test_visual_component_and_contained_cushion_use_different_relations(self):
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(24) for y in range(24)])
        seat=seat_surface()
        rows={
            "screen_fragment":make("screen_fragment","pillow",pts[:24],[[.1,.1],[.2,.1],[.2,.4],[.1,.4]]),
            "tv":make("tv","television",pts,[[.08,.08],[.9,.08],[.9,.9],[.08,.9]]),
            "cushion":make("cushion","pillow",(seat+3.)[:48],[[.1,.1],[.2,.1],[.2,.4],[.1,.4]],"sofa:front"),
            "sofa":make("sofa","sofa",seat+3.,[[.08,.08],[.9,.08],[.9,.9],[.08,.9]],"sofa:front"),
            "nearby":make("nearby","chair",seat+[1.,0.,0.],[[.91,.1],[.99,.1],[.99,.8],[.91,.8]]),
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
                        answer={"objects":{eid:checks(rows[eid]["attributes"][0]["values"]["proposal_hint"]) for eid in context}}
                    else:
                        assert request["prompt"].startswith(PROMPT)
                        context=json.loads(request["prompt"][len(PROMPT)+1:])
                        answer={}
                        for pid,p in context.items():
                            assert p["target"]["view_pairs"][0][0]==p["reference"]["view_pairs"][0][0]
                            for side in ("target","reference"):
                                assert "proposed_category" not in p[side]
                                assert all(1<=n<=len(request["images"]) for _,*ns in p[side]["view_pairs"] for n in ns)
                            is_fragment=p["target_id"]=="screen_fragment"
                            answer[pid]={"relation":"component" if is_fragment else "distinct",
                                "target_category":None if is_fragment else "pillow","reference_category":"television" if is_fragment else "sofa",
                                "evidence":"flat screen within TV" if is_fragment else "loose cushion on sofa"}
                    return {"text":json.dumps(answer),"input_tokens":10,"output_tokens":10}
            audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local)
            self.assertEqual(audit["cross_category_review"]["suppressed_components"],{})
            self.assertEqual(audit["primary_local_verdicts"]["screen_fragment"]["status"],"confirmed")
            self.assertEqual(audit["objects"]["screen_fragment"]["status"],"uncertain")
            self.assertTrue(audit["objects"]["screen_fragment"]["requires_external_review"])
            self.assertIn("screen_fragment",audit["gpt_required_ids"])
            self.assertIn("screen_fragment",audit["unresolved"])
            self.assertNotIn("tv",audit["gpt_required_ids"])
            self.assertEqual(audit["objects"]["cushion"]["subordinate_of"],"sofa")
            self.assertNotIn("duplicate_of",audit["objects"]["cushion"])
            final=apply_labels(frozen,audit)
            self.assertEqual(set(final),{"tv","sofa","nearby"})
            self.assertEqual(final["sofa"]["subordinate_details"][0]["id"],"cushion")
            self.assertEqual(final["sofa"]["attributes"][0]["values"][GRAPH_FIELD],
                             rows["sofa"]["attributes"][0]["values"][GRAPH_FIELD])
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
                        result={eid:checks(rows[eid]["attributes"][0]["values"]["proposal_hint"]) for eid in ctx}
                    else:
                        ctx=json.loads(req["prompt"][len(PROMPT)+1:])
                        result={pid:{"relation":"uncertain","target_category":None,
                                     "reference_category":"television","evidence":"unclear"} for pid in ctx}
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
        record={"relation":"distinct","target_category":"chair","reference_category":"chair","evidence":"separate item"}
        valid,errors=validate_pair_verdicts({"pairs":{"a":record,"b":{**record,"category":"chair"},"invented":record}},{pid:{"target":"a","reference":"b"} for pid in ("a","b","c")},
            {k:{"proposed_category":"chair"} for k in ("a","b")})
        self.assertEqual(set(valid),{"a"})
        self.assertEqual(set(errors),{"b","c","_unexpected_pairs"})

    def test_direct_pair_map_retains_good_rows_and_flags_unknown_ids(self):
        record={"relation":"distinct","target_category":"chair",
                "reference_category":"chair","evidence":"separate item"}
        valid,errors=validate_pair_verdicts({"p1":record,"p2":{**record,"relation":"maybe"},"invented":record},
                                           {pid:{"target":"a","reference":"b"} for pid in ("p1","p2","p3")},
            {k:{"proposed_category":"chair"} for k in ("a","b")})
        self.assertEqual(set(valid),{"p1"})
        self.assertEqual(set(errors),{"p2","p3","_unexpected_pairs"})
        with self.assertRaises(ValueError):
            validate_pair_verdicts({"pairs":{"p1":record},"p1":record},{"p1":{"target":"a","reference":"b"}}, {k:{"proposed_category":"chair"} for k in ("a","b")})

    def test_blind_pair_disagreement_routes_even_when_sam_labels_match(self):
        from cognitive_vln.semantic.cross_category_review import unresolved_category_conflicts
        pair={"target":"a","reference":"b","same_category":True}
        proposals={k:{"proposed_category":"chair"} for k in ("a","b")}
        records,errors=validate_pair_verdicts({"p1":{"relation":"distinct",
            "target_category":"armchair","reference_category":"stool","evidence":"separate seating"}},
            {"p1":pair},proposals)
        self.assertFalse(errors)
        self.assertTrue(records["p1"]["target_category_correct"])
        self.assertFalse(records["p1"]["reference_category_correct"])
        self.assertEqual(set(unresolved_category_conflicts({"pairs":{"p1":pair},"verdicts":records},
                         {"a","b"},{})),{"a","b"})

    def test_same_sam_label_cannot_hide_conflicting_independent_subtypes(self):
        from cognitive_vln.semantic.cross_category_review import unresolved_category_conflicts
        pair={"target":"a","reference":"b","same_category":True,
              "target_voxels":30,"shared_voxels":30}
        proposals={k:{"proposed_category":"chair"} for k in ("a","b")}
        local={"a":{"status":"confirmed","category":"armchair","qwen_category":"armchair"},
               "b":{"status":"confirmed","category":"rocking chair","qwen_category":"rocking chair"}}
        verdicts,errors=validate_pair_verdicts({"p":{"relation":"same_object",
            "target_category":"armchair","reference_category":"rocking chair","evidence":"same outline"}},
            {"p":pair},proposals,local)
        self.assertFalse(errors)
        self.assertTrue(verdicts["p"]["target_category_correct"])
        self.assertTrue(verdicts["p"]["reference_category_correct"])
        review={"pairs":{"p":pair},"verdicts":verdicts,
                "coverage":{"p":{"complete_target_evidence":True,"paired_high_resolution":True}}}
        _,suppressed=apply_pair_verdicts(local,review)
        self.assertFalse(suppressed)
        self.assertEqual(set(unresolved_category_conflicts(review,local,{})),set(local))

    def test_invalid_batch_retries_only_missing_pair(self):
        from collections import Counter
        pairs={"p1":{"target":"a","reference":"b"},"p2":{"target":"b","reference":"a"}}
        local={k:{"status":"confirmed"} for k in ("a","b")}
        record={"relation":"distinct","target_category":"chair",
                "reference_category":"chair","evidence":"separate objects"}
        seen=[]
        def pair_request_fake(frozen,path,remaining,cfg,proposals, *, compact_local=False):
            self.assertTrue(compact_local)
            seen.append(set(remaining))
            return [],remaining,{}
        def call_fake(worker,request,cache,stats):
            if len(seen)==1:
                return {"text":json.dumps({"p1":record})}
            return {"text":json.dumps({"pairs":{"p2":record}})}
        with patch("cognitive_vln.semantic.cross_category_review.pair_request",side_effect=pair_request_fake), \
             patch("cognitive_vln.semantic.landmark_mapping.cached_call",side_effect=call_fake):
            result=review_pairs(None,None,None,pairs,{"batch_size":4,"landmark_audit_max_new_tokens":576},
                                {k:{"proposed_category":"chair"} for k in ("a","b")},local,None,Counter())
        self.assertEqual(seen,[{"p1","p2"},{"p2"}])
        self.assertEqual(set(result["verdicts"]),{"p1","p2"})
        self.assertFalse(result["errors"])

    def test_failed_qwen_categories_review_real_tv_counts_before_merging(self):
        """Replay the two real TV pair surface counts, with no shared camera."""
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
                    return {"text":json.dumps({eid:checks("television",mask=eid!="sofa_fragment") for eid in ctx})}
            from test_landmark_mapping import verdict
            class Teacher:
                def __init__(self,*a,**kw):self.calls=0;self.cache_hits=0
                def json_request(self,prompt,ctx,images):
                    self.calls+=1
                    assert set(ctx["entities"])==fragments
                    assert ctx["phase"]=="landmark_final_review"
                    # Reject the contaminated sofa mask; explicitly confirm the
                    # clean second candidate as another observation of a TV.
                    result={}
                    for eid,info in ctx["entities"].items():
                        if eid=="sofa_fragment":
                            ref=info["allowed_refs"][0]
                            result[eid]={"status":"rejected","category":None,"object_type":"component",
                                "alternative_categories":[],"evidence_refs":[ref],
                                "visual_cues":{ref:"screen fragment"},"issues":[],"remove_refs":{}}
                        else:
                            result[eid]={**verdict(info["primary_refs"],"television"),
                                         "remove_refs":{},"object_type":"partial_object"}
                    return {"objects":result}
                def accept_review(self,*a):pass
                def reject_review(self,*a):pass
            audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local,teacher_factory=Teacher)
            self.assertEqual(audit["cross_category_review"]["pairs"],{})
            geometrical=audit["cross_category_review"]["geometric_candidates"]
            self.assertEqual({(p["shared_voxels"],p["target_voxels"],p["reference_voxels"])
                              for p in geometrical.values()},{(518,518,1900),(1162,1165,1893)})
            self.assertEqual(set(audit["gpt_required_ids"]),fragments)
            self.assertEqual(audit["gpt_reviewed_count"],2)
            self.assertEqual(audit["gpt_calls"],1)
            self.assertEqual(audit["post_gpt_identity_review"]["gpt_calls"],0)
            self.assertEqual(audit["pre_gpt_identity_review"]["suppressed_duplicates"],{})
            self.assertEqual(audit["post_gpt_identity_review"]["suppressed_duplicates"],
                             {"painting_fragment":"tv_two"})
            frozen=load_frozen(path)
            merged=apply_labels(frozen,audit)
            self.assertEqual(set(merged),old)
            self.assertEqual(len(merged["tv_one"]["attributes"]),1)
            self.assertEqual(len(merged["tv_two"]["attributes"]),2)
            self.assertEqual(len(frozen["instances"]["tv_two"]["attributes"]),1)
            self.assertEqual(set(audit["gpt_verdicts"]),fragments)

    def test_initial_gpt_label_correction_does_not_trigger_second_request(self):
        from test_landmark_mapping import verdict
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(24) for y in range(24)])
        poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
        rows={"fragment":make("fragment","picture",pts[:400],poly,"new:front"),
              "tv":make("tv","television",pts,poly,"old:front")}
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
                    assert req["prompt"].startswith(VALIDATION_PROMPT)
                    ctx=json.loads(req["prompt"][len(VALIDATION_PROMPT)+1:])
                    # Unknown identity consistency needs independent semantic review.
                    return {"text":json.dumps({eid:checks(None if eid=="fragment" else rows[eid]["attributes"][0]["values"]["proposal_hint"],
                                                          instance=None if eid=="fragment" else True)
                                               for eid in ctx})}
            class Teacher:
                seen=[]
                def __init__(self,*a,**kw):self.calls=0;self.cache_hits=0
                def json_request(self,prompt,ctx,images):
                    self.calls+=1
                    self.seen.append(ctx["phase"])
                    assert self.seen==["landmark_final_review"]
                    assert set(ctx["entities"])=={"fragment"}
                    info=ctx["entities"]["fragment"]
                    return {"objects":{"fragment":{**verdict(info["primary_refs"],"television"),
                        "remove_refs":{},"object_type":"partial_object"}}}
                def accept_review(self,*a):pass
                def reject_review(self,*a):pass
            audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local,teacher_factory=Teacher)
            self.assertEqual(audit["gpt_required_ids"],["fragment"])
            self.assertEqual(audit["gpt_calls"],1)
            self.assertEqual(audit["gpt_reviewed_count"],1)
            self.assertEqual(audit["pre_gpt_identity_merge_count"],0)
            self.assertEqual(audit["post_gpt_identity_review"]["suppressed_duplicates"],{"fragment":"tv"})
            self.assertEqual(audit["post_gpt_identity_review"]["gpt_calls"],0)
            self.assertEqual(Teacher.seen,["landmark_final_review"])
            self.assertEqual(set(apply_labels(load_frozen(path),audit)),{"tv"})

    def test_post_gpt_merges_only_strong_geometry_and_retains_core_ambiguity(self):
        from cognitive_vln.semantic.cross_category_review import geometry_identity_merges, hold_unresolved_identity
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(24) for y in range(24)])
        poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
        rows={"new":make("new","television",pts[:400],poly,"new:front"),
              "old":make("old","television",pts,poly,"old:front")}
        result={k:{"status":"confirmed","category":"television","issues":[],"requires_external_review":False}
                for k in rows}
        pair={"target":"new","reference":"old","same_category":True,"target_voxels":400,
              "reference_voxels":576,"shared_voxels":400,"target_surface_fraction":1.,
              "reference_surface_fraction":400/576}
        for n,distinct in ((400,set()),(320,set()),(319,set()),(400,{frozenset(rows)})):
            pairs={"p":{**pair,"shared_voxels":n,"target_surface_fraction":n/400}}
            effective,merges=geometry_identity_merges(rows,result,pairs,set(result),distinct)
            held=hold_unresolved_identity(effective,pairs,{"new"},distinct)
            self.assertEqual(effective["old"]["status"],"confirmed")
            if distinct:
                self.assertFalse(merges)
                self.assertFalse(held)
                self.assertEqual(effective["new"]["status"],"confirmed")
            elif n>=320:
                self.assertEqual(merges["new"]["reference"],"old")
                self.assertEqual(effective["new"]["status"],"rejected")
                self.assertFalse(held)
            else:
                self.assertFalse(merges)
                self.assertFalse(held)
                self.assertEqual(effective["new"]["status"],"confirmed")
            self.assertEqual(result["new"]["status"],"confirmed")
        # A different confirmed category or a reflected mask cannot merge.
        # Multiple eligible carriers no longer veto redundancy suppression.
        pairs={"p":pair}
        effective,merges=geometry_identity_merges(rows,{**result,"new":{**result["new"],"category":"chair"}},pairs,set(result),set())
        self.assertFalse(merges)
        rows["new"]["attributes"][0]["values"]["possible_reflection_hint"]=True
        _,merges=geometry_identity_merges(rows,result,pairs,set(result),set())
        self.assertFalse(merges)
        rows["new"]["attributes"][0]["values"].pop("possible_reflection_hint")
        rows["another"]=deepcopy(rows["old"])
        result["another"]=deepcopy(result["old"])
        pairs["q"]={**pair,"reference":"another"}
        _,merges=geometry_identity_merges(rows,result,pairs,set(result),set())
        self.assertEqual(merges["new"]["reference"],"another")
        from cognitive_vln.semantic.cross_category_review import protect_existing_from_recovery
        recovered=deepcopy(result)
        merges,held=protect_existing_from_recovery(rows,recovered,pairs,{"new"},set())
        self.assertEqual(merges["new"]["reference"],"another")
        self.assertFalse(held)

    def test_relaxed_containment_requires_label_and_keeps_bad_surface_out(self):
        from cognitive_vln.semantic.cross_category_review import geometry_identity_merges, surface_contained
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(40) for y in range(30)])
        poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
        # 95/100 of the fragment but only 95/900 of the carrier: the real
        # chair fragments in the replay have similarly asymmetric support.
        rows={"small":make("small","chair",np.vstack([pts[:95],pts[900:905]]),poly,"small:front"),
              "large":make("large","chair",pts[:900],poly,"large:front")}
        result={k:{"status":"confirmed","category":"chair","issues":[],
                   "requires_external_review":False} for k in rows}
        pair={"target":"small","reference":"large","same_category":True,
              "target_voxels":100,"reference_voxels":900,"shared_voxels":95,
              "target_surface_fraction":.95,"reference_surface_fraction":95/900}
        def merge(p, verdicts=result, distinct=(), primary=None):
            return geometry_identity_merges(rows,verdicts,{"p":p},{"small","large"},
                                            set(distinct),primary=primary)[1]
        merged=merge(pair)
        self.assertEqual(merged["small"]["reference"],"large")
        self.assertEqual(merged["small"]["observation_keys"],[]) # 5% unsupported surface
        # These are strict integer boundaries, not rounded display scores.
        self.assertTrue(surface_contained({**pair,"shared_voxels":80,"reference_voxels":100000}))
        self.assertFalse(surface_contained({**pair,"shared_voxels":79}))
        self.assertTrue(surface_contained({**pair,"reference_voxels":951}))
        self.assertFalse(merge(pair,distinct=[frozenset(rows)]))
        wrong={**result,"small":{**result["small"],"category":"pillow"}}
        self.assertFalse(merge({**pair,"same_category":False},wrong))
        # Before GPT, failed checks cannot be waived even by exact containment.
        failed={**result,"small":{"status":"uncertain","category":None,"issues":["wrong_label"],
                "checks":{"category_correct":False,"instance_consistent":True,"mask_correct":True}}}
        self.assertFalse(merge(pair,failed,primary=failed))
        ordinary={**pair,"same_category":False,"target_voxels":100,
                  "reference_voxels":300,"shared_voxels":90}
        self.assertFalse(merge(ordinary,failed,primary=failed))
        for mask_correct in (False,None):
            bad=deepcopy(failed)
            bad["small"]["checks"]["mask_correct"]=mask_correct
            self.assertFalse(merge(ordinary,bad,primary=bad))
            self.assertFalse(merge({**ordinary,"shared_voxels":100},bad,primary=bad))

    def test_pre_gpt_containment_never_waives_local_check(self):
        from cognitive_vln.semantic.cross_category_review import geometry_identity_merges
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(24) for y in range(24)])
        poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
        rows={"small":make("small","television",pts[:400],poly,"a:front"),
              "large":make("large","television",pts,poly,"b:front")}
        good={"status":"confirmed","category":"television","issues":[],"suspect_refs":[],
              "checks":{"category_correct":True,"mask_correct":True,"instance_consistent":True}}
        pair={"target":"small","reference":"large","same_category":True,
              "target_voxels":400,"reference_voxels":576,"shared_voxels":400,
              "target_surface_fraction":1.,"reference_surface_fraction":400/576}
        def merges(target):
            verdicts={"small":target,"large":good}
            return geometry_identity_merges(rows,verdicts,{"p":pair},set(rows),set(),primary=verdicts)[1]
        self.assertIn("small",merges(good))
        for check in good["checks"]:
            for value in (False,None):
                with self.subTest(check=check,value=value):
                    self.assertEqual(merges({**good,"checks":{**good["checks"],check:value}}),{})
        self.assertEqual(merges({**good,"suspect_refs":["a:front"]}),{})
        self.assertEqual(merges({**good,"status":"uncertain"}),{})

    def test_conflicting_clock_mirror_both_get_initial_gpt_review(self):
        self._check_conflicting_clock_mirror(small=False)

    def test_small_admission_uses_same_conflict_and_gpt_routing(self):
        self._check_conflicting_clock_mirror(small=True)

    def _check_conflicting_clock_mirror(self, small):
        """Replay real overlap 319/407 vs 319/781 and the directional Qwen verdict.

        The Qwen-only clock used to bypass GPT, while the corrected mirror could
        be withheld. Both are now independently reviewed in the original batch.
        """
        from test_landmark_mapping import verdict
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(50) for y in range(40)])
        poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
        rows={"clock":make("clock","clock",pts[:407],poly,"clock:front"),
              "mirror":make("mirror","painting",np.vstack([pts[:319],pts[407:869]]),
                            poly,"mirror:front")}
        if small:
            rows["clock"]["attributes"][0]["values"]["core_small_mask"]=True
            # Even historical metadata must not bypass shared conflict routing.
            rows["clock"]["small_core_recovery"]={"raw_ids":["clock"],"stable_surface_voxels":407}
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
                        result={eid:checks("clock" if eid=="clock" else "mirror",mask=eid=="clock",
                                           instance=eid=="clock") for eid in ctx}
                    else:
                        ctx=json.loads(req["prompt"][len(PROMPT)+1:])
                        result={pid:{"relation":"distinct","target_category":"clock",
                            "reference_category":"mirror",
                            "evidence":"sunburst wall decor vs large canvas painting"} for pid in ctx}
                    return {"text":json.dumps(result)}
            class Teacher:
                seen=[]
                def __init__(self,*a,**kw):self.calls=0;self.cache_hits=0
                def json_request(self,prompt,ctx,images):
                    self.calls+=1
                    self.seen.append(ctx["phase"])
                    assert ctx["phase"]=="landmark_final_review"
                    assert set(ctx["entities"])=={"clock","mirror"}
                    return {"objects":{eid:{**verdict(info["primary_refs"],"mirror"),
                        "remove_refs":{}} for eid,info in ctx["entities"].items()}}
                def accept_review(self,*a):pass
                def reject_review(self,*a):pass
            audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local,teacher_factory=Teacher)
            pair=next(iter(audit["cross_category_review"]["pairs"].values()))
            self.assertEqual((pair["shared_voxels"],pair["target_voxels"],pair["reference_voxels"]),
                             (319,407,781))
            self.assertEqual(set(audit["gpt_required_ids"]),{"clock","mirror"})
            self.assertIn("cross_category_label_conflict",audit["gpt_required_reasons"]["clock"])
            self.assertEqual(audit["gpt_calls"],1)
            self.assertEqual(Teacher.seen,["landmark_final_review"])
            self.assertEqual(audit["post_gpt_identity_review"]["gpt_calls"],0)
            self.assertFalse(audit["post_gpt_identity_review"]["held_unresolved"])
            # Imperfect overlap and a distinct verdict prohibit automatic merge.
            # Both corrected categories are safe; do not sacrifice correct recall.
            exported=apply_labels(load_frozen(path),audit)
            self.assertEqual(set(exported),{"clock","mirror"})
            self.assertEqual({a["category"] for a in audit["objects"].values()},{"mirror"})

    def test_gpt_confirmed_cushion_becomes_subordinate_not_duplicate(self):
        """Replay 1518/1529 vs 1518/2721: high overlap is not physical identity."""
        from test_landmark_mapping import verdict
        pts=seat_surface(80,55)
        poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
        rows={"cushion":make("cushion","cushion",pts[:1529],poly,"chair:front"),
              "chair":make("chair","chair",np.vstack([pts[:1518],pts[1529:2732]]),
                           poly,"chair:front")}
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
                        result={eid:checks(rows[eid]["attributes"][0]["values"]["proposal_hint"]) for eid in ctx}
                    else:
                        ctx=json.loads(req["prompt"][len(PROMPT)+1:])
                        result={pid:{"relation":"component","target_category":"cushion",
                            "reference_category":"chair",
                            "evidence":"blue cushion resting on the grey chaise lounge"} for pid in ctx}
                    return {"text":json.dumps(result)}
            class Teacher:
                seen=[]
                def __init__(self,*a,**kw):self.calls=0;self.cache_hits=0
                def json_request(self,prompt,ctx,images):
                    self.calls+=1
                    self.seen.append(ctx["phase"])
                    assert set(ctx["entities"])=={"cushion"}
                    info=ctx["entities"]["cushion"]
                    return {"objects":{"cushion":{**verdict(info["primary_refs"],"pillow"),
                        "remove_refs":{}}}}
                def accept_review(self,*a):pass
                def reject_review(self,*a):pass
            audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local,teacher_factory=Teacher)
            pair=next(iter(audit["cross_category_review"]["pairs"].values()))
            self.assertEqual((pair["shared_voxels"],pair["target_voxels"],pair["reference_voxels"]),
                             (1518,1529,2721))
            self.assertEqual(audit["gpt_required_ids"],["cushion"])
            self.assertEqual(Teacher.seen,["landmark_final_review"])
            self.assertFalse(audit["post_gpt_identity_review"]["held_unresolved"])
            self.assertFalse(audit["post_gpt_identity_review"]["suppressed_duplicates"])
            final=apply_labels(load_frozen(path),audit)
            self.assertEqual(set(final),{"chair"})
            self.assertEqual(audit["objects"]["cushion"]["subordinate_of"],"chair")
            self.assertEqual(final["chair"]["subordinate_details"][0]["category"],"pillow")
            self.assertEqual(audit["post_gpt_identity_review"]["suppressed_attachments"],{"cushion":"chair"})
            self.assertEqual(audit["gpt_calls"],1)

    def test_final_identity_rechecks_asymmetric_same_label_even_if_initial_pair_absent(self):
        from cognitive_vln.semantic.cross_category_review import final_identity_candidates
        pts=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(24) for y in range(24)])
        poly=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]
        rows={"new":make("new","television",pts[:160],poly,"new:front"),
              "old":make("old","television",pts,poly,"old:front")}
        frozen={"instances":rows,"evidence":{k:{"views":r["views"],"view_images":{r["views"][0]:{}}}
                    for k,r in rows.items()}}
        proposals={k:proposed_label_evidence(v) for k,v in rows.items()}
        # Keep the initial visual-pair request narrow, but include asymmetric
        # containment in the geometry retrieval (including premerge).
        self.assertEqual(find_conflicts(frozen,proposals,list(rows)),{})
        premerge_pairs=find_conflicts(frozen,proposals,list(rows),post_label=True)
        self.assertEqual(len(premerge_pairs),1)
        self.assertEqual(next(iter(premerge_pairs.values()))["target_surface_fraction"],1.)
        result={k:{"status":"confirmed","category":"television","requires_external_review":False} for k in rows}
        _,_,pairs=final_identity_candidates(frozen,result,{},{"new"})
        self.assertEqual(len(pairs),1)
        self.assertEqual(next(iter(pairs.values()))["target_surface_fraction"],1.)

