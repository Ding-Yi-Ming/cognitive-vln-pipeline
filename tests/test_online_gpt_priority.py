"""Regression coverage for evidence-linked online semantics and review routing."""
from cognitive_vln.semantic.local_category_agreement import category_agreement
from cognitive_vln.semantic.online_review_reuse import collect_mask_seeds,reusable_verdicts,PROTOCOL
from cognitive_vln.semantic.cross_category_review import reconcile_pair_categories
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD
import base64,zlib,struct

def surface(cells):
    return base64.b64encode(zlib.compress(struct.pack("<"+"q"*len(cells),*cells))).decode()

def test_online_original_name_wins_and_new_measured_views_do_not_require_qwen(monkeypatch):
    from cognitive_vln.semantic import landmark_mapping, landmark_geometry
    poly=[[0,0],[1,0],[1,1],[0,1]]
    ref="f:front"
    state={"evidence_index":{ref:{}},"working_landmarks":{"tmp":{
        "semantic_status":"gpt_assessed","visibility":"clear","detector_category":"base cabinet",
        "proposed_category":"dark base cabinet","image_points":{ref:[.5,.5]},
        "coarse_observations":{ref:{"ref":ref,"point":[.5,.5],"category":"base cabinet","raw_mask_id":"mask"}}}}}
    seeds=collect_mask_seeds(state)
    assert seeds["mask"][0]["semantic_category"]=="dark base cabinet"
    def obs(ref,mask,cells):
        return {"frame":ref,"values":{"raw_mask_id":mask,"polygon":poly,GRAPH_FIELD:surface(cells)}}
    row={"category":"__unlabeled__","position":[0,0,0],
        "attributes":[obs(ref,"mask",list(range(30))),obs("g:front","new",list(range(4,34)))]}
    monkeypatch.setattr("cognitive_vln.semantic.online_review_reuse.observation_domain",lambda _:"simulator")
    monkeypatch.setattr(landmark_geometry,"landmark_shape_risk",lambda *args:None)
    frozen={"instances":{"obj":row},"metadata":{"online_mask_seeds":seeds}}
    proposals={"obj":{"proposed_category":"cabinet","hint_agreement":1}}
    cfg={"require_gpt_core_review":True,"risk_based_gpt_review":True}
    result=reusable_verdicts(frozen,proposals,["obj"],{},cfg)["obj"]
    assert result["category"]=="dark base cabinet" and result["qwen_category"] is None
    assert result["evidence_refs"]==[ref] and result["native_geometry_refs"]==["g:front"]
    assert result["validation_protocol"]==PROTOCOL
    row["attributes"][1]["values"][GRAPH_FIELD]=surface(list(range(100,130)))
    assert not reusable_verdicts(frozen,proposals,["obj"],{},cfg)

def test_no_added_descriptive_aliases():
    assert category_agreement("base cabinet","cabinet") is None
    assert category_agreement("mirror","curtain")=="mismatch"

def test_pair_correction_keeps_raw_verdict_and_does_not_waive_mask_failure():
    from copy import deepcopy
    def verdict(status,proposed):
        return {"status":status,"category":"towel" if status=="confirmed" else None,
                "qwen_category":"towel","proposed_category":proposed,
                "validation_protocol":"independent_category_visual_validation_v3",
                "checks":{"category_correct":status=="confirmed","mask_correct":True,"instance_consistent":True},
                "issues":[] if status=="confirmed" else ["wrong_label"],"evidence_refs":["f:front"],"suspect_refs":[]}
    local={"a":verdict("confirmed","towel"),"b":verdict("uncertain","bag")}
    raw={"pairs":{"p":{"target":"a","reference":"b","target_voxels":100,"shared_voxels":95,
                        "same_category":False}},
         "coverage":{"p":{"complete_target_evidence":True,"paired_high_resolution":False}},
         "verdicts":{"p":{"relation":"same_object","target_category":"towel","reference_category":"towel",
                            "target_category_correct":True,"reference_category_correct":False}}}
    old=deepcopy(raw)
    local["b"]["qwen_category"]="bag"
    effective,corrected=reconcile_pair_categories(local,raw)
    assert raw==old and "b" in corrected and local["b"]["category"]=="towel"
    assert effective["verdicts"]["p"]["reference_category_correct"] is True
    local["b"]=verdict("uncertain","bag")
    local["b"]["checks"]["mask_correct"]=False
    assert not reconcile_pair_categories(local,raw)[1]


def test_qwen_same_object_is_not_vetoed_by_low_surface_overlap():
    from cognitive_vln.semantic.cross_category_review import confirmed_visual_pair_merges
    rows={e:{"attributes":[]} for e in ("a","b")}
    local={e:{"status":"confirmed","category":"chair"} for e in rows}
    p={"target":"a","reference":"b","target_voxels":100,"reference_voxels":200,
       "shared_voxels":30,"target_surface_fraction":.3,"reference_surface_fraction":.15}
    v={"relation":"same_object","target_category":"chair","reference_category":"chair",
       "target_category_correct":True,"reference_category_correct":True}
    review={"pairs":{"p":p},"verdicts":{"p":v},"coverage":{"p":{"complete_target_evidence":True}}}
    result,merges=confirmed_visual_pair_merges(rows,local,review,{"a":[],"b":[]})
    assert result["a"]["duplicate_of"]=="b" and result["b"]["category"]=="chair"
    assert merges["a"]["visual_identity_review"] and merges["a"]["observation_keys"]==[]
    assert local["a"]["status"]=="confirmed"
    review["coverage"]["p"]["complete_target_evidence"]=False
    assert not confirmed_visual_pair_merges(rows,local,review,{"a":[],"b":[]})[1]
