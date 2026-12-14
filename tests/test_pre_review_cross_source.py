from copy import deepcopy
import numpy as np
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from cognitive_vln.semantic.observation_repair import observation_key
from cognitive_vln.semantic.pre_review_cross_source import (PROTOCOL, plan_cross_source,
    replay_cross_source, prepare_cross_source)

def row(ref, points):
    obs={"frame":ref,"values":{GRAPH_FIELD:encode_surface(np.asarray(points),GRAPH_VOXEL_M),
         "polygon":[[.1,.1],[.8,.1],[.8,.8]],"confidence":.9}}
    return {"position":[0,0,0],"category":"__sam_instance__","views":[ref],"attributes":[obs]}

def rec(row):
    o=row["attributes"][0];ref=o["frame"]
    return {"views":[ref],"view_images":{ref:{"observation_index":0,
        "observation_key":observation_key(o),"images":{role:{"path":role,"sha256":"x"}
            for role in ("context","outlined_crop")}}}}

def scene(n=80):
    base=[[i*.025+.01,.01,.01] for i in range(1000)]
    native=base[:n]+[[i*.025+.01,2.01,.01] for i in range(100-n)]
    rows={"sim":row("f001:front",base),"native":row("f002:original_front",native)}
    proposals={eid:{"proposed_category":"chair"} for eid in rows}
    evidence={eid:rec(r) for eid,r in rows.items()}
    return rows,proposals,evidence

def test_native_eighty_percent_preserves_render_geometry_and_masks():
    rows,labels,evidence=scene()
    before=deepcopy(rows)
    plans=plan_cross_source(rows,labels,evidence)
    assert set(plans)=={"native"}
    assert plans["native"]["reference"]=="sim"
    report={"protocol":PROTOCOL,"merges":plans}
    derived=replay_cross_source({"instances":rows},report)
    assert set(derived["instances"])=={"sim"}
    sim=derived["instances"]["sim"]
    assert sim["attributes"]==before["sim"]["attributes"]
    assert sim["position"]==before["sim"]["position"]
    assert sim["views"]==before["sim"]["views"]
    assert sim==before["sim"]
    assert "supplementary_visual_observations" not in sim
    assert rows==before

def test_low_overlap_wrong_category_and_ambiguous_render_stay_independent():
    assert not plan_cross_source(*scene(79))
    rows,labels,evidence=scene()
    labels["native"]["proposed_category"]="lamp"
    assert not plan_cross_source(rows,labels,evidence)
    rows,labels,evidence=scene()
    rows["sim2"]=deepcopy(rows["sim"])
    labels["sim2"]=deepcopy(labels["sim"]);evidence["sim2"]=deepcopy(evidence["sim"])
    assert not plan_cross_source(rows,labels,evidence)

def test_near_visual_group_accepts_offset_and_compatible_names():
    from cognitive_vln.semantic.near_identity_premerge import plan_near_sources
    rows,labels,evidence=scene(100)
    pts=np.array([[i*.025+.01,.06,.01] for i in range(100)])
    rows["native"]=row("f002:original_front",pts)
    labels["native"]["proposed_category"]="armchair"
    evidence["native"]=rec(rows["native"])
    plans,stats=plan_near_sources(rows,labels,evidence)
    assert set(plans)=={"native"}
    assert plans["native"]["exact_target_surface_fraction"]==0
    assert plans["native"]["target_surface_fraction"]==1
    assert plans["native"]["cross_source"]
    assert stats["cross_source_merges"]==1
    derived=replay_cross_source({"instances":rows},{"protocol":PROTOCOL,"merges":plans})
    assert derived["instances"]["sim"]["attributes"]==rows["sim"]["attributes"]

def test_near_group_protects_native_glass_and_keeps_fragment_evidence():
    from cognitive_vln.semantic.near_identity_premerge import plan_near_sources
    rows,labels,evidence=scene(100)
    rows["native"]["attributes"][0]["values"]["material_hint"]="glass"
    plans,stats=plan_near_sources(rows,labels,evidence)
    assert not plans and stats["protected_native_glass_ids"]==["native"]
    rows,labels,evidence=scene(100)
    rows["native"]=row("f002:front",[[i*.025+.01,.035,.01] for i in range(100)])
    evidence["native"]=rec(rows["native"])
    plans,stats=plan_near_sources(rows,labels,evidence)
    assert set(plans)=={"native"} and not plans["native"]["cross_source"]
    assert stats["within_source_merges"]==1
    assert plans["native"]["observations"][0]["polygon"]==rows["native"]["attributes"][0]["values"]["polygon"]
    derived=replay_cross_source({"instances":rows},{"protocol":PROTOCOL,"merges":plans})
    assert derived["instances"]["sim"]["attributes"]==rows["sim"]["attributes"]
    assert derived["instances"]["sim"]==rows["sim"]
    assert "native" not in derived["instances"]

def test_near_group_does_not_cross_distinct_veto_or_erase_native_glass_table():
    from cognitive_vln.semantic.near_identity_premerge import plan_near_sources
    rows,labels,evidence=scene(100)
    assert not plan_near_sources(rows,labels,evidence,blocked=[["native","sim"]])[0]
    for label in labels.values():
        label["proposed_category"]="table"
    plans,stats=plan_near_sources(rows,labels,evidence)
    assert not plans and "native" in stats["protected_native_glass_ids"]


def test_hard_dedup_manifest_never_links_donor_images(tmp_path,monkeypatch):
    from cognitive_vln.semantic import instance_labeler, landmark_mapping, pre_review_cross_source
    from cognitive_vln.io import write_json, read_json
    rows,labels,evidence=scene(100)
    frozen={"instances":rows,"evidence":evidence,"metadata":{}}
    before=deepcopy(frozen)
    source=tmp_path/"source.json"
    write_json(source,frozen)
    monkeypatch.setattr(instance_labeler,"load_frozen",lambda *a,**kw:frozen)
    monkeypatch.setattr(landmark_mapping,"proposed_label_evidence",
                        lambda r:labels["sim" if r is rows["sim"] else "native"])
    linked=[]
    monkeypatch.setattr(pre_review_cross_source,"_link_evidence",
                        lambda rec,*args:linked.append(rec))
    out,report=prepare_cross_source(source,tmp_path/"review",
        {"mapping":{"render_primary_instances":True}})
    derived=read_json(out)
    assert report["filtered_count"]==1
    assert report["removed_mask_observations"]==1
    assert derived["instances"]=={"sim":rows["sim"]}
    assert derived["evidence"]=={"sim":evidence["sim"]}
    assert linked==[evidence["sim"]]
    assert frozen==before and read_json(source)==before

def test_annotate_does_not_restore_donor_after_carrier_correction(tmp_path,monkeypatch):
    from cognitive_vln.semantic import instance_labeler, landmark_mapping
    from cognitive_vln.semantic import pre_review_geometry, pre_review_cross_source
    from cognitive_vln.io import write_json
    rows,labels,evidence=scene(100)
    plans=plan_cross_source(rows,labels,evidence)
    report={"protocol":PROTOCOL,"merges":plans,"filtered_count":1}
    original=tmp_path/"source.json"
    derived=tmp_path/"dedup.json"
    write_json(original,{"instances":rows})
    write_json(derived,replay_cross_source({"instances":rows},report))
    monkeypatch.setattr(pre_review_geometry,"prepare_review_input",lambda *a,**kw:original)
    prepared=[]
    def prepare(*a,**kw):
        prepared.append(1)
        return derived,report
    monkeypatch.setattr(pre_review_cross_source,"prepare_cross_source",prepare)
    called=[]
    def review(path,*args,**kw):
        called.append(path)
        return {"objects":{"sim":{"status":"confirmed","category":"lamp"}},
                "observation_repairs":{"sim":{}}}
    monkeypatch.setattr(landmark_mapping,"annotate_landmarks",review)
    out=tmp_path/"audit"
    out.mkdir()
    result=instance_labeler.annotate(original,out,
        {"mapping":{"render_primary_instances":True},
         "instance_labeling":{"strategy":"landmark","native_incremental_supplement":False}})
    assert prepared==[1] and called==[derived]
    assert result["pre_review_cross_source"]==report
    assert set(result["objects"])=={"sim"}
    assert "pre_review_cross_source_attempts" not in result


def test_near_premerge_same_frame_overlapping_outlines_not_distinct():
    from cognitive_vln.semantic.mask_identity import same_frame_conflict, all_masks_covered
    a={"attributes":[{"frame":"f001:front","values":{"polygon":[[.1,.1],[.8,.1],[.8,.8]]}}]}
    b={"attributes":[{"frame":"f001:front","values":{"polygon":[[.11,.1],[.8,.1],[.8,.8]]}}]}
    assert not same_frame_conflict(a,b)
    assert all_masks_covered(a,b)
    b["attributes"][0]["values"]["polygon"]=[[.01,.9],[.1,.9],[.1,.99]]
    assert same_frame_conflict(a,b)
    assert not all_masks_covered(a,b)
