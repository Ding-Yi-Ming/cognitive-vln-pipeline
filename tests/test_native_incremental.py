"""CPU tests for render-first native coverage filtering; no model requests."""
from copy import deepcopy

import numpy as np

from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from cognitive_vln.semantic.native_incremental import plan_native_coverage, apply_incremental, PROTOCOL
from cognitive_vln.semantic.instance_labeler import apply_labels

def row(ref,points,category="chair",confirmed=False):
    out={"category":category,"position":[0.,0.,0.],"views":[ref],
         "attributes":[{"frame":ref,"values":{"polygon":[[.1,.1],[.8,.1],[.8,.8]],
                    GRAPH_FIELD:encode_surface(np.array(points),GRAPH_VOXEL_M),
                    "proposal_hint":category}}]}
    if confirmed:
        out["vlm_annotation"]={"status":"confirmed","category":category,
                               "requires_external_review":False,"issues":[]}
    return out

def scene():
    pts=np.array([[i*.025+.01,.01,.01] for i in range(100)])
    native={"n":row("f001:original_front",pts)}
    # Each reference explains only half. Their union explains the full native
    # surface despite the 5cm depth offset. Keep centers outside the position gate.
    render={"a":row("f002:front",pts[:50]+[0,.05,0],"chair",True),
            "b":row("f003:front",pts[50:]+[0,.05,0],"chair",True)}
    native["n"]["position"]=[1.,0.,0.]
    return native,render,{"n":{"proposed_category":"chair"}}

def test_compatible_union_coverage_filters_without_single_carrier():
    native,render,proposals=scene()
    before=deepcopy((native,render))
    report=plan_native_coverage(native,render,proposals)
    assert set(report["filtered"])=={"n"}
    assert report["filtered"]["n"]["coverage_fraction"]==1.
    assert report["filtered"]["n"]["covering_rendered_ids"]==["a","b"]
    assert plan_native_coverage(native,{"a":render["a"]},proposals)["native_after"]==1
    assert (native,render)==before

def test_duplicate_coverage_is_not_double_counted_and_uncertain_render_not_used():
    native,render,proposals=scene()
    render["b"]=deepcopy(render["a"])
    assert not plan_native_coverage(native,render,proposals)["filtered"]
    native,render,proposals=scene()
    render["b"]["vlm_annotation"]["status"]="uncertain"
    assert not plan_native_coverage(native,render,proposals)["filtered"]

def test_protected_glass_point_and_distinct_stay_in_queue():
    native,render,proposals=scene()
    assert not plan_native_coverage(native,render,proposals,[["n","a"]])["filtered"]
    native["n"]["attributes"][0]["values"]["material_hint"]="glass"
    report=plan_native_coverage(native,render,proposals)
    assert report["protected_native_glass_ids"]==["n"] and not report["filtered"]
    native,render,proposals=scene()
    native["n"]["localization_mode"]="semantic_point_only_v1"
    assert not plan_native_coverage(native,render,proposals)["filtered"]

def test_composite_export_does_not_publish_filtered_native_or_change_render():
    native,render,_=scene()
    rows={**native,**render}
    frozen={"instances":rows,"evidence":{eid:{} for eid in rows}}
    verdict={"status":"confirmed","category":"sofa"}
    sim_audit={"objects":{"a":verdict},"model":"test"}
    audit={"native_incremental":{"protocol":PROTOCOL,
        "stages":[{"source_ids":["a","b"],"audit":sim_audit},
                  {"source_ids":[],"audit":{"objects":{},"model":"test"}}],
        "coverage":{"filtered":{"n":{}}}}}
    expected=apply_labels({"instances":render},sim_audit)
    assert apply_incremental(frozen,audit)==expected
    assert set(expected)=={"a"}


def test_same_source_never_uses_75cm_for_ordinary_objects():
    from cognitive_vln.semantic.native_incremental import plan_within_source
    pts=np.array([[i*.025+.01,.01,.01] for i in range(20)])
    for prefix in ("front","original_front"):
        a=row("f001:"+prefix,pts,"chair",True)
        b=row("f002:"+prefix,pts+[0,0,.5],"chair",True)
        b["position"]=[0,0,.5]
        assert not plan_within_source({"a":a,"b":b})["filtered"]
        b["attributes"][0]["values"][GRAPH_FIELD]=encode_surface(pts+[0,0,.05],GRAPH_VOXEL_M)
        assert len(plan_within_source({"a":a,"b":b})["filtered"])==1
        assert len(plan_within_source({"a":a,"b":b},[["a","b"]])["filtered"])==1


def test_same_source_point_and_overlapping_glass_masks():
    from cognitive_vln.semantic.native_incremental import plan_within_source
    pts=np.array([[i*.025+.01,.01,.01] for i in range(20)])
    a=row("f001:original_front",pts,"coffee table",True)
    b=row("f001:original_front",pts,"coffee table",True)
    for r in (a,b):
        r["localization_mode"]="semantic_point_only_v1"
        r["attributes"][0]["values"]["material_hint"]="glass"
    b["position"]=[2,0,0]
    b["attributes"][0]["values"]["polygon"]=[[.11,.1],[.8,.1],[.8,.8]]
    assert len(plan_within_source({"a":a,"b":b})["filtered"])==1
    b["position"]=[.1,0,0]
    b["attributes"][0]["values"]["polygon"]=[[.01,.9],[.1,.9],[.1,.99]]
    assert not plan_within_source({"a":a,"b":b})["filtered"]
    b["attributes"][0]["frame"]="f002:original_front"
    assert len(plan_within_source({"a":a,"b":b})["filtered"])==1
    b["position"]=[.2,0,0]
    assert not plan_within_source({"a":a,"b":b})["filtered"]


def test_cross_source_75cm_retained_and_post_review_table_no_longer_exempt():
    pts=np.array([[i*.025+.01,.01,.01] for i in range(20)])
    a=row("f001:front",pts,"table",True)
    b=row("f002:original_front",pts+[0,0,.6],"table",True)
    b["position"]=[0,0,.6]
    assert not plan_native_coverage({"b":b},{"a":a},{"b":{"proposed_category":"table"}})["filtered"]
    assert plan_native_coverage({"b":b},{"a":a},{},post_review=True)["filtered"]["b"]["reason"]=="covered_by_same_category_position"
    b["attributes"][0]["values"]["material_hint"]="glass"
    assert not plan_native_coverage({"b":b},{"a":a},{},post_review=True)["filtered"]


def test_within_source_replay_and_cross_domain_rejection():
    from unittest import TestCase
    pts=np.array([[i*.025+.01,.01,.01] for i in range(20)])
    rows={"a":row("f001:front",pts),"b":row("f002:front",pts),"n":row("f003:original_front",pts)}
    frozen={"instances":rows,"evidence":{eid:{} for eid in rows}}
    verdict={"status":"confirmed","category":"chair"}
    stages=[{"source_ids":["a","b"],"audit":{"objects":{"a":verdict,"b":verdict},"model":"test"}},
            {"source_ids":["n"],"audit":{"objects":{"n":verdict},"model":"test"}}]
    report={"protocol":PROTOCOL,"stages":stages,"coverage":{"filtered":{}},
            "post_review_coverage":{"filtered":{"n":{"covering_rendered_ids":["a"]}},
                                    "within_source_dedup":{"filtered":{"b":{"reference":"a"}}}}}
    assert set(apply_incremental(frozen,{"native_incremental":report}))=={"a"}
    report["post_review_coverage"]["within_source_dedup"]["filtered"]["b"]["reference"]="n"
    with TestCase().assertRaises(ValueError):
        apply_incremental(frozen,{"native_incremental":report})


def test_final_hard_surface_ignores_optical_and_old_distinct_vetoes():
    from cognitive_vln.semantic.native_incremental import plan_within_source
    pts=np.array([[i*.025+.01,.01,.01] for i in range(40)])
    for prefix in ("front","original_front"):
        a=row("f001:"+prefix,pts,"mirror",True)
        b=row("f002:"+prefix,pts+[0,.05,0],"mirror",True)
        b["attributes"][0]["values"].update(material_hint="specular",possible_reflection_hint=True)
        report=plan_within_source({"a":a,"b":b},[["a","b"]])
        assert len(report["filtered"])==1
        assert next(iter(report["filtered"].values()))["coverage_fraction"]==1.
        b["category"]="chair"
        assert not plan_within_source({"a":a,"b":b})["filtered"]


def test_final_cross_source_hard_surface_ignores_optical_and_extra_view():
    pts=np.array([[i*.025+.01,.01,.01] for i in range(100)])
    a=row("f001:front",pts,"mirror",True)
    b=row("f002:original_front",pts+[0,.05,0],"mirror",True)
    b["attributes"][0]["values"].update(material_hint="specular",possible_reflection=True)
    extra=row("f003:original_front",pts[:12]+[0,.5,0],"mirror",True)["attributes"][0]
    b["attributes"].append(extra)
    report=plan_native_coverage({"b":b},{"a":a},{},[["a","b"]],post_review=True)
    assert report["filtered"]["b"]["coverage_fraction"]>=.80
    assert report["filtered"]["b"]["reason"]=="covered_by_confirmed_rendered_union"
    assert not plan_native_coverage({"b":b},{"a":a},{"b":{"proposed_category":"mirror"}},post_review=False)["filtered"]


def test_shower_alias_requires_surface_not_75cm_position():
    pts=np.array([[i*.025+.01,.01,.01] for i in range(100)])
    a=row("f001:front",pts,"shower head",True)
    b=row("f002:original_front",pts+[0,.05,0],"shower",True)
    b["position"]=[0,.05,0]
    assert plan_native_coverage({"b":b},{"a":a},{},post_review=True)["filtered"]
    b["attributes"][0]["values"][GRAPH_FIELD]=encode_surface(pts+[0,.5,0],GRAPH_VOXEL_M)
    assert not plan_native_coverage({"b":b},{"a":a},{},post_review=True)["filtered"]


def test_reverse_surface_and_reflected_point_cross_source():
    pts=np.array([[i*.025+.01,.01,.01] for i in range(100)])
    a=row("f001:front",pts[:60],"oven",True)
    b=row("f002:original_front",pts,"oven",True)
    b["attributes"][0]["values"]["material_hint"]="specular"
    report=plan_native_coverage({"b":b},{"a":a},{},post_review=True)
    assert report["filtered"]["b"]["reason"]=="covered_by_confirmed_rendered_reverse_surface"
    a["category"]=b["category"]="mirror"
    a["localization_mode"]="semantic_point_only_v1"
    b["position"]=[.08,0,0]
    b["attributes"][0]["values"]["possible_reflection_hint"]=True
    report=plan_native_coverage({"b":b},{"a":a},{},post_review=True)
    assert report["filtered"]["b"]["reason"]=="covered_by_same_category_position"

def test_pre_review_sink_survives_counter_and_cabinet_coverage():
    native,render,_=scene()
    native["n"]["category"]="sink"
    for ref,label in zip(render.values(),("counter","base cabinet")):
        ref["category"]=ref["vlm_annotation"]["category"]=label
    assert not plan_native_coverage(native,render,{"n":{"proposed_category":"sink"}})["filtered"]

def test_confirmed_single_surface_retains_supplementary_lineage():
    pts=np.array([[i*.025+.01,.01,.01] for i in range(100)])
    a=row("f001:front",pts,"chair",True)
    b=row("f002:original_front",pts+[0,.05,0],"chair",True)
    b["position"]=[1.,0.,0.]
    before=deepcopy((a,b))
    report=plan_native_coverage({"b":b},{"a":a},{},post_review=True)
    assert report["filtered"]["b"]["identity_policy"]=="single_confirmed_reference"
    assert report["filtered"]["b"]["covering_rendered_ids"]==["a"]
    assert (a,b)==before
