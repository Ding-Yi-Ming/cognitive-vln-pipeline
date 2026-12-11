from copy import deepcopy
import numpy as np
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from cognitive_vln.v3.observation_repair import observation_key
from cognitive_vln.v3.pre_review_cross_source import (PROTOCOL, plan_cross_source,
    replay_cross_source, failed_donors)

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
    assert sim["supplementary_visual_observations"][0]["frame"]=="f002:original_front"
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

def test_failed_carrier_restores_native():
    plans=plan_cross_source(*scene())
    report={"merges":plans}
    assert failed_donors(report,{"objects":{"sim":{"status":"confirmed","category":"chair"}}})==set()
    assert failed_donors(report,{"objects":{"sim":{"status":"uncertain"}}})=={"native"}
    assert failed_donors(report,{"objects":{"sim":{"status":"confirmed","category":"lamp"}}})=={"native"}
    assert failed_donors(report,{"objects":{"sim":{"status":"confirmed","category":"chair"}},
                                  "observation_repairs":{"sim":{}}})=={"native"}
