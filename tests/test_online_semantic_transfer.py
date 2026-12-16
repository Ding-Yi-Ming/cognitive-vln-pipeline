from copy import deepcopy

from cognitive_vln.mapping.deferred_objects import final_landmark_lineage
from cognitive_vln.semantic.online_semantic_transfer import transfer_online_semantics
from cognitive_vln.semantic.compact_map import compact_navigation_map
from cognitive_vln.semantic.instance_lineage import observation_keys

POLY=[[.1,.1],[.4,.1],[.4,.9],[.1,.9]]
RIGHT=[[.6,.1],[.9,.1],[.9,.9],[.6,.9]]

def obs(ref,key,polygon=POLY):
    return {"frame":ref,"values":{"polygon":polygon,"raw_mask_id":key}}

def obj(category,observations,region=None,attributes=None):
    return {"category":category,"name":category,"status":"confirmed",
            "position":[1,0,2],"region":region,"attributes":attributes or {},
            "detections":observations,"targets":[],"views":[]}

def landmark(ref,point,category,attributes=(),region="room",key=None,**extra):
    row={"semantic_status":"gpt_assessed","detector_category":category,
         "proposed_category":category,"image_points":{ref:point},"visual_attributes":list(attributes),
         "region_binding_status":"established","region_id":region}
    if key:row["coarse_observations"]={ref:{"point":point,"category":category,"raw_mask_id":key}}
    return {**row,**extra}

def fixture():
    entities={"sofa":obj("sofa",[obs("a","m1"),obs("b","m2")]),
              "table":obj("table",[obs("a","m3",RIGHT)],"room"),
              "other_sofa":obj("sofa",[obs("a","m4",RIGHT)],"room"),
              "bad":{**obj("sofa",[obs("a","bad")]),"status":"rejected"}}
    state={"evidence_index":{"a":{},"b":{},"alias":{"canonical_ref":"b"}},
        "working_landmarks":{
            "first":landmark("a",[.2,.4],"sofa",["white"],key="m1"),
            "second":landmark("alias",[.2,.4],"sofa",["leather"]),
            "third":landmark("a",[.7,.4],"table",["round"]),
        },
        "working_relations":{
            "r":{"subject_id":"second","object_id":"third","relation":"near","semantic_status":"gpt_assessed"},
            "owner":{"subject_id":"first","object_id":"room","relation":"object_region","semantic_status":"gpt_assessed"},
            "old":{"subject_id":"first","object_id":"third","relation":"visible_from","semantic_status":"gpt_assessed"},
        }}
    data={"schema_version":7,"source":{},"geometry":{"nodes":{},"edges":{}},
          "decision_graph":{"nodes":[],"edges":{}},
          "semantic":{"entities":entities,"regions":{"room":{"entities":["table","other_sofa"]}},
                      "relations":{},"online_landmark_hypotheses":state["working_landmarks"]}}
    return data,state

def test_final_mask_and_pixel_lineage_many_to_one_survives_compaction():
    data,state=fixture()
    assert observation_keys(data["semantic"]["entities"]["sofa"])==["m1","m2"]
    links=final_landmark_lineage(state,data["semantic"]["entities"])
    assert links["first"]["canonical_id"]==links["second"]["canonical_id"]=="sofa"
    assert links["second"]["status"]=="unique_final_mask_pixel_lineage"
    original_pos=deepcopy(data["semantic"]["entities"]["sofa"]["position"])
    report=transfer_online_semantics(data,state)
    assert report["matched_landmark_records"]==3
    assert report["attributes_added"]==3 and report["region_bindings_added"]==1
    result=compact_navigation_map(data)
    sofa=result["semantic"]["entities"]["sofa"]
    assert sofa["attributes"]=={"color":"white","material":"leather"}
    assert sofa["position"]==original_pos and sofa["region"]=="room"
    assert result["semantic"]["entities"]["table"]["attributes"]=={"shape":"round"}
    assert set(result["semantic"]["entities"])=={"sofa","table","other_sofa"}
    assert result["semantic"]["regions"]["room"]["entities"]==["other_sofa","sofa","table"]
    assert set(result["semantic"]["relations"])=={"online:r","online:owner"}
    assert "online_landmark_hypotheses" not in result["semantic"] and "detections" not in sofa
    assert transfer_online_semantics(data,state)["attributes_added"]==0

def test_conflicting_mask_identity_cannot_transfer_attributes_or_relation():
    data,state=fixture()
    state["working_landmarks"]["first"].update(canonical_entity_id="other_sofa")
    report=transfer_online_semantics(data,state)
    assert report["unresolved_landmark_records"]==1
    assert "color" not in data["semantic"]["entities"]["sofa"]["attributes"]
    assert data["semantic"]["entities"]["other_sofa"]["attributes"]=={}
    assert "online:owner" not in data["semantic"]["relations"]

def test_overlapping_masks_stay_unresolved_and_final_attributes_win():
    data,state=fixture()
    data["semantic"]["entities"]["other_sofa"]["detections"].append(obs("b","ambiguous"))
    data["semantic"]["entities"]["sofa"]["attributes"]={"color":"blue"}
    links=final_landmark_lineage(state,data["semantic"]["entities"])
    assert links["second"]["canonical_id"] is None
    report=transfer_online_semantics(data,state)
    assert report["attribute_conflicts"]==1 and report["unresolved_landmark_records"]==1
    assert data["semantic"]["entities"]["sofa"]["attributes"]=={"color":"blue"}
    assert "online:r" not in data["semantic"]["relations"]

def test_confirmed_native_portal_relations_retained_without_new_edges():
    data,state=fixture()
    data["semantic"]["regions"]["hall"]={"entities":[]}
    data["semantic"]["portals"]={"door":{"connections":["room","hall"]}}
    data["semantic"]["relations"]["geometry"]={"subject":"room","type":"connected_passage","object":"hall"}
    state["working_relations"].update({
        "portal":{"subject_id":"room","object_id":"door","relation":"region_portal","semantic_status":"gpt_assessed"},
        "connect":{"subject_id":"hall","object_id":"room","relation":"connects","semantic_status":"gpt_assessed"},
        "uncertain":{"subject_id":"hall","object_id":"table","relation":"near","semantic_status":"unresolved"}})
    geo=deepcopy(data["geometry"])
    transfer_online_semantics(data,state)
    result=compact_navigation_map(data)
    assert {"online:portal","online:connect"}<=set(result["semantic"]["relations"])
    assert "online:uncertain" not in result["semantic"]["relations"]
    assert result["geometry"]==geo
