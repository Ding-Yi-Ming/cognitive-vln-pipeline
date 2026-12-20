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

def bind_approach(data,eid):
    node="node_"+eid
    data["geometry"]["nodes"][node]={}
    data["semantic"]["entities"][eid]["targets"]=[{"node":node,"kind":"near_landmark"}]

def test_final_mask_and_pixel_lineage_many_to_one_survives_compaction():
    data,state=fixture()
    for eid in data["semantic"]["entities"]:
        bind_approach(data,eid)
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


def test_early_transfer_updates_native_ownership_audit_without_overwriting_owner():
    from cognitive_vln.semantic.online_semantic_transfer import transfer_online_entities
    data,state=fixture()
    sofa=data["semantic"]["entities"]["sofa"]
    sofa["region_binding"]={"method":"ambiguous","candidates":[{"region":"room"}],
                            "requires_gpt_region_review":True}
    data["semantic_observation_audit"]={"object_region_binding":{
        "pending_core_ids":["sofa"],"core_region_binding_complete":False,
        "unbound_retained":1,"unbound_secondary_ids":[]}}
    plan=transfer_online_entities(data,state)
    assert plan["summary"]["region_bindings_added"]==1
    assert sofa["region"]=="room"
    assert sofa["region_binding"]["method"]=="online_gpt_region_fallback"
    assert sofa["region_binding"]["selected_region"]=="room"
    assert sofa["region_binding"]["requires_gpt_region_review"] is False
    audit=data["semantic_observation_audit"]["object_region_binding"]
    assert audit["pending_core_ids"]==[] and audit["core_region_binding_complete"]
    assert audit["unbound_retained"]==0
    assert "online:r" not in data["semantic"]["relations"]

    data,state=fixture()
    data["semantic"]["regions"]["hall"]={"entities":[]}
    data["semantic"]["entities"]["sofa"]["region"]="hall"
    plan=transfer_online_entities(data,state)
    assert data["semantic"]["entities"]["sofa"]["region"]=="hall"
    assert plan["summary"]["region_conflicts"]==1

def test_final_builder_uses_online_owner_before_approaches_and_relations_before_routes(monkeypatch):
    from cognitive_vln.semantic import map as mapping
    from cognitive_vln.semantic.online_semantic_transfer import PROTOCOL
    data,state=fixture()
    data["source"]["object_label_source"]="sam31_fixed"
    data["frames"]={};data["floor_maps"]=[]
    data["semantic"]["regions"]["room"].update(category="living_room",features=[],evidence_refs=[])
    events=[]
    def bind(current,floors,**kwargs):
        events.append("native_binding")
        current["semantic"]["entities"]["sofa"]["region_binding"]={"method":"ambiguous","candidates":[{"region":"room"}]}
    def approaches(current,floors,observer):
        events.append("approaches")
        sofa=current["semantic"]["entities"]["sofa"]
        assert sofa["region"]=="room" and sofa["attributes"]["color"]=="white"
        bind_approach(current,"sofa")
    def auto_relations(*args):
        events.append("native_relations")
        return {}
    def bind_portals(current):
        events.append("native_portals")
        return []
    def routes(current,**kwargs):
        events.append("routes")
        assert current["semantic"]["relations"]["online:r"]["subject"]=="sofa"
        assert current["semantic"]["relations"]["online:owner"]["object"]=="room"
        assert current["source"]["online_semantic_transfer_protocol"]==PROTOCOL
        return current
    monkeypatch.setattr(mapping,"validate_detector_owned_objects",lambda *args:None)
    monkeypatch.setattr(mapping,"Observations",lambda *args:None)
    monkeypatch.setattr(mapping,"restore_entity_approaches",lambda *args:None)
    monkeypatch.setattr(mapping,"bind_object_regions",bind)
    monkeypatch.setattr(mapping,"refine_object_approaches",approaches)
    monkeypatch.setattr(mapping,"prefer_closer_verified_bindings",lambda *args:{})
    monkeypatch.setattr(mapping,"bind_automatic_relations",auto_relations)
    monkeypatch.setattr(mapping,"bind_structural_portals",bind_portals)
    monkeypatch.setattr(mapping,"refresh_dimensions",lambda *args:None)
    monkeypatch.setattr(mapping,"rebuild_route_graph",routes)
    result=mapping.build_geometry_evidence(data,{"region_updates":{},"entity_updates":{},
        "new_entities":{},"relations":[]},None,[],online_state=state)
    assert events==["native_binding","approaches","native_relations","native_portals","routes"]
    assert result["semantic"]["entities"]["sofa"]["region"]=="room"
    assert result["source"]["online_semantic_transfer_summary"]["relations_added"]==2
    assert compact_navigation_map(result)["semantic"]["entities"]["sofa"]["attributes"]["color"]=="white"
