"""Regression contracts for the duplicate identities observed in Scene 17."""
from cognitive_vln.mapping.decision_scope import build_decision_scope,select_local_records,rebuild_room_memberships
from cognitive_vln.mapping.room_exploration import bind_room_identity,proposed_gaps
from cognitive_vln.mapping.map_agent_models import JointMappingDecision
from cognitive_vln.mapping.model_context import alias_context,restore_response_aliases
from cognitive_vln.semantic.candidate_resolver import resolve_candidates
from cognitive_vln.semantic.online_identity import reconcile_online_identity
import pytest

def evidence(frame,x=0):
    return {"frame_id":frame,"rgb_sha256":frame,"depth_sha256":"d"+frame,
            "camera_pose_world":{"position":[x,1.25,0]},"camera_intrinsics":{"fx":1}}

def state():
    return {"run_id":"run","revision":0,"active_room":None,"room_knowledge":{},
            "working_regions":{},"working_portals":{},"working_relations":{},"working_landmarks":{},
            "working_entity_assessments":{},"knowledge_gaps":{},"online_instances":{},"entities":{},
            "evidence_index":{"old:front":evidence("old"),"new:front":evidence("new",.2),"far:front":evidence("far",20)}}

def region(ref,category="living room",**kw):
    return {"region_action":"create_candidate","region_category":category,"perspective":"camera_inside_candidate",
            "status":"candidate","evidence_refs":[ref],**kw}

def landmark(ref,**kw):
    return {"proposed_category":"sofa","visual_description":"curved gray sofa","navigation_role":"route_landmark",
            "importance":"high","reason":"distinctive furniture","evidence_refs":[ref],"status":"candidate","requested_detection":False,**kw}

def test_new_room_owner_and_semantic_portal_committed_without_geometry():
    s=state()
    s.update(resolve_candidates(s,"task:1",{"frame":"old","scene_understanding":region("old:front"),
        "region_updates":[region("old:front","dining room",perspective="visible_only")],
        "landmark_discovery":[landmark("old:front",region_proposal_index=0)],
        "portal_proposals":[{"opening_description":"open doorway","candidate_region_ids":[],"region_proposal_indices":[0,1],
             "threshold_pixels":{},"evidence_refs":["old:front"],"status":"candidate"}]}))
    rid=next(k for k,v in s["working_regions"].items() if v["category"]=="living room")
    other=next(k for k in s["working_regions"] if k!=rid)
    lm=next(iter(s["working_landmarks"].values()))
    assert lm["region_id"]==rid and lm["region_binding_status"]=="established"
    assert lm["region_binding_source"]=="gpt" and lm["semantic_status"]=="gpt_assessed" and lm["geometry_status"]=="pending"
    portal=next(iter(s["working_portals"].values()))
    assert set(portal["candidate_region_ids"])=={rid,other} and portal["motion_status"]=="unknown"
    assert portal["geometry_status"]=="pending" and portal["semantic_status"]=="gpt_assessed"
    s["room_knowledge"]={"r":{"region_id":rid},"other":{"region_id":other}}
    s["active_room"]="r"
    scope=build_decision_scope(s,{"frame":"new"})
    assert scope.allowed_region_ids=={rid,other}
    selected,_=select_local_records(s,{"frame":"new"},scope)
    assert len(selected["working_landmarks"])==1 and len(selected["working_portals"])==1

def test_across_task_relocalization_and_unbound_local_identity():
    s=state()
    s.update(resolve_candidates(s,"task:1",{"frame":"old","scene_understanding":region("old:front"),
        "landmark_discovery":[landmark("old:front")]}))
    rid=next(iter(s["working_regions"]))
    s["room_knowledge"]={"oldroom":{"region_id":rid}}
    assert s["active_room"] is None
    scope=build_decision_scope(s,{"frame":"new"})
    assert scope.current_room_id is None and scope.identity_candidate_region_ids=={rid}
    selected,_=select_local_records(s,{"frame":"new"},scope)
    assert len(selected["working_landmarks"])==1
    selected,_=select_local_records(s,{"frame":"far"})
    assert not selected["working_regions"] and not selected["working_landmarks"]

def test_historical_identity_evidence_is_not_inside_camera_seed():
    s=state()
    s.update(resolve_candidates(s,"task:1",{"frame":"old","scene_understanding":region("old:front","dining room")}))
    s.update(resolve_candidates(s,"task:2",{"frame":"new","scene_understanding":region("new:front",evidence_refs=["old:front","new:front"])}))
    assert len(s["working_regions"])==2
    row=next(v for v in s["working_regions"].values() if v["category"]=="living room")
    assert row["inside_evidence_refs"]==["new:front"] and row["identity_evidence_refs"]==["old:front"]
    assert all(v["semantic_status"]=="gpt_assessed" for v in s["working_regions"].values())

def test_room_identity_is_derived_from_gpt_region_choice():
    s=state();ctx={"room_candidate_id":"newroom","active_room_id":"oldroom","rooms":{"oldroom":{"region_id":"region1"}}}
    dimension={"status":"uncertain","reason":"partial","evidence_refs":["new:front"]}
    raw={"navigation":{"operation":"STOP","purpose":"task","reason":"arrived"},"task_progress":{},"decision_summary":"done",
         "scene_understanding":region("new:front",region_action="same_region",region_id="region1"),
         "room_exploration":{"room_id":"newroom","region_category":"bedroom","room_understanding":"existing room",
             "object_visibility_assessment":dimension,"traversable_space_assessment":dimension,
             "exploration_status":"continue","sufficiency_reason":"partial","evidence_refs":["new:front"]}}
    joint=bind_room_identity(JointMappingDecision.model_validate(raw),{"room_context":ctx},s)
    assert joint.room_exploration.room_id=="oldroom" and joint.room_exploration.region_category=="living room"
    assert joint.navigation.observations.room=="living room"

def test_same_image_threshold_is_same_portal_not_two_ids():
    s=state()
    def portal(uv):return {"opening_description":"doorway","candidate_region_ids":[],"threshold_pixels":{"old:front":uv},
                            "evidence_refs":["old:front"],"status":"candidate"}
    s.update(resolve_candidates(s,"task:1",{"portal_proposals":[portal([.663,.731])]}))
    s.update(resolve_candidates(s,"task:2",{"portal_proposals":[portal([.665,.730])]}))
    assert len(s["working_portals"])==1

def test_direct_correction_preserves_identity_and_updates_owner():
    s=state();s["working_regions"]={"r1":{"inside_evidence_refs":[]},"r2":{"inside_evidence_refs":[]}}
    s.update(resolve_candidates(s,"task:1",{"landmark_discovery":[landmark("old:front",region_id="r1")]}))
    lid=next(iter(s["working_landmarks"]))
    s.update(resolve_candidates(s,"task:2",{"landmark_discovery":[landmark("new:front",landmark_id=lid,region_id="r2",correct_existing=True,proposed_category="chair")]}))
    row=s["working_landmarks"][lid]
    assert len(s["working_landmarks"])==1 and row["region_id"]=="r2" and row["proposed_category"]=="chair"
    assert row["semantic_correction_history"][0]["region_id"]=="r1"
    assert sum(r.get("semantic_status")!="superseded" for r in s["working_relations"].values())==1

def test_unique_mask_point_links_without_reclassifying_raw_mask():
    s=state();s.update(resolve_candidates(s,"task:1",{"landmark_discovery":[landmark("old:front",region_id="r1",image_points={"old:front":[.2,.2]})]}))
    square=[[.1,.1],[.4,.1],[.4,.4],[.1,.4]]
    s["online_instances"]={"online:1":{"category":"__sam_instance__","signature":"sig","mask_observation_keys":["m1"],
          "mask_evidence":{"old:front":[{"polygon":square,"hints":["sofa"]}]}}}
    landmarks,rows=reconcile_online_identity(s)
    lid=next(iter(landmarks));assert landmarks[lid]["matched_entity_id"]=="online:1"
    assert rows["online:1"]["category"]=="sofa" and rows["online:1"]["raw_instance_category"]=="__sam_instance__"
    assert rows["online:1"]["region_id"]=="r1" and rows["online:1"]["requires_independent_review"] is False
    assert s["online_instances"]["online:1"]["category"]=="__sam_instance__"
    s["online_instances"]["online:2"]={**s["online_instances"]["online:1"],"signature":"other","mask_observation_keys":["m2"]}
    landmarks,rows=reconcile_online_identity(s)
    assert not next(iter(landmarks.values())).get("matched_entity_id") and all(v["category"]=="__sam_instance__" for v in rows.values())

def test_role_aliases_and_local_reference_roundtrip():
    current="room_"+"1"*32;new="room_"+"2"*32;reg="region_"+"3"*32
    view,aliases=alias_context({"working_regions":{reg:{}},
        "room_context":{"active_room_id":current,"room_candidate_id":new,"rooms":{current:{"region_id":reg}},
                        "identity_candidate_region_ids":[reg]}})
    assert view["room_context"]["active_room_id"]=="@current_room"
    assert view["room_context"]["room_candidate_id"]=="@new_room"
    assert view["room_context"]["identity_candidate_region_ids"]==["@r1"]
    assert restore_response_aliases({"room_id":"@current_room"},aliases)["room_id"]==current

def test_normal_navigation_can_resolve_room_gap_without_second_observation():
    from cognitive_vln.mapping.map_agent_models import RoomExplorationDecision
    s=state();s["knowledge_gaps"]["g"]={"room_id":"r","evidence_refs":["old:front"],"status":"pending"}
    dim={"status":"uncertain","reason":"partial","evidence_refs":["new:front"]}
    d=RoomExplorationDecision.model_validate({"room_id":"r","room_understanding":"room","exploration_status":"continue",
        "object_visibility_assessment":dim,"traversable_space_assessment":dim,"sufficiency_reason":"partial","evidence_refs":["new:front"],
        "unresolved_knowledge":[{"gap_id":"g","kind":"landmark","description":"identified sofa","status":"resolved","evidence_refs":["new:front"]}]})
    result=proposed_gaps(s,d,{"frame":"new","joint_evidence_refs":["new:front"]})
    assert result["g"]["status"]=="resolved" and result["g"]["observation_evidence_refs"]==["new:front"]
    with pytest.raises(ValueError,match="newly acquired"):proposed_gaps(s,d,{"frame":"old","joint_evidence_refs":["new:front"]})


def _cross_room_gap_decision(updates, resolved=()):
    from cognitive_vln.mapping.map_agent_models import RoomExplorationDecision
    dim={"status":"uncertain","reason":"partial","evidence_refs":["new:front"]}
    return RoomExplorationDecision.model_validate({"room_id":"bathroom","room_understanding":"bathroom interior",
        "exploration_status":"continue","object_visibility_assessment":dim,"traversable_space_assessment":dim,
        "sufficiency_reason":"The shower and entrance are now visible","evidence_refs":["new:front"],
        "unresolved_knowledge":updates,"resolved_knowledge_refs":list(resolved)})

def test_cross_room_and_portal_gaps_resolve_without_reparenting():
    s=state()
    s["knowledge_gaps"]={
        "g1":{"room_id":"living","target_id":"living","kind":"task","reason":"find shower","status":"pending","evidence_refs":["old:front"]},
        "g2":{"target_id":"portal1","kind":"portal","reason":"portal_evidence_unresolved","status":"pending","evidence_refs":["old:front"]}}
    d=_cross_room_gap_decision([
        {"gap_id":"g1","kind":"task","description":"shower identified","status":"resolved","evidence_refs":["new:front"]},
        {"gap_id":"g2","kind":"portal","description":"doorway identified","status":"resolved","evidence_refs":["new:front"]}])
    req={"frame":"new","joint_evidence_refs":["new:front"],"open_knowledge_gaps":s["knowledge_gaps"]}
    result=proposed_gaps(s,d,req)
    assert result["g1"]["room_id"]=="living" and result["g1"]["target_id"]=="living"
    assert "room_id" not in result["g2"] and result["g2"]["target_id"]=="portal1"
    assert all(v["status"]=="resolved" and v["last_assessed_room_id"]=="bathroom" for v in result.values())
    assert result["g1"]["reason"]=="find shower" and result["g1"]["resolution"]=="shower identified"
    assert s["knowledge_gaps"]["g1"]["status"]=="pending"
    with pytest.raises(ValueError,match="offered"):proposed_gaps(s,d,{**req,"open_knowledge_gaps":{"g1":{}}})

def test_resolved_reference_does_not_require_duplicate_gap_update():
    s=state();s["knowledge_gaps"]["g1"]={"room_id":"living","target_id":"living","kind":"task",
        "reason":"find shower","status":"pending","evidence_refs":["old:front"]}
    req={"frame":"new","joint_evidence_refs":["new:front"],"open_knowledge_gaps":s["knowledge_gaps"]}
    result=proposed_gaps(s,_cross_room_gap_decision([],["g1"]),req)
    assert result["g1"]["status"]=="resolved" and result["g1"]["room_id"]=="living"
    assert result["g1"]["resolution_evidence_refs"]==["new:front"]
    with pytest.raises(ValueError,match="newly acquired"):
        proposed_gaps(s,_cross_room_gap_decision([],["g1"]),{**req,"frame":"old"})

def test_cross_room_gap_updates_original_room_summary():
    from cognitive_vln.mapping.room_exploration import apply_room
    from cognitive_vln.mapping.room_knowledge_state import new_room
    s=state();s["active_room"]="living";s["room_knowledge"]={"living":new_room("living",0)}
    s["knowledge_gaps"]["g1"]={"room_id":"living","target_id":"living","kind":"task",
        "reason":"find shower","status":"pending","evidence_refs":["old:front"]}
    s["room_knowledge"]["living"]["knowledge_gaps"]={"g1":s["knowledge_gaps"]["g1"]}
    d=_cross_room_gap_decision([],["g1"])
    joint=JointMappingDecision.model_validate({"navigation":{"operation":"STOP","purpose":"task","reason":"arrived"},
        "room_exploration":d.model_dump(),"task_progress":{},"decision_summary":"shower identified"})
    updates=apply_room(s,{},joint,{"task":"t","frame":"new","joint_evidence_refs":["new:front"]},"t:1")
    assert updates["room_knowledge"]["living"]["knowledge_gaps"]["g1"]["status"]=="resolved"
    assert not updates["room_knowledge"]["bathroom"]["knowledge_gaps"]
    assert updates["active_room"]=="bathroom"
