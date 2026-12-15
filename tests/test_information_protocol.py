"""Real MapAgent protocol regressions using the mock transport and native data."""
import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from cognitive_vln.mapping.map_agent import MapAgent
from cognitive_vln.mapping.map_agent_models import parse_information_response,InformationBatch,InformationRequest
from cognitive_vln.mapping.information_retriever import InformationRetriever,NativeInformation
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.mapping.frontier import known_routes
from cognitive_vln.mapping.model_context import operation_keys,build_final_decision_context

def ask(typ,target,ident="R1",**kw):
    return {"request_id":ident,"type":typ,"target_ref":target,"question":"needed for current task",
            "why_needed":"changes current decision",**kw}

def batch(*requests):
    return {"information_status":"need_more","information_requests":list(requests)}

def stop(**kw):
    return {"information_status":"sufficient","navigation":{"operation":"STOP","purpose":"task","reason":"observed goal"},
            "task_progress":{},"decision_summary":"done",**kw}

class Teacher:
    def __init__(self,answers):self.answers=iter(answers);self.calls=[]
    def request_settings(self,context):return {"model":"test"}
    def json_request(self,system,context,images):
        self.calls.append((context,list(images)))
        answer=next(self.answers)
        return answer(context,images) if callable(answer) else answer

def setup(tmp):
    agent=MapAgent.open(tmp,{"scene":"scene"},"sensor")
    def capture(fid,pos,view="front"):
        rgb=f"{fid}-{view}.jpg";depth=f"{fid}-{view}.npy"
        Image.new("RGB",(8,8),(int(fid[1:])*20,40,80)).save(tmp/rgb)
        np.save(tmp/depth,np.ones((8,8),np.float32)*2)
        pose={"position":pos,"rotation_xyzw":[0.,0.,0.,1.]}
        agent.observe({"id":fid,"pose":pose,"views":{view:{"rgb":rgb,"depth":depth,
            "camera":{**pose,"fx":4.,"fy":4.,"cx":3.5,"cy":3.5,"width":8,"height":8}}}},root=tmp)
        return tmp/rgb
    old=capture("f1",[1.,0.,0.])
    current=capture("f2",[0.,0.,0.])
    remote=capture("f3",[20.,0.,0.])
    grid=tmp/"grid.jpg";Image.new("RGB",(8,8),(0,0,0)).save(grid)
    req={"task":"t","seq":1,"frame":"f2","phase":"TASK","exploration_scope":"task_integrated",
         "instruction":"Find the doorway","views":["front"],"pose":{"position":[0.,0.,0.],"rotation_xyzw":[0.,0.,0.,1.]},
         "navigation_targets":[{"id":"P1","kind":"waypoint","position":[.5,0.,.5],"floor_id":0,"known_path_distance_m":.8}],
         "scan_yaws":[15],"max_forward_steps_by_yaw":{},"survey_available":True,
         "exploration_registry_revision":"r","information_supplement_budget":1}
    return agent,req,[current,grid],old,remote

def test_wire_schema_mutually_exclusive_and_bounded():
    assert isinstance(parse_information_response(batch(ask("related_rgb","current"))),InformationBatch)
    for bad in ({"navigation":{}},batch(),batch(*[ask("related_rgb","current",str(i)) for i in range(9)]),
                batch(ask("arbitrary_file","/etc/passwd")),batch(ask("related_rgb","current"),ask("depth_evidence","current")),
                {**batch(ask("related_rgb","current")),"navigation":stop()["navigation"]},
                stop(information_requests=[ask("related_rgb","current")])):
        with pytest.raises(ValueError):parse_information_response(bad)

def test_direct_decision_one_call_and_exact_replay(tmp_path):
    agent,req,images,_,_=setup(tmp_path)
    teacher=Teacher([stop()])
    assert agent.decide(teacher,req,images,supplement_enabled=False)["stop"]
    assert agent.decide(teacher,req,images,supplement_enabled=False)["stop"]
    assert len(teacher.calls)==1
    context=teacher.calls[0][0]
    assert context["instruction"]==req["instruction"]
    assert context["information_round"]=="initial"
    assert context["pose"]==req["pose"]
    assert "P1" in context["information_reference_index"]["navigation"]
    assert agent.token_ledger.summary()["information_protocol"]["decision_sufficient_first_pass"]==1

def test_multiple_requests_one_batch_and_no_premature_commit(tmp_path):
    agent,req,images,old,_=setup(tmp_path)
    first=batch(ask("related_rgb_history","current","R1"),ask("depth_evidence","f2:front","R2"),
                ask("related_rgb_history","current","R3"),ask("room_details","not_registered","R4"),
                ask("related_rgb","f3:front","R5"),ask("related_rgb","current","R6",view_hint="front"))
    def final(context,attachments):
        assert not agent.store.state["joint_decisions"]
        assert context["information_round"]=="final"
        assert len(context["information_requests"])==6
        rows={r["request_id"]:r for r in context["supplement_bundle"]}
        assert rows["R1"]["resolved_status"]=="resolved"
        assert rows["R2"]["content"]["median_depth_m"]==2
        assert rows["R3"]["source_refs"]==rows["R1"]["source_refs"]
        assert rows["R4"]["resolved_status"]==rows["R5"]["resolved_status"]=="unavailable"
        assert "map_revision" not in rows["R1"]
        assert old in attachments and len(attachments)==3
        assert "f1:front" in context["joint_evidence_refs"]
        assert all("f3" not in r for r in context["joint_evidence_refs"])
        return stop()
    teacher=Teacher([first,final])
    assert agent.decide(teacher,req,images,supplement_enabled=False)["stop"]
    assert len(teacher.calls)==2
    stats=agent.token_ledger.summary()["information_protocol"]
    assert stats["information_request_count"]==6
    assert stats["duplicate_request_count"]==1
    assert stats["decision_sufficient_after_supplement"]==1

@pytest.mark.parametrize("mode",["repeat","budget","stale","invalid_action","illegal_side_effect"])
def test_bounded_failure_and_no_physical_side_effect(tmp_path,mode):
    agent,req,images,_,_=setup(tmp_path)
    first=batch(ask("related_rgb_history","current"))
    def final(context,attachments):
        if mode=="stale":
            agent.store.program_update(budgets={**agent.store.state["budgets"],"agent_decisions":agent.store.state["budgets"]["agent_decisions"]+1})
            return stop()
        if mode=="invalid_action":
            return {**stop(),"navigation":{"operation":"EXECUTE_TASK_WAYPOINT","target_id":"invented","purpose":"test","reason":"test"}}
        return first
    if mode=="budget":req["information_supplement_budget"]=0
    if mode=="illegal_side_effect":first["navigation"]=stop()["navigation"]
    teacher=Teacher([first,final])
    result=agent.decide(teacher,req,images,supplement_enabled=False)
    assert result["end"] and not result.get("stop")
    assert len(teacher.calls)==(1 if mode in {"budget","illegal_side_effect"} else 2)
    assert not agent.store.state["joint_decisions"]
    assert not agent.store.state["perception_results"]

def test_native_route_geometry_and_topology_are_measured(tmp_path):
    agent,req,images,_,_=setup(tmp_path)
    free=np.ones((12,12),dtype=bool)
    f=Floor(0,0.,.1,(-2,-2),free,np.zeros_like(free),np.ones_like(free,dtype=float),free.copy())
    graph=known_routes([f],req["pose"]["position"])
    native=NativeInformation([f],graph,"r")
    retriever=InformationRetriever(agent.store.state,req,tmp_path,native=native,initial_images=images)
    requests=[InformationRequest.model_validate(ask(t,"P1",str(i))) for i,t in enumerate(("local_geometry","local_topology","route_details"))]
    bundle=retriever.resolve(requests)
    assert all(r["resolved_status"]=="resolved" for r in bundle["results"])
    assert bundle["results"][0]["content"]["query_cell_connected"]
    assert bundle["results"][1]["content"]["local_edge_count"]>0
    assert bundle["results"][2]["content"]["path_node_count"]>1
    stale=InformationRetriever(agent.store.state,req,tmp_path,native=NativeInformation([f],graph,"old"),initial_images=images)
    assert stale.resolve(requests)["results"][0]["resolved_status"]=="missing"

def test_no_top_three_semantic_selection_and_hidden_native_action(tmp_path):
    from cognitive_vln.mapping.model_context import semantic_observation_targets
    targets=[{"id":f"F{i}","frontier_id":f"g{i}","known_path_distance_m":1} for i in range(6)]
    req={"phase":"TASK","navigation_targets":targets,"local_frontier_candidates":[{"id":t["frontier_id"]} for t in targets],
         "room_context":{"room_viewpoint_candidates":[{"id":t["id"]} for t in targets]},"remaining_observation_budget":1}
    assert len(semantic_observation_targets(req))==6
    req["remaining_observation_budget"]=0
    assert not semantic_observation_targets(req)
