"""Deferred online object measurement and conservative identities."""
import numpy as np
from cognitive_vln.mapping.online_perception import OnlinePerception
from cognitive_vln.mapping.deferred_objects import (coarse_observations,apply_coarse_observations,
    provisional_context,final_landmark_lineage,valid_observations)
from cognitive_vln.mapping.landmark_measurement import required_measurements

def row(ref,point):
    return {"semantic_status":"gpt_assessed","detector_category":"chair","proposed_category":"chair",
            "region_id":"r","region_binding_status":"established","image_points":{ref:point}}

def test_two_chairs_are_not_one_or_two_observation_counts():
    camera={"position":[0.,0.,0.],"rotation_xyzw":[0.,0.,0.,1.],"width":20,"height":20,
            "fx":10.,"fy":10.,"cx":9.5,"cy":9.5}
    state={"working_landmarks":{"a":row("f",[.25,.5]),"b":row("f",[.75,.5])},
           "evidence_index":{"f":{}},"room_knowledge":{"room":{"region_id":"r"}}}
    response={"detections":[{"raw_mask_id":"one","proposal_hint":"chair","polygon":[[.1,.1],[.4,.1],[.4,.9],[.1,.9]]},
                            {"raw_mask_id":"two","proposal_hint":"chair","polygon":[[.6,.1],[.9,.1],[.9,.9],[.6,.9]]}]}
    observations=coarse_observations(state,"f",response,np.ones((20,20)),camera)
    assert set(observations)=={"a","b"}
    for lid,r in state["working_landmarks"].items():
        apply_coarse_observations(r,lid,{"views":[{"coarse_observations":observations}]},state["evidence_index"])
    cats,hints=provisional_context(state,["room"],state["working_landmarks"])
    assert cats=={"room":["chair"]}
    assert "possible_same_as" not in hints["a"]
    assert hints["a"]["coarse_measurement_view_count"]==1
    spanning={"detections":[{"raw_mask_id":"wide","proposal_hint":"chair","polygon":[[0,0],[1,0],[1,1],[0,1]]}]}
    assert coarse_observations(state,"f",spanning,np.ones((20,20)),camera)=={}
    canonical={"x":{"detections":[{"frame":"f","values":{"polygon":response["detections"][0]["polygon"],"raw_mask_id":"one"}}]}}
    assert final_landmark_lineage(state,canonical)["a"]["canonical_id"]=="x"
    assert final_landmark_lineage(state,canonical)["b"]["canonical_id"] is None
    state["working_landmarks"]["a"]["detector_category"]="sofa"
    assert valid_observations(state["working_landmarks"]["a"],state["evidence_index"])=={}

def test_deferred_batch_and_restore_never_fuse(monkeypatch):
    worker=object.__new__(OnlinePerception)
    worker.defer_instance_fusion=True
    worker.disabled=False
    def forbidden(*args,**kwargs):raise AssertionError("online fusion was called")
    monkeypatch.setattr(worker,"_fuse",forbidden)
    monkeypatch.setattr(worker,"execute",lambda request,task,decision,**kw:({"request":request,"status":"observed","views":[{"status":"admitted"}]},None))
    assert worker.restore()["status"]=="raw_observations_retained"
    results=worker.execute_sam_batch([{"tool":"sam"},{"tool":"sam"}],"task","decision")
    assert len(results)==2 and all(rows is None for _,rows in results)

def test_coarse_evidence_stops_repeated_measurement():
    index={};r=row("f0",[.5,.5]);r["coarse_observations"]={}
    for i in range(3):
        ref=f"f{i}"
        index[ref]={"source":"measured_capture","rgb_sha256":"r","depth_sha256":"d",
                    "camera_pose_world":{"position":[i,0,0],"rotation_xyzw":[0,0,0,1]},"camera_intrinsics":{"fx":1}}
        r["image_points"][ref]=[.5,.5]
        r["coarse_observations"][ref]={"point":[.5,.5],"category":"chair","raw_mask_id":str(i),"position":[0,0,0]}
    state={"evidence_index":index,"working_landmarks":{"a":r},"perception_results":[],"joint_decisions":{}}
    assert required_measurements(state,{"defer_instance_fusion":True,"landmark_target_views":3})==[]

def test_final_fusion_is_authority_for_many_temporary_ids():
    from cognitive_vln.semantic.instance_lineage import resolve_online_relations
    state={"working_landmarks":{},"evidence_index":{},"working_relations":{}}
    observations=[]
    for i in range(3):
        ref=f"f{i}";key=f"mask{i}";lid=f"temp{i}"
        state["evidence_index"][ref]={}
        r=row(ref,[.5,.5]);r["coarse_observations"]={ref:{"point":[.5,.5],"category":"chair","raw_mask_id":key}}
        state["working_landmarks"][lid]=r
        observations.append({"frame":ref,"values":{"polygon":[[0,0],[1,0],[1,1]],"raw_mask_id":key}})
        state["working_relations"][lid]={"subject_id":lid,"relation":"object_region","object_id":"room"}
    canonical={"native":{"detections":observations}}
    lineage=final_landmark_lineage(state,canonical)
    assert {v["canonical_id"] for v in lineage.values()}=={"native"}
    assert all(v["resolved_references"]["subject_id"]=="native" for v in resolve_online_relations(state,{},canonical,{"room":{}}).values())
    assert set(canonical)=={"native"}

def test_ordinary_object_uses_one_view_but_important_retains_multiview():
    s={"evidence_index":{},"working_landmarks":{},"perception_results":[],"joint_decisions":{}}
    r=row("f0",[.5,.5])
    for i in range(4):
        ref=f"f{i}"
        s["evidence_index"][ref]={"source":"measured_capture","rgb_sha256":"r","depth_sha256":"d",
            "camera_pose_world":{"position":[i,0,0],"rotation_xyzw":[0,0,0,1]},"camera_intrinsics":{"fx":1}}
        r["image_points"][ref]=[.5,.5]
    r.update(navigation_role="none",importance="low")
    s["working_landmarks"]["a"]=r
    assert len(required_measurements(s,{"defer_instance_fusion":True}))==1
    r.update(navigation_role="instruction_target",importance="high")
    assert len(required_measurements(s,{"defer_instance_fusion":True}))==3

def test_compact_object_defaults():
    from cognitive_vln.mapping.map_agent_models import LandmarkCandidate
    p=LandmarkCandidate.model_validate({"proposed_category":"chair","evidence_refs":["f"],"image_points":{"f":[.5,.5]}})
    assert p.visual_description=="chair" and p.importance=="low" and p.navigation_role=="none"

def test_observation_index_updates_and_removal():
    from cognitive_vln.mapping.observation_index import ObservationIndex
    r=row("f",[.5,.5]);r["evidence_refs"]=["f"]
    s={"working_landmarks":{"a":r},"evidence_index":{"f":{}}}
    idx=ObservationIndex().sync(s)
    assert idx.candidates({"views":[{"ref":"f"}]},s)=={"a"}
    assert len(idx.points["f"])==1
    s={**s,"working_landmarks":{}}
    idx.sync(s)
    assert not idx.points["f"] and not idx.refs["f"]

def test_pending_history_index_tracks_receipts():
    from cognitive_vln.mapping.observation_index import PerceptionHistory
    a={"request_id":"a","request":{"tool":"sam"}}
    b={"request_id":"b","request":{"tool":"sam"}}
    s={"joint_decisions":{"t:1":{"perception_plan":[a,b]}},"perception_results":[]}
    idx=PerceptionHistory().sync(s)
    assert list(idx.pending())==[("t:1",a),("t:1",b)]
    idx.sync({**s,"perception_results":[{"request_id":"a","request":{"tool":"sam"},"task":"t"}]})
    assert list(idx.pending())==[("t:1",b)]
    assert idx.counts=={("t","sam"):1}
    idx.sync(s)
    assert list(idx.pending())==[("t:1",a),("t:1",b)]

def test_incremental_detection_room_update_matches_full():
    from cognitive_vln.mapping.decision_scope import rebuild_room_memberships,refresh_detection_room_memberships
    a=row("f",[.5,.5])
    s={"working_landmarks":{"a":a},"room_knowledge":{"room":{"region_id":"r"},"other":{"region_id":"r2"}}}
    s["room_knowledge"]=rebuild_room_memberships(s)
    changed={"a":{**a,"detection_status":"detector_mask_available"}}
    actual=refresh_detection_room_memberships(s,changed,changed)
    assert actual==rebuild_room_memberships({**s,"working_landmarks":changed})
    assert actual["other"] is s["room_knowledge"]["other"]

def test_semantic_room_delta_matches_full_on_move_add_and_relation():
    from cognitive_vln.mapping.decision_scope import rebuild_room_memberships,refresh_semantic_room_memberships
    a=row("f",[.5,.5]);b={**row("f",[.6,.6]),"region_id":"r2"}
    s={"working_landmarks":{"a":a,"b":b},"room_knowledge":{"one":{"region_id":"r"},"two":{"region_id":"r2"},"three":{"region_id":"r3"}},
       "working_relations":{"old":{"subject_id":"a","object_id":"r","relation":"object_region"}}}
    s["room_knowledge"]=rebuild_room_memberships(s)
    n={**s,"working_landmarks":{"a":{**a,"region_id":"r2"},"b":b,"new":row("f",[.7,.7])},
       "working_relations":{"new":{"subject_id":"a","object_id":"b","relation":"near"}}}
    result=refresh_semantic_room_memberships(s,n)
    assert result==rebuild_room_memberships(n)
    assert result["three"] is s["room_knowledge"]["three"]
    assert "a" not in result["one"]["landmarks"] and "a" in result["two"]["landmarks"]

def test_current_decision_only_no_history_measurement_quota():
    from cognitive_vln.mapping.landmark_measurement import decision_measurements
    from cognitive_vln.mapping.map_agent_models import LandmarkCandidate
    from types import SimpleNamespace
    index={}
    for i in range(5):
        index[f"f{i}"]={"source":"measured_capture","rgb_sha256":"r","depth_sha256":"d",
            "camera_pose_world":{"position":[i,0,0],"rotation_xyzw":[0,0,0,1]},"camera_intrinsics":{"fx":1}}
    historical=row("f0",[.5,.5])
    historical["image_points"].update({f"f{i}":[.5,.5] for i in range(4)})
    s={"evidence_index":index,"working_landmarks":{"old":historical},"joint_decisions":{},"perception_results":[]}
    p=LandmarkCandidate.model_validate({"proposed_category":"chair","evidence_refs":["f4"],"image_points":{"f4":[.5,.5]}})
    jobs=decision_measurements(SimpleNamespace(landmark_discovery=[p]),s)
    assert len(jobs)==1 and jobs[0]["frame_refs"]==["f4"]
    assert not decision_measurements(SimpleNamespace(landmark_discovery=[]),s)

def test_optional_history_similarity_requires_rgbd_and_pose(tmp_path):
    from PIL import Image
    from cognitive_vln.mapping.evidence_retriever import similar_rgbd_ref
    from cognitive_vln.mapping.processing_ledger import file_hash
    evidence={}
    for i in range(3):
        rgb=np.zeros((64,64,3),dtype=np.uint8)
        if i==2:rgb[16:32,16:32]=255
        image=tmp_path/f"{i}.png";Image.fromarray(rgb).save(image)
        depth=tmp_path/f"{i}.npy";np.save(depth,np.ones((64,64)))
        evidence[str(i)]={"rgb_path":image.name,"depth_path":depth.name,"rgb_sha256":file_hash(image),
            "depth_sha256":file_hash(depth),"camera_pose_world":{"position":[i*.02,0,0],"rotation_xyzw":[0,0,0,1]}}
    cache={}
    assert similar_rgbd_ref("0","1",evidence,tmp_path,cache)
    assert not similar_rgbd_ref("0","2",evidence,tmp_path,cache)
    evidence["1"]["camera_pose_world"]["position"]=[2,0,0]
    assert not similar_rgbd_ref("0","1",evidence,tmp_path,cache)

def test_exploration_arrival_attaches_route_photos_with_exact_refs(tmp_path):
    from PIL import Image
    from cognitive_vln.mapping.evidence_retriever import retrieve,attachment_manifest
    from cognitive_vln.mapping.processing_ledger import file_hash
    from types import SimpleNamespace
    evidence={}
    for i in range(4):
        img=tmp_path/f"rgb{i}.png"
        Image.fromarray(np.full((32,32,3),i*60,dtype=np.uint8)).save(img)
        depth=tmp_path/f"d{i}.npy";np.save(depth,np.ones((32,32)))
        ref=f"f{i}:front"
        evidence[ref]={"frame_id":f"f{i}","view":"front","source":"measured_capture",
            "rgb_path":img.name,"depth_path":depth.name,"rgb_sha256":file_hash(img),
            "depth_sha256":file_hash(depth),"evidence_id":ref,
            "camera_pose_world":{"position":[i*.5,0,0],"rotation_xyzw":[0,0,0,1]}}
    grid=tmp_path/"grid.png";Image.fromarray(np.full((32,32,3),255,dtype=np.uint8)).save(grid)
    state={"evidence_index":evidence,"observation_history":[{"task":"t","seq":1,
        "result":{"exploration_locked":True,"arrived":True},
        "evidence_refs":["f0:front","f1:front","f2:front"]}]}
    request={"task":"t","seq":2,"frame":"f3","pose":{"position":[1.5,0,0]},
        "cognition_event":{"reasons":["EXPLORATION_ARRIVAL"],"requires_joint_cognition":False}}
    refs,images,selected=retrieve(state,request,[tmp_path/"rgb3.png",grid],tmp_path)
    assert len(images)==4 and len(selected)==2
    assert all(r["reason"]=="exploration_route" for r in selected)
    refs,images,manifest,_=attachment_manifest(state,{**request,"retrieved_history_images":selected},refs,images)
    assert {"f0:front","f1:front","f3:front"}==set(refs)
    assert all("exploration_route_rgb" in r["roles"] for r in manifest[2:])
    # Route pictures from an earlier decision are not resent automatically.
    assert not retrieve(state,{**request,"seq":3},[tmp_path/"rgb3.png",grid],tmp_path)[2]
