"""Native admission regression, independent of the Scene 17 annotation labels."""
import json
from pathlib import Path
from copy import deepcopy
import numpy as np
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.mapping.exploration_goals import build_observation_goals, admission_evidence
from cognitive_vln.mapping.frontier import FrontierHistory

def floor():
    free=np.zeros((20,20),bool)
    free[1:10,1:19]=True
    return Floor(0,0.,.1,(0,0),free,np.zeros_like(free),np.ones_like(free,dtype=float),free.copy())

def candidate(f,zs,targets=None,conflict=False):
    interfaces=[[9,z] for z in zs]
    return {"floor_id":0,"frontier_position":f.xyz((9,zs[0])),
            "approach_position":f.xyz((8,zs[0])),
            "approach_positions":[f.xyz((8,z)) for z in zs],
            "boundary_xz_cells":interfaces,"boundary_cells":len(zs),
            "classification":"contradictory_passage" if conflict else "unconfirmed_open_boundary",
            "unknown_interface_cells":interfaces,
            "unknown_target_cells":targets if targets is not None else [[10,z] for z in zs],
            "conflict_interface_cells":interfaces if conflict else [],
            "connectivity_review_gain":1 if conflict else 0,
            "conflict_resolution_gain":1 if conflict else 0,
            "expected_gain_cells":len(zs),"local_evidence_signature":str(zs)}

def test_direct_contact_not_nearby_proxy_and_mixed_opening():
    f=floor()
    genuine=candidate(f,[3,4],conflict=True)
    noise=candidate(f,[13,14],targets=[[10,16],[10,17]],conflict=True)
    # Two direct cells can be a genuine narrow opening; a nearby proxy and
    # scalar conflict gain are not a substitute for a measured interface.
    before=deepcopy([genuine,noise])
    result=build_observation_goals([genuine,noise],[f],{})
    assert [g["scheduling_role"] for g in result["raw_frontier_candidates"]]==["PRIMARY","DIAGNOSTIC"]
    assert set(result["observation_goals"][0]["kind_flags"])=={"OPEN_UNKNOWN","CONNECTIVITY_REVIEW"}
    assert result["suppression_audit"][0]["status"]!="RESOLVED"
    assert [genuine,noise]==before
    for raw,original in zip(result["raw_frontier_candidates"],before):
        for k in ("frontier_position","boundary_xz_cells","classification","unknown_target_cells"):
            assert raw[k]==original[k]

def test_unsafe_view_and_pure_conflict_no_scalar_gain_shortcut():
    f=floor()
    r=candidate(f,[5,6],targets=[],conflict=True)
    a=build_observation_goals([r],[f],{})
    assert not a["dispatch_frontiers"]
    f.nav[8,5]=False
    f.nav[8,6]=False
    r=candidate(f,[5,6])
    a=build_observation_goals([r],[f],{})
    assert a["suppression_audit"][0]["admission_reason"]=="no_safe_viewpoint"

def test_overlap_alternate_retains_independent_prediction_and_promotes():
    f=floor()
    p=candidate(f,[3,4,5,6,7,8])
    a=candidate(f,[5,6,7,8,9])
    result=build_observation_goals([p,a],[f],{})
    assert result["primary_goal_count"]==1
    assert result["alternate_viewpoint_count"]==1
    alias=result["alternate_viewpoints"][0]
    assert alias["unique_predicted_unknown_cells"]==[[10,9]]
    history=FrontierHistory()
    first=history.update(result["dispatch_frontiers"])[0]
    # New fused evidence covers only the main target. The remaining
    # independent unknown cell is still adjacent to the alternate.
    f.free[10,3:9]=True
    remaining=candidate(f,[9])
    # Retain the original alternate source boundary; only current measured
    # interface and target sets shrink.
    remaining["boundary_xz_cells"]=a["boundary_xz_cells"]
    remaining["boundary_cells"]=a["boundary_cells"]
    second=build_observation_goals([remaining],[f],{})
    assert second["primary_goal_count"]==1 and not second["alternate_viewpoints"]
    promoted=history.update(second["dispatch_frontiers"])[0]
    assert promoted["goal_id"]!=first["goal_id"]
    assert first["goal_id"] in promoted["parent_goal_ids"]

def test_scene17_annotation_is_not_fabricated_sensor_replay():
    f=json.loads((Path(__file__).parent/"fixtures/scene17_three_goal_labels.json").read_text())
    assert f["expected_primary_count"]==4
    assert set(f["expected_primary_labels"])=={"P1","P2","P3","N9"}
    assert len(f["candidates"])==11
    assert sum(c["expected_snapshot_role"]=="alternate_viewpoint_not_independent_goal" for c in f["candidates"])==1
    assert sum(c["expected_snapshot_role"]=="not_primary_goal" for c in f["candidates"])==6
    assert not f["algorithm_selection_tested"]
    n9=next(c for c in f["candidates"] if c["label"]=="N9")
    assert len(n9["boundary_xz_cells"])==2 and n9["diagnostic"]["unknown_cells_within_original_05m_proxy"]==18
