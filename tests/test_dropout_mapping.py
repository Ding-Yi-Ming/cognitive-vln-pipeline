"""Missing surfaces cannot become walkable cells or prevent a safe partial export."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from mapping_joint_fixture import global_catalog
from cognitive_vln.io import read_json
from cognitive_vln.mapping.coverage import TaskMapMonitor, assess, completion_status, assert_connected_graph
from cognitive_vln.mapping.frontier import FrontierHistory, frontier_routes
from cognitive_vln.mapping.geometry import Floor, geometry
from cognitive_vln.mapping.manual import Recorder
from cognitive_vln.mapping.semantic import bind, decision_graph


def dropout_floor(disconnected_visit=False):
    # A supported room with a wide gap in the scanned right wall. The other
    # side is unknown: no floor, wall or connection is fabricated.
    free=np.zeros((22,16),bool)
    free[2:12,2:14]=True
    occ=np.zeros_like(free)
    occ[1:13,1:15]=True;occ[free]=False
    occ[12,5:11]=False
    clear=distance_transform_edt(free)*.1
    f=Floor(0,0.,.1,[0,0],free,occ,clear,free&(clear>=.1))
    f.walk=np.zeros_like(free);f.walk[3,5]=True
    if disconnected_visit:
        f.free[18,9]=True;f.nav[18,9]=True;f.walk[18,9]=True
    return f


START=[.35,0,.55]
SETTINGS={"robot_clearance_m":.1,"mapping_task_budget":1}


def trace(termination="global_blocked"):
    choice={"end":True,"blocked":True,"reason":"no additional return"}
    if termination=="global_complete": choice={"end":True}
    return {"episode_id":"1","instruction":"Explore room","terminal":"teacher_stop",
            "steps":[{"position":START}],"task_end_step":0,
            "decisions":[{"phase":"TASK","step_index":0,"choice":{"stop":True}},
                         {"phase":"POST_TASK","step_index":0,"choice":choice}],
            "post_task":{"scope":"global_completion","requested":True,"termination":termination,"actions":0}}


def test_partial_export_is_connected_and_gap_remains_unknown():
    f=dropout_floor()
    t=trace()
    a=TaskMapMonitor(SETTINGS).observe([f],START,[t])
    assert a["ready"] and a["coverage_status"]=="partial"
    assert a["actionable_frontier_groups"]>0
    assert a["global_pass_finished"] and not a["global_pass_accepted"]
    assert a["true_coverage"] is None
    floors,raw,_=assess([f],START,SETTINGS)
    assert completion_status(raw,[a],[t],1)["ready"]  # same offline evidence
    restored=Floor.load(floors[0].dictionary())
    assert not restored.free[12,8] and not restored.occupied[12,8]
    assert not restored.nav[12,8]
    nodes,edges=geometry([restored])
    _,entities,_=bind(nodes,edges,{},[],{})
    assert_connected_graph(nodes,edges,decision_graph(nodes,edges,entities))
    assert all(restored.nav[tuple(n["cell"])] for n in nodes.values())

    old=copy.deepcopy(a);old["observed_evidence_digest"]="stale"
    assert not completion_status(raw,[old],[t],1)["ready"]


@pytest.mark.parametrize("termination",["global_blocked","action_budget","decision_budget"])
def test_bounded_pass_accepts_partial_but_not_disconnected(termination):
    t=trace(termination)
    assert TaskMapMonitor(SETTINGS).observe([dropout_floor()],START,[t])["ready"]
    a=TaskMapMonitor(SETTINGS).observe([dropout_floor(True)],START,[t])
    assert not a["ready"] and a["unattached_visited_cells"]>0


def test_partial_requires_actual_final_pass_and_existing_support():
    t=trace()
    t["decisions"].pop()
    t["post_task"]["termination"]="teacher_error"
    assert not TaskMapMonitor(SETTINGS).observe([dropout_floor()],START,[t])["ready"]
    assert not TaskMapMonitor({**SETTINGS,"mapping_task_budget":2}).observe(
        [dropout_floor()],START,[{**t,"post_task":{"scope":"task_integrated","requested":False,"termination":None,"actions":0}}])["ready"]


def test_frontier_no_gain_is_persistent_and_new_local_evidence_reopens():
    f=dropout_floor()
    floors,a,_=assess([f],START,SETTINGS)
    frontiers=a["actionable_frontiers"]
    assert frontiers
    history=FrontierHistory()
    row=history.update(frontiers)[0]
    for i in range(3):
        history.record(row["id"],f"f{i}",row["approach_position"],0,"arrived")
    tracker=FrontierHistory(json.loads(json.dumps(history.state())))
    paused=tracker.update(frontiers)[0]
    assert paused["exploration_suspended"] and paused["no_gain_attempts"]==3
    assert not frontier_routes(floors,START,[0,0,-1],{"+0":1},[paused])
    assert tracker.summary(frontiers)["suspended_frontier_groups"]==1

    # A new distant cell doesn't reactivate the frontier.
    f.occupied[20,1]=True
    _,far,_=assess([f],START,SETTINGS)
    assert tracker.update(far["actionable_frontiers"])[0]["exploration_suspended"]
    # New local measured free space, even while some boundary still remains.
    f.free[12,7:9]=True;f.nav[12,7:9]=True;f.clearance[12,7:9]=.1
    _,near,_=assess([f],START,SETTINGS)
    updated=next(r for r in tracker.update(near["actionable_frontiers"]) if r["id"]==row["id"])
    assert not updated["exploration_suspended"] and updated["no_gain_attempts"]==0


def test_no_return_view_is_attempted_but_not_geometry():
    cfg=read_json("configs/main.json")
    r=Recorder(Path("."),SimpleNamespace(),cfg)
    camera={"rotation_xyzw":[0,0,0,1],"fx":16,"cx":15.5}
    r.remember_view(START,camera,np.zeros((32,32)))
    assert r.already_observed(START,0)
    assert r.already_observed(START,30)
    assert not r.observed_views
    assert not r.already_observed([.85,0,.55],0)
    r.remember_view(START,camera,np.ones((32,32)))
    assert r.observed_views  # later valid returns still contribute normally


def test_suspended_targets_allow_partial_or_blocked_not_complete():
    request={"phase":"POST_TASK","exploration_scope":"global_completion",
             "frontier_catalog":[],"suspended_frontier_groups":3}
    # No executable goal triggers bounded cognition; it does not mean
    # completion and cannot revive a suspended goal by an unbound scan.
    assert set(global_catalog(request))=={("BLOCKED",None),("UPDATE_MAP",None),("FINISH_PARTIAL",None)}
    assert set(global_catalog({**request,"survey_available":True}))=={("BLOCKED",None),("UPDATE_MAP",None),("FINISH_PARTIAL",None)}
    from cognitive_vln.mapping.teacher_mapping import validate_action
    from cognitive_vln.mapping.coverage import geometry_completion_reasons
    import pytest
    req={**request,"views":["front"],"global_geometry_ready":False}
    with pytest.raises(ValueError,match="global gaps remain"):
        validate_action({"end":True},req)
    assert validate_action({"end":True,"blocked":True,"reason":"no safe goal"},req)["blocked"]
    assert "unresolved sensor-limited or diagnostic boundaries" in geometry_completion_reasons({
        "components":1,"active_cells":10,"observed_free_beyond_path_cells":4,
        "unattached_visited_cells":0,"actionable_frontier_groups":3,
        "pending_high_value_geometry_count":0,"unresolved_sensor_limited_count":3})
