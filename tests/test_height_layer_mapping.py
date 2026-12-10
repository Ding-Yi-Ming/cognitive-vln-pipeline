"""Regression coverage for replayable sensor layers and GPT frontier routing."""
import json
from unittest.mock import patch

import numpy as np
from scipy.ndimage import distance_transform_edt

from cognitive_vln.mapping.build import topology_audit
from cognitive_vln.mapping.coverage import assess, assert_connected_graph, geometry_completion_reasons
from cognitive_vln.mapping.frontier import FrontierHistory, frontier_routes
from cognitive_vln.mapping.geometry import Floor, Fusion, geometry
from cognitive_vln.mapping.teacher_mapping import validate_action
from cognitive_vln.reasoning.review import map_image


SETTINGS={"robot_clearance_m":.1,"frontier":{"frontier_min_width_m":.2,"frontier_approach_m":.5}}


def slope():
    points=[[.05+.20*i,.02+.12*i,.05] for i in range(11)]
    return [{"position":p,"action":"move_forward","collided":False} for p in points]


def test_same_xz_different_height_and_resets_do_not_join():
    f=Fusion(.1,.1,0)
    f.visit([.05,0,.05]);f.visit([.05,2.88,.05])
    # Even a malformed 'forward' teleport cannot certify an intervening path.
    f.motion([{"position":[.05,0,.05]},{"position":[.05,2.88,.05],"action":"move_forward","collided":False}])
    layers,audit,_=assess(f.finalize(),[.05,0,.05],SETTINGS)
    assert audit["observed_layers"]==2
    assert audit["connected_layers"]==1
    assert audit["unattached_visited_cells"]==1
    assert audit["verified_cross_layer_links"]==0
    assert "visited locations still not connected" in geometry_completion_reasons(audit)
    nodes,_=geometry(layers)
    assert {n["floor"] for n in nodes.values()}=={0}


def test_real_motion_crosses_layers_replays_and_serializes(tmp_path):
    steps=slope()
    live=Fusion(.1,.1,0);replay=Fusion(.1,.1,0)
    live.visit(steps[0]["position"])
    for a,b in zip(steps,steps[1:]):
        live.motion([a,b]);live.visit(b["position"])
    for step in reversed(steps): replay.visit(step["position"])
    replay.motion(steps)
    layers,audit,_=assess(live.finalize(),steps[0]["position"],SETTINGS)
    again,audit2,_=assess(replay.finalize(),steps[0]["position"],SETTINGS)
    assert audit["observed_layers"]>=3
    assert audit["connected_layers"]==audit["observed_layers"]
    assert audit["unattached_visited_cells"]==0
    assert audit["verified_cross_layer_links"]>=2
    assert audit["observed_evidence_digest"]==audit2["observed_evidence_digest"]
    assert [f.dictionary() for f in layers]==[f.dictionary() for f in again]
    serialized=json.loads(json.dumps([f.dictionary() for f in layers]))
    loaded=[Floor.load(f) for f in serialized]
    nodes,edges=geometry(loaded)
    assert_connected_graph(nodes,edges)
    topology_audit(loaded,nodes,edges)
    transitions=[e for e in edges.values() if e.get("from_floor")!=e.get("to_floor")]
    assert len(transitions)>=4
    assert all(e["evidence"]=="executed continuous motion across height layers" for e in transitions)
    assert max(n["position"][1] for n in nodes.values())>1.
    path=tmp_path/"layers.jpg"
    map_image({"floor_maps":serialized,"geometry":{"nodes":nodes,"edges":edges},
               "semantic":{"regions":{}}},path)
    assert path.stat().st_size>0


def test_collision_does_not_record_cross_layer():
    f=Fusion(.1,.1,0);f.visit([.05,.20,.05]);f.visit([.25,.32,.05])
    f.motion([{"position":[.05,.20,.05]},{"position":[.25,.32,.05],"action":"move_forward","collided":True}])
    _,audit,_=assess(f.finalize(),[.05,.20,.05],SETTINGS)
    assert audit["verified_cross_layer_links"]==0
    assert audit["connected_layers"]==1


def test_ground_is_relative_to_actual_foot_and_has_measured_height():
    f=Fusion(.1,.1,0)
    # Elevation .20 is within layer 0, but is not the band's nominal height 0.
    foot=[.05,.20,.05];camera={"position":[.05,1.45,.05]}
    def points(u,v,depth,camera):
        return np.tile([.45,.205,-.25],(len(u),1))
    with patch("cognitive_vln.mapping.geometry.camera_points",side_effect=points):
        f.observe(np.ones((16,16)),camera,foot)
    layer=f.finalize()[0]
    key=layer.index([.45,.205,-.25])
    assert layer.free[key] and not layer.occupied[key]
    assert abs(layer.heights[key]-.205)<1e-5


def test_unwalked_height_discontinuity_does_not_connect():
    free=np.ones((10,8),dtype=bool)
    occupied=np.zeros_like(free)
    clear=distance_transform_edt(free)*.1
    heights=np.zeros_like(clear);heights[5:,:]=.30
    f=Floor(0,0,.1,[0,0],free,occupied,clear,free.copy(),heights=heights)
    layers,audit,_=assess([f],[.25,0,.35],SETTINGS)
    assert layers[0].contains((2,3))
    assert not layers[0].contains((6,3))
    assert audit["unattached_candidate_cells"]>0


def boundary(fid,point,cells):
    return {"floor_id":fid,"frontier_position":point,"approach_position":point,
            "boundary_cells":len(cells),"boundary_xz_cells":cells}


def test_frontier_id_persists_and_floor_separates_history():
    history=FrontierHistory()
    a=history.update([boundary(0,[.35,0,.35],[[3,3],[4,3],[5,3]])])[0]
    history.record(a["id"],"f00001",[.15,0,.35],0,"depth_guard")
    b,c=history.update([boundary(0,[.65,0,.35],[[5,3],[6,3]]),
                        boundary(1,[.65,.48,.35],[[5,3],[6,3]])])
    assert b["id"]==a["id"]
    assert b["attempt_count"]==1
    assert b["inspection_status"]=="attempted_unresolved"
    assert c["id"]!=a["id"] and c["attempt_count"]==0
    restored=FrontierHistory(json.loads(json.dumps(history.state())))
    assert restored.update([boundary(0,[.65,0,.35],[[5,3],[6,3]])])[0]["id"]==a["id"]


def test_known_approach_route_uses_only_offered_actions():
    free=np.ones((7,15),dtype=bool);occ=np.zeros_like(free);clear=distance_transform_edt(free)*.1
    f=Floor(0,0,.1,[0,0],free,occ,clear,free.copy())
    layers,_,_=assess([f],[.35,0,1.25],SETTINGS)
    rows=FrontierHistory().update([boundary(0,[.35,0,.35],[[3,3],[3,4]])])
    routes=frontier_routes(layers,[.35,0,1.25],[0,0,-1],{"+0":2},rows)
    assert routes and routes[0]["next_action"]=={"yaw":0,"steps":1}
    req={"phase":"POST_TASK","exploration_scope":"global_completion","views":["front"],
         "frontier_catalog":rows,"known_frontier_routes":routes,"max_forward_steps_by_yaw":{"+0":2}}
    chosen=validate_action({"frontier_id":rows[0]["id"],"follow_frontier_route":True},req)
    assert chosen["steps"]==1 and chosen["yaw"]==0
    import pytest
    with pytest.raises(ValueError):
        validate_action({"frontier_id":"invented","follow_frontier_route":True},req)
    with pytest.raises(ValueError):
        validate_action({"frontier_id":rows[0]["id"],"follow_frontier_route":True,"yaw":90,"steps":9},req)
    req["max_forward_steps_by_yaw"]={}
    with pytest.raises(ValueError):
        validate_action({"frontier_id":rows[0]["id"],"follow_frontier_route":True},req)
    assert frontier_routes(layers,[.35,0,1.25],[0,0,-1],{},rows)[0]["next_action"] is None


def test_reference_audit_includes_unobserved_height_layer():
    from cognitive_vln.mapping.reference_audit import audit_map
    class TwoLevels:
        def get_bounds(self): return [0.,0.,0.],[.2,1.44,.2]
        def get_island(self,p): return 0
        def snap_point(self,p):
            return [p[0],min((0.,1.44),key=lambda y:abs(y-p[1])),p[2]]
        def is_navigable(self,p,*args):
            return 0<=p[0]<.2 and 0<=p[2]<.2 and min(abs(p[1]-y) for y in (0.,1.44))<=.5
    free=np.ones((2,2),dtype=bool);occ=np.zeros_like(free);clear=np.ones((2,2))
    lower=Floor(0,0,.1,[0,0],free,occ,clear,free)
    data={"schema_version":7,"source":{"mapping_evidence_protocol":"height_layers_frontier_v1"},
          "floor_maps":[lower.dictionary()],"settings":{"geometry_mode":"sensor_connected"}}
    report=audit_map(data,TwoLevels(),[.05,0,.05])
    assert report["reference_main_cells"]==8
    assert report["reference_coverage"]==.5
    assert report["unobserved_reference_cells"]==4
    assert [r["floor_id"] for r in report["layer_metrics"]]==[0,3]


def test_known_route_does_not_recommend_identical_failed_approach():
    free=np.ones((7,15),dtype=bool);occ=np.zeros_like(free);clear=distance_transform_edt(free)*.1
    f=Floor(0,0,.1,[0,0],free,occ,clear,free.copy())
    layers,_,_=assess([f],[.35,0,1.25],SETTINGS)
    tracker=FrontierHistory();target=boundary(0,[.35,0,.35],[[3,3],[3,4]])
    rows=tracker.update([target])
    tracker.record(rows[0]["id"],"f00001",[.35,0,1.25],0,"collision",heading=0.)
    rows=tracker.update([target])
    assert frontier_routes(layers,[.35,0,1.25],[0,0,-1],{"+0":1},rows)[0]["next_action"] is None
    # Different viewpoint is not suppressed.
    assert frontier_routes(layers,[.35,0,1.05],[0,0,-1],{"+0":1},rows)[0]["next_action"]=={"yaw":0,"steps":1}
