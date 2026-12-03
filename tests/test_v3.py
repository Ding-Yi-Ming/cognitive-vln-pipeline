from pathlib import Path

import numpy as np
import pytest

from cognitive_vln.io import read_json
from cognitive_vln.pipeline.world import Grid
from cognitive_vln.v2.geometry import Floor
from cognitive_vln.v3.map import route_evidence, summarize
from cognitive_vln.v3.navigation import TEMPORARY_START, Planner, rank, record_history, resolution
from cognitive_vln.v3.retrieval import decision_input, local_offset


def simple_map():
    entities={"lamp":{"position":[-.6,0.,-1.],"name":"lamp","category":"lamp","aliases":[],"region":None,
                      "views":[],"threshold":None,"targets":[],"connections":[]}}
    return {"geometry":{"nodes":{},"edges":{}},"semantic":{"entities":entities,"regions":{},"relations":{}},
            "decision_graph":{"nodes":[],"edges":{}},"settings":{"robot_clearance_m":.15}}


def test_exact_polyline_clipping_and_reverse_events():
    data=simple_map()
    data["semantic"]["entities"]["far"]={"position":[.4,0.,-3.],"name":"poster","category":"art",
                                           "views":[],"threshold":None}
    a,b,c=[0.,0.,0.],[0.,0.,-1.75],[0.,0.,-4.]
    forward=route_evidence(data,[a,c],[])
    backwards=route_evidence(data,[c,a],[])
    trimmed=route_evidence(data,[a,b],[])
    assert [e["entity"] for e in forward]==["lamp","far"]
    assert [e["entity"] for e in backwards]==["far","lamp"]
    assert [e["side"] for e in forward]==["left","right"]
    assert [e["side"] for e in backwards]==["left","right"]
    assert [(e["entity"],e["s_m"]) for e in trimmed]==[("lamp",1.)]


def test_history_uses_executed_turns_and_movement():
    data=simple_map()
    steps=[{"position":[0,0,0]},
           {"position":[0,0,0],"action":"turn_right"},
           {"position":[0,0,0],"action":"turn_right"},
           {"position":[0,0,-.25],"action":"move_forward"},
           {"position":[0,0,-.50],"action":"move_forward"},
           {"position":[0,0,-.50],"action":"move_forward","collided":True}]
    entry=record_history(data,steps,"collision","x")
    assert entry["moved_m"]==.5 and entry["result"]=="collision"
    assert entry["events"][0]=={"type":"turn","label":"right","s_m":0.,"confidence":"executed_actions"}
    assert all(e["s_m"]<=.5 for e in entry["events"])


def test_resolution_is_reversible_and_far_keeps_both_layers():
    assert resolution(8.,True)=="region_topology"
    assert resolution(3.,True)=="topology"
    assert resolution(1.2,True)=="fine"
    assert resolution(1.2,True,True)=="region_topology"
    assert resolution(12.,False)=="topology"
    assert local_offset([0,0,0],[0,0,-1],[-.4,0,-.2])=={"left_m":.4,"forward_m":.2}


def test_qwen_receives_stop_and_replan_even_without_verified_movement(monkeypatch):
    data = simple_map()
    cfg = {"evidence": {"max_route_m": 18., "low_step_m": .7, "max_moves": 8}}
    planner = Planner(data, [], cfg)
    monkeypatch.setattr(planner, "anchor_list", lambda p, local: [])
    monkeypatch.setattr(planner, "steerable", lambda *a: False)
    _, choices, _ = planner.options([0, 0, 0], [0, 0, -1], None, "Walk to the lamp.",
                                     {"movements": []}, set())
    assert [r["goal"] for r in choices] == ["STOP", "REPLAN"]
    assert choices[0]["stop_evidence"] == []


def start_fixture(positions, occupied_cell=None):
    data = simple_map()
    data["geometry"]["nodes"] = {
        node: {"position": pos, "floor": 0, "adjacent": [], "roles": [], "regions": [], "entities": []}
        for node, pos in positions.items()
    }
    occupied = np.zeros((25, 25), dtype=bool)
    if occupied_cell is not None:
        occupied[occupied_cell] = True
    free = ~occupied
    floor = Floor(0, 0., .1, (0, 0), free, occupied, np.ones_like(free, dtype=float), free)
    cfg = read_json("configs/v3.json")
    return data, Planner(data, [floor], cfg), Grid(.1, .7, .15)


def test_start_within_threshold_uses_nearest_reachable_mapped_node():
    start = [1., 0., 1.05]
    _, planner, grid = start_fixture({"a": [1.94, 0., 1.05], "b": [1., 0., 2.]})
    attachment = planner.attach_start(start,grid)
    assert attachment["kind"] == "mapped" and attachment["node"] == "a"
    assert attachment["position"] == start and attachment["distance_m"] == pytest.approx(.94)
    assert TEMPORARY_START not in planner.nodes


def test_start_does_not_snap_or_connect_through_a_wall():
    start = [.42, 0., 1.05]
    data, planner, grid = start_fixture({"across_wall": [.61, 0., 1.05]}, occupied_cell=(5,slice(None)))
    attachment = planner.attach_start(start,grid)
    assert attachment["kind"] == "temporary" and attachment["links"] == []
    assert planner.nodes[TEMPORARY_START]["position"] == start
    assert "transit" in planner.nodes[TEMPORARY_START]["roles"]
    assert set(data["geometry"]["nodes"]) == {"across_wall"}


def test_start_tries_next_reachable_node_within_threshold():
    start = [.42, 0., 1.05]
    _, planner, grid = start_fixture({"across_wall": [.61, 0., 1.05], "same_side": [.18, 0., 1.05]}, (5,10))
    assert planner.attach_start(start,grid)["node"] == "same_side"


def test_snapped_start_produces_the_same_decision_as_the_exact_node_position():
    actual = [.45, 0., 1.05]
    node = [1.25, 0., 1.05]
    positions = {"center": node, "left": [1.25, 0., 1.85]}
    data, planner, grid = start_fixture(positions)
    _, normal, normal_grid = start_fixture(positions)
    assert planner.attach_start(actual,grid)["node"] == "center"
    history = {"movements": []}
    planning = planner.planning_position(actual,history)
    assert planning == node
    facing = [1., 0., 0.]
    instruction = "Walk forward."
    actual_choice = planner.options(planning,facing,grid,instruction,history,set())
    exact_choice = normal.options(node,facing,normal_grid,instruction,history,set())
    assert actual_choice == exact_choice
    a, c, scale = actual_choice
    assert decision_input(planner,a,planning,facing,c,history,instruction,"full",scale) == (
        decision_input(normal,a,node,facing,c,history,instruction,"full",scale))
    later = [.7, 0., 1.05]
    assert planner.planning_position(later,{"movements":[{"moved_m": .25}]}) == later


def test_temporary_node_has_all_voronoi_neighbors_and_two_way_links():
    start = [1.25, 0., 1.25]
    data, planner, grid = start_fixture({"west": [.25, 0., 1.25], "east": [2.25, 0., 1.25],
                                         "north": [1.25, 0., .25], "south": [1.25, 0., 2.25]})
    attachment = planner.attach_start(start,grid)
    assert attachment["kind"] == "temporary"
    assert set(attachment["links"]) == {f"{TEMPORARY_START}>{n}" for n in data["geometry"]["nodes"]}
    assert planner.nodes[TEMPORARY_START]["cell"] == [12,12]
    for eid in attachment["links"]:
        edge = planner.edges[eid]
        neighbor = edge["to"]
        reverse = f"{neighbor}>{TEMPORARY_START}"
        assert edge["path"][0] == start and edge["status"] == "geometry_verified"
        assert planner.edges[reverse]["path"] == edge["path"][::-1]
        assert reverse in planner.nodes[neighbor]["adjacent"]
        assert data["geometry"]["nodes"][neighbor]["adjacent"] == []
    assert data["geometry"]["edges"] == {} and TEMPORARY_START not in data["geometry"]["nodes"]
    current, choices, level = planner.options(start,[1., 0., 0.],grid,"Walk forward.",{"movements":[]},set())
    assert current == TEMPORARY_START
    payload = decision_input(planner,current,start,[1.,0.,0.],choices,{"movements":[]},"Walk forward.","full",level)
    assert {v["node"] for v in payload["local_topology"]} == set(data["geometry"]["nodes"])


def test_visibility_does_not_turn_into_an_approach_fact():
    data = simple_map()
    data["geometry"]["nodes"] = {"n": {"regions": [], "position": [-.6, 0, -1.], "adjacent": []}}
    data["semantic"]["entities"]["lamp"]["views"] = [{"node": "n", "bearing_deg": 0., "frame": "f:front"}]
    planner = Planner(data, [], {"evidence": {"nearby_approach_m": .85}})
    assert planner.nearby_approaches([-.6, 0, -1.], "n") == []


@pytest.mark.parametrize("winner", ["A", "B", "C"])
def test_qwen_raw_winner_is_used_for_movement_stop_and_replan(winner):
    options = [{"id": k, "kind": kind} for k, kind in (("A", "known"), ("B", "stop"), ("C", "replan"))]
    scores = {item["id"]: -20. if item["id"] != winner else -19.875 for item in options}

    class Worker:
        def call(self, request):
            assert request["ids"] == ["A", "B", "C"]
            return {"scores": scores}

    selected, scoring = rank(Worker(), {"instruction": "walk to the lamp"}, options)
    assert selected == winner
    assert scoring["scores"] == scores and scoring["rule"] == "raw_logit_argmax"


def test_full_and_compact_keep_five_context_sections_and_identical_choices():
    data=simple_map()
    planner=Planner(data,[],{"evidence":{"history_full":12,"history_compact":4}})
    empty={"targets":[]}
    options=[{"id":"A","goal":"m","kind":"local","path":[[0,0,0],[0,0,-2]],"distance_m":2,
              "direction":"straight","regions":[],"onward":[],"destination":empty,
              "evidence":[{"type":"turn","label":"left","s_m":.7},{"type":"pass_landmark","label":"rug","s_m":1.2}]},
             {"id":"B","goal":"REPLAN","kind":"replan","regions":[],"evidence":[]}]
    input_=lambda mode:decision_input(planner,None,[0,0,0],[0,0,-1],options,{"movements":[]},"Turn at the counter.",mode,
                                     "region_topology")
    full,compact=input_("full"),input_("compact")
    assert list(full)==list(compact)==["instruction","environment","history","local_topology","candidates"]
    assert [r["id"] for r in full["candidates"]]==[r["id"] for r in compact["candidates"]]==["A","B"]
    assert full["environment"]["decision_resolution"]=="region_topology"
    assert full["candidates"][0]["events"][0]["type"]=="turn"


def test_frozen_map_preserves_geometry_and_grounded_bathrooms():
    old_path=Path("artifacts/v2-five/map/map.json")
    v3_path=Path("artifacts/v3-run/map/map.json")
    if not old_path.exists() or not v3_path.exists():
        pytest.skip("sensor-grounded collection is optional for offline tests")
    old,new=read_json(old_path),read_json(v3_path)
    assert old["floor_maps"]==new["floor_maps"]
    assert old["geometry"]["edges"]==new["geometry"]["edges"]
    assert {k:v["position"] for k,v in old["geometry"]["nodes"].items()}=={
        k:v["position"] for k,v in new["geometry"]["nodes"].items()}
    assert len(summarize(new)["regions"])>=7
    assert all(new["semantic"]["regions"][r]["anchors"] for r in ("bathroom_01","bathroom_02"))
    assert new["semantic"]["entities"]["table_01"]["targets"]
    assert all(0<=e["s_m"]<=branch["length_m"]+.001 for branch in new["decision_graph"]["edges"].values()
               for e in branch["events"])
    node="g00103"
    assert node in new["geometry"]["nodes"]
    planner=Planner(new,[Floor.load(f) for f in new["floor_maps"]],{"evidence":{"history_full":12,"history_compact":4}})
    payload=decision_input(planner,node,new["geometry"]["nodes"][node]["position"],[0,0,-1],
        [{"id":"A","goal":"g00114","kind":"known","direction":"right","distance_m":2.3,"regions":["bathroom_01"],
          "path":[[2.1,0.,-.25],[3.6,0.,.45]],"region_goal":["bathroom_01"],"destination":{"targets":[]},
          "onward":[],"evidence":[{"type":"cross_portal","label":"guest bathroom doorway","s_m":.75}]}],
        {"movements":[]},"Go to the bathroom and stop by the sink.","compact","region_topology")
    assert payload["environment"]["region_network"] and payload["local_topology"]
    assert payload["candidates"][0]["region_gateway"]
    outside=decision_input(planner,None,[10.,0.,10.],[0,0,-1],
        [{"id":"A","goal":"local:100,0,99","kind":"local","direction":"straight","distance_m":.25,
          "regions":[],"path":[[10.,0.,10.],[10.,0.,9.75]],"destination":{"targets":[]},"onward":[],"evidence":[]}],
        {"movements":[]},"Go to the bathroom and stop by the sink.","full","region_topology")
    assert outside["environment"]["region"]=="unmapped"
    assert outside["environment"]["region_network"]
    assert "unverified" in outside["environment"]["region_network_scope"]
    assert outside["local_topology"][0]["source"]=="verified short segment from live depth"


def test_quarter_meter_candidate_executes_motion(monkeypatch):
    from types import SimpleNamespace
    from cognitive_vln.v3.navigation import Motor
    from cognitive_vln.io import read_json

    class Sim:
        def __init__(self):
            self.steps=[{"position":[0.,0.,0.]}]
        def pose(self):
            return self.steps[-1]
        def forward(self):
            return np.asarray([0.,0.,-1.])
        def step(self,action):
            assert action=="move_forward"
            self.steps.append({"position":[0.,0.,-.25],"action":action,"collided":False})
            return {}
    sim=Sim()
    planner=SimpleNamespace(steerable=lambda *args:True)
    live=SimpleNamespace(local=None,capture=lambda *args:True)
    motor=Motor(sim,planner,live,read_json("configs/v3.json"))
    motor.steps=list(sim.steps)
    assert motor.execute({"path":[[0.,0.,0.],[0.,0.,-.25]]})=="arrived"
    assert motor.distance==.25 and len(motor.steps)==2
