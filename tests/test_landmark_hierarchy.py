"""Isolate the landmark hierarchy from geometry, model ranking and live perception."""
from copy import deepcopy
from math import cos, sin, pi, dist
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cognitive_vln.mapping.coverage import assert_connected_graph
from cognitive_vln.mapping.geometry import graph_distances
from cognitive_vln.mapping.semantic import decision_graph, LANDMARK_HIERARCHY_PROTOCOL
from cognitive_vln.reasoning.navigation import Planner
from cognitive_vln.reasoning.map_only_policy import query_anchors
from cognitive_vln.reasoning.map_only_retrieval import decision_input, scoped_events
from cognitive_vln.reasoning.review import validate_review


def fixture():
    # A cyclic corridor avoids trivially promoting every articulation point.
    nodes = {}
    edges = {}
    for i in range(16):
        n = f"n{i:02}"
        nodes[n] = dict(position=[2.5*cos(i*pi/8),0.,2.5*sin(i*pi/8)],
                        roles=["transit"],regions=["r"],floor=0,clearance_m=.6,
                        adjacent=[],entities=[],evidence_refs=[])
    for i in range(16):
        a = f"n{i:02}"
        for j in ((i-1)%16,(i+1)%16):
            b=f"n{j:02}"
            eid=f"{a}>{b}"; nodes[a]["adjacent"].append(eid)
            path=[nodes[a]["position"],nodes[b]["position"]]
            edges[eid]=dict(path=path, length_m=dist(*path), **{"from":a,"to":b},clearance_m=.6)
    def obj(name, targets, role="local_object", status="confirmed"):
        return dict(name=name,category=name,aliases=[],region="r",position=nodes[targets[0]]["position"],
                    status=status,navigation_role=role,targets=[dict(node=n,kind="near_landmark") for n in targets],
                    views=[],threshold=None,connections=[],evidence_refs=["f:front"])
    entities={
        "sofa":obj("sofa",["n03","n04","n05"],"global_landmark"),
        "cup":obj("cup",["n08","n09","n10"]),
        "unknown":obj("unknown",["n14"],"global_landmark","unconfirmed_detection"),
    }
    return dict(source={"scene":"test","landmark_hierarchy_protocol":LANDMARK_HIERARCHY_PROTOCOL},
                schema_version=7,settings={"robot_clearance_m":.1},
                geometry={"nodes":nodes,"edges":edges},
                semantic={"entities":entities,"regions":{"r":{"anchors":["n00"],"category":"lounge",
                          "label":"lounge","evidence_refs":["f:front"]}},"relations":{}},
                frames={"f":{"views":{"front":{}}}})


def build(data):
    geom=data["geometry"]; semantic=data["semantic"]
    data["decision_graph"]=decision_graph(geom["nodes"],geom["edges"],semantic["entities"],
        region_anchors={rid:r["anchors"] for rid,r in semantic["regions"].items()})
    return data


def test_sparse_anchors_and_unchanged_approaches():
    data=fixture(); before=deepcopy(data)
    geom=data["geometry"]; semantic=data["semantic"]
    legacy=decision_graph(deepcopy(geom["nodes"]),geom["edges"],deepcopy(semantic["entities"]))
    build(data)
    high=data["decision_graph"]; entities=semantic["entities"]
    assert_connected_graph(geom["nodes"],geom["edges"],high)
    assert "n00" in high["nodes"]
    assert entities["sofa"]["decision_anchor"] in high["nodes"]
    assert entities["cup"]["decision_anchor"] is None
    assert entities["unknown"]["navigation_role"]=="local_object"
    assert len(high["nodes"]) < len(legacy["nodes"])
    for eid,obj in entities.items():
        assert obj["targets"]==before["semantic"]["entities"][eid]["targets"]
        assert obj["coarse_anchor"] in high["nodes"]
        costs,_=graph_distances(geom["nodes"],geom["edges"],obj["coarse_anchor"])
        assert any(t["node"] in costs for t in obj["targets"])  # reachability, not high-layer spacing
    assert geom["edges"]==before["geometry"]["edges"]


def test_near_only_target_scope_and_coarse_hints():
    data=build(fixture())
    cfg={"evidence":{"allow_local_candidates":False,"max_route_m":18.,"max_moves":30,
                     "nearby_approach_m":.85,"history_compact":4,"history_full":12}}
    planner=Planner(data,[],cfg,policy="map_only")
    cup=planner.entities["cup"]; sofa=planner.entities["sofa"]
    costs,_=graph_distances(planner.nodes,planner.edges,"n00")
    planner.update_target_scope(costs)
    assert query_anchors(planner,"Wait by the cup.")==({"r"},{cup["coarse_anchor"]})
    assert planner.coarse_object_hints[cup["coarse_anchor"]]
    assert all(not any(t["entity"]=="cup" for t in planner.place(n)["targets"]) for n in planner.nodes)
    assert {n for n in planner.nodes if any(t["entity"]=="sofa" for t in planner.place(n)["targets"])}=={sofa["decision_anchor"]}
    # Candidate generation must not bring back a distant low-level node through
    # the fine resolution or cross-region fallback.
    goals={n:(d,"n00",graph_distances(planner.nodes,planner.edges,"n00")[1]) for n,d in costs.items() if d>=.6}
    with patch.object(planner,"steerable",return_value=True):
        proposals,_=planner.mapped_routes(planner.nodes["n00"]["position"],[0,0,1],None,"n00",goals,
                                         {cup["coarse_anchor"]},"fine")
    assert (set(proposals)-planner.high) <= {n for n,d in costs.items() if d<=2.3}
    event={"type":"approach_landmark","entity":"cup","label":"cup"}
    assert scoped_events(planner,[event])==[]
    proxy=cup["coarse_anchor"]
    candidate={"id":"A","kind":"known","goal":proxy,"path":[planner.nodes[proxy]["position"]],
               "distance_m":4.,"direction":"straight","destination":planner.place(proxy),
               "regions":["r"],"evidence":[event],"onward":[]}
    packet=decision_input(planner,None,planner.nodes["n00"]["position"],[0,0,1],[candidate],
                          {"movements":[]},"Wait by the cup.","full","region_topology")
    assert packet["candidates"][0]["coarse_target_hints"]
    assert packet["candidates"][0]["events"]==[]
    assert not any(t["entity"]=="cup" for t in packet["candidates"][0]["at_destination"])
    near,_=graph_distances(planner.nodes,planner.edges,"n08")
    planner.update_target_scope(near)
    assert query_anchors(planner,"Wait by the cup.")==({"r"},{"n08","n09","n10"})
    assert planner.coarse_object_hints=={}
    assert scoped_events(planner,[event])==[event]
    assert any(t["entity"]=="cup" for t in planner.place("n08")["targets"])
    # Distance is on verified routes, not Euclidean proximity across a wall.
    planner.update_target_scope({"n08":2.31,"n09":2.3})
    assert query_anchors(planner,"Wait by the cup.")==({"r"},{"n09"})
    assert not any(t["entity"]=="cup" for t in planner.place("n08")["targets"])


def test_review_role_requires_visual_confirmation():
    data=fixture()
    review=dict(scene="test",region_updates={"r":{"category":"lounge","status":"confirmed",
                "evidence_refs":["f:front"]}},entity_updates={"sofa":{"status":"confirmed",
                "navigation_role":"global_landmark","evidence_refs":["f:front"]}},
                new_entities={},relations=[],revisit_requests=[])
    assert validate_review(review,data,[])==review
    for role,status in [("global_landmark","uncertain"),("global_landmark","rejected"),("anything","confirmed")]:
        bad=deepcopy(review);bad["entity_updates"]["sofa"].update(navigation_role=role,status=status)
        with pytest.raises(ValueError):
            validate_review(bad,data,[])


def test_core_vocabulary_automatically_creates_high_landmarks_not_every_object():
    data=fixture()
    geom=data["geometry"];objects=data["semantic"]["entities"]
    sofa=objects["sofa"]
    sofa.update(navigation_role="local_object",status="multi_view_detection",
                detector_evidence={"tier":"reliable"})
    # A confirmed non-core object may still be found locally, but cannot
    # independently generate an important high-level navigation point.
    objects["cup"]["navigation_role"]="global_landmark"
    objects["unknown"].update(category="chair",status="unconfirmed_detection",
                              detector_evidence={"tier":"candidate"})
    objects["desk"]=deepcopy(sofa)
    objects["desk"].update(category="desk",requires_gpt_confirmation=True)
    objects["curtain"]=deepcopy(sofa)
    objects["curtain"].update(category="curtain",requires_gpt_confirmation=True,status="confirmed")
    high=decision_graph(geom["nodes"],geom["edges"],objects,
        region_anchors={"r":["n00"]},core_landmarks=True)
    assert objects["sofa"]["navigation_role"]=="global_landmark"
    assert objects["sofa"]["decision_anchor"] in high["nodes"]
    assert objects["curtain"]["decision_anchor"] in high["nodes"]
    for eid in ("cup","unknown","desk"):
        assert objects[eid]["navigation_role"]=="local_object"
        assert objects[eid]["decision_anchor"] is None
    assert_connected_graph(geom["nodes"],geom["edges"],high)


def test_whole_map_review_cannot_modify_unselected_detector_objects():
    data=fixture()
    data["source"]["object_label_source"]="sam31_fixed"
    review=dict(scene="test", region_updates={"r":{"category":"lounge","status":"confirmed",
        "evidence_refs":["f:front"]}},entity_updates={"sofa":{"status":"confirmed",
        "evidence_refs":["f:front"]}},new_entities={},relations=[],revisit_requests=[])
    assert validate_review(review,data,[],allowed_entity_ids=["sofa"])==review
    with pytest.raises(ValueError,match="selected review entities"):
        validate_review(review,data,[],allowed_entity_ids=["cup"])
