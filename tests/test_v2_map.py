from math import dist

import numpy as np

from cognitive_vln.pipeline.state import TaskState
from cognitive_vln.v2.build import topology_audit
from cognitive_vln.v2.geometry import Floor, Fusion, geometry, graph_distances
from cognitive_vln.v2.navigation import line_checked
from cognitive_vln.v2.retrieval import DecisionEvidenceRetriever
from cognitive_vln.v2.semantic import bind, decision_graph, route_events


def floor(mask, walls=None):
    mask = np.asarray(mask,dtype=bool)
    return Floor(0,0.,.1,[0,0],mask,np.zeros_like(mask) if walls is None else walls,
                 np.full(mask.shape,.23),mask.copy())


def test_uniform_coverage_and_disconnected_wall():
    mask=np.zeros((96,35),dtype=bool)
    mask[2:94,3:30]=True
    mask[47,:]=False
    f=floor(mask,~mask)
    nodes,edges=geometry([f])
    audit=topology_audit([f],nodes,edges)[0]
    assert audit["observed_components"]==audit["graph_components"]==2
    assert audit["max_node_coverage_gap_m"]<=.69
    assert len(nodes)>20 and all(e["clearance_m"]>=.15 for e in edges.values())
    assert not line_checked(f,[2,0,1],[7,0,1])
    for row in nodes.values():
        assert all(n in edges for n in row["adjacent"])


def test_no_diagonal_shortcut_through_occupied_corner():
    mask=np.array([[1,0],[0,1]],dtype=bool)
    f=floor(mask,~mask)
    assert not line_checked(f,f.xyz((0,0)),f.xyz((1,1)))
    _,edges=geometry([f])
    assert not edges


def test_global_graph_has_reachable_routes_longer_than_four_metres():
    mask=np.zeros((95,10),dtype=bool)
    mask[1:92,2:8]=True
    f=floor(mask)
    nodes,edges=geometry([f])
    start=min(nodes,key=lambda n:nodes[n]["position"][0])
    end=max(nodes,key=lambda n:nodes[n]["position"][0])
    assert graph_distances(nodes,edges,start)[0][end]>8


def test_unknown_cells_not_assigned_free_by_malformed_depth():
    fusion=Fusion()
    camera={"position":[0.,1.25,0.],"rotation_xyzw":[0.,0.,0.,1.],"fx":16.,"fy":16.,"cx":15.5,"cy":15.5}
    fusion.observe(np.zeros((32,32)),camera,[0.,0.,0.])
    assert not fusion.finalize()


def test_high_edges_expand_into_geometry_without_intermediate_high_nodes():
    f=floor(np.ones((45,31),dtype=bool))
    nodes,edges=geometry([f])
    rooms,entities,relations=bind(nodes,edges,{},[],{},advanced=False)
    high=decision_graph(nodes,edges,entities)
    assert 0<len(high["nodes"])<len(nodes)
    for e in high["edges"].values():
        path=[edges[k] for k in e["geometry_edges"]]
        assert path[0]["from"]==e["from"] and path[-1]["to"]==e["to"]
        assert all(a["to"]==b["from"] for a,b in zip(path,path[1:]))
        assert not any(a["to"] in high["nodes"] for a in path[:-1])


def test_directions_reverse_geometric_landmark_side():
    a,b=[0.,0.,1.],[0.,0.,-1.]
    nodes={"a":{"regions":[],"roles":[],"entities":["sofa"]},
           "b":{"regions":[],"roles":[],"entities":["sofa"]}}
    entities={"sofa":{"position":[-.65,.20,0.],"category":"couch","aliases":["sofa"],"confidence":.85,
                     "source":"codex_validated_yoloe_depth","evidence_refs":["f01:front"]}}
    edges={"a>b":{"from":"a","to":"b","length_m":dist(a,b)},"b>a":{"from":"b","to":"a","length_m":dist(a,b)}}
    assert route_events(nodes,edges,entities,["a>b"],[a,b])[0]["side"]=="left"
    assert route_events(nodes,edges,entities,["b>a"],[b,a])[0]["side"]=="right"


def test_dynamic_retrieval_preserves_options_alias_stop_and_order():
    state=TaskState("Pass the couch on your left. Stop at the bathroom.",np.array([0.,0.,-1.]),True)
    events=[{"type":"pass_landmark","label":"settee","aliases":["sofa"],"s_m":.35,
             "status":"metric_projection","side":"left"},
            {"type":"enter_region","label":"bathroom","s_m":1.,"status":"inferred"}]
    events+=events[:1]
    events.append({"type":"visible_landmark","label":"generic decorative tile","s_m":.5,"status":"view_bound"})
    def candidate(ident, events, kind="known"):
        return {"id":ident,"goal":ident,"evidence":events,"kind":kind,"direction":"left","distance_m":2.,
                "regions":["bathroom"],"repeat":0,"clearance":.22,"stop_evidence":{"matching_cues":["vanity"]}}
    rows=[candidate("A",events),candidate("B",[]),candidate("C",[],"stop")]
    retriever=DecisionEvidenceRetriever({"events_per_route":1,"details_char_budget":24})
    payload,log=retriever.choose(rows,state,{"region":"living room"})
    assert log["candidate_ids"]==["A","B","C"]
    chosen=payload["choices"][0]["key_events"]
    assert [e["event"] for e in chosen]==["pass_landmark","enter_region"]
    assert chosen[0]["side"]=="left"
    assert log["protected_events"]==log["retained_protected_events"]>0
    assert payload["choices"][-1]["stop_evidence"]["matching_cues"]==["vanity"]
    assert log["retained_events"]<log["original_events"]
