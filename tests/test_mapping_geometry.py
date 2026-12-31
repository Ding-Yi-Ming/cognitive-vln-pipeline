from math import dist

import numpy as np

from cognitive_vln.mapping.build import topology_audit
from cognitive_vln.mapping.geometry import Floor, Fusion, geometry, graph_distances
from cognitive_vln.mapping.navigation import line_checked
from cognitive_vln.mapping.semantic import bind, decision_graph, route_events


def floor(mask, walls=None):
    mask = np.asarray(mask,dtype=bool)
    return Floor(0,0.,.1,[0,0],mask,np.zeros_like(mask) if walls is None else walls,
                 np.full(mask.shape,.23),mask.copy())


def test_binding_wall_evidence_is_separate_from_navigation_obstacles():
    from cognitive_vln.semantic.annotation import approach_clear
    layer = floor(np.ones((12, 6), dtype=bool))
    layer.occupied[5, :] = True
    layer.free[5, :] = layer.nav[5, :] = False
    evidence = Fusion(cell=.1).elevation
    near, end = layer.xyz((2, 2)), layer.xyz((8, 2))
    evidence.observe([[.55, y, z] for z in (.15, .25) for y in (.25, .7, 3.3, 3.9, 4.4)])
    layer.record_binding_walls(evidence)
    assert approach_clear(layer, end, near)
    assert not line_checked(layer, near, end)
    evidence.observe([[.55, 1.3, z] for z in (.15, .25)])
    layer.record_binding_walls(evidence)
    restored = Floor.load(layer.dictionary())
    assert not approach_clear(restored, end, near)
    assert not line_checked(restored, near, end)
    assert np.array_equal(restored.nav, layer.nav)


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
