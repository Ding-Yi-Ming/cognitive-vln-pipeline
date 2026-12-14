"""Offline region partition tests with no simulator, model or official ground truth."""
from copy import deepcopy
import unittest

import numpy as np

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.region_refine import (connected, partition, select_views, split_region,
                                             validate_review)


def fixture():
    # Two small rooms joined by one actual narrow corridor. The remaining cells
    # are occupied, and only explicitly verified neighbor links may be traversed.
    free=np.zeros((9,5),dtype=bool)
    free[:4,:]=True; free[5:,:]=True; free[4,2]=True
    links=set()
    for x,z in zip(*np.where(free)):
        for dx,dz in ((1,0),(0,1)):
            q=(int(x+dx),int(z+dz))
            if q[0]<9 and q[1]<5 and free[q]:
                links.add(tuple(sorted(((int(x),int(z)),q))))
    clear=np.where(free,.40,0.);clear[4,2]=.12
    floor=Floor(0,0.,.25,(0,0),free,~free,clear,free,links=links)
    nodes={n:{"cell":list(p),"position":floor.xyz(p),"floor":0,"clearance_m":float(clear[p])}
           for n,p in (("a",(1,1)),("b",(2,3)),("c",(6,1)),("d",(7,3)))}
    index={"f1:front":"a","f2:front":"b","f3:front":"c","f4:front":"d","f1:left":"a"}
    parent={"nodes":list(nodes),"cells":[list(map(int,p)) for p in np.argwhere(free)],
            "floor":0,"anchors":["a"],"evidence_refs":list(index),"label":"suite","category":"suite"}
    patch={"parts":[{"category":"bedroom","features":[],"status":"confirmed","evidence_refs":["f1:front","f2:front"]},
                    {"category":"bathroom","features":[],"status":"confirmed","evidence_refs":["f3:front","f4:front"]}],
           "boundary_kind":"doorway","boundary_evidence":["f2:front","f3:front"]}
    data={"source":{"scene":"fixture"},"semantic":{"regions":{"r":parent}},"geometry":{"nodes":nodes}}
    return floor,nodes,index,parent,patch,data


class RegionRefinementTests(unittest.TestCase):
    def test_split_preserves_cells_nodes_and_connectivity(self):
        f,nodes,index,parent,patch,data=fixture()
        old=deepcopy(parent)
        children=split_region("r",parent,patch,f,nodes,index)
        self.assertEqual(len(children),2)
        self.assertEqual(parent,old)
        sets=[{tuple(v) for v in c["cells"]} for c in children.values()]
        self.assertEqual(set.union(*sets),{tuple(v) for v in parent["cells"]})
        self.assertFalse(sets[0]&sets[1])
        for cells in sets:
            self.assertTrue(connected(f,cells))
        self.assertEqual([c["category"] for c in children.values()],["bedroom","bathroom"])
        self.assertEqual(children["r.part_01"]["nodes"],["a","b"])
        self.assertEqual(children["r.part_02"]["nodes"],["c","d"])
        self.assertEqual(children["r.part_01"]["evidence_refs"],["f1:front","f2:front","f1:left"])

    def test_multiple_views_same_station_do_not_create_room(self):
        f,nodes,index,parent,patch,_=fixture()
        patch["parts"][1]["evidence_refs"]=["f1:left","f3:front"]
        with self.assertRaisesRegex(ValueError,"same observation station"):
            split_region("r",parent,patch,f,nodes,index)

    def test_unobserved_connection_does_not_become_region(self):
        f,_,_,parent,_,_=fixture()
        f.links={e for e in f.links if not (min(x[0] for x in e)==3 and max(x[0] for x in e)==4)}
        with self.assertRaisesRegex(ValueError,"connected parts"):
            partition(f,parent,[{(1,1)},{(2,3)}])

    def test_disconnected_multi_seed_group_is_rejected(self):
        f,_,_,parent,_,_=fixture()
        # Middle seeds separate two outer seeds of one proposed room.
        seeds=[{(1,1),(7,1)},{(3,2),(5,2)}]
        # Build an unambiguous 1-D fixture to enforce disconnection.
        nav=np.ones((7,1),dtype=bool)
        f=Floor(0,0.,.1,(0,0),nav,~nav,np.ones_like(nav,dtype=float),nav)
        with self.assertRaisesRegex(ValueError,"connected parts"):
            partition(f,{"cells":[[i,0] for i in range(7)]},[{(0,0),(6,0)},{(3,0)}])

    def test_review_cannot_use_unoffered_view_or_unknown_parent(self):
        _,_,index,_,patch,data=fixture()
        review={"scene":"fixture","regions":{"r":patch}}
        self.assertIs(validate_review(review,data,index,list(index)),review)
        with self.assertRaises(ValueError):
            validate_review(review,data,index,["f1:front","f2:front","f3:front"])
        review["regions"]["fake"]=review["regions"].pop("r")
        with self.assertRaises(ValueError):
            validate_review(review,data,index,list(index))

    def test_view_selection_prioritizes_distinct_spatial_stations(self):
        _,_,index,_,_,data=fixture()
        selected=select_views(data,index,limit=4)
        self.assertEqual(len({index[ref] for ref in selected}),4)


def frozen_fixture():
    """Fully connected geometry with a deliberately over-merged semantic basin."""
    from math import dist
    from cognitive_vln.mapping.stair_graph import ELEVATION_CONNECTOR_PROTOCOL
    from cognitive_vln.mapping.semantic import LANDMARK_HIERARCHY_PROTOCOL
    from cognitive_vln.semantic.map import rebuild_semantics
    f,nodes,index,parent,patch,data=fixture()
    parent.update(entities=[],portals=[],features=[],area_m2=round(len(parent["cells"])*f.cell**2,3))
    for n in nodes.values():
        n.update(adjacent=[],roles=["transit"],regions=["r"],entities=[],evidence_refs=[])
    edges={}
    # All path segments traverse the two rooms' observed open connection.
    for a,b,cells in [
        ("a","b",[(1,1),(1,2),(2,2),(2,3)]),
        ("b","c",[(2,3),(2,2),(3,2),(4,2),(5,2),(6,2),(6,1)]),
        ("c","d",[(6,1),(6,2),(7,2),(7,3)]),
    ]:
        for start,end,path in [(a,b,cells),(b,a,cells[::-1])]:
            pts=[f.xyz(c) for c in path];eid=f"{start}>{end}"
            edges[eid]={"from":start,"to":end,"path":pts,
                        "length_m":sum(dist(p,q) for p,q in zip(pts,pts[1:])),
                        "clearance_m":.12}
            nodes[start]["adjacent"].append(eid)
    data["geometry"]["edges"]=edges
    data["semantic"].update(entities={},relations={})
    data.update(schema_version=7,floor_maps=[f.dictionary()],
                settings={"geometry_mode":"sensor_connected","robot_clearance_m":.1},
                exploration_audit={"ready":True,"reference_used":False,
                    "completion_claim":"task_integrated_then_global_sensor_evidence_only"})
    data["source"].update(uses_reference_geometry=False,whole_map_review_mode="gpt",
        task_mapping_protocol="task_integrated_semantic_then_global_v3",
        elevation_connector_protocol=ELEVATION_CONNECTOR_PROTOCOL,
        landmark_hierarchy_protocol=LANDMARK_HIERARCHY_PROTOCOL)
    rebuild_semantics(data,[f])
    return data,index,{"scene":"fixture","regions":{"r":patch}}


def test_actual_refinement_stage_and_connection_without_door(tmp_path):
    from unittest.mock import Mock, patch
    from cognitive_vln.semantic import region_refine
    from cognitive_vln.semantic.annotation import audit_region_connectivity, bind_automatic_relations
    from cognitive_vln.semantic.navigation import Planner
    from cognitive_vln.semantic.map_only_retrieval import decision_input
    import pytest
    data,index,review=frozen_fixture()
    teacher=Mock(spec=region_refine.MappingTeacher)
    teacher.json_request.return_value=review
    with patch.object(region_refine,"prepare",return_value=({"selected_view_refs":list(index)},[],index)), \
            patch.object(region_refine,"MappingTeacher",return_value=teacher):
        refined=region_refine.run_refinement(data,tmp_path,[],tmp_path,{"max_calls_total":1})
    teacher.accept_review.assert_called_once()
    assert refined["region_refinement"]["after_regions"]==2
    audit=refined["region_connectivity_audit"]
    assert audit["connected"] and audit["connection_pairs"]==1
    assert audit["directed_cross_region_edges"]==2
    assert audit["regions_with_high_level_anchor"]==2
    assert (tmp_path/"region_connectivity_audit.json").exists()
    assert refined["geometry"]["edges"].keys()==data["geometry"]["edges"].keys()
    assert not refined["semantic"]["entities"]
    # The same connection remains after removing a visual door annotation.
    semantic=refined["semantic"]; nodes=refined["geometry"]["nodes"]; edges=refined["geometry"]["edges"]
    door={"threshold":"b","evidence_refs":["f2:front"],"connections":[]}
    with_door=bind_automatic_relations(nodes,edges,{"door":door},semantic["regions"])
    assert any(r["type"]=="connected_by_door" for r in with_door.values())
    semantic["relations"]=bind_automatic_relations(nodes,edges,{},semantic["regions"])
    assert audit_region_connectivity(refined)["directed_cross_region_edges"]==2
    # Feed the real map-only text retrieval path, not just the graph.
    planner=Planner(refined,[],{"evidence":{"history_full":12,"history_compact":4}},policy="map_only")
    packet=decision_input(planner,None,nodes["a"]["position"],[0,0,1],[],
                          {"movements":[]},"Go to the bathroom.","compact","region_topology")
    assert packet["environment"]["region_network"]==[
        {"from":"bedroom","to":"bathroom","connection":"verified passage","from_id":"r.part_01","to_id":"r.part_02"}]
    bad=deepcopy(refined); bad["semantic"]["relations"].clear()
    with pytest.raises(ValueError,match="physical crossing missing"):
        audit_region_connectivity(bad)
    bad=deepcopy(refined)
    next(iter(bad["semantic"]["relations"].values()))["edges"].append("a>b")
    with pytest.raises(ValueError,match="without a verified cross-region edge"):
        audit_region_connectivity(bad)


def test_reject_child_with_disconnected_navigation_subgraph():
    from cognitive_vln.semantic.region_refine import split_region
    import pytest
    f,nodes,index,parent,patch,_=fixture()
    for n in nodes.values():
        n["adjacent"]=[]
    with pytest.raises(ValueError,match="child navigation graph"):
        split_region("r",parent,patch,f,nodes,index,{})


if __name__=="__main__":
    unittest.main()
