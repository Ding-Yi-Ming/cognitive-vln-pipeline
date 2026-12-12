"""Regression coverage for broad GPT-confirmed navigation entrances."""
import unittest
from unittest.mock import patch
import numpy as np

from cognitive_vln.v2.geometry import Floor
from cognitive_vln.v3.portal_discovery import (PROTOCOL, validate_discoveries, discovery_batches,
    joint_inventory, validate_joint_discoveries, run_discovery)
from cognitive_vln.v3.portal_review import bind_structural_portals, portal_label, _binding
from cognitive_vln.v3.portal_photo_confirmation import validate_confirmation, distinct_views


class PortalDiscoveryTests(unittest.TestCase):
    def test_open_transition_without_edge_is_valid(self):
        f=Floor(0,0.,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        shown={"floor":0,"candidate_categories":{"r":"living room","s":"dining room"},
               "views":[{"ref":"f:front"}],"edges":{}}
        row={"cell":[5,4],"connects":["r","s"],"description":"open dining entrance",
             "evidence_refs":["f:front"],"edge":None}
        records=validate_discoveries({"portals":[row]},shown,{}, {0:f})
        self.assertEqual(records[0]["kind"],"portal")
        self.assertIsNone(records[0]["edge"])
        self.assertEqual(portal_label(records[0]),"open dining entrance")

    def test_map_only_entrance_has_concrete_world_position(self):
        f=Floor(0,0.,.1,(10,-5),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        shown={"floor":0,"candidate_categories":{"r":"living room","s":"dining room"},"views":[]}
        row={"cell":[3,4],"connects":["r","s"],"description":"open entrance","evidence_refs":[]}
        result=validate_discoveries({"portals":[row]},shown,{}, {0:f})[0]
        np.testing.assert_allclose(result["position"],f.xyz((3,4)))
        self.assertEqual(result["position_source"],"gpt_map_grid")
        self.assertEqual(result["evidence_refs"],[])
        with self.assertRaises(ValueError):
            validate_discoveries({"portals":[{**row,"cell":[10,4]}]},shown,{}, {0:f})

    def test_map_only_creates_one_batch_per_layer_without_photos(self):
        f=Floor(0,0.,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        data={"floor_maps":[{}],"semantic":{"regions":{"a":{"floor":0},"b":{"floor":0}}}}
        with patch("cognitive_vln.v3.portal_discovery.Floor.load",return_value=f):
            _,batches,missing=discovery_batches(data,None,None,32,0)
        self.assertEqual(list(batches.values()),[(0,None,[])])
        self.assertEqual(missing,[])

    def test_confirmation_requires_two_distinct_actual_views_and_retains_location(self):
        f=Floor(0,0.,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        shown={"floor":0,"candidate_categories":{"r":"bathroom"},
               "views":[{"ref":"a:front"},{"ref":"b:front"},{"ref":"c:front"}]}
        record={"cell":[3,4],"position":f.xyz((3,4)),"connections":["r"]}
        camera={"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.]}
        picked=[(0.,"a:front",None,camera,["r"]),
                (0.,"b:front",None,{**camera,"position":[1.,1.,0.]},["r"]),
                (0.,"c:front",None,camera,["r"])]
        self.assertEqual(len(distinct_views(picked)),2)
        row={"status":"confirmed","cell":[4,4],"connects":["r"],
             "description":"shower entrance","evidence_refs":["a:front","b:front"]}
        result=validate_confirmation(row,record,picked,shown,f)["portal"]
        np.testing.assert_allclose(result["position"],f.xyz((4,4)))
        self.assertEqual(result["photo_evidence_count"],2)
        self.assertEqual(result["discovery_cell"],[3,4])
        for refs in ([],["a:front"],["a:front","a:front"],
                     ["a:front","c:front"],["a:front","missing:front"]):
            with self.assertRaises(ValueError):
                validate_confirmation({**row,"evidence_refs":refs},record,picked,shown,f)
        result=validate_confirmation({"status":"insufficient","evidence_refs":["a:front"]},
                                     record,picked,shown,f)
        self.assertEqual(result["status"],"insufficient")

    def test_joint_annotation_accepts_cross_layer_connections_and_requires_two_views(self):
        f=Floor(0,0.,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        g=Floor(1,.48,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        maps=[{"floor":0,"candidate_categories":{"r":"bathroom"}},
              {"floor":1,"candidate_categories":{"s":"shower"}}]
        a=(0.,"a:front",None,{"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.]},["r"])
        b=(0.,"b:front",None,{"position":[1.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.]},["s"])
        duplicate=(0.,"c:front",None,{"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,-1.]},["r"])
        picked,by_floor=joint_inventory({"a":(0,None,[a]),"b":(1,None,[a,b,duplicate])})
        self.assertEqual(len(picked),3)
        self.assertEqual(by_floor[1],["a:front","b:front","c:front"])
        row={"floor":0,"cell":[3,4],"connects":["r","s"],"description":"shower entrance",
             "status":"confirmed","evidence_refs":["a:front","b:front"]}
        confirmed,pending=validate_joint_discoveries({"portals":[row]},maps,picked,{0:f,1:g})
        self.assertEqual(len(confirmed),1)
        self.assertFalse(pending)
        self.assertEqual(next(iter(confirmed.values()))["connections"],["r","s"])
        confirmed,pending=validate_joint_discoveries({"portals":[{**row,"evidence_refs":["a:front","c:front"]}]},maps,picked,{0:f,1:g})
        self.assertFalse(confirmed)
        self.assertEqual(len(pending),1)

    def test_whole_scene_uses_one_gpt_request(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        f=Floor(0,0.,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        g=Floor(1,.48,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        a=(0.,"a:front",None,{"position":[0.,1.,0.]},["r"])
        b=(0.,"b:front",None,{"position":[1.,1.,0.]},["s"])
        data={"source":{"scene":"test"},"semantic":{"regions":{"r":{"floor":0},"s":{"floor":1}}}}
        response={"portals":[{"floor":0,"cell":[3,4],"connects":["r","s"],
                  "description":"entrance","status":"confirmed","evidence_refs":["a:front","b:front"]}]}
        def render(data,floor,rows,path,known=None,**kwargs):
            return {"floor":floor.id,"candidate_categories":{("r" if floor.id==0 else "s"):"room"}}
        with TemporaryDirectory() as dest, patch("cognitive_vln.v3.portal_discovery.discovery_batches",
             return_value=({0:f,1:g},{"a":(0,None,[a]),"b":(1,None,[b])},[])), patch(
             "cognitive_vln.v3.portal_discovery.render_global_map",side_effect=render), patch(
             "cognitive_vln.v3.portal_discovery.render_numbered_photos",return_value=[Path("a.jpg"),Path("b.jpg")]), patch(
             "cognitive_vln.v3.portal_discovery.MappingTeacher") as factory:
            teacher=factory.return_value
            teacher.json_request.return_value=response
            teacher.calls=1;teacher.cache_hits=0
            result=run_discovery(data,Path(dest),{"review":{}},Path(dest))
            teacher.json_request.assert_called_once()
            self.assertEqual(len(teacher.json_request.call_args.args[1]["maps"]),2)
            self.assertEqual(len(teacher.json_request.call_args.args[1]["views"]),2)
            self.assertEqual(result["requests"],1)
            self.assertEqual(result["photo_confirmation"]["requests"],0)
            self.assertEqual(len(data["semantic"]["portal_reviews"]),1)

    def test_entrance_view_coverage_precedes_generic_room_coverage(self):
        from cognitive_vln.v3.portal_view_selection import greedy_multiview
        rows=[(0.,str(i),None,{"position":p},[]) for i,p in enumerate(
            ([0.,1.,0.],[1.,1.,0.],[2.,1.,0.],[3.,1.,0.]))]
        targets=[{"kind":"crossing_hint"},{"kind":"interior"},{"kind":"perimeter"}]
        quality=np.array([[.8,0.,0.],[.8,0.,0.],[0.,1.,1.],[0.,1.,1.]])
        rays=np.array([[[1.,0.]]*3,[[0.,1.]]*3,[[1.,0.]]*3,[[0.,1.]]*3])
        chosen,count=greedy_multiview(rows,targets,quality,rays,2)
        self.assertEqual(chosen,[0,1])
        self.assertEqual(count.tolist(),[2,0,0])

    def test_first_view_for_each_entrance_precedes_second_view(self):
        from cognitive_vln.v3.portal_view_selection import greedy_multiview
        rows=[(0.,str(i),None,{"position":p},[]) for i,p in enumerate(
            ([0.,1.,0.],[1.,1.,0.],[2.,1.,0.]))]
        targets=[{"kind":"crossing_hint"},{"kind":"crossing_hint"},{"kind":"interior"}]
        quality=np.array([[1.,0.,.8],[.9,0.,0.],[0.,.6,.8]])
        rays=np.array([[[1.,0.]]*3,[[0.,1.]]*3,[[-1.,0.]]*3])
        chosen,count=greedy_multiview(rows,targets,quality,rays,2)
        self.assertEqual(chosen,[0,2])
        self.assertEqual(count.tolist(),[1,1,2])

    def test_gpt_portal_without_geometry_is_retained(self):
        record={"kind":"portal","floor":0,"cell":[3,4],"position":[.35,0.,.45],
                "connections":["r"],"description":"shower entrance","evidence_refs":["f:front"],"edge":None}
        data={"geometry":{"nodes":{},"edges":{}},"semantic":{
            "regions":{"r":{"portals":[]}},"relations":{},"portal_discovery_protocol":PROTOCOL,
            "portal_reviews":{"p":record}}}
        with patch("cognitive_vln.v3.portal_review.crossing_candidates",return_value={}):
            self.assertEqual(bind_structural_portals(data),[])
        p=data["semantic"]["portals"]["p"]
        self.assertEqual(p["binding_status"],"semantic_only")
        self.assertEqual(p["geometry_edges"],[])
        self.assertEqual(data["semantic"]["regions"]["r"]["portals"],["p"])
        self.assertIn("p",data["semantic"]["unbound_portals"])
        self.assertEqual(data["geometry"],{"nodes":{},"edges":{}})

    def test_crossing_near_threshold_is_not_rejected_at_four_cm(self):
        geometry={"nodes":{"a":{"position":[-.6649,0.,0.],"regions":["r"]},
                           "b":{"position":[.0285,0.,0.],"regions":["s"]}},
                  "edges":{"a>b":{"from":"a","to":"b","path":[[-.6649,0.,0.],[.0285,0.,0.]]}}}
        bound=_binding([0.,0.,0.],"a>b",{"a>b":[0.,0.,0.]},geometry)
        self.assertIsNotNone(bound)
        self.assertEqual(bound["anchors"],["a","b"])

    def test_invalid_map_reference_is_not_semantic_veto(self):
        f=Floor(0,0.,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        shown={"floor":0,"candidate_categories":{"r":"bathroom"},"views":[{"ref":"f:front"}],"edges":{}}
        row={"cell":[4,4],"connects":["r"],"description":"bathroom entrance",
             "evidence_refs":["f:front"],"edge":"nonexistent"}
        self.assertIsNone(validate_discoveries({"portals":[row]},shown,{}, {0:f})[0]["edge"])


if __name__=="__main__":
    unittest.main()
