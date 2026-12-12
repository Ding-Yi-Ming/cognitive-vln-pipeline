"""Regression coverage for broad GPT-confirmed navigation entrances."""
import unittest
from unittest.mock import patch
import numpy as np

from cognitive_vln.v2.geometry import Floor
from cognitive_vln.v3.portal_discovery import PROTOCOL, validate_discoveries, discovery_batches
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
