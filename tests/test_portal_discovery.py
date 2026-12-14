"""Regression coverage for broad GPT-confirmed navigation entrances."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.portal_discovery import (PROTOCOL, validate_discoveries, discovery_batches,
    joint_inventory, validate_joint_discoveries, run_discovery, fixed_photo_refs, entrance_photo_pair,
    _near_obstruction)
from cognitive_vln.semantic.portal_review import (bind_structural_portals, portal_label, _binding,
    structural_door_hints)
from cognitive_vln.semantic.portal_photo_confirmation import validate_confirmation, distinct_views


class PortalDiscoveryTests(unittest.TestCase):
    def test_joint_context_regions_are_not_endpoints(self):
        f=Floor(0,0.,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        categories={"room":"bathroom","step":"bathroom","other":"sitting area"}
        picked=[(0.,str(i),None,{"position":[float(i),1.,0.]},[]) for i in range(2)]
        row={"floor":0,"cell":[3,4],"connects":["room"],"context_regions":["room","step","other","step"],
             "description":"shower entrance","status":"confirmed","evidence_refs":["0","1"]}
        incomplete={**row,"status":"insufficient","evidence_gap":"only one view","evidence_refs":["0"]}
        confirmed,pending=validate_joint_discoveries({"portals":[row,incomplete]},
            [{"floor":0,"candidate_categories":categories}],picked,{0:f})
        self.assertEqual(next(iter(pending.values()))["evidence_gap"],"only one view")
        self.assertEqual(next(iter(confirmed.values()))["context_regions"],["step","other"])
        sem={"regions":{rid:{"portals":[]} for rid in categories},"relations":{},
             "portal_discovery_protocol":PROTOCOL,"portal_reviews":confirmed}
        data={"geometry":{"nodes":{},"edges":{}},"semantic":sem}
        with patch("cognitive_vln.semantic.portal_review.crossing_candidates",return_value={}):
            bind_structural_portals(data)
        self.assertEqual(sem["regions"]["room"]["portals"],list(confirmed))
        self.assertEqual(sem["regions"]["step"]["portals"],[])
        self.assertEqual(sem["regions"]["other"]["portals"],[])
        self.assertEqual(next(iter(sem["portals"].values()))["scope"],"within_region")

    def test_legacy_multi_region_does_not_advertise_unverified_destinations(self):
        p={"kind":"portal","position":[0.,0.,0.],"floor":0,"connections":["a","b","c"],
           "binding_status":"semantic_only","geometry_edges":[]}
        planner=SimpleNamespace(nodes={"n":{"floor":0,"regions":["a"]}},
            regions={r:{"label":r} for r in p["connections"]},data={"semantic":{"portals":{"p":p}}})
        def hints():
            return structural_door_hints(planner,"n",[0.,0.,0.],None,lambda *args:"ahead")
        self.assertEqual(hints()[0]["to"],[])
        p.update(geometry_edges=["edge"],bound_regions=["a","c"],binding_status="verified_crossing")
        self.assertEqual(hints()[0]["to"],["c"])
        planner.nodes["n"]["regions"]=["b"]
        self.assertEqual(hints(),[])

    def test_approach_photos_prefer_unobstructed_views_with_standoff(self):
        depth=np.full((20,20),3.)
        wall=np.full((20,20),.13)
        self.assertTrue(_near_obstruction(wall))
        self.assertFalse(_near_obstruction(None))
        self.assertFalse(_near_obstruction(np.zeros_like(wall)))
        self.assertFalse(_near_obstruction(np.hstack([wall,depth])))
        def row(i,z):
            cam={"position":[0.,1.,z],"rotation_xyzw":[0.,0.,0.,1.],
                 "fx":10.,"fy":10.,"cx":10.,"cy":10.,"width":20,"height":20}
            return (float(i),str(i),None,cam,[])
        rows=[row(0,1.),row(1,.5),row(2,1.5),row(3,2.)]
        def loaded(ref):
            return wall if ref=="0" else depth
        picked=entrance_photo_pair(rows,[0.,0.,0.],depth_for=loaded,approach=True)
        self.assertEqual([r[1] for r in picked],["2","3"])
        known=entrance_photo_pair(rows,[0.,0.,0.],["1"],depth_for=loaded,approach=True)
        self.assertEqual(known[0][1],"1")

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
        with patch("cognitive_vln.semantic.portal_discovery.Floor.load",return_value=f):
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

    def test_three_regions_and_bad_row_do_not_lose_good_portals(self):
        f=Floor(0,0.,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        maps=[{"floor":0,"candidate_categories":{"r":"bathroom","s":"shower","t":"step"}}]
        picked=[(0.,str(i),None,{"position":[float(i),1.,0.]},[]) for i in range(2)]
        row={"floor":0,"cell":[3,4],"connects":["r","s","t"],"description":"entrance",
             "status":"confirmed","evidence_refs":["0","1"]}
        errors=[]
        confirmed,pending=validate_joint_discoveries(
            {"portals":[row,{**row,"cell":[999,0]},{**row,"evidence_refs":["0"],"status":"insufficient"}]},
            maps,picked,{0:f},row_errors=errors)
        self.assertEqual(len(confirmed),1)
        self.assertEqual(len(pending),1)
        self.assertEqual(len(errors),1)
        self.assertEqual(next(iter(confirmed.values()))["connections"],["r","s","t"])

    def test_photo_pair_prefers_visible_target_and_distinct_camera(self):
        camera={"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.],
                "fx":100.,"fy":100.,"cx":100.,"cy":100.,"width":200,"height":200}
        rows=[(0.,"away",None,{**camera,"rotation_xyzw":[0.,1.,0.,0.]},[]),
              (1.,"front",None,camera,[]),
              (1.1,"duplicate",None,camera,[]),
              (2.,"second",None,{**camera,"position":[.4,1.,0.]},[])]
        self.assertEqual([r[1] for r in entrance_photo_pair(rows,[0.,0.,-2.])],["front","second"])

    def test_whole_scene_uses_one_gpt_request(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        f=Floor(0,0.,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        g=Floor(1,.48,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        a=(0.,"a:front",None,{"position":[0.,1.,0.]},["r"])
        b=(0.,"b:front",None,{"position":[1.,1.,0.]},["s"])
        data={"source":{"scene":"test"},"semantic":{"regions":{"r":{"floor":0},"s":{"floor":1}}},
              "semantic_observation_audit":{"detector_refs":["a:front","b:front"]}}
        response={"portals":[{"floor":0,"cell":[3,4],"connects":["r","s"],
                  "description":"entrance","status":"confirmed","evidence_refs":["a:front","b:front"]}]}
        def render(data,floor,rows,path,known=None,**kwargs):
            return {"floor":floor.id,"candidate_categories":{("r" if floor.id==0 else "s"):"room"}}
        with TemporaryDirectory() as dest, patch("cognitive_vln.semantic.portal_discovery.discovery_batches",
             return_value=({0:f,1:g},{"a":(0,None,[a]),"b":(1,None,[b])},[])), patch(
             "cognitive_vln.semantic.portal_discovery.render_global_map",side_effect=render), patch(
             "cognitive_vln.semantic.portal_discovery.render_numbered_photos",return_value=[Path("a.jpg"),Path("b.jpg")]), patch(
             "cognitive_vln.semantic.portal_discovery.MappingTeacher") as factory:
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

    def test_door_photo_selection_does_not_fill_a_quota(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        f=Floor(0,0.,.1,(0,0),np.ones((10,10),bool),np.zeros((10,10),bool),
                np.ones((10,10)),np.ones((10,10),bool))
        with TemporaryDirectory() as dest:
            path=Path(dest)/"photo.jpg"
            path.touch()
            camera={"position":[.25,1.,.25],"rotation_xyzw":[0.,0.,0.,1.]}
            refs=["f%d:front"%i for i in range(8)]
            frames={r.split(":")[0]:{"pose":{"position":[.25,0.,.25]},
                     "views":{"front":{"camera":camera,"rgb":"photo.jpg"}}} for r in refs}
            data={"floor_maps":[{}],"geometry":{"nodes":{},"edges":{}},"frames":frames,
                  "semantic":{"regions":{"r":{"floor":0,"cells":[[2,2]],"evidence_refs":refs}}},
                  "semantic_observation_audit":{"detector_refs":refs}}
            rows=[(0.,ref,path,camera,["r"]) for ref in refs[:2]]
            hints={"door":{"floor":0,"candidates":["r"],"edges":{"e":[.25,0.,.25]}}}
            with patch("cognitive_vln.semantic.portal_discovery.Floor.load",return_value=f), patch(
                 "cognitive_vln.semantic.portal_review.crossing_candidates",return_value=hints), patch(
                 "cognitive_vln.semantic.region_boundary_review._view_info",return_value=rows) as retrieve:
                _,batches,missing=discovery_batches(data,Path(dest),None)
                picked,_=joint_inventory(batches)
                self.assertEqual([p[1] for p in picked],refs[:2])
                self.assertEqual(retrieve.call_args.args[5],2)
                self.assertEqual(missing,[])
                # A high explicit cap is not a request to pad the input.
                _,batches,_=discovery_batches(data,Path(dest),None,32,100)
                self.assertEqual(len(joint_inventory(batches)[0]),2)

    def test_fixed_photo_inventory_does_not_expand_to_history(self):
        data={"semantic_observation_audit":{"detector_refs":["a:front","b:front"]},
              "frames":{"other":{"views":{"front":{}}}}}
        self.assertEqual(fixed_photo_refs(data),{"a:front","b:front"})
        with self.assertRaises(ValueError):
            fixed_photo_refs({"frames":data["frames"]})

    def test_gpt_portal_without_geometry_is_retained(self):
        record={"kind":"portal","floor":0,"cell":[3,4],"position":[.35,0.,.45],
                "connections":["r"],"description":"shower entrance","evidence_refs":["f:front"],"edge":None}
        data={"geometry":{"nodes":{},"edges":{}},"semantic":{
            "regions":{"r":{"portals":[]}},"relations":{},"portal_discovery_protocol":PROTOCOL,
            "portal_reviews":{"p":record}}}
        with patch("cognitive_vln.semantic.portal_review.crossing_candidates",return_value={}):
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
