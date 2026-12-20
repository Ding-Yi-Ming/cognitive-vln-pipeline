"""Build-time target bindings use observed visibility, not ground rays."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.annotation import approach_clear
from cognitive_vln.semantic.compact_map import compact_navigation_map
from cognitive_vln.semantic.map import Observations, make_entity


def fixture(tmp_path):
    free=np.ones((50,50),dtype=bool)
    occupied=np.zeros_like(free)
    # Cabinet footprint in front of the sink. It cannot be walked through;
    # it does not block an eye-height sightline to the basin.
    occupied[19:23,9:15]=True
    free[occupied]=False
    floor=Floor(0,0.,.1,(0,-50),free,occupied,np.ones_like(free,dtype=float),free)
    nodes={
        "observed":{"position":[2.05,0.,-.95],"floor":0,"adjacent":["observed>closer"],"regions":["bathroom"]},
        "closer":{"position":[2.05,0.,-1.65],"floor":0,"adjacent":["closer>observed"],"regions":["bathroom"]},
        "unseen":{"position":[2.75,0.,-3.95],"floor":0,"adjacent":["unseen>closer"],"regions":["other"]},
    }
    camera={"position":[2.05,1.25,-.95],"rotation_xyzw":[0.,0.,0.,1.],
            "fx":32.,"fy":32.,"cx":31.5,"cy":31.5}
    frames={"f":{"pose":{"position":[2.05,0.,-.95]},"views":{
        "front":{"camera":camera,"depth":"depth.npz"}}}}
    target=[2.05,.75,-3.95]
    obs=Observations(frames,tmp_path,nodes,[floor])
    return obs,target,floor


def entity(obs,target):
    return make_entity("sink","sink","sink",[],target,["f:front"],obs,
                       "multi_view_detection","sam31_depth")


class VisibleApproachTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp_path=Path(temp.name)

    def test_registered_visible_node_is_eligible_without_object_distance_gate(self):
        obs,target,floor=fixture(self.tmp_path)
        # Raw depth not available (e.g. RGB-only map archive). Keep the real
        # registered observation; do not invent a closer viewpoint.
        assert not approach_clear(floor,target,obs.nodes["observed"]["position"])
        result=entity(obs,target)
        assert result["anchor"]=="observed"
        assert result["targets"][0]["object_range_m"]==3.0
        assert result["targets"][0]["visibility_method"]=="registered_observation"
        assert result["region"] is None  # region cells are bound at semantic rebuild


    def test_depth_supported_closer_node_wins_even_with_occupied_object_footprint(self):
        obs,target,floor=fixture(self.tmp_path)
        obs.depths["f:front"]=np.full((64,64),3.,dtype=np.float32)
        assert not approach_clear(floor,target,obs.nodes["closer"]["position"])
        result=entity(obs,target)
        assert result["anchor"]=="closer"
        assert result["targets"][0]["visibility_method"]=="rgbd_sightline"
        # No distance threshold to target; no geometry-only unseen candidate.
        assert result["targets"][0]["object_range_m"]==2.3
        assert result["views"][0]["node"]=="observed"
        assert result["targets"][0]["evidence_ref"]=="f:front"


    def test_occluded_or_unobserved_closer_node_not_invented(self):
        obs,target,_=fixture(self.tmp_path)
        # A closer surface obstructs the candidate ray in the registered view.
        obs.depths["f:front"]=np.full((64,64),.3,dtype=np.float32)
        result=entity(obs,target)
        assert result["anchor"]=="observed"
        assert not obs.depth_visible("f:front","closer",target)


    def test_unlocalized_detection_stays_view_only(self):
        obs,_,_=fixture(self.tmp_path)
        result=entity(obs,None)
        assert result["views"] and not result["targets"] and result["anchor"] is None


    def test_non_traversable_view_landing_not_used(self):
        obs,target,floor=fixture(self.tmp_path)
        obs.nodes["observed"]["adjacent"]=[]
        obs.nodes["closer"]["adjacent"]=[]
        assert not entity(obs,target)["targets"]


    def multi_view_fixture(self, lateral=1.5):
        obs,_,_=fixture(self.tmp_path)
        obs.nodes.clear(); obs.frames.clear()
        # Three distinct positions on the same long side, one redundant
        # viewpoint and a farther point on the same ray from the object.
        # At 2 m range, 1.5 m lateral separation clears the 35 degree gate.
        for node,x,z in [("middle",2.,-1.),("left",2.-lateral,-1.),
                         ("right",2.+lateral,-1.),("duplicate",2.1,-1.),
                         ("farther",2.,-.2)]:
            pos=[x,0.,z]
            obs.nodes[node]={"position":pos,"floor":0,"adjacent":["linked"],"regions":["room"]}
            obs.frames[node]={"pose":{"position":pos},"views":{"front":{"camera":{
                "position":[x,1.25,z],"rotation_xyzw":[0.,0.,0.,1.],
                "fx":32.,"fy":32.,"cx":31.5,"cy":31.5},"depth":node+".npz"}}}
        refs=[n+":front" for n in obs.nodes]
        return obs,refs,[2.,.75,-3.]

    def exported_nodes(self, obs, result):
        data = dict(geometry=dict(nodes=obs.nodes, edges={}), decision_graph=dict(nodes=[], edges={}),
                    semantic=dict(entities={"object": result}, regions={}))
        obj = compact_navigation_map(data)["semantic"]["entities"]["object"]
        return {t["node"] for t in obj["targets"]}

    def test_long_object_keeps_both_ends_without_redundant_nodes(self):
        obs,refs,pos=self.multi_view_fixture()
        detections=[{"frame":r,"values":{"center_xyz":pos,
                      "bounds_xyz":[[.6,.3,-3.2],[3.4,1.,-2.8]]}} for r in refs]
        result=make_entity("sofa","sofa","sofa",[],pos,refs,obs,"multi_view_detection",
                           "sam31_depth",detections=detections)
        self.assertEqual(result["anchor"],"middle")
        self.assertEqual({t["node"] for t in result["targets"]},set(obs.nodes))
        self.assertEqual(self.exported_nodes(obs, result), {"left","middle","right"})
        self.assertEqual([t["approach_role"] for t in result["targets"]],
                         ["primary"]+["alternative"]*4)
        self.assertEqual(len(result["views"]),5)
        self.assertEqual(len(result["evidence_refs"]),5)

    def test_close_angles_on_one_side_stay_suppressed(self):
        obs,refs,pos=self.multi_view_fixture(lateral=1.)
        detections=[{"frame":r,"values":{"center_xyz":pos,
                      "bounds_xyz":[[.6,.3,-3.2],[3.4,1.,-2.8]]}} for r in refs]
        result=make_entity("sofa","sofa","sofa",[],pos,refs,obs,"multi_view_detection",
                           "sam31_depth",detections=detections)
        self.assertEqual(len(result["targets"]),5)
        self.assertEqual(self.exported_nodes(obs, result), {"middle"})

    def test_small_object_uses_the_same_direction_rule(self):
        obs,refs,pos=self.multi_view_fixture()
        detections=[{"frame":r,"values":{"center_xyz":pos,
                      "bounds_xyz":[[1.8,.6,-3.2],[2.2,.8,-2.8]]}} for r in refs]
        result=make_entity("cup","cup","cup",[],pos,refs,obs,"multi_view_detection",
                           "sam31_depth",detections=detections)
        self.assertEqual(self.exported_nodes(obs, result), {"left","middle","right"})

    def test_fused_bed_retains_more_than_six_observed_approaches(self):
        obs,_,_=fixture(self.tmp_path)
        obs.nodes.clear(); obs.frames.clear()
        pos=[2.5,.75,-2.5]
        # Eight distinct registered positions surrounding one fused bed,
        # rather than eight independently detected furniture fragments.
        for i in range(8):
            theta=np.pi*i/4
            x,z=pos[0]+1.65*np.cos(theta),pos[2]+1.65*np.sin(theta)
            node=f"side_{i}"
            point=[float(x),0.,float(z)]
            obs.nodes[node]={"position":point,"floor":0,"adjacent":["linked"],"regions":["room"]}
            obs.frames[node]={"pose":{"position":point},"views":{"front":{"camera":{
                "position":[float(x),1.25,float(z)],"rotation_xyzw":[0.,0.,0.,1.],
                "fx":32.,"fy":32.,"cx":31.5,"cy":31.5},"depth":node+".npz"}}}
        refs=[n+":front" for n in obs.nodes]
        detections=[{"frame":r,"values":{"center_xyz":pos,
                      "bounds_xyz":[[1.45,.3,-3.55],[3.55,1.,-1.45]]}} for r in refs]
        result=make_entity("bed","bed","bed",[],pos,refs,obs,"confirmed",
                           "sam31_depth",detections=detections)
        self.assertEqual({t["node"] for t in result["targets"]},set(obs.nodes))
        self.assertEqual(sum(t["approach_role"]=="primary" for t in result["targets"]),1)
        self.assertEqual(result["anchor"],result["targets"][0]["node"])
        self.assertTrue(all(t["visibility_method"]=="registered_observation" for t in result["targets"]))

    def test_large_extent_cannot_make_an_occluded_alternative_valid(self):
        obs,pos,_=fixture(self.tmp_path)
        # Distinct projected section of the object, within pose-registration
        # range. It would be a representative if its ray were supported.
        pos = [2.05, .75, -2.]  # About 47 degrees between the two candidate directions.
        obs.nodes["closer"]["position"]=[2.75,0.,-1.35]
        obs.depths["f:front"]=np.full((64,64),.3,dtype=np.float32)
        detection={"frame":"f:front","values":{"center_xyz":pos,
                    "bounds_xyz":[[.6,.4,-2.1],[3.4,1.,-1.8]]}}
        from unittest.mock import patch
        with patch.object(obs,"depth_visible",wraps=obs.depth_visible) as visibility:
            result=make_entity("bed","bed","bed",[],pos,["f:front"],obs,
                               "multi_view_detection","sam31_depth",detections=[detection])
        visibility.assert_called_once_with("f:front","closer",pos)
        self.assertEqual([t["node"] for t in result["targets"]],["observed"])

    def test_partial_views_have_extent_even_without_boxes(self):
        obs,refs,pos=self.multi_view_fixture()
        detections=[{"frame":r,"values":{"center_xyz":[x,.75,-3.]}}
                    for r,x in zip(refs,[2.,.6,3.4,2.,2.])]
        result=make_entity("sofa","sofa","sofa",[],pos,refs,obs,
                           "multi_view_detection","sam31_depth",detections=detections)
        self.assertGreaterEqual(len(result["targets"]),2)
        self.assertEqual(result["anchor"],"middle")

