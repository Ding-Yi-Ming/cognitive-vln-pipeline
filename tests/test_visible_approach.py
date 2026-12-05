"""Build-time target bindings use observed visibility, not ground rays."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cognitive_vln.v2.geometry import Floor
from cognitive_vln.v3.annotation import approach_clear
from cognitive_vln.v3.map import Observations, make_entity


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
        assert result["region"]=="bathroom"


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
