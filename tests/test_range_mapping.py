import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from mapping_joint_fixture import global_catalog
from cognitive_vln.mapping.geometry import Fusion, Floor
from cognitive_vln.mapping.range_observations import capture_clouds, replay_clouds
from cognitive_vln.mapping.hazards import glass_boundary, detector_marks
from cognitive_vln.mapping.ros_slam import traversability_grid


def lattice(x0,x1,z0,z1,y=0):
    return np.array([[x*.1+.05,y,z*.1+.05] for x in range(x0,x1) for z in range(z0,z1)])


class RangeMapping(unittest.TestCase):
    def test_pool_drop_and_lidar_wall_survive_rgbd_ray_clear(self):
        f=Fusion(.1,.1,0,5)
        ground=np.concatenate([lattice(-5,0,-5,5),lattice(5,10,-5,5)])
        drop=lattice(0,5,-5,5,-.65)
        wall=np.array([[.85,.65,z*.1+.05] for z in range(-5,5)])
        f.observe_points(ground,[0,1.25,0],[-.3,0,0],source="ground_depth",raycast=False)
        f.observe_points(drop,[0,1.25,0],[-.3,0,0],source="ground_depth",raycast=False)
        f.observe_points(wall,[0,.50,0],[-.3,0,0],source="lidar",raycast=False)
        # Rays that pass the lower space or hit beyond a glass barrier do not clear it.
        for _ in range(12):
            f.observe_points(np.array([[1.5,.6,.05]]),[-.35,.8,.05],[-.35,0,.05],source="rgbd")
        result=f.finalize()[0]
        for pt in ([.25,0,.05],[.85,0,.05]):
            self.assertTrue(result.blocked[result.index(pt)])
            self.assertFalse(result.nav[result.index(pt)])
        self.assertTrue(result.free[result.index([-.25,0,.05])])

    def test_missing_ground_and_no_return_stay_unknown(self):
        f=Fusion(.1,.1,0,5)
        f.observe_points(np.array([[1.5,.8,0]]),[0,1.25,0],[0,0,0],source="rgbd")
        f.visit([.05,0,.05])
        floor=f.finalize()[0]
        p=floor.index([.85,0,.05])
        self.assertFalse(floor.free[p])
        self.assertFalse(floor.blocked[p])
        empty=Fusion()
        empty.observe(np.zeros((32,32)),{},[0,0,0])
        self.assertFalse(empty.finalize())

    def test_failed_forward_is_persistent_but_real_walk_wins(self):
        f=Fusion(.1,.1,0)
        f.observe_points(lattice(-4,4,-6,4),[0,.5,0],[.05,0,.05],raycast=False,source="ground_depth")
        a={"position":[.05,0,.05],"rotation_xyzw":[0,0,0,1]}
        fail={**a,"action":"move_forward","collided":True}
        f.motion([a,fail])
        result=f.finalize()[0]
        p=[.05,0,-.20]
        self.assertTrue(result.blocked[result.index(p)])
        self.assertFalse(result.nav[result.index(p)])
        f.motion([a,{"position":p,"action":"move_forward","collided":False}])
        result=f.finalize()[0]
        self.assertFalse(result.blocked[result.index(p)])

    def test_range_packets_replay_exactly(self):
        foot=[.05,0,.05]
        points=lattice(-3,4,-4,4)
        clouds=[{"source":"ground_depth","origin":[.05,.6,.05],"points":points},
                {"source":"lidar","origin":[.05,.5,.05],"points":np.array([[.35,.5,.15]])}]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/"frame";folder.mkdir()
            f,g=Fusion(),Fusion()
            records=capture_clouds(f,clouds,folder,root,foot)
            replay_clouds(g,{"pose":{"position":foot},"range_observations":records},root)
            self.assertEqual(f.finalize()[0].dictionary(),g.finalize()[0].dictionary())
            result=g.finalize()[0]
            self.assertEqual(Floor.load(json.loads(json.dumps(result.dictionary()))).dictionary(),result.dictionary())

    def test_glass_requires_two_real_border_supports(self):
        depth=np.full((80,80),4.)
        mask=np.zeros_like(depth,dtype=bool);mask[20:66,20:60]=True
        depth[20:66,17:20]=2.;depth[20:66,60:63]=2.
        camera={"position":[0,1.25,0],"rotation_xyzw":[0,0,0,1],
                "fx":40.,"fy":40.,"cx":39.5,"cy":39.5}
        cells=glass_boundary(mask,depth,camera,[0,0,0],.1,10.)
        self.assertTrue(cells)
        self.assertTrue(all(-21<=z<=-19 for x,z in cells))
        self.assertFalse(glass_boundary(mask,np.full_like(depth,4.),camera,[0,0,0],.1,10.))
        marks=detector_marks({"detections":[{"category":"glass door","confidence":.8,
                   "polygon":[[.2,.2],[.8,.2],[.8,.8],[.2,.8]]},
                   {"category":"glass cup","confidence":.9,"polygon":[]}]},"front")
        self.assertEqual([m["category"] for m in marks],["glass"])

    def test_real_slam_grid_uses_ground_and_clearance(self):
        # ROS x/y/z, not Habitat x/y/z.
        ground=lattice(-5,6,-5,6)[:,[0,2,1]]
        ground=np.concatenate([ground[ground[:,0]<.3],np.array([[.45,.05,-.6]])])
        wall=np.array([[.05,.05,.4]])
        r=traversability_grid(ground,wall,0.,cell=.1,radius=.1,height=.8)
        data=np.array(r["data"]).reshape(r["height"],r["width"])
        def at(x,y):
            i,j=np.floor((np.array([x,y])-r["origin_xy_m"])/.1).astype(int)
            return data[j,i]
        self.assertEqual(at(.05,.05),100)
        self.assertEqual(at(.45,.05),100)
        self.assertEqual(at(-.25,.05),0)
        self.assertEqual(at(.55,.05),-1)

    def test_live_options_follow_same_fused_range_mask(self):
        from cognitive_vln.mapping.manual import Recorder
        from cognitive_vln.io import read_json
        foot=[.05,0,.05]
        class Sim:
            def pose(self): return {"position":foot,"rotation_xyzw":[0,0,0,1]}
            def forward(self): return np.array([0,0,-1.])
            def camera(self,view):
                return {"position":[.05,1.25,.05],"rotation_xyzw":[0,0,0,1],
                        "width":32,"height":32,"fx":16,"fy":16,"cx":15.5,"cy":15.5}
        obs={"rgb":np.zeros((32,32,3),dtype=np.uint8),"depth":np.zeros((32,32)),
             "mapping_clouds":[{"source":"ground_depth","origin":[.05,.6,.05],
                               "points":lattice(-6,7,-10,7)}]}
        with tempfile.TemporaryDirectory() as folder:
            rec=Recorder(Path(folder),Sim(),read_json("configs/main.json"))
            rec.save(obs,"t","decision")
            self.assertGreaterEqual(rec.options().get("+0",0),1)
            obs["mapping_clouds"].append({"source":"lidar","origin":[.05,.5,.05],
                        "points":np.array([[x*.1+.05,.5,-.20] for x in range(-2,3)])})
            rec.save(obs,"t","decision")
            self.assertNotIn("+0",rec.options())

    def test_global_catalog_requires_an_admitted_route_and_never_fakes_completion(self):
        request={"phase":"POST_TASK","exploration_scope":"global_completion",
                 "global_geometry_ready":False,"pose":{"position":[0,0,0],"rotation_xyzw":[0,0,0,1]},
                 "frontier_catalog":[{"id":"F","frontier_position":[0,0,-1],"boundary_cells":4}],
                 "known_frontier_routes":[{"id":"F","next_action":{"yaw":0,"steps":1},"at_approach":False}]}
        request["max_forward_steps_by_yaw"]={"+0":1}
        self.assertIn(("NAVIGATE_TO_VIEWPOINT","motion:+0:1"),global_catalog(request))
        request["known_frontier_routes"]=[]
        self.assertEqual(set(global_catalog(request)),{("BLOCKED",None),("UPDATE_MAP",None),("FINISH_PARTIAL",None)})
        request["action_budget_exhausted"]=True
        self.assertTrue(global_catalog(request)["BLOCKED",None]["choice"]["blocked"])
        request["global_geometry_ready"]=True
        complete=global_catalog(request)["COMPLETE_GLOBAL_COVERAGE",None]["choice"]
        self.assertTrue(complete["end"])
        self.assertNotIn("blocked",complete)


if __name__=="__main__":
    unittest.main()
