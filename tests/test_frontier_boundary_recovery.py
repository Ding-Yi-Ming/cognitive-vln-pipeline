"""Regression cases for evidence-grounded boundary repair and fair exploration."""
import unittest
import numpy as np
from scipy.ndimage import distance_transform_edt

from cognitive_vln.mapping.coverage import assess
from mapping_joint_fixture import global_catalog
from cognitive_vln.mapping.frontier import (FrontierHistory,
    frontier_routes, known_routes, navigation_targets, elevation_frontier)
from cognitive_vln.mapping.geometry import Floor, Fusion
from cognitive_vln.habitat import camera_points


def source_with_seam(conflicting):
    shape=(24,18)
    free=np.zeros(shape,bool);free[2:11,2:16]=True;free[12:22,2:16]=True
    occupied=np.zeros(shape,bool);occupied[1:23,1:17]=True;occupied[free]=False
    clear=distance_transform_edt(free)*.1
    f=Floor(0,0,.1,[0,0],free,occupied,clear,free.copy())
    if conflicting:
        f.review_conflict[11,7:10]=True
    return f


class FrontierBoundaryRecovery(unittest.TestCase):
    def test_contradictory_occupied_seam_is_rechecked_without_opening(self):
        f=source_with_seam(True)
        floors,audit,_=assess([f],[.45,0,.45],{"robot_clearance_m":.1})
        rows=audit["actionable_frontiers"]
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["classification"],"contradictory_passage")
        self.assertTrue(floors[0].blocked[11,8])
        self.assertFalse(floors[0].nav[12,8])
        self.assertFalse(floors[0].nav[11,8])
        self.assertGreater(len(rows[0]["approach_positions"]),1)

    def test_real_wall_and_support_boundary_are_not_opened(self):
        f=source_with_seam(False)
        _,a,_=assess([f],[.45,0,.45],{"robot_clearance_m":.1})
        self.assertEqual(a["actionable_frontier_groups"],0)
        f.review_conflict[11,7:10]=True
        f.support_boundary[11,7:10]=True
        _,a,_=assess([f],[.45,0,.45],{"robot_clearance_m":.1})
        self.assertEqual(a["actionable_frontier_groups"],0)

    def test_suspected_hazard_not_an_unknown_opening(self):
        f=source_with_seam(False)
        f.occupied[1,7:10]=False;f.suspected_hazard[1,7:10]=True
        _,a,_=assess([f],[.45,0,.45],{"robot_clearance_m":.1})
        self.assertEqual(a["actionable_frontier_groups"],0)

    def test_uninspected_opening_is_ranked_ahead_of_repeated_site(self):
        f=source_with_seam(False);f.occupied[1,3:6]=False;f.occupied[1,12:15]=False
        start=[.55,0,.85]
        floors,a,_=assess([f],start,{"robot_clearance_m":.1})
        tracker=FrontierHistory()
        rows=tracker.update(a["actionable_frontiers"])
        self.assertEqual(len(rows),2)
        tracker.record(rows[0]["id"],"f1",rows[0]["approach_position"],0,"view_inspected")
        rows=tracker.update(a["actionable_frontiers"])
        routes=frontier_routes(floors,start,[0,0,-1],{f"{i:+d}":1 for i in range(-180,181,30)},rows)
        self.assertEqual(routes[0]["id"],rows[1]["id"])

    def test_alternate_approach_after_unproductive_view(self):
        f=source_with_seam(True)
        floors,a,_=assess([f],[.45,0,.45],{"robot_clearance_m":.1})
        tracker=FrontierHistory();row=tracker.update(a["actionable_frontiers"])[0]
        start=row["approach_position"]
        tracker.record(row["id"],"f1",start,0,"view_inspected",approach_position=start)
        row=tracker.update(a["actionable_frontiers"])[0];row["map_label"]="F1"
        graph=known_routes(floors,start)
        routes=frontier_routes(floors,start,[0,0,-1],{f"{i:+d}":1 for i in range(-180,181,30)},[row],graph,survey_yaws=[])
        self.assertFalse(routes[0]["at_approach"])
        self.assertNotEqual(routes[0]["approach_position"],start)
        targets=navigation_targets(floors,start,[0,0,-1],[row],routes,graph,limit=0)
        self.assertEqual(targets[0]["position"],routes[0]["approach_position"])

    def test_global_exploration_does_not_starve_other_frontiers_for_pavers(self):
        req={"phase":"POST_TASK","exploration_scope":"global_completion",
             "pose":{"position":[0,0,0],"rotation_xyzw":[0,0,0,1]},
             "max_forward_steps_by_yaw":{"+0":1},
             "observed_elevation_steps":{"+0":{"unvisited":True,"exploration_candidate":True}},
             "frontier_catalog":[{"id":"frontier:0:1","frontier_position":[1,0,0]}],
             "known_frontier_routes":[{"id":"frontier:0:1","target_id":"F1","at_approach":False}]}
        req["navigation_targets"]=[{"id":"F1","frontier_id":"frontier:0:1"}]
        self.assertIn(("NAVIGATE_TO_VIEWPOINT","F1"),global_catalog(req))
        req["known_frontier_routes"]=[]
        self.assertIn(("NAVIGATE_TO_VIEWPOINT","motion:+0:1"),global_catalog(req))
        req["observed_elevation_steps"]["+0"]["exploration_candidate"]=False
        self.assertEqual(set(global_catalog(req)),{("BLOCKED",None),("UPDATE_MAP",None),("FINISH_PARTIAL",None)})
        self.assertFalse(elevation_frontier(req["observed_elevation_steps"]["+0"]))

    def test_coarse_calibrated_black_contour_is_blocked_but_not_a_wall(self):
        # Oblique real-ground/no-return edge, with only sparse image samples.
        foot=[0.,0.,.1];res=48;end=-1.8
        pitch=np.radians(-30.)/2
        c={"position":[0,1.25,.1],"rotation_xyzw":[np.sin(pitch),0,0,np.cos(pitch)],
           "fx":res/2,"fy":res/2,"cx":(res-1)/2,"cy":(res-1)/2}
        u,v=np.meshgrid(np.arange(res),np.arange(res));o=np.array(c["position"])
        rays=camera_points(u.ravel(),v.ravel(),np.ones(u.size),c)-o
        t=np.divide(-o[1],rays[:,1],out=np.zeros(u.size),where=rays[:,1]<-.001)
        points=o+rays*t[:,None]
        depth=np.where((t>.1)&(t<5)&(points[:,2]>=end),t,0).reshape(res,res)
        f=Fusion(.1,.1,0,5);f.visit(foot);f.observe(depth,c,foot)
        layer=f.finalize()[0]
        self.assertGreater(layer.support_boundary.sum(),0)
        self.assertFalse(np.any(layer.support_boundary & (layer.nav|layer.occupied|layer.walk)))
        # Even at low resolution the large visible missing ground footprint
        # is directly blocked; space beyond the sensor range remains unknown.
        self.assertTrue(layer.contains(layer.index([0,0,-3.5]),layer.support_boundary))
        self.assertFalse(layer.contains(layer.index([0,0,-6.0]),layer.blocked))
        observed=np.where((t>.1)&(t<5),t,0).reshape(res,res)
        f.observe(observed,c,foot)
        new=f.finalize()[0]
        self.assertLess(new.support_boundary.sum(),layer.support_boundary.sum())
