"""Remote stair inspection, persistence, storey estimates and completion."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from scipy.ndimage import distance_transform_edt

from cognitive_vln.io import read_json
from cognitive_vln.mapping.coverage import assess, geometry_completion_reasons
from mapping_joint_fixture import global_catalog
from cognitive_vln.mapping.frontier import (FrontierHistory, frontier_routes,
                                       known_routes, navigation_targets)
from cognitive_vln.mapping.geometry import Floor, Fusion
from cognitive_vln.mapping.manual import Recorder
from cognitive_vln.mapping.multilevel import PASSAGE, elevation_passages, supported_landing
from test_stair_navigation import StairSim


def height(z):
    return min(2.4,max(0.,.15*(int(np.floor((-z+1e-7)/.25))+1))) if z<0 else 0.


def cloud(surface=height):
    return np.array([[x*.1+.05,surface(z*.1+.05),z*.1+.05]
                     for x in range(-6,7) for z in range(-75,35)])


REPORT = [{"position":[.05,0,.15],"direction":"up"}]


class MultiLevel(unittest.TestCase):
    def setUp(self):
        self.settings={"robot_clearance_m":.1,"cell_m":.1}
        self.start=[.05,0,2.95]

    def ground(self, points):
        f=Fusion(radius=.1,margin=0)
        f.observe_points(points,[0,.6,0],self.start,raycast=False)
        f.visit(self.start)
        return f

    def audit(self,f,previous=(),marks=REPORT):
        return assess(f.finalize(),self.start,self.settings,fusion=f,previous_passages=previous,stair_marks=marks)

    def test_unreported_distant_and_wrong_direction_do_not_dispatch(self):
        f=self.ground(cloud())
        _,a,_=self.audit(f)
        old=[r for r in a["actionable_frontiers"] if r["classification"]==PASSAGE]
        self.assertTrue(old)
        for marks in ([],[dict(REPORT[0],position=self.start)],[dict(REPORT[0],direction="down")]):
            _,audit,_=self.audit(f,old,marks)
            self.assertFalse(audit["multilevel"]["remaining_elevation_passages"])
            self.assertEqual(audit["multilevel"]["passage_search_executed"],bool(marks))
        self.assertTrue(self.audit(f)[1]["multilevel"]["remaining_elevation_passages"])

    def test_partial_global_finish_is_explicit(self):
        from cognitive_vln.mapping.map_agent_tools import execution_choice
        request=dict(phase="POST_TASK",exploration_scope="global_completion",views=["front"],
                     global_geometry_ready=False)
        action=dict(operation="FINISH_PARTIAL",purpose="finish",reason="only repeated scans remain")
        choice=execution_choice(action,request,"global_coverage")
        self.assertTrue(choice["partial"] and choice["end"])
        self.assertNotIn("blocked",choice)
        with self.assertRaises(ValueError):
            execution_choice(action,request,"explore_task")

    def test_remote_stairs_detected_and_program_routes_to_approach(self):
        f=self.ground(cloud())
        floors,a,_=self.audit(f)
        self.assertEqual(a["multilevel"]["level_detection_status"],"additional_level_possible")
        self.assertEqual(a["multilevel"]["estimated_connected_storeys"],1)
        rows=FrontierHistory().update(a["actionable_frontiers"])
        passages=[r for r in rows if r["classification"]==PASSAGE]
        self.assertTrue(passages)
        self.assertTrue(all(r["elevation_direction"]=="up" for r in passages))
        self.assertGreater(np.linalg.norm(np.subtract(self.start,passages[0]["approach_position"])),2.)
        self.assertIn("unresolved elevation entrances",geometry_completion_reasons(a))
        options={"+0":10,"+30":2,"-30":2}
        graph=known_routes(floors,self.start)
        routes=frontier_routes(floors,self.start,[0,0,-1],options,rows,graph)
        for i,r in enumerate(rows):
            r["map_label"]=f"F{i+1}"
        targets=navigation_targets(floors,self.start,[0,0,-1],rows,routes,graph)
        req={"phase":"POST_TASK","exploration_scope":"global_completion","global_geometry_ready":False,
             "pose":{"position":self.start,"rotation_xyzw":[0,0,0,1]},"frontier_catalog":rows,
             "navigation_targets":targets,"known_frontier_routes":routes,"max_forward_steps_by_yaw":options,
             "observed_elevation_steps":{}}
        offered=[r["choice"] for r in global_catalog(req).values() if r["choice"].get("navigate_to")]
        self.assertTrue({r["frontier_id"] for r in offered}&{r["id"] for r in passages})
        # Arriving only offers a live matched stair action, not a blind flat step.
        r=passages[0];req.update({"pose":{"position":r["approach_position"],"rotation_xyzw":[0,0,0,1]},
                                 "frontier_catalog":[r],"known_frontier_routes":[{"id":r["id"],"at_approach":True}],
                                 "max_forward_steps_by_yaw":{"+0":1}})
        self.assertNotIn(("NAVIGATE_TO_VIEWPOINT","motion:+0:1"),global_catalog(req))
        req["observed_elevation_steps"]={"+0":{"position":r["frontier_position"],
                "rise_m":r["frontier_position"][1]-r["approach_position"][1],"unvisited":True}}
        choice=global_catalog(req)["NAVIGATE_TO_VIEWPOINT","motion:+0:1"]["choice"]
        self.assertEqual(choice["steps"],1)
        self.assertEqual(choice["frontier_id"],r["id"])

    def test_lost_approach_retained_and_explicit_block_can_resolve(self):
        f=self.ground(cloud());floors,a,_=self.audit(f)
        passage=next(r for r in a["actionable_frontiers"] if r["classification"]==PASSAGE)
        for layer in floors:
            layer.nav[:]=False;layer.walk[:]=False
        retained=elevation_passages(f,floors,[passage])
        self.assertEqual(len(retained),1)
        history=FrontierHistory(max_no_gain_attempts=1)
        r=history.update(retained)[0]
        history.record(r["id"],"f1",r["approach_position"],0,"view_inspected")
        self.assertTrue(history.update(retained)[0]["exploration_suspended"])
        self.assertEqual(len(elevation_passages(f,floors,retained)),1)
        # Verified collision, unlike a failed observation, is blocking evidence.
        row=f.floor(passage["elevation_path"][1][1])
        row["collision"].add(f.elevation.key(passage["elevation_path"][1]))
        self.assertEqual(elevation_passages(f,floors,retained),[])

    def test_black_gap_wall_and_isolated_tread_not_second_floor(self):
        base=cloud(lambda z:0)
        lower=base[base[:,2]>=0]
        wall=np.array([[x*.1+.05,y,-.05] for x in range(-6,7) for y in np.arange(.1,1.6,.1)])
        for points in (lower,np.vstack([lower,wall]),cloud(lambda z: -.7 if z<0 else 0)):
            _,a,_=self.audit(self.ground(points))
            self.assertEqual(a["multilevel"]["remaining_elevation_passages"],0)
            self.assertEqual(a["multilevel"]["level_detection_status"],"no_additional_level_confirmed")
        _,a,_=self.audit(self.ground(cloud(lambda z:.15 if z<0 else 0)))
        self.assertEqual(a["multilevel"]["level_detection_status"],"no_additional_level_confirmed")

    def test_isolated_furniture_patch_not_a_remote_elevation_candidate(self):
        points=cloud(lambda z:0.)
        raised=(np.abs(points[:,0])<=.25)&(points[:,2]<0)&(points[:,2]>=-.4)
        points[raised,1]=.15
        f=self.ground(points)
        _,a,_=self.audit(f)
        self.assertEqual(a["multilevel"]["remaining_elevation_passages"],0)

    def test_single_step_into_measured_landing_is_retained(self):
        for rise in (.15,-.15):
            f=self.ground(cloud(lambda z:rise if z<0 else 0.))
            _,a,_=self.audit(f,marks=[dict(REPORT[0],direction="up" if rise>0 else "down")])
            rows=[r for r in a["actionable_frontiers"] if r["classification"]==PASSAGE]
            self.assertTrue(rows,rise)
            self.assertTrue(all(r["elevation_evidence_kind"]=="isolated_local_step" for r in rows))
            self.assertEqual(a["multilevel"]["level_detection_status"],"no_additional_level_confirmed")

    def test_landing_requires_forward_extent_full_width_and_clearance(self):
        f=self.ground(cloud(lambda z:.15 if z<0 else 0.))
        a=[.05,0,.15]; b=[.05,.15,-.10]
        self.assertTrue(supported_landing(f.elevation,a,b,lambda _:False))
        self.assertFalse(supported_landing(f.elevation,a,b,lambda p:p[2]<-.4))
        short=self.ground(cloud(lambda z:.15 if -.4<z<0 else 0.))
        self.assertFalse(supported_landing(short.elevation,a,b,lambda _:False))
        narrow=cloud(lambda z:.15 if z<0 else 0.)
        narrow=narrow[(narrow[:,2]>=0)|(np.abs(narrow[:,0]-.05)<.05)]
        f=self.ground(narrow)
        self.assertFalse(supported_landing(f.elevation,a,b,lambda _:False))

    def test_actual_ascent_connects_two_floor_like_levels_and_clears_flight(self):
        cfg=read_json("configs/main.json")
        cfg["mapping"]["robot_clearance_m"]=.1
        cfg["mapping"]["route_survey"]["enabled"]=False
        start=[.05,0,.15]
        with TemporaryDirectory() as d:
            sim=StairSim(start,height)
            rec=Recorder(Path(d),sim,cfg)
            points=cloud()
            rec.fusion.observe_points(points,[0,.6,0],start,raycast=False)
            rec.integrate(sim.obs);rec.save(sim.obs,"stairs","decision")
            _,before,_=assess(rec.fusion.finalize(),start,self.settings,stair_marks=REPORT,fusion=rec.fusion)
            self.assertGreater(before["multilevel"]["remaining_elevation_passages"],0)
            history=rec.frontier_history.update(before["actionable_frontiers"])
            for _ in range(17):
                rec.fusion.observe_points(points,[0,sim.p[1]+.6,sim.p[2]],sim.p,raycast=False)
                rec.sync_grid()
                _,motion=rec.execute(0,1,"stairs",sim.obs)
                self.assertEqual(motion["moves"],1,motion)
            rec.fusion.observe_points(points,[0,sim.p[1]+.6,sim.p[2]],sim.p,raycast=False)
            rec.sync_grid()
            floors,a,_=assess(rec.fusion.finalize(),start,self.settings,stair_marks=REPORT,fusion=rec.fusion,
                              previous_passages=history)
            m=a["multilevel"]
            self.assertGreaterEqual(a["verified_cross_layer_links"],5)
            self.assertEqual(a["connected_layers"],6)
            self.assertEqual(m["estimated_connected_storeys"],2)
            self.assertEqual(m["level_detection_status"],"multiple_connected_floor_like_levels")
            self.assertEqual(m["remaining_elevation_passages"],0)
            self.assertGreater(m["connected_floor_like_levels"][1]["remaining_planar_frontiers"],0)
            self.assertFalse(m["all_connected_levels_observed_frontiers_resolved"])
            json.dumps(a)  # capture and final replay audits must be serializable

    def test_closed_two_levels_and_upper_unresolved_boundary(self):
        def room(fid,y):
            free=np.zeros((17,17),bool);free[2:15,2:15]=True
            occ=np.zeros_like(free);occ[1:16,1:16]=True;occ[free]=False
            f=Floor(fid,y,.1,[0,0],free,occ,distance_transform_edt(free)*.1,free.copy())
            f.walk[8,8]=True
            return f
        f,g=room(0,0),room(5,2.4)
        # A disconnected observed upper floor cannot count as explored.
        _,a,_=assess([f,g],[.85,0,.85],self.settings,fusion=Fusion())
        self.assertEqual(a["multilevel"]["estimated_connected_storeys"],1)
        self.assertIn("visited locations still not connected",geometry_completion_reasons(a))
        # Five real intermediate cross-layer links would normally be supplied by
        # Fusion.motion; this isolated audit fixture tests its connected input.
        f.cross_links.add(((8,8),5,(8,8)));g.cross_links.add(((8,8),0,(8,8)))
        _,a,_=assess([f,g],[.85,0,.85],self.settings,fusion=Fusion())
        self.assertEqual(a["multilevel"]["estimated_connected_storeys"],2)
        self.assertTrue(a["multilevel"]["all_connected_levels_observed_frontiers_resolved"])
        self.assertEqual(geometry_completion_reasons(a),[])
        g.occupied[1,6:10]=False
        _,a,_=assess([f,g],[.85,0,.85],self.settings,fusion=Fusion())
        self.assertFalse(a["multilevel"]["all_connected_levels_observed_frontiers_resolved"])
        self.assertEqual(a["multilevel"]["connected_floor_like_levels"][0]["status"],"observed_frontiers_resolved")
        self.assertEqual(a["multilevel"]["connected_floor_like_levels"][1]["status"],"unresolved")
        self.assertIn("unresolved observation goals",geometry_completion_reasons(a))


if __name__=="__main__":
    unittest.main()
