from mapping_joint_fixture import JointTeacherFixture
"""Sensor-only waypoint macro regression tests (no Habitat or API required)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cognitive_vln.habitat import heading_vector
from cognitive_vln.io import read_json
from cognitive_vln.mapping.coverage import candidate_floor
from cognitive_vln.mapping.frontier import (automatic_global_choice, frontier_routes,
    known_routes, navigation_targets)
from cognitive_vln.mapping import manual
from cognitive_vln.mapping.manual import Recorder, safe
from cognitive_vln.mapping.teacher_mapping import validate_action


class Sim:
    def __init__(self, point):
        self.p=np.array(point,dtype=float);self.yaw=0
        self.steps=[self.pose()]
        self.obs={"rgb":np.zeros((32,32,3),dtype=np.uint8),
                  "depth":np.zeros((32,32),dtype=float)}
        self.after_forward=None

    def __enter__(self): return self
    def __exit__(self,*args): pass
    def reset(self,point,rotation):
        # Match Habitat.reset: restore the supplied pose, including yaw.
        # Copy the position so subsequent steps cannot mutate the saved pose.
        self.p=np.array(point,dtype=float,copy=True)
        x,y,z,w=np.asarray(rotation,dtype=float)
        if abs(x)>1e-8 or abs(z)>1e-8:
            raise ValueError("planar test simulator only supports yaw rotations")
        self.yaw=float(np.degrees(2*np.arctan2(y,w)))
        self.steps=[self.pose()]
        return self.obs

    def pose(self):
        a=np.radians(self.yaw)/2
        return {"position":self.p.tolist(),"rotation_xyzw":[0.,float(np.sin(a)),0.,float(np.cos(a))]}

    def forward(self):
        return heading_vector(self.yaw)

    def camera(self,view):
        a=np.radians(self.yaw+{"front":0,"left":90,"back":180,"right":-90}[view])/2
        return {**self.pose(),"position":(self.p+[0,1.25,0]).tolist(),
                "rotation_xyzw":[0.,float(np.sin(a)),0.,float(np.cos(a))],
                "width":32,"height":32,"fx":16,"fy":16,"cx":15.5,"cy":15.5}

    def step(self,action):
        if action=="turn_left": self.yaw+=15
        elif action=="turn_right": self.yaw-=15
        else: self.p+=self.forward()*.25
        self.steps.append({**self.pose(),"action":action,"collided":False})
        if action=="move_forward" and self.after_forward: self.after_forward(self)
        return self.obs


def points(x0,x1,z0,z1,y=0.):
    return np.array([[x*.1+.05,y,z*.1+.05] for x in range(x0,x1) for z in range(z0,z1)])


class WaypointNavigation(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cfg=read_json("configs/main.json")
        self.cfg["mapping"]["robot_clearance_m"]=.1
        self.cfg["mapping"]["route_survey"]["enabled"]=False

    def recorder(self,start,ground):
        sim=Sim(start)
        rec=Recorder(Path(self.temp.name),sim,self.cfg)
        rec.fusion.observe_points(ground,[*start[:1],.6,start[2]],start,
                                  raycast=False,source="ground_depth")
        rec.integrate(sim.obs)
        rec.save(sim.obs,"task","decision")
        return rec

    def test_reset_restores_nonzero_yaw_and_quaternion_sign(self):
        sim=Sim([.55,0,2.55])
        for yaw in (-150,-45,30,135,270):
            sim.yaw=yaw
            saved=sim.pose()
            forward=sim.forward().copy()
            for sign in (1,-1):
                sim.yaw=0
                sim.reset(saved["position"],[sign*q for q in saved["rotation_xyzw"]])
                np.testing.assert_allclose(sim.forward(),forward,atol=1e-12)
                np.testing.assert_allclose(sim.pose()["position"],saved["position"],atol=1e-12)
                self.assertTrue(np.allclose(sim.pose()["rotation_xyzw"],saved["rotation_xyzw"]) or
                                np.allclose(sim.pose()["rotation_xyzw"],-np.asarray(saved["rotation_xyzw"])))
                sim.step("move_forward")
                np.testing.assert_allclose(sim.p,np.asarray(saved["position"])+forward*.25,atol=1e-12)

    def test_agent_pause_returns_control_without_failure(self):
        ground=points(0,10,0,35)
        rec=self.recorder([.55,0,2.55],ground)
        target={"id":"P1","position":[.55,0,.55],"floor_id":0}
        obs,first=rec.navigate_to(target,"task",rec.sim.obs,observe_after_m=.5)
        self.assertTrue(first["observation_pause"],first)
        self.assertFalse(first["arrived"])
        self.assertIsNone(first["failure"])
        self.assertAlmostEqual(first["travelled_m"],.5)
        _,last=rec.navigate_to(target,"task",obs,observe_after_m=5.)
        self.assertTrue(last["arrived"],last)
        self.assertFalse(last["observation_pause"])

    def test_single_command_turns_corner_and_records_every_motion(self):
        ground=np.concatenate((points(0,10,0,30),points(0,30,0,10)))
        rec=self.recorder([.55,0,2.55],ground)
        target={"id":"P1","position":[2.55,0,.55],"floor_id":0}
        obs,motion=rec.navigate_to(target,"task",rec.sim.obs)
        self.assertTrue(motion["arrived"],motion)
        self.assertIsNone(motion["failure"])
        self.assertGreater(motion["moves"],12)
        self.assertGreater(motion["actions"],motion["moves"])
        self.assertEqual(motion["moves"],sum(s.get("action")=="move_forward" for s in rec.sim.steps))
        # Native actions remain complete, but intermediate in-place turns
        # no longer archive redundant full panoramas.
        self.assertLess(len(rec.frames),len(rec.sim.steps))
        self.assertLess(motion["replans"],motion["moves"])
        for step in rec.sim.steps:
            if step.get("action")=="move_forward":
                self.assertTrue(any(f["pose"]["position"]==step["position"] for f in rec.frames))
        checked={r["step_index"] for r in rec.route_station_checks}
        for i,step in enumerate(rec.sim.steps):
            if step.get("action")=="move_forward": self.assertIn(i-1,checked)
        self.assertEqual(rec.route_station_checks[-1]["position"],motion["end"])
        for step in rec.sim.steps:
            x,_,z=step["position"]
            self.assertTrue(x<1.0 or z<1.0,step)

    def test_exploration_route_ignores_measured_change_until_arrival(self):
        from cognitive_vln.mapping.event_detector import EventDetector
        rec=self.recorder([.55,0,2.55],points(0,11,0,30))
        rec.phase="TASK"
        rec.event_detector=EventDetector()
        rec.route_cognition_signals=lambda target:(("GOAL_MEASURED_CHANGE","first_step"),)
        target={"id":"P1","position":[.55,0,.55],"floor_id":0}
        _,motion=rec.navigate_to(target,"task",rec.sim.obs,exploration_locked=True)
        self.assertTrue(motion["arrived"],motion)
        self.assertGreater(motion["moves"],1)
        self.assertTrue(motion["exploration_locked"])
        self.assertIsNone(motion["failure"])

    def test_new_lidar_wall_blocks_route_before_next_forward(self):
        rec=self.recorder([.55,0,2.55],points(0,11,0,30))
        def wall(sim):
            # New obstacle across the narrow corridor, ahead of the first step.
            if sum(s.get("action")=="move_forward" for s in sim.steps)==1:
                rec.fusion.observe_points(points(0,11,17,19,.5),[.55,.5,2.3],
                                          sim.p,raycast=False,source="lidar")
        rec.sim.after_forward=wall
        _,motion=rec.navigate_to({"id":"P1","position":[.55,0,.55],"floor_id":0},"task",rec.sim.obs)
        self.assertFalse(motion["arrived"],motion)
        self.assertIsNotNone(motion["failure"])
        self.assertEqual(motion["moves"],1)

    def test_locked_exploration_still_stops_at_new_obstacle(self):
        rec=self.recorder([.55,0,2.55],points(0,11,0,30))
        def wall(sim):
            if sum(s.get("action")=="move_forward" for s in sim.steps)==1:
                rec.fusion.observe_points(points(0,11,17,19,.5),[.55,.5,2.3],
                                          sim.p,raycast=False,source="lidar")
        rec.sim.after_forward=wall
        _,motion=rec.navigate_to({"id":"P1","position":[.55,0,.55],"floor_id":0},
                                 "task",rec.sim.obs,exploration_locked=True)
        self.assertFalse(motion["arrived"],motion)
        self.assertIsNotNone(motion["failure"])
        self.assertEqual(motion["moves"],1)

    def test_never_routes_to_disconnected_or_different_height_destination(self):
        ground=np.concatenate((points(0,11,0,30),points(20,30,0,30),points(0,11,0,30,2.)))
        rec=self.recorder([.55,0,2.55],ground)
        rec.fusion.observe_points(points(20,30,0,30),[2.55,.6,2.55],[2.55,0,2.55],
                                  raycast=False,source="ground_depth")
        rec.fusion.observe_points(points(0,11,0,30,2.),[.55,2.6,2.55],[.55,2.,2.55],
                                  raycast=False,source="ground_depth")
        rec.sync_grid()
        for point,floor in [([2.55,0,.55],0),([.55,2.,2.55],4)]:
            _,motion=rec.navigate_to({"id":"P1","position":point,"floor_id":floor},"task",rec.sim.obs)
            self.assertFalse(motion["arrived"])
            self.assertEqual(motion["moves"],0)

    def test_action_budget_never_exceeded(self):
        self.cfg["execution"]["max_actions"]=3
        rec=self.recorder([.55,0,2.55],points(0,11,0,30))
        _,motion=rec.navigate_to({"id":"P1","position":[.55,0,.55],"floor_id":0},"task",rec.sim.obs)
        self.assertEqual(motion["failure"],"action_budget")
        self.assertEqual(motion["actions"],3)

    def test_collect_calls_gpt_at_waypoint_endpoint_not_each_step_without_cognition_event(self):
        self.collect_waypoint(pause=False)

    def test_observation_pause_reaches_next_model_request_and_trace(self):
        self.collect_waypoint(pause=True)

    def collect_waypoint(self, pause):
        self.cfg.setdefault("event_triggers",{}).update(max_cognition_distance_m=100,max_cognition_interval_s=3600)
        self.cfg["mapping_tasks"]=1
        self.cfg["evaluation_tasks"]=0
        sim=Sim([.55,0,2.55])
        sim.obs["mapping_clouds"]=[{"source":"ground_depth","origin":[.55,.6,2.55],
                                   "points":points(0,11,0,30)}]
        calls=[]
        class GPT(JointTeacherFixture):
            def __init__(self,*args): pass
            def json_request(self,system,request,images):
                result=super().json_request(system,request,images)
                if pause and len(calls)==1:
                    result["observe_after_m"]=.5
                return result
            def legacy_request(self,system,request,images):
                calls.append(request)
                if request["phase"]=="TASK":
                    if len([r for r in calls if r["phase"]=="TASK"])==1:
                        target=max(request["navigation_targets"],key=lambda t:t["known_path_distance_m"])
                        return {"navigate_to":target["id"]}
                    return {"stop":True}
                return {"end":True,"blocked":True,"reason":"synthetic sensor observation ends here"}
        tasks=[{"id":"one","start":[.55,0,2.55],"rotation":[0,0,0,1],"instruction":"Go down the corridor."}]
        root=self.temp.name
        args=SimpleNamespace(output=root,tasks_only=pause,resume=False,revisit=None,teacher="gpt",no_detector=True,teacher_max_calls=None,max_decisions=5)
        with patch.object(manual,"Habitat",return_value=sim), patch.object(manual,"scene",return_value=SimpleNamespace(path="test",identity=lambda:{"scene":"test"})), patch.object(manual,"select",return_value={"mapping":tasks,"evaluation":[]}), patch.object(manual,"MappingTeacher",GPT):
            manual.collect(args,self.cfg)
        trace=manual.read_traces(Path(root)/"teacher_trajectories.jsonl")[0]
        task_calls=[r for r in calls if r["phase"]=="TASK"]
        self.assertEqual(len(task_calls),2)
        first=trace["decisions"][0]
        if pause:
            last=task_calls[1]["last_action_feedback"]
            self.assertEqual(last["purpose"],"scripted regression test")
            self.assertEqual(last["reason"],"scripted regression action")
            feedback=last["motion"]
            self.assertTrue(feedback["observation_pause"])
            self.assertEqual(feedback["travelled_m"],.5)
            self.assertIsNone(feedback["failure"])
            manual.validate_task_traces([trace],1)
            first["motion"]["observe_after_m"]=2.
            with self.assertRaisesRegex(ValueError,"observation pause"):
                manual.validate_task_traces([trace],1)
            return
        self.assertTrue(first["motion"]["arrived"],first)
        self.assertGreater(first["motion"]["moves"],4)
        self.assertEqual(trace["decisions"][1]["step_index"],first["motion"]["actions"])
        manual.validate_task_traces([trace],1)
        missing={**trace,"route_station_checks":[]}
        with self.assertRaises(ValueError): manual.validate_task_traces([missing],1)
        # Export from the online checkpoint and independently from the raw
        # archive; final safety geometry must agree. No detector/GPU needed.
        from cognitive_vln.mapping.build import build
        from cognitive_vln.mapping.fusion_checkpoint import NAME
        # The production export uses the capture agent and a station review.
        from cognitive_vln.mapping.map_agent import MapAgent, agent_context
        from cognitive_vln.mapping import teacher_mapping
        def review(prompt, context, images):
            return {"scene":context["scene"],"scopes":{
                sid:[dict(id=None,category="hallway",features=[],areas=[area["number"]])
                     for area in scope["areas"]] for sid,scope in context["scopes"].items()}}
        def export(dest):
            agent=MapAgent.open(root,self.cfg,manual.EVIDENCE_PROTOCOL)
            with agent_context(agent), patch.object(teacher_mapping,"MappingTeacher") as teacher:
                teacher.return_value.json_request.side_effect=review
                build(SimpleNamespace(capture=root,output=str(dest),no_detector=True),self.cfg)
                teacher.return_value.json_request.assert_called_once()
        frozen=Path(root)/"checkpoint_export"
        export(frozen)
        self.assertTrue(read_json(frozen/"construction.json")["geometry_checkpoint_used"])
        (Path(root)/NAME).unlink()
        replay=Path(root)/"raw_export"
        export(replay)
        self.assertFalse(read_json(replay/"construction.json")["geometry_checkpoint_used"])
        self.assertEqual(read_json(frozen/"map.json")["floor_maps"],
                         read_json(replay/"map.json")["floor_maps"])

    def test_multi_step_motion_inspects_before_each_move_including_endpoint(self):
        rec=self.recorder([.55,0,2.55],points(0,11,0,30))
        rec.cfg["mapping"]["route_survey"]["enabled"]=True
        rec.cfg["mapping"]["route_survey"]["max_targets_per_station"]=1
        # An unobserved side gap yields an in-place scan. No extra GPT decision.
        _,motion=rec.execute(0,3,"task",rec.sim.obs)
        self.assertEqual(motion["moves"],3,motion)
        self.assertTrue(motion["surveys"],motion)
        first=next(i for i,s in enumerate(rec.sim.steps) if s.get("action")=="move_forward")
        self.assertGreater(first,1)
        checked={r["step_index"]:r for r in rec.route_station_checks}
        for i,step in enumerate(rec.sim.steps):
            if step.get("action")=="move_forward":
                self.assertEqual(checked[i-1]["position"],rec.sim.steps[i-1]["position"])
        self.assertEqual(rec.route_station_checks[-1]["position"],motion["end"])
        self.assertTrue(any(r["residual_unknown_directions"] for r in rec.route_station_checks))

    def test_panorama_is_fused_and_avoids_redundant_turns(self):
        rec=self.recorder([.55,0,2.55],points(0,11,0,30))
        rec.cfg["mapping"]["route_survey"]["enabled"]=True
        sim=rec.sim
        sim.obs["views"]={name:{"rgb":np.zeros((32,32,3),dtype=np.uint8),
                                 "depth":np.full((32,32),2.)}
                           for name in ("front","left","back","right")}
        rec.save(sim.obs,"task","panoramic_station")
        self.assertEqual(set(rec.frames[-1]["views"]),{"front","left","back","right"})
        self.assertTrue(all(rec.already_observed(sim.p,yaw) for yaw in range(0,360,15)))
        self.assertEqual(rec.survey_plan(),[])
        _,survey=rec.check_route_station(sim.obs,"task","before_forward")
        self.assertIsNone(survey)
        self.assertEqual(set(rec.route_station_checks[-1]["valid_depth_views"]),set(sim.obs["views"]))
        self.assertEqual(len(sim.steps),1)

    def test_no_local_free_exploration_when_all_gaps_resolved(self):
        request={"phase":"TASK","exploration_scope":"local_region","views":["front"],
                 "frontier_catalog":[],"local_frontier_candidates":[],"post_task_available":True,
                 "post_task_possible_survey_yaws":[],"route_station_check":{"status":"no_sampled_visible_gap"}}
        with self.assertRaises(ValueError):
            validate_action({"stop":True,"explore_after_stop":True},request)
        self.assertTrue(validate_action({"stop":True},{**request,"exploration_scope":"task_integrated"})["stop"])
        with self.assertRaises(ValueError): validate_action({"stop":True,"explore_after_stop":False},request)

    def test_gpt_and_automatic_choice_use_offered_connected_ids_in_all_phases(self):
        rec=self.recorder([.55,0,2.55],points(0,11,0,30))
        floors=[candidate_floor(f,.1)[0] for f in rec.fusion.finalize()]
        pos=rec.sim.pose()["position"];forward=rec.sim.forward()
        frontier={"id":"gap","map_label":"F1","floor_id":0,
                  "approach_position":[.55,0,.55],"frontier_position":[.55,0,.05]}
        graph=known_routes(floors,pos)
        routes=frontier_routes(floors,pos,forward,rec.options(),[frontier],graph)
        targets=navigation_targets(floors,pos,forward,[frontier],routes,graph,
                                    permitted=lambda a,b:safe(rec.grid,*rec.fresh,a,b))
        self.assertTrue(any(x["id"]=="F1" for x in targets),targets)
        self.assertTrue(any(x["kind"]=="waypoint" for x in targets),targets)
        request={"phase":"TASK","exploration_scope":"local_region","views":["front"],
                 "frontier_catalog":[frontier],"known_frontier_routes":routes,
                 "navigation_targets":targets,"pose":rec.sim.pose()}
        valid=validate_action({"navigate_to":"F1"},request)
        self.assertEqual(valid["frontier_id"],"gap")
        for bad in ({"navigate_to":"made-up"},{"navigate_to":"F1","steps":1},
                    {"navigate_to":"F1","stop":True},{"navigate_to":"F1","position":[0,0,0]}):
            with self.assertRaises(ValueError):validate_action(bad,request)
        local={**request,"phase":"POST_TASK"}
        with self.assertRaises(ValueError):validate_action({"navigate_to":"F1"},local)
        with self.assertRaises(ValueError): validate_action({"navigate_to":"F1","local_intent":"return_to_local_gap"},local)
        global_request={**local,"exploration_scope":"global_completion"}
        choice=automatic_global_choice(global_request)
        self.assertEqual(choice["navigate_to"],"F1")
        self.assertNotIn("steps",validate_action(choice,global_request))
        self.assertEqual(validate_action({"frontier_id":"gap","follow_frontier_route":True},
                                         global_request)["navigate_to"],"F1")


if __name__=="__main__":
    unittest.main()
