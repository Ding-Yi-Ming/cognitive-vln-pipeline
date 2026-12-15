from mapping_joint_fixture import JointTeacherFixture
"""Evidence-aware loop detection and real collector recovery decisions."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cognitive_vln.io import read_json
from cognitive_vln.mapping import manual
from cognitive_vln.mapping.loop_guard import MappingLoopGuard, blocked_choice, return_indices
from cognitive_vln.mapping.teacher_mapping import validate_action
from cognitive_vln.pipeline.teacher import TeacherError
from test_waypoint_navigation import Sim, points


class Guard(unittest.TestCase):
    def setUp(self):
        self.guard=MappingLoopGuard()
        self.a=[0.,0.,0.];self.b=[0.,0.,-.5]
        self.evidence={(0,0,"free",0)}
        self.req={"phase":"POST_TASK","exploration_scope":"global_completion","views":["front"],
                  "global_geometry_ready":False,"max_forward_steps_by_yaw":{"+0":10,"+180":10}}
        self.guard.observe(self.a,0,self.evidence)

    def step(self,choice,position,heading=0,motion=None,new=0,request=None):
        self.guard.record(choice,request or self.req,motion if motion is not None else {"moves":1})
        for _ in range(new):
            self.evidence.add((len(self.evidence),0,"free",0))
        return self.guard.observe(position,heading,self.evidence)

    def test_repeated_failed_action_requires_review_then_refuses_retry(self):
        action={"yaw":0,"steps":1}
        for i in range(3):
            event=self.step(action,self.a,motion={"moves":0,"failure":"collision"})
        self.assertEqual(event["stage"],"gpt_review")
        self.assertEqual(event["kind"],"repeated_action")
        self.assertTrue(self.guard.forbids(action,self.req))
        self.assertFalse(self.guard.forbids({"yaw":180,"steps":1},self.req))
        self.assertTrue(validate_action(blocked_choice(self.req,"loop repeated"),self.req)["blocked"])

    def test_position_cycle_even_with_different_actions(self):
        for i,(p,yaw) in enumerate(((self.b,0),(self.a,180),(self.b,0),(self.a,180))):
            event=self.step({"yaw":yaw,"steps":i+1},p)
        self.assertEqual(event["kind"],"repeated_position_cycle")
        self.assertEqual(event["stage"],"gpt_review")
        self.assertEqual(return_indices([self.a,self.b,self.a,self.b,self.a]),[0,2,4])
        # Refuse another loop following a different set of commands.
        for p in (self.b,self.a,self.b,self.a):
            event=self.step({"yaw":90,"steps":1},p)
        self.assertEqual(event["stage"],"stop")

    def test_shuttle_with_raster_growth_still_has_bounded_recovery(self):
        for i,(point,yaw) in enumerate(((self.b,0),(self.a,180),(self.b,0),(self.a,180))):
            event=self.step({"yaw":yaw,"steps":1},point,new=8)
        self.assertEqual(event["kind"],"repeated_position_cycle")
        self.assertEqual(event["stage"],"gpt_review")

    def test_transient_waypoint_ids_do_not_hide_repeated_target(self):
        for i in range(3):
            req={**self.req,"navigation_targets":[{"id":f"P{i}","position":self.b,"floor_id":0}]}
            event=self.step({"navigate_to":f"P{i}"},self.a,motion={"failure":"route_blocked"},request=req)
        self.assertEqual(event["kind"],"repeated_action")
        req={**self.req,"navigation_targets":[{"id":"F17","position":self.b,"floor_id":0}]}
        self.assertTrue(self.guard.forbids({"navigate_to":"F17"},req))
        req["navigation_targets"][0]["position"]=[0,2.4,-.5]
        req["navigation_targets"][0]["floor_id"]=5
        self.assertFalse(self.guard.forbids({"navigate_to":"F17"},req))

    def test_repeat_with_new_evidence_and_long_transit_not_stalled(self):
        for i in range(14):
            self.assertIsNone(self.step({"yaw":0,"steps":1},[0,0,-.25*(i+1)]))
        self.guard=MappingLoopGuard();self.guard.observe(self.a,0,self.evidence)
        for i in range(9):
            self.assertIsNone(self.step({"survey":True},self.a,motion={"moves":0},new=6))

    def test_slow_monotone_transit_is_not_repeated_failure(self):
        for i in range(12):
            self.assertIsNone(self.step({"yaw":0,"steps":1},[0,0,-.1*(i+1)]))

    def test_stationary_spin_without_gain_and_real_recovery(self):
        for i in range(5):
            event=self.step({"yaw":30,"steps":0},self.a,heading=(i+1)*30,motion={})
        self.assertEqual(event["kind"],"no_motion_or_evidence")
        self.assertEqual(event["stage"],"gpt_review")
        # Actual new evidence clears recovery rather than permanently blacklisting.
        self.assertIsNone(self.step({"yaw":180,"steps":1},self.b,new=6))
        self.assertFalse(self.guard.recovering)

    def test_semantic_votes_cannot_keep_stationary_recovery_alive(self):
        for i in range(7):
            self.evidence.update((100*i+j,1,"suspected_non_traversable",0) for j in range(10))
            event=self.step({"yaw":30,"steps":0},self.a,heading=(i+1)*30,motion={})
            if i==4:
                self.assertEqual(event["stage"],"gpt_review")
            if i==6:
                self.assertEqual(event["stage"],"stop")

    def test_stationary_inspection_has_hard_stop_even_with_new_pixels(self):
        for i in range(14):
            event=self.step({"yaw":30,"steps":0},self.a,heading=(i+1)*30,motion={},new=6)
            if i<11:
                self.assertIsNone(event)
            elif i==11:
                self.assertEqual(event["kind"],"stationary_inspection_budget")
                self.assertEqual(event["stage"],"gpt_review")
            elif i==13:
                self.assertEqual(event["kind"],"stationary_inspection_budget_exhausted")
                self.assertEqual(event["stage"],"stop")

    def test_native_route_stall_immediately_requests_review(self):
        req={**self.req,"navigation_targets":[{"id":"P1","position":self.b,"floor_id":0}]}
        event=self.step({"navigate_to":"P1"},self.a,motion={"failure":"route_stalled"},request=req)
        self.assertEqual(event["kind"],"native_route_stalled")
        self.assertEqual(event["stage"],"gpt_review")
        self.assertTrue(self.guard.forbids({"navigate_to":"P1"},req))

    def test_vertical_movement_not_same_position(self):
        for i in range(8):
            self.assertIsNone(self.step({"yaw":0,"steps":1},[0,(i+1)*.15,0]))
        self.assertEqual(return_indices([self.a,[0,.5,0],self.a]),[0,2])

    def test_recovery_after_escape_can_review_independent_loop(self):
        for i in range(3):
            self.step({"yaw":0,"steps":1},self.a,motion={"moves":0})
        self.assertTrue(self.guard.recovering)
        for z in (-.5,-1.):
            self.assertIsNone(self.step({"yaw":90,"steps":1},[1.,0,z]))
        self.assertFalse(self.guard.recovering)
        for i in range(3):
            event=self.step({"yaw":0,"steps":1},[1.,0,-1.],motion={"moves":0})
        self.assertEqual(event["stage"],"gpt_review")


class CollectorLoop(unittest.TestCase):
    def run_cycle(self,review_mode="repeat",budget=8):
        cfg=read_json("configs/main.json")
        cfg["mapping_tasks"]=1
        cfg["mapping"]["route_survey"]["enabled"]=False
        cfg["mapping"]["robot_clearance_m"]=.1
        cfg["mapping"]["gpt_exploration"]["enabled"]=False
        cfg["mapping"]["automatic_frontier"].update({"enabled":True,"max_gpt_requests":budget})
        sim=Sim([.55,0,2.55])
        sim.obs["mapping_clouds"]=[{"source":"ground_depth","origin":[.55,.6,2.55],
                                   "points":points(0,11,0,30)}]
        calls=[];auto_calls=[]
        class GPT(JointTeacherFixture):
            def __init__(self,*args): pass
            def legacy_request(self,system,request,images):
                calls.append(request)
                if request["phase"]=="TASK":
                    return {"stop":True}
                assert request["mapping_loop_recovery"]["event"]["stage"]=="gpt_review"
                if review_mode=="unavailable":
                    raise TeacherError("test API unavailable")
                if review_mode=="invalid":
                    return {"yaw":180,"steps":10000}
                # Try the same physical leg of the cycle; program must reject
                # it even though this is a valid offered yaw/step action.
                return {"yaw":180,"steps":1}
        def automatic(request):
            auto_calls.append(request)
            route=next(r for r in request["known_frontier_routes"] if r.get("next_action")=={"yaw":0 if len(auto_calls)==1 else 180,"steps":1})
            return {"frontier_id":route["id"],**route["next_action"]}
        original_routes=manual.frontier_routes
        def cycle_routes(*args,**kwargs):
            # Isolate a faulty native route planner that repeatedly offers a
            # safe but cyclic leg of an admitted goal. Do not bypass binding.
            routes=original_routes(*args,**kwargs)
            if routes:
                routes[0]["next_action"]={"yaw":0 if not auto_calls else 180,"steps":1}
            return routes
        tasks=[{"id":"loop","start":[.55,0,2.55],"rotation":[0,0,0,1],"instruction":"Go forward."}]
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=tmp,resume=False,revisit=None,teacher="gpt",no_detector=True,teacher_max_calls=None,max_decisions=6)
            with patch.object(manual,"Habitat",return_value=sim), patch.object(manual,"scene",return_value=SimpleNamespace(path="test",identity=lambda:{"scene":"test"})), patch.object(manual,"select",return_value={"mapping":tasks,"evaluation":[]}), patch.object(manual,"MappingTeacher",GPT), patch.object(manual,"automatic_global_choice",side_effect=automatic), patch.object(manual,"frontier_routes",side_effect=cycle_routes):
                manual.collect(args,cfg)
            trace=manual.read_traces(Path(tmp)/"teacher_trajectories.jsonl")[0]
            global_calls=[r for r in calls if r["phase"]=="POST_TASK"]
            self.assertEqual(len(global_calls),int(budget>0))
            self.assertEqual(trace["global_gpt_requests"],int(budget>0))
            self.assertEqual(trace["post_task"]["termination"],"global_blocked")
            self.assertTrue(trace["decisions"][-1]["choice"]["blocked"])
            self.assertTrue(trace["decisions"][-1]["loop_blocked"])
            self.assertEqual(trace["mapping_loop_events"][0]["stage"],"gpt_review")
            self.assertEqual(sum(s.get("action")=="move_forward" for s in trace["steps"]),4)
            manual.validate_task_traces([trace],1)
            audit=read_json(Path(tmp)/"coverage_progress.json")[-1]
            self.assertFalse(audit["global_pass_accepted"])
            self.assertEqual(audit["coverage_status"],"partial")
            return trace

    def test_task_loop_is_not_success_and_final_global_still_runs(self):
        cfg=read_json("configs/main.json")
        cfg["mapping_tasks"]=1
        cfg["mapping"]["route_survey"]["enabled"]=False
        cfg["mapping"]["robot_clearance_m"]=.1
        cfg["mapping"]["automatic_frontier"]["enabled"]=False
        sim=Sim([.55,0,2.55])
        sim.obs["mapping_clouds"]=[{"source":"ground_depth","origin":[.55,.6,2.55],
                                   "points":points(0,11,0,30)}]
        calls=[]
        class GPT(JointTeacherFixture):
            def __init__(self,*args): pass
            def legacy_request(self,system,request,images):
                calls.append(request)
                if request["phase"]=="POST_TASK":
                    return {"end":True,"blocked":True,"reason":"synthetic incomplete scene"}
                if request.get("mapping_loop_recovery"):
                    assert request["mapping_loop_recovery"]["event"]["stage"]=="gpt_review"
                yaw=0 if len(calls)==1 else 180
                assert any(r["target_id"]==f"motion:{yaw:+d}:1" for r in request["operation_catalog"])
                return {"yaw":yaw,"steps":1}
        tasks=[{"id":"loop","start":[.55,0,2.55],"rotation":[0,0,0,1],"instruction":"Go forward."}]
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=tmp,resume=False,revisit=None,teacher="gpt",no_detector=True,teacher_max_calls=None,max_decisions=10)
            # Exercise genuine local recovery with no available high-level
            # route and only two safe one-step native directions.
            native_options=manual.Recorder.options
            def recovery_options(rec):
                return {yaw:1 for yaw,count in native_options(rec).items() if yaw in {"+0","+180"} and count>=1}
            with patch.object(manual,"Habitat",return_value=sim), patch.object(manual,"scene",return_value=SimpleNamespace(path="test",identity=lambda:{"scene":"test"})), patch.object(manual,"select",return_value={"mapping":tasks,"evaluation":[]}), patch.object(manual,"MappingTeacher",GPT), patch.object(manual,"navigation_targets",return_value=[]), patch.object(manual.Recorder,"options",recovery_options):
                manual.collect(args,cfg)
            trace=manual.read_traces(Path(tmp)/"teacher_trajectories.jsonl")[0]
            self.assertEqual(trace["terminal"],"loop_blocked")
            self.assertTrue(trace["post_task"]["requested"])
            self.assertEqual(trace["post_task"]["termination"],"global_blocked")
            self.assertFalse(any(d["choice"].get("stop") for d in trace["decisions"]))
            manual.validate_task_traces([trace],1)

    def test_global_auto_cycle_calls_gpt_once_then_stops_repeated_action(self):
        trace=self.run_cycle()
        self.assertEqual([r["stage"] for r in trace["mapping_loop_events"]],["gpt_review","stop"])

    def test_global_loop_budget_exhausted_stops_without_gpt(self):
        trace=self.run_cycle(budget=0)
        self.assertIn("budget exhausted",trace["decisions"][-1]["choice"]["reason"])

    def test_global_loop_review_unavailable_or_invalid_stops(self):
        for mode in ("unavailable","invalid"):
            with self.subTest(mode=mode):
                trace=self.run_cycle(review_mode=mode)
                self.assertIn(mode,trace["decisions"][-1]["choice"]["reason"])


if __name__=="__main__":
    unittest.main()
