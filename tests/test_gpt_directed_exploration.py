from mapping_joint_fixture import JointTeacherFixture
"""GPT chooses mapping targets and deliberate looks; native safety stays in control."""
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cognitive_vln.io import read_json
from cognitive_vln.mapping import manual
from cognitive_vln.mapping.teacher_mapping import validate_action
from test_waypoint_navigation import Sim, points


class GPTDirectedExploration(unittest.TestCase):
    def config(self):
        cfg=read_json("configs/main.json")
        cfg["mapping"]["boundary_detector"]=False
        cfg["mapping"]["gpt_exploration"]["enabled"]=True
        cfg["mapping"]["route_survey"]["enabled"]=False
        cfg["mapping"]["robot_clearance_m"]=.1
        return cfg

    def test_deliberate_look_available_without_automatic_survey_and_bounded(self):
        cfg=self.config()
        sim=Sim([.55,0,2.55])
        with tempfile.TemporaryDirectory() as tmp:
            rec=manual.Recorder(Path(tmp),sim,cfg)
            rec.phase="POST_TASK"
            self.assertFalse(rec.survey_plan())
            self.assertIn(30,rec.scan_options())
            self.assertIn(-30,rec.scan_options())
            original=sim.pose()["position"]
            _,motion=rec.execute(30,0,"test",sim.obs)
            self.assertEqual(motion["moves"],0)
            self.assertEqual(sim.pose()["position"],original)
            self.assertEqual([s["action"] for s in sim.steps[1:]],["turn_left","turn_left"])
            self.assertNotIn(-30,rec.scan_options())  # no immediate reversal to inspected heading
            self.assertIn(-60,rec.scan_options())  # opposite side still available
            cfg["execution"]["max_actions"]=len(sim.steps)-1
            self.assertEqual(rec.scan_options(),[])
        request={"phase":"POST_TASK","exploration_scope":"global_completion","views":["front"],
                 "scan_yaws":[30,-30],"max_forward_steps_by_yaw":{},"survey_available":False}
        self.assertEqual(validate_action({"yaw":-30,"steps":0},request),{"yaw":-30,"steps":0})
        for action,req in (({"yaw":0,"steps":1},request),({"yaw":60,"steps":0},request),
                           ({"yaw":30,"steps":0},{**request,"action_budget_exhausted":True})):
            with self.assertRaises(ValueError):
                validate_action(action,req)

    def test_no_local_review_and_gpt_global_waypoint_then_look(self):
        cfg=self.config()
        cfg["mapping_tasks"]=2
        cfg["mapping"]["post_task_exploration"]["final_global_max_actions"]=100
        cfg["mapping"]["automatic_frontier"]["enabled"]=True  # must not bypass GPT
        sim=Sim([.55,0,2.55])
        sim.obs["mapping_clouds"]=[{"source":"ground_depth","origin":[.55,.6,2.55],
                                    "points":points(0,11,0,30)}]
        seen=[]
        class GPT(JointTeacherFixture):
            def __init__(self,*args): pass
            def legacy_request(self,system,request,images):
                seen.append(request)
                assert request["exploration_strategy"]=="gpt_directed"
                if request["phase"]=="TASK":
                    assert not request.get("local_review_required",False)
                    return {"stop":True}
                if request["exploration_scope"]=="local_region":
                    raise AssertionError("non-final task started forbidden local exploration")
                calls=[r for r in seen if r["phase"]=="POST_TASK" and r["task"]=="1"]
                if len(calls)==1:
                    target=min(request["navigation_targets"],key=lambda t:t["known_path_distance_m"])
                    return {"navigate_to":target["id"]}
                if len(calls)==2:
                    assert request["last_action_feedback"]["motion"]["arrived"]
                    assert not request["survey_available"]
                    scans=[r for r in request["operation_catalog"] if r["operation"]=="REQUEST_SURVEY" and str(r["target_id"]).startswith("scan:")]
                    assert scans and all(r.get("goal_id") for r in scans)
                    angle=int(scans[0]["target_id"].split(":")[1])
                    return {"yaw":angle,"steps":0}
                assert request["last_action_feedback"]["motion"]["moves"]==0
                return {"end":True,"blocked":True,"reason":"Synthetic remaining boundary"}
        tasks=[{"id":str(i),"start":[.55,0,2.55],"rotation":[0,0,0,1],
                "instruction":"Inspect the room."} for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(manual,"Habitat",return_value=sim), \
                patch.object(manual,"scene",return_value=SimpleNamespace(path="test",identity=lambda:{"scene":"test"})), \
                patch.object(manual,"select",return_value={"mapping":tasks,"evaluation":[]}), \
                patch.object(manual,"MappingTeacher",GPT), \
                patch.object(manual,"automatic_global_choice",side_effect=AssertionError("GPT bypassed")):
            args=SimpleNamespace(output=tmp,resume=False,revisit=None,teacher="gpt",teacher_max_calls=None,max_decisions=5,no_detector=True)
            manual.collect(args,cfg)
            traces=manual.read_traces(Path(tmp)/"teacher_trajectories.jsonl")
            self.assertEqual(len(traces),2)
            self.assertFalse(traces[0]["post_task"].get("local_review_required",False))
            self.assertFalse(traces[0]["post_task"]["requested"])
            self.assertNotIn("explore_after_stop",traces[0]["decisions"][0]["choice"])
            self.assertEqual(traces[0]["task_end_step"],0)
            global_trace=traces[1]
            self.assertEqual(global_trace["global_gpt_requests"],3)
            self.assertEqual(global_trace["global_geometry_decisions"],0)
            post=[d for d in global_trace["decisions"] if d["phase"]=="POST_TASK"]
            self.assertTrue(post[0]["motion"]["arrived"])
            self.assertEqual(post[1]["choice"]["steps"],0)
            self.assertTrue(post[1]["choice"]["goal_id"])
            self.assertEqual(post[1]["motion"]["start"],post[1]["motion"]["end"])
            self.assertEqual(global_trace["post_task"]["termination"],"global_blocked")
            manual.validate_task_traces(traces,2)

    def test_continue_global_keeps_the_original_task_and_reopens_its_last_pose(self):
        cfg=self.config()
        cfg["mapping_tasks"]=1
        cfg["mapping"]["post_task_exploration"]["final_global_max_actions"]=1
        sim=Sim([.55,0,2.55])
        sim.obs["mapping_clouds"]=[{"source":"ground_depth","origin":[.55,.6,2.55],
                                    "points":points(0,11,0,30)}]
        requests=[]
        class GPT(JointTeacherFixture):
            def __init__(self,*args): pass
            def legacy_request(self,system,request,images):
                requests.append(request)
                if request["phase"]=="TASK":return {"stop":True}
                motions=[r for r in request["operation_catalog"] if r.get("goal_id") and str(r["target_id"]).startswith("motion:") and r["target_id"].endswith(":1") and r["target_id"].split(":")[1]=="+0"]
                if motions:return {"yaw":0,"steps":1}
                scans=[r for r in request["operation_catalog"] if r.get("goal_id") and str(r["target_id"]).startswith("scan:") and abs(int(r["target_id"].split(":")[1]))==15]
                if scans:return {"yaw":int(scans[0]["target_id"].split(":")[1]),"steps":0}
                return {"end":True,"blocked":True,"reason":"no goal-bound one-action continuation"}
        tasks=[{"id":"0","start":[.55,0,2.55],"rotation":[0,0,0,1],"instruction":"Inspect the room."}]
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(manual,"Habitat",return_value=sim), \
                patch.object(manual,"scene",return_value=SimpleNamespace(path="test",identity=lambda:{"scene":"test"})), \
                patch.object(manual,"select",return_value={"mapping":tasks,"evaluation":[]}), \
                patch.object(manual,"MappingTeacher",GPT):
            args=SimpleNamespace(output=tmp,resume=False,continue_global=False,revisit=None,
                                 teacher_max_calls=None,max_decisions=None,no_detector=True)
            manual.collect(args,cfg)
            root=Path(tmp)
            original=manual.read_traces(root/"teacher_trajectories.jsonl")[0]
            self.assertEqual(original["post_task"]["actions"],1)
            self.assertTrue(original["decisions"][-1]["choice"]["blocked"])
            continued_cfg=deepcopy(cfg)
            continued_cfg["mapping"]["post_task_exploration"]["final_global_max_actions"]=2
            args.resume=args.continue_global=True
            requests.clear()
            manual.collect(args,continued_cfg)
            traces=manual.read_traces(root/"teacher_trajectories.jsonl")
            self.assertEqual(len(traces),1)
            trace=traces[0]
            self.assertEqual(requests[0]["phase"],"POST_TASK")
            self.assertEqual(requests[0]["pose"]["position"],original["steps"][-1]["position"])
            self.assertEqual(trace["task_end_step"],original["task_end_step"])
            self.assertEqual(trace["steps"][:len(original["steps"])],original["steps"])
            self.assertTrue(trace["decisions"][len(original["decisions"])-1]["continued_global_pass"])
            self.assertGreaterEqual(trace["post_task"]["actions"],1)
            self.assertLessEqual(trace["post_task"]["actions"],2)
            # A remaining budget is not permission to move without a goal.
            if trace["post_task"]["actions"]==1:
                self.assertTrue(trace["decisions"][-1]["choice"]["blocked"])
                self.assertFalse(any(r.get("goal_id") and (r.get("target_id")=="motion:+0:1" or str(r.get("target_id")).startswith("scan:") and abs(int(r["target_id"].split(":")[1]))==15) for r in requests[0]["operation_catalog"]))
            self.assertEqual(read_json(root/"config.json"),continued_cfg)
            manual.validate_task_traces(traces,1)

if __name__=="__main__":
    unittest.main()
