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

    def test_no_local_review_and_gpt_selects_admitted_global_goal(self):
        cfg=self.config()
        cfg["mapping_tasks"]=2
        cfg["mapping"]["post_task_exploration"]["final_global_max_actions"]=25
        sim=Sim([.55,0,2.55])
        sim.obs["mapping_clouds"]=[{"source":"ground_depth","origin":[.55,.6,2.55],
                                    "points":points(0,11,0,30)}]
        seen=[]
        class GPT(JointTeacherFixture):
            def __init__(self,*args): pass
            def json_request(self,system,request,images):
                result=super().json_request(system,request,images)
                if result["navigation"]["operation"]=="NAVIGATE_TO_VIEWPOINT":
                    result["observe_after_m"]=.25
                return result
            def legacy_request(self,system,request,images):
                seen.append(request)
                assert request["exploration_strategy"]=="native_goal_registry"
                if request["phase"]=="TASK":
                    assert not request.get("local_review_required",False)
                    return {"stop":True}
                if request["exploration_scope"]=="local_region":
                    raise AssertionError("non-final task started forbidden local exploration")
                assert "frontier_catalog" not in request
                assert "known_frontier_routes" not in request
                if sum(r["phase"]=="POST_TASK" for r in seen)==1:
                    assert request["instruction"].startswith("FINAL GLOBAL MAPPING")
                    selected=max((c for c in request["coverage_candidates"] if c.get("position")),key=lambda c:c["known_path_distance_m"])
                    return {"navigate_to":selected["id"]}
                return {"end":True,"blocked":True,"reason":"Synthetic remaining boundary"}
        tasks=[{"id":str(i),"start":[.55,0,2.55],"rotation":[0,0,0,1],
                "instruction":"Inspect the room."} for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(manual,"Habitat",return_value=sim), \
                patch.object(manual,"scene",return_value=SimpleNamespace(path="test",identity=lambda:{"scene":"test"})), \
                patch.object(manual,"select",return_value={"mapping":tasks,"evaluation":[]}), \
                patch.object(manual,"MappingTeacher",GPT):
            args=SimpleNamespace(output=tmp,resume=False,revisit=None,teacher="gpt",teacher_max_calls=None,max_decisions=5,no_detector=True)
            manual.collect(args,cfg)
            traces=manual.read_traces(Path(tmp)/"teacher_trajectories.jsonl")
            self.assertEqual(len(traces),2)
            self.assertFalse(traces[0]["post_task"].get("local_review_required",False))
            self.assertFalse(traces[0]["post_task"]["requested"])
            self.assertNotIn("explore_after_stop",traces[0]["decisions"][0]["choice"])
            self.assertEqual(traces[0]["task_end_step"],0)
            global_trace=traces[1]
            self.assertEqual(global_trace["global_geometry_decisions"],0)
            post=[d for d in global_trace["decisions"] if d["phase"]=="POST_TASK"]
            self.assertTrue(any(d["decision_source"]=="gpt" and d["choice"].get("goal_id") for d in post))
            self.assertTrue(post[0]["motion"]["observation_pause"])
            self.assertEqual(global_trace["global_gpt_requests"],sum(r["phase"]=="POST_TASK" for r in seen))
            self.assertEqual(global_trace["post_task"]["termination"],"global_blocked")
            manual.validate_task_traces(traces,2)

    def test_continue_global_rejects_changed_config(self):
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
                ops=request["operation_catalog"]
                moves=[r for r in ops if r.get("frontier_id") and r["operation"]=="NAVIGATE_TO_VIEWPOINT"]
                if moves:
                    target=moves[0]["target_id"]
                    if target.startswith("motion:"):
                        _,yaw,count=target.split(":")
                        return {"yaw":int(yaw),"steps":int(count)}
                    return {"navigate_to":target}
                scans=[r for r in ops if r.get("frontier_id") and str(r["target_id"]).startswith("scan:")]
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
            self.assertLessEqual(original["post_task"]["actions"],1)
            self.assertTrue(original["decisions"][-1]["choice"]["blocked"])
            continued_cfg=deepcopy(cfg)
            continued_cfg["mapping"]["post_task_exploration"]["final_global_max_actions"]=2
            args.resume=args.continue_global=True
            requests.clear()
            with self.assertRaisesRegex(ValueError,"identical active mapping config"):
                manual.collect(args,continued_cfg)
            self.assertFalse(requests)
            self.assertEqual(read_json(root/"config.json"),cfg)
            self.assertEqual(manual.read_traces(root/"teacher_trajectories.jsonl"),[original])

if __name__=="__main__":
    unittest.main()
