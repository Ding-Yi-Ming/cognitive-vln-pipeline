from mapping_joint_fixture import JointTeacherFixture
"""Regression tests for coverage, physical links and evidence-constrained GPT mapping."""
import copy
import unittest

import numpy as np
import gzip
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from cognitive_vln.mapping import manual
from cognitive_vln.habitat import heading_vector
from pathlib import Path
from cognitive_vln.pipeline.cli import select
from cognitive_vln.mapping.task_selection import next_random_task

from cognitive_vln.io import read_json
from cognitive_vln.pipeline.world import Grid
from cognitive_vln.mapping.coverage import assert_connected_graph, connected_floor, TaskMapMonitor, completion_status, validate_task_traces
from cognitive_vln.mapping.reference_audit import audit_map
from scipy.ndimage import distance_transform_edt
from cognitive_vln.mapping.geometry import Floor, Fusion, component_sets, geometry, extend_floor
from cognitive_vln.mapping.semantic import bind, decision_graph
from cognitive_vln.mapping.teacher_mapping import validate_action
from cognitive_vln.semantic.navigation import Planner
from cognitive_vln.semantic.review import validate_review


class Mesh:
    """Two physical islands, plus a thin blocked adjacency across the main island."""
    main={(x,z) for x in range(6) for z in range(4)}
    other={(8,0),(8,1)}
    blocked={frozenset(((2,0),(3,0)))}

    def cell(self,p): return tuple(np.floor(np.asarray(p)[[0,2]]/.1).astype(int))
    def get_bounds(self): return [0.,0.,0.],[.9,.1,.4]
    def is_navigable(self,p,*a): return self.cell(p) in self.main|self.other
    def get_island(self,p): return 0 if self.cell(p) in self.main else 1
    def snap_point(self,p): return np.asarray(p)
    def try_step_no_sliding(self,a,b):
        return np.asarray(a if (frozenset((self.cell(a),self.cell(b))) in self.blocked
                              or self.get_island(a)!=self.get_island(b)) else b)


def source(opening=False, visited_island=False):
    free=np.zeros((20,14),dtype=bool);occ=free.copy()
    free[2:12,2:12]=True;occ[1:13,1:13]=True;occ[free]=False
    # A visually observed patch has no observed free link to the starting room.
    free[15:18,4:8]=True;occ[14:19,3:9]=True;occ[free]=False
    if opening:
        free[11:15,6:9]=True;occ[11:15,6:9]=False
    clearance=distance_transform_edt(free)*.1-.05;nav=free&(clearance>=.1)
    f=Floor(0,0.,.1,[0,0],free,occ,clearance,nav)
    f.walk=np.zeros_like(nav);f.walk[2,3]=True;f.walk[3,3]=True
    f.walk_links={((2,3),(3,3))};f.walk_points={}
    if visited_island:f.walk[16,5]=True
    return f


class MappingQuality(unittest.TestCase):
    def test_exclude_unconnected_without_official_mesh(self):
        floor,audit,_=connected_floor(source(),[.25,0,.35],radius=.1)
        self.assertIsNone(audit["true_coverage"])
        self.assertFalse(audit["reference_used"])
        self.assertGreater(audit["unattached_candidate_cells"],0)
        self.assertEqual(audit["components"],1)
        self.assertEqual(audit["visited_cells_recovered_from_clearance"],1)
        self.assertTrue(floor.contains((2,3)))
        self.assertFalse(floor.contains((16,5)))
        self.assertTrue(floor.contains((16,5),floor.free))
        self.assertFalse(floor.contains((16,5),floor.occupied))
        self.assertIs(extend_floor(floor,{(16,5)},set(),.1),floor)
        reloaded=Floor.load(floor.dictionary())
        self.assertEqual(len(component_sets(reloaded)),1)
        nodes,edges=geometry([reloaded]);_,entities,_=bind(nodes,edges,{},[],{})
        assert_connected_graph(nodes,edges,decision_graph(nodes,edges,entities))

    @staticmethod
    def task(i):
        return {"episode_id":str(i),"instruction":"walk through the hall","terminal":"teacher_stop",
                "steps":[{"position":[.25,0,.35]}],"task_end_step":0,
                "decisions":[{"phase":"TASK","step_index":0,"choice":{"stop":True}}]}

    def test_actionable_frontier_prevents_completion_even_after_five_tasks(self):
        mapping={"robot_clearance_m":.1,"frontier":{"frontier_min_width_m":.2,"frontier_approach_m":.5}}
        m=TaskMapMonitor(mapping)
        for n in range(1,6):
            audit=m.observe([source(opening=True)],[.25,0,.35],[self.task(i) for i in range(n)])
        self.assertGreater(audit["actionable_frontier_groups"],0)
        self.assertFalse(audit["ready"])
        self.assertIsNone(audit["true_coverage"])

    def test_single_task_can_finish_without_arbitrary_exploration_quota(self):
        mapping={"robot_clearance_m":.1}
        monitor=TaskMapMonitor(mapping)
        a=monitor.observe([source()],[.25,0,.35],[self.task(0)])
        self.assertTrue(a["ready"])
        layer,=monitor.connected_layers
        self.assertEqual(int(layer.nav.sum()),a["active_cells"])
        self.assertTrue(layer.contains((2,3)))  # recovered walked cell
        self.assertFalse(layer.contains((16,5)))  # unconnected patch
        self.assertGreater(a["new_observed_cells"],10)
        self.assertEqual(a["completion_claim"],"task_integrated_then_global_sensor_evidence_only")
        self.assertIsNone(a["true_coverage"])
        self.assertFalse(a["reference_used"])
        # A genuine visited island cannot be hidden simply by excluding it from the graph.
        b=monitor.observe([source(visited_island=True)],[.25,0,.35],[self.task(0),self.task(1)])
        self.assertFalse(b["ready"]);self.assertGreater(b["unattached_visited_cells"],0)

    def test_an_isolated_start_without_depth_evidence_is_not_a_complete_map(self):
        fusion=Fusion(.1,.1,0.)
        fusion.visit([.25,0,.35])
        a=TaskMapMonitor({"robot_clearance_m":.1}).observe(fusion.finalize(),[.25,0,.35],[self.task(0)])
        self.assertFalse(a["ready"])
        self.assertEqual(a["observed_free_beyond_path_cells"],0)

    def test_unrequested_post_stop_exploration_is_rejected(self):
        t=self.task(0)
        validate_task_traces([t])
        for invalid in ("phase","extra_step","extra_decision"):
            bad=copy.deepcopy(t)
            if invalid=="phase": bad["decisions"][0]["phase"]="EXPLORE"
            elif invalid=="extra_step": bad["steps"].append({"position":[.5,0,.35]})
            else: bad["decisions"].append({"phase":"TASK","choice":{"yaw":0,"steps":1},"motion":{}})
            with self.assertRaises(ValueError): validate_task_traces([bad])

    def test_only_final_global_pass_preserves_task_endpoint(self):
        t=self.task(0)
        t["decisions"]+=[{"phase":"POST_TASK","step_index":0,"choice":{"yaw":0,"steps":1},"motion":{"moves":1}},
                        {"phase":"POST_TASK","step_index":1,"choice":{"end":True}}]
        t["steps"].append({"position":[.25,0,.10],"action":"move_forward","collided":False})
        t["post_task"]={"scope":"global_completion","requested":True,"termination":"global_complete","actions":1}
        validate_task_traces([t],1)
        self.assertEqual(len(t["steps"][:t["task_end_step"]+1]),1)
        bad=copy.deepcopy(t);bad["decisions"][0]["choice"]["explore_after_stop"]=True
        with self.assertRaises(ValueError): validate_task_traces([bad],1)
        bad=copy.deepcopy(t);bad["decisions"][-1]["choice"]={"stop":True}
        with self.assertRaises(ValueError): validate_task_traces([bad],1)
        bad=copy.deepcopy(t);bad["post_task"]["scope"]="task_integrated"
        with self.assertRaises(ValueError): validate_task_traces([bad],1)

    def test_tasks_follow_fixed_random_order_not_coverage(self):
        pool=[{"id":"0","start":[.25,0,.35],"instruction":"walk through the hall"},
              {"id":"1","start":[5,0,.35],"instruction":"walk through the kitchen"},
              {"id":"2","start":[-5,0,.35],"instruction":"walk through the hall"}]
        self.assertEqual(next_random_task(pool,[])["id"],"0")
        self.assertEqual(next_random_task(pool,[self.task(0)])["id"],"1")
        with self.assertRaises(ValueError): next_random_task(pool,[self.task(2)])

    def test_fixed_random_pool_has_only_requested_tasks_and_preserves_holdout(self):
        cfg=read_json("configs/main.json")
        with tempfile.TemporaryDirectory() as folder:
            cfg["annotation"]=str(Path(folder)/"tasks.json.gz")
            episodes=[{"scene_id":cfg["scene"],"trajectory_id":str(i),"episode_id":str(2*i+j),
                       "start_position":[i,0,0],"start_rotation":[0,0,0,1],
                       "instruction":{"instruction_text":"walk to the next room"},
                       "goals":[{"position":[999,0,999]}]} for i in range(60) for j in range(2)]
            with gzip.open(cfg["annotation"],"wt") as f: json.dump({"episodes":episodes},f)
            # Independent reconstruction of the original random sample.
            import random
            rng=random.Random(cfg["seed"]);ids=sorted(str(i) for i in range(60));rng.shuffle(ids)
            groups={str(i):[r for r in episodes if r["trajectory_id"]==str(i)] for i in range(60)}
            expected=[str(rng.choice(sorted(groups[i],key=lambda r:str(r["episode_id"])))["episode_id"]) for i in ids[:25]]
            new=select(cfg)
            self.assertEqual([r["id"] for r in new["mapping"]+new["evaluation"]],expected)
            self.assertEqual(len(new["mapping"]),5)
            self.assertEqual(len(new["evaluation"]),20)
            self.assertFalse({r["trajectory_id"] for r in new["mapping"]}&{r["trajectory_id"] for r in new["evaluation"]})
            self.assertTrue(all("goals" not in r for r in new["mapping"]))

    def test_actual_motion_rescues_narrow_walked_corridor(self):
        fusion=Fusion(.1,.1,0.)
        steps=[{"position":[.05,0,.05]}, {"position":[.30,0,.05],"action":"move_forward","collided":False},
               {"position":[.55,0,.05],"action":"move_forward","collided":False}]
        fusion.motion(steps)
        raw=fusion.finalize()[0];self.assertEqual(int(raw.nav.sum()),0)
        f,a,_=connected_floor(raw,steps[0]["position"],radius=.1)
        self.assertGreaterEqual(a["active_cells"],5)
        self.assertEqual(len(component_sets(f)),1)
        self.assertEqual(a["visited_cells_recovered_from_clearance"],a["active_cells"])

    def test_sensor_candidate_does_not_fall_back_to_live_free(self):
        floor,_,_=connected_floor(source(),[.25,0,.35],radius=.1)
        data={"geometry":{"nodes":{},"edges":{}},"semantic":{"entities":{},"regions":{}},
              "decision_graph":{"nodes":[]},"settings":{"robot_clearance_m":.1}}
        planner=Planner(data,[floor],read_json("configs/main.json"))
        grid=Grid(.1,.7,.1);a=[1.05,0,.55];b=[1.65,0,.55]
        grid.traverse(a,b);planner.live_free=set(grid.traversed)
        self.assertFalse(planner.steerable(a,b,grid))

    def test_official_map_is_only_a_post_freeze_metric(self):
        raw=np.zeros((9,4),dtype=bool)
        for p in Mesh.main:raw[p]=True
        raw[0,0]=False;raw[8,0]=True
        f=Floor(0,0.,.1,[0,0],raw,np.zeros_like(raw),np.ones_like(raw,dtype=float),raw)
        data={"schema_version":7,"floor_maps":[f.dictionary()],"settings":{"geometry_mode":"sensor_connected"}}
        original=copy.deepcopy(data)
        report=audit_map(data,Mesh(),[.15,0,.15])
        self.assertEqual(report["reference_main_cells"],24)
        self.assertEqual(report["true_positive_cells"],23)
        self.assertEqual(report["false_negative_cells"],1)
        self.assertEqual(report["wrong_island_navigation_cells"],1)
        self.assertEqual(report["purpose"],"post_freeze_evaluation_only")
        self.assertEqual(data,original)

    def test_mapping_action_requires_safe_candidate_or_scan(self):
        request={"phase":"TASK","views":["front"],"scan_yaws":[15],"max_forward_steps_by_yaw":{"+0":3}}
        for choice in ({"yaw":0,"steps":3},{"yaw":15,"steps":0},{"end":True},{"stop":True}):
            self.assertEqual(validate_action(choice,request),choice)
        for choice in ({"yaw":90,"steps":2},{"yaw":0,"steps":4},{"yaw":90,"steps":0},
                       {"yaw":0,"steps":1,"cues":{"back":["invisible landmark"]}}):
            with self.assertRaises(ValueError): validate_action(choice,request)

        with self.assertRaises(ValueError): validate_action({"stop":True},{**request,"phase":"POST_TASK"})
        self.assertEqual(validate_action({"end":True},{**request,"phase":"POST_TASK","exploration_scope":"global_completion","global_geometry_ready":True}),{"end":True})
        with self.assertRaises(ValueError): validate_action({"stop":True,"explore_after_stop":True},request)
        with self.assertRaises(ValueError): validate_action({"stop":True,"explore_after_stop":True},{**request,"post_task_available":True})

    def test_survey_cues_are_bound_to_real_direction_frames(self):
        request={"phase":"TASK","views":["front"],"scan_yaws":[],"max_forward_steps_by_yaw":{},
                 "survey_available":True,"route_survey":{"frames":{"left":"f1","back":"f2"}}}
        self.assertEqual(validate_action({"survey":True},request),{"survey":True})
        self.assertEqual(validate_action({"stop":True,"survey_cues":{"back":["door"]}},request)["survey_cues"],{"back":["door"]})
        with self.assertRaises(ValueError): validate_action({"survey":True},{**request,"survey_available":False})
        with self.assertRaises(ValueError): validate_action({"stop":True,"survey_cues":{"right":["door"]}},request)
        with self.assertRaises(ValueError): validate_action({"stop":True,"survey":True},request)

    @staticmethod
    def fake_sim():
        obs={"rgb":np.zeros((32,32,3),dtype=np.uint8),"depth":np.zeros((32,32),dtype=float)}
        class Sim:
            def __enter__(self): return self
            def __exit__(self,*a): pass
            def reset(self,p,r):
                self.p=np.asarray(p,dtype=float);self.yaw=0;self.steps=[self.pose()];return obs
            def pose(self):
                angle=np.radians(self.yaw)/2
                return {"position":self.p.tolist(),"rotation_xyzw":[0.,float(np.sin(angle)),0.,float(np.cos(angle))]}
            def forward(self): return heading_vector(self.yaw)
            def camera(self,view):
                return {**self.pose(),"position":(self.p+[0,1.25,0]).tolist(),
                        "width":32,"height":32,"fx":16,"fy":16,"cx":15.5,"cy":15.5}
            def step(self,action):
                if action=="turn_left": self.yaw+=15
                elif action=="turn_right": self.yaw-=15
                else: self.p+=self.forward()*.25
                self.steps.append({**self.pose(),"action":action,"collided":False});return obs
        return Sim()

    def test_survey_skips_enclosed_observed_room_and_reuses_views_across_tasks(self):
        cfg=read_json("configs/main.json");sim=self.fake_sim()
        pos=[.05,0,.05];sim.reset(pos,[0,0,0,1])
        with tempfile.TemporaryDirectory() as folder:
            rec=manual.Recorder(Path(folder),sim,cfg)
            for x in range(-10,11):
                for z in range(-10,11):
                    rec.grid.cells[(x,0,z)]=2 if abs(x)==10 or abs(z)==10 else -2
            rec.begin_task()
            # Unknown beyond the observed closed wall is not a reason to scan.
            self.assertEqual(rec.survey_plan(),[])
            self.assertFalse(rec.survey_due())
            # Opening in one wall -> unseen directions, but not all around.
            for z in range(-5,6): rec.grid.cells.pop((-10,0,z),None)
            plan=rec.survey_plan();self.assertTrue(plan)
            self.assertTrue(all(r["yaw"]>0 for r in plan))
            # Acquired directional view is remembered across a task reset.
            yaw=plan[0]["yaw"];angle=np.radians(yaw)/2
            rec.remember_view(pos,{"rotation_xyzw":[0.,float(np.sin(angle)),0.,float(np.cos(angle))]},np.ones((8,8)))
            rec.begin_task()
            self.assertTrue(rec.already_observed(pos,yaw))
            self.assertNotIn(yaw,[r["yaw"] for r in rec.survey_plan()])

    def test_semantic_scope_has_no_distance_cutoff_and_keeps_original_route(self):
        cfg=read_json("configs/main.json");sim=self.fake_sim()
        pos=[.05,0,.05];sim.reset(pos,[0,0,0,1])
        with tempfile.TemporaryDirectory() as folder:
            rec=manual.Recorder(Path(folder),sim,cfg)
            rec.begin_task();rec.phase="POST_TASK";rec.task_boundary=0
            for x in range(-50,51):
                for z in range(-50,51):
                    rec.grid.cells[(x,0,z)]=-2
            gap={"frontier_position":[3.55,0,.05],"approach_position":[3.05,0,.05]}
            door={"frontier_position":[.55,0,.05],"approach_position":[.45,0,.05]}
            rows=rec.frontier_catalog([gap,door])
            self.assertEqual(len(rows),2)
            self.assertGreater(rows[0]["distance_to_original_task_route_m"],2)
            self.assertLess(rows[1]["distance_to_original_task_route_m"],1)
            self.assertNotIn("within_local_route_scope",rows[0])
            # The farther same-room gap stays selectable; even after a mapping detour
            # its advisory route distance is anchored to the task, not the detour.
            sim.steps.append({"position":[2.55,0,.05],"action":"move_forward","collided":False})
            self.assertEqual(rec.frontier_catalog([gap])[0]["distance_to_original_task_route_m"],3.0)
            self.assertEqual(rec.task_route(),[pos])
            with patch.object(manual,"safe",return_value=True):
                self.assertEqual(rec.options()["+0"],10)
            with patch.object(manual,"safe",return_value=False):
                self.assertEqual(rec.options(),{})
            rec.post_scope="global_completion";rec.task_boundary=400
            self.assertEqual(rec.action_limit(),900)
            self.assertEqual(rec.action_limit("TASK"),500)

    def test_gaps_remain_pending_without_local_post_task_motion(self):
        portal={"id":"portal"};gap={"id":"gap"}
        request={"phase":"TASK","exploration_scope":"task_integrated","views":["front"],
                 "frontier_catalog":[portal,gap]}
        defer=[{"id":"portal","reason":"opening still needs global inspection","view":"front"}]
        result=validate_action({"stop":True,"deferred_frontiers":defer},request)
        self.assertEqual(result["deferred_frontiers"],defer)
        with self.assertRaises(ValueError):
            validate_action({"stop":True,"explore_after_stop":True},request)
        with self.assertRaises(ValueError):
            validate_action({"end":True,"deferred_frontiers":defer},
                            {**request,"phase":"POST_TASK","exploration_scope":"global_completion"})
        with self.assertRaises(ValueError):
            validate_action({"yaw":0,"steps":1},{**request,"phase":"POST_TASK","exploration_scope":"local_region"})

    def test_final_global_sweep_cannot_declare_completion_with_remaining_gaps(self):
        request={"phase":"POST_TASK","exploration_scope":"global_completion","views":["front"],
                 "global_geometry_ready":False,"frontier_catalog":[{"id":"gap"}]}
        with self.assertRaises(ValueError):validate_action({"end":True},request)
        with self.assertRaises(ValueError):validate_action({"end":True,"blocked":True},request)
        self.assertTrue(validate_action({"end":True,"blocked":True,"reason":"no safe observed route"},request)["blocked"])
        with self.assertRaises(ValueError):validate_action({"end":True,"deferred_frontiers":[{"id":"gap","reason":"later"}]},request)
        request["global_geometry_ready"]=True
        self.assertTrue(validate_action({"end":True},request)["end"])

    def test_only_final_global_pass_can_freeze_map_even_if_early_geometry_closed(self):
        mapping={"robot_clearance_m":.1,"mapping_task_budget":2}
        monitor=TaskMapMonitor(mapping)
        local=self.task(0);local["post_task"]={"scope":"task_integrated","requested":False,"termination":None,"actions":0}
        a=monitor.observe([source()],[.25,0,.35],[local])
        self.assertFalse(a["ready"]);self.assertIn("fixed random mapping tasks not yet finished",a["stop_reasons"])
        final=self.task(1)
        final["post_task"]={"scope":"global_completion","requested":True,"termination":"global_complete","actions":0}
        final["decisions"].append({"phase":"POST_TASK","step_index":0,"choice":{"end":True}})
        b=monitor.observe([source()],[.25,0,.35],[local,final])
        self.assertTrue(b["ready"]);self.assertTrue(b["global_pass_accepted"])
        self.assertEqual(b["global_exploration_actions"],0)
        final["post_task"]["termination"]="global_blocked"
        final["decisions"][-1]["choice"]={"end":True,"blocked":True,"reason":"unconfirmed visual opening"}
        c=monitor.observe([source()],[.25,0,.35],[local,final])
        self.assertTrue(c["ready"])
        self.assertEqual(c["coverage_status"],"partial")
        self.assertFalse(c["global_pass_accepted"])
        self.assertTrue(c["global_pass_finished"])
        with self.assertRaises(ValueError):validate_task_traces([final],2)

    def test_collector_forbids_local_pass_and_runs_only_final_global_pass(self):
        for tasks_only in (False,True):
            with self.subTest(tasks_only=tasks_only):
                cfg=read_json("configs/main.json");cfg["mapping_tasks"]=2
                cfg["mapping"]["route_survey"]["max_targets_per_station"]=1
                sim=self.fake_sim();calls=[]
                class GPT(JointTeacherFixture):
                    def __init__(self,*a): pass
                    def legacy_request(self,system,request,images):
                        calls.append(request)
                        task=request["task"]
                        if request["phase"]=="TASK":
                            assert request["route_survey"] and len(images)==3
                            assert request["is_final_mapping_task"]==(task=="1")
                            return {"stop":True}
                        assert task=="1", "non-final task started forbidden local exploration"
                        assert request["exploration_scope"]=="global_completion"
                        assert request["task_completed"]
                        global_calls=[r for r in calls if r["task"]=="1" and r["phase"]=="POST_TASK"]
                        if len(global_calls)==1: return {"end":True}  # premature END must be corrected
                        if request.get("validation_feedback"): return {"yaw":0,"steps":1}
                        return {"end":True,"blocked":True,"reason":"simulated sensor has no depth"}
                tasks=[{"id":str(i),"start":[.25+2*i,0,.35],"rotation":[0,0,0,1],"instruction":"Go forward."} for i in range(2)]
                # Safety and scope motion are isolated here; separate tests exercise the real guard.
                with tempfile.TemporaryDirectory() as folder, patch.object(manual,"Habitat",return_value=sim), patch.object(manual,"scene",return_value=SimpleNamespace(path="test",identity=lambda:{"scene":"test"})), patch.object(manual,"select",return_value={"mapping":tasks,"evaluation":[]}), patch.object(manual,"MappingTeacher",GPT), patch.object(manual,"safe",return_value=True):
                    args=SimpleNamespace(output=folder,resume=False,revisit=None,teacher="gpt",no_detector=True,teacher_max_calls=None,max_decisions=5,tasks_only=tasks_only)
                    manual.collect(args,cfg)
                    traces=manual.read_traces(Path(folder)/"teacher_trajectories.jsonl")
                    self.assertEqual([t["episode_id"] for t in traces],["0","1"])
                    local,final=traces
                    self.assertEqual(local["terminal"],"teacher_stop")
                    self.assertEqual(local["post_task"]["actions"],0)
                    self.assertFalse(local["post_task"]["requested"])
                    self.assertEqual(local["task_end_step"],local["decisions"][0]["step_index"])
                    self.assertEqual(local["task_end_step"],local["survey_turn_actions"])
                    self.assertEqual(final["post_task"]["scope"],"global_completion")
                    if tasks_only:
                        self.assertFalse(final["post_task"]["requested"])
                        self.assertEqual(final["post_task"]["termination"],"skipped_by_request")
                        self.assertEqual(final["post_task"]["actions"],0)
                        self.assertTrue(all(q["phase"]=="TASK" for q in calls))
                        audit=read_json(Path(folder)/"coverage_progress.json")[-1]
                        self.assertFalse(audit["global_pass_finished"])
                        self.assertFalse(audit["ready"])
                        validate_task_traces(traces,2)
                        local["post_task"]["termination"]="skipped_by_request"
                        with self.assertRaises(ValueError):
                            validate_task_traces(traces,2)
                        continue
                    self.assertTrue(final["post_task"]["requested"])
                    # The simulated sensor supplies no admitted goal: the correction
                    # is an unbound step and must not be executed.
                    self.assertEqual(final["post_task"]["actions"],0)
                    self.assertTrue(final["decisions"][-1]["choice"]["blocked"])
                    self.assertEqual(final["post_task"]["termination"],"global_blocked")
                    self.assertNotIn("explore_after_stop",final["decisions"][0]["choice"])
                    # Neither premature success nor a corrected, unbound step is executable.
                    post=[r for r in calls if r["phase"]=="POST_TASK"]
                    self.assertEqual(len(post),2)
                    self.assertIn("navigation.operation",post[1]["validation_feedback"])
                    self.assertEqual(post[1]["previous_invalid_response"]["navigation"]["operation"],"COMPLETE_GLOBAL_COVERAGE")
                    self.assertFalse(read_json(Path(folder)/"coverage_progress.json")[-1]["ready"])
                    validate_task_traces(traces,2)
                    restored=manual.Recorder(Path(folder),sim,cfg)
                    manual.restore(restored)
                    survey=local["route_surveys"][0];target=survey["targets"][0]
                    self.assertTrue(restored.already_observed(survey["pose"]["position"],target["yaw"]))
                    final["post_task"].update(requested=False,termination="skipped_by_request")
                    with self.assertRaises(ValueError):
                        validate_task_traces(traces,2)

    def test_review_cannot_invent_evidence_or_nodes(self):
        data={"source":{"scene":"scene"},"frames":{"f1":{"views":{"front":{}}}},
              "geometry":{"nodes":{"g1":{}}},"semantic":{"regions":{"room":{"evidence_refs":["f1:front"]}},"entities":{}}}
        traces=[{"decisions":[{"frame":"f1"}]}]
        review={"scene":"scene","review":"observed","region_updates":{"room":{"category":"hall",
            "status":"confirmed","evidence_refs":["f1:front"]}},"entity_updates":{},"new_entities":{"door":{"category":"door","aliases":[],
            "pins":[["f1:front",.3,.4]]}},"relations":[],"revisit_requests":[]}
        self.assertEqual(validate_review(review,data,traces),review)
        invalid=copy.deepcopy(review);invalid["new_entities"]["door"]["pins"][0][0]="f99:front"
        with self.assertRaises(ValueError):validate_review(invalid,data,traces)
        invalid=copy.deepcopy(review);invalid["revisit_requests"]=[{"node":"imaginary","reason":"test","evidence_refs":[]}]
        with self.assertRaises(ValueError):validate_review(invalid,data,traces)
        with self.assertRaises(ValueError):validate_review(review,data,traces,allowed_refs=[])
        invalid=copy.deepcopy(review);invalid["relations"]=[{"subject":"room","object":"door","type":"reachable","evidence_refs":["f1:front"]}]
        with self.assertRaises(ValueError):validate_review(invalid,data,traces)

    def test_disconnected_graph_is_rejected_even_if_nodes_have_degree(self):
        nodes={n:{"adjacent":[f"{n}>{q}"]} for n,q in [("a","b"),("b","a"),("c","d"),("d","c")]}
        edges={e:{"from":e[0],"to":e[-1],"length_m":1.} for n in nodes.values() for e in n["adjacent"]}
        with self.assertRaises(ValueError):assert_connected_graph(nodes,edges)

if __name__=="__main__":
    unittest.main()
