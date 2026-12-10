"""Route-only Blink retains baseline actions and never uses atomic recall."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from cognitive_vln.reasoning.candidate_supplement import MODEL_ID, PROTOCOL, propose
from cognitive_vln.reasoning.navigation import Planner


class RouteOnlyBlinkTests(TestCase):
    def test_variable_budget_no_atomic_recall_and_no_fixed_four_additions(self):
        planner = SimpleNamespace(nodes={"start": {"regions": []}}, regions={}, entities={})
        def option(n):
            return {"goal": f"node-{n:02}", "kind": "known", "regions": [],
                    "direction": "straight", "distance_m": float(n),
                    "destination": {"targets": []}, "evidence": []}
        pool = [option(n) for n in range(20)]
        baseline = [{**pool[0], "id": "A"}, {"goal": "STOP", "id":"B"},
                    {"goal": "REPLAN", "id":"C"}]
        before = [dict(row) for row in baseline]
        class Encoder:
            meta = {"model": MODEL_ID}
            gap = .15
            strategy = "clauses"
            def score(self, query, passages):
                self.query = query
                return [.9]*8 + [.1]*12
            def score_many(self, queries, passages):
                raise AssertionError("unexpected joint atomic scoring")
        encoder = Encoder()
        goals, audit = propose(encoder, planner, "start", "Walk forward.",
                               {"movements": []}, pool, baseline, ())
        self.assertEqual(audit["protocol"], PROTOCOL)
        self.assertNotIn("atomic_recall", audit)
        self.assertEqual(goals, [f"node-{n:02}" for n in range(1,8)])
        self.assertEqual(audit["capacity"], 13)
        self.assertEqual(baseline,before)

    def test_real_planner_appends_and_preserves_all_control_letters(self):
        nodes={f"n{i}":{"position":[float(i),0.,0.],"regions":[],"floor":0,
                       "roles":[],"entities":[],"adjacent":[]} for i in range(7)}
        edges={}
        for i in range(6):
            for a,b in [(i,i+1),(i+1,i)]:
                x,y=f"n{a}",f"n{b}"
                eid=x+">"+y
                edges[eid]={"from":x,"to":y,"path":[nodes[x]["position"],nodes[y]["position"]],"length_m":1.}
                nodes[x]["adjacent"].append(eid)
        data={"geometry":{"nodes":nodes,"edges":edges},
              "semantic":{"entities":{},"regions":{},"relations":{}},
              "decision_graph":{"nodes":["n0","n1"],"edges":{}},
              "settings":{"robot_clearance_m":.1}}
        cfg={"evidence":{"allow_local_candidates":False,"max_moves":1,"max_route_m":10}}
        def run(model=None):
            p=Planner(data,[],cfg,policy="map_only",candidate_supplement=model)
            def materialize(start,forward,node,path,route,via,kind,**kwargs):
                return {"goal":node,"kind":kind,"path":path,"edges":route,
                        "direction":"straight","distance_m":float(path[-1][0]),
                        "regions":[],"destination":{"targets":[]},"evidence":[]}
            with patch.object(p,"anchor_list",return_value=[(0.,"n0")]), \
                    patch.object(p,"steerable",return_value=True), \
                    patch.object(p,"candidate",side_effect=materialize), \
                    patch.object(p,"nearby_approaches",return_value=[]), \
                    patch.object(p,"floor",return_value=None), \
                    patch("cognitive_vln.reasoning.navigation.smooth_path",side_effect=lambda f,path:path), \
                    patch.object(p,"update_target_scope"), \
                    patch("cognitive_vln.reasoning.navigation.map_only_policy.cached_mentions",return_value=[]), \
                    patch("cognitive_vln.reasoning.navigation.map_only_policy.query_anchors",
                          side_effect=lambda p,*a,**kw:(setattr(p,"pending_objective_nodes",set()) or (set(),set()))):
                _,out,_=p.options([0.,0.,0.],[1.,0.,0.],None,"Walk to sofa",{"movements":[]},set())
            return out,p.candidate_ranking
        base,_=run()
        augmented,log=run(SimpleNamespace(meta={"model":MODEL_ID},score=lambda q,d:[.1,.1,.79,.8,.1,.1]))
        self.assertNotIn("error",log)
        self.assertEqual(augmented[:len(base)],base)
        self.assertEqual([o["goal"] for o in augmented[len(base):]],["n4","n3"])
        self.assertEqual([o["id"] for o in augmented],list("ABCDE"))
        def failed(q,d):
            raise RuntimeError("inference failed")
        same,log=run(SimpleNamespace(score=failed))
        self.assertEqual(same,base)
        self.assertIn("error",log)
