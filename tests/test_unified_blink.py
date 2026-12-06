"""Unified Blink candidate protection/progress tests without model weights."""
import unittest
from types import SimpleNamespace

from cognitive_vln.v3.candidate_supplement import propose
from cognitive_vln.v3.blink_recall import select_unified_goals
from cognitive_vln.v3.ordered_retrieval import completed_region_occurrences
from test_blink_recall import fixture, option

class UnifiedBlinkTests(unittest.TestCase):
    def test_single_joint_batch_and_protected_route_prefix(self):
        ranker, planner, pool, base=fixture()
        calls=[]
        def scores(queries,passages):
            calls.append((queries,passages))
            return [[.95 if j==2 else
                     .9 if label in {"toilet","washroom"} else .88 if label=="commode" else .05
                     for j,label in enumerate(passages)] for _ in queries]
        ranker.score_many=scores
        additions,log=propose(ranker,planner,None,"Enter the bathroom.",{"movements":[]},pool,base,())
        self.assertEqual(len(calls),1)
        self.assertEqual(len(calls[0][0]),2)
        self.assertEqual(log["atomic_recall"]["scoring_calls"],1)
        protected=log["atomic_recall"]["protected_route_goals"]
        self.assertTrue(protected)
        self.assertEqual(additions[:len(protected)],protected)
        self.assertIn("b2",additions)
        self.assertIn("t",additions)
        self.assertEqual(len(set(additions)),len(additions))
        self.assertEqual(len(base),3)

    def test_completed_region_needs_actual_later_transition_and_handles_repeat(self):
        nodes={"a":{"regions":["r1"]},"b":{"regions":["r2"]},"c":{"regions":["r1"]}}
        p=SimpleNamespace(nodes=nodes)
        mentions=[{"regions":["r1"],"word_index":2},{"regions":["r2"],"word_index":7}]
        history={"movements":[{"nodes":["a","b"],"moved_m":2.}]}
        self.assertEqual(completed_region_occurrences(mentions,p,["r2"],history),{"r1":7})
        self.assertEqual(completed_region_occurrences(mentions,p,["r2"],{"movements":[]}),{})
        self.assertEqual(completed_region_occurrences(mentions,p,["r1"],{"movements":[{"nodes":["a","c"],"moved_m":1.}]}),{})
        self.assertEqual(completed_region_occurrences(mentions+[{"regions":["r1"],"word_index":10}],p,["r2"],history),{})
        # A planned route does not count as actual motion.
        self.assertEqual(completed_region_occurrences(mentions,p,["r2"],{"movements":[{"nodes":["a","b"],"moved_m":0.}]}),{})

    def test_return_demoted_only_if_later_equivalent_current_room(self):
        ranker, planner, pool, base=fixture()
        planner.nodes={"d":{"regions":["dine"]},"b1":{"regions":["bath1"]}}
        planner.target_retrieval={"mentions":[{"regions":["dine"],"word_index":2},{"regions":["bath1"],"word_index":6}]}
        old=option("old","dine",distance=5)
        local=option("new","bath1",distance=1)
        old["path"][-1]=[5.,0.,2.]
        local["path"][-1]=[1.,0.,2.]
        pool.extend([old,local])
        oldfact={"goal":"old","channel":"landmark","instance":"old_obj","label":"sofa","score":.8,"trust":"verified","priority":0}
        localfact={**oldfact,"goal":"new","instance":"new_obj"}
        def run(fs,protected=()):
            rows=[{"clause":"Wait by the sofa","eligible":fs,"matched_objects":[]}]
            return select_unified_goals(planner,"b1","Cross the dining room. Enter the bathroom. Wait by the sofa.",
                {"movements":[{"nodes":["d","b1"],"moved_m":5}]},pool,base,protected,rows,8,(),gap=.15)
        added,log=run([oldfact,localfact])
        self.assertNotIn("old",added)
        self.assertIn("new",added)
        self.assertIn("old",log["progress"]["deferred_goals"])
        added,log=run([oldfact])
        self.assertIn("old",added)
        self.assertNotIn("old",log["progress"]["deferred_goals"])
        # Protection is absolute even when the learned progress heuristic disagrees.
        added,log=run([oldfact,localfact],["old"])
        self.assertEqual(added[0],"old")

    def test_offline_goal_coverage_is_geodesic_and_outside_only(self):
        from cognitive_vln.v3.evaluate import goal_candidate_coverage
        from math import dist
        sim=SimpleNamespace(path=lambda p,q:(dist(p,q),[p,q]))
        rows=[{"position":[0,0,0],"selected_id":"A","candidates":[
            {"id":"A","kind":"known","path":[[0,0,0],[4,0,0]]},
            {"id":"B","kind":"stop","path":[[0,0,0]]}]},
            {"position":[4,0,0],"selected_id":"A","candidates":[]}]
        self.assertEqual(goal_candidate_coverage(sim,rows,[5,0,0]),
            {"outside_goal_decisions":1,"goal_endpoint_offered":1,"goal_endpoint_selected":1})

    def test_no_semantic_refill_for_pure_turn_and_preserve_overflow(self):
        ranker,planner,pool,base=fixture()
        added,log=propose(ranker,planner,None,"Turn left.",{"movements":[]},pool,base,())
        self.assertEqual(added,[])
        extra=[{"goal":f"base{i}","id":f"base{i}","kind":"stop","evidence":[]} for i in range(13)]
        added,log=propose(ranker,planner,None,"Go into the bathroom.",{"movements":[]},pool,base+extra,())
        self.assertEqual(added,[])
        self.assertIn("b1",log["atomic_recall"]["overflow_goals"])
        self.assertIn("b2",log["atomic_recall"]["overflow_goals"])

if __name__=="__main__":
    unittest.main()
