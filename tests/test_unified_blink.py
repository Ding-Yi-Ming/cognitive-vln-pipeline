"""Unified Blink candidate protection/progress tests without model weights."""
import unittest
from types import SimpleNamespace

from cognitive_vln.v3.candidate_supplement import propose
from cognitive_vln.v3.blink_recall import select_unified_goals
from cognitive_vln.v3.ordered_retrieval import completed_region_occurrences
from test_blink_recall import fixture, option

class UnifiedBlinkTests(unittest.TestCase):
    def test_single_joint_batch_and_joint_compact_ranking(self):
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
        audit=log["atomic_recall"]
        self.assertEqual(set(audit["sources"]),set(additions))
        self.assertEqual(set(audit["ordered_move_goals"]),{"d", *additions})
        self.assertLessEqual(len(additions),4)
        self.assertLessEqual(len(additions)+len(base),12)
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
        def run(fs,routes=()):
            rows=[{"clause":"Wait by the sofa","eligible":fs,"matched_objects":[]}]
            return select_unified_goals(planner,"b1","Cross the dining room. Enter the bathroom. Wait by the sofa.",
                {"movements":[{"nodes":["d","b1"],"moved_m":5}]},pool,base,routes,rows,8,(),gap=.15)
        added,log=run([oldfact,localfact])
        self.assertNotIn("old",added)
        self.assertIn("new",added)
        self.assertIn("old",log["progress"]["deferred_goals"])
        added,log=run([oldfact])
        self.assertIn("old",added)
        self.assertNotIn("old",log["progress"]["deferred_goals"])
        # The same progress rule now applies to Blink route recall too.
        added,log=run([oldfact,localfact],[{"clause":"Wait by the sofa","eligible":[{"goal":"old","score":.9}]}])
        self.assertNotIn("old",added)
        # A valid earlier room target needed later must remain possible.
        self.assertIn("old",run([oldfact])[0])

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


class GeneralCandidateRankingTests(unittest.TestCase):
    def test_same_policy_across_unseen_label_and_node_names(self):
        """No scene names, reference endpoints or historical success in selection."""
        from copy import deepcopy
        from cognitive_vln.v3.candidate_supplement import MODEL_ID
        # Two independent fictional maps with different categories, graph IDs,
        # coordinate ranges and scale. Only their live score bands are inputs.
        for prefix, room, obj, other, scale in (
                ("alpha-", "study", "desk", "balcony", 1.),
                ("new-", "laundry", "washer", "garage", 2.)):
            with self.subTest(room=room):
                rid=prefix+"r"
                distractor=prefix+"other"
                goal=prefix+"target"
                canonical=prefix+"anchor"
                bad=prefix+"bad"
                basegoal=prefix+"base"
                planner=SimpleNamespace(
                    regions={rid:{"label":room,"category":room,"anchors":[canonical]},
                             distractor:{"label":other,"category":other,"anchors":[bad]}},
                    nodes={}, entities={prefix+"entity":{"name":obj,"region":rid,
                        "targets":[{"node":goal,"kind":"near_landmark","approach_role":"primary"}]}},
                    coarse_object_hints={}, target_retrieval={"mentions":[]},
                    local_object_activation_m=3.)
                pool=[option(basegoal,distractor,distance=1.*scale),
                      option(goal,rid,distance=2.*scale),
                      option(canonical,rid,distance=1.5*scale),
                      option(bad,distractor,distance=4.*scale)]
                base=[pool[0],{"goal":"STOP","kind":"stop"},{"goal":"REPLAN","kind":"replan"}]
                facts=[{"goal":goal,"channel":"landmark","instance":prefix+"entity",
                        "label":obj,"score":.9,"trust":"verified","priority":0,
                        "entity":prefix+"entity","kind":"near_landmark","mode":"destination"},
                       {"goal":canonical,"channel":"region","instance":rid,
                        "label":room,"score":.26,"trust":"verified","priority":0}]
                # The weaker room score must not be rejected by the strong
                # object score; both independent physical alternatives fit.
                rows=[{"clause":"Go to the "+obj,"eligible":facts,"matched_objects":facts[:1],"matches":facts}]
                snapshot=deepcopy(base)
                extra,audit=select_unified_goals(planner,None,"Go to the "+obj,{"movements":[]},
                    pool,base,[],rows,2,(),gap=.15)
                self.assertEqual(base,snapshot)
                self.assertEqual(set(extra),{goal,canonical})
                self.assertEqual(audit["ordered_move_goals"][0],goal)
                self.assertNotIn(bad,extra)
                self.assertEqual(set(audit["selected_evidence"]),{goal})

    def test_route_and_atomic_same_goal_preserve_actual_evidence(self):
        ranker,planner,pool,base=fixture()
        ranker.score_many=lambda qs,ls: [[.95 if j==2 else .9 if l in {"toilet","washroom"} else
                    .88 if l=="commode" else .05 for j,l in enumerate(ls)] for _ in qs]
        # Make the far mapped commode share the route winner's coarse anchor.
        next(o for o in pool if o["goal"]=="t")["distance_m"]=8.
        extra,log=propose(ranker,planner,None,"Go to the bathroom",{"movements":[]},pool,base,())
        self.assertIn("b1",extra)
        self.assertTrue(any(f["entity"]=="t" and f["mode"]=="coarse"
                            for f in log["atomic_recall"]["selected_evidence"]["b1"]))

    def test_flat_encoder_does_not_shuffle_rule_candidates(self):
        ranker,planner,pool,base=fixture()
        ranker.score_many=lambda qs,ls:[[.2]*len(ls) for _ in qs]
        from copy import deepcopy
        base=[deepcopy(pool[0]),deepcopy(pool[2]),*base[1:]]
        planner.target_retrieval={"mentions":[{"text":"bathroom","word_index":2,
            "ranked_nodes":["b1","d"],"regions":["bath1"]}]}
        extra,log=propose(ranker,planner,None,"Enter the bathroom",{"movements":[]},pool,base,())
        self.assertEqual(extra,[])
        self.assertEqual(log["atomic_recall"]["ordered_move_goals"],["d","b1"])

    def test_final_letters_and_base_audit_follow_ranked_goals(self):
        from cognitive_vln.v3.navigation import order_supplemented_options
        from copy import deepcopy
        _,_,pool,base=fixture()
        options=[*deepcopy(base),deepcopy(pool[2])]
        for i,o in enumerate(options): o["id"]=chr(65+i)
        snapshot=deepcopy(options)
        info={"base_goals":["d","STOP","REPLAN"],
              "atomic_recall":{"ordered_move_goals":["b1","d"]}}
        actual=order_supplemented_options(options,info)
        self.assertEqual(options,snapshot)
        self.assertEqual([o["goal"] for o in actual],["b1","d","STOP","REPLAN"])
        self.assertEqual([o["id"] for o in actual],list("ABCD"))
        self.assertEqual(info["base_action_ids"],["B","C","D"])
        self.assertTrue(all({k:v for k,v in o.items() if k!="id"} ==
                            {k:v for k,v in next(x for x in options if x["goal"]==o["goal"]).items() if k!="id"}
                            for o in actual))

if __name__=="__main__":
    unittest.main()
