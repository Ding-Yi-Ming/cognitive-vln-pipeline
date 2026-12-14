"""Execution history and Qwen-owned STOP safeguards; no model weights needed."""
import unittest
from types import SimpleNamespace

from cognitive_vln.semantic.navigation import record_history
from cognitive_vln.semantic.map_only_policy import rank


def fixture():
    return {
        "geometry":{"nodes":{
            "left":{"position":[-.5,0.,0.],"regions":["a"]},
            "right":{"position":[.5,0.,0.],"regions":["b"]}},
            "edges":{"left>right":{"from":"left","to":"right","path":[[-.5,0.,0.],[.5,0.,0.]]},
                     "right>left":{"from":"right","to":"left","path":[[.5,0.,0.],[-.5,0.,0.]]}}},
        "semantic":{"regions":{"a":{"label":"hall"},"b":{"label":"bathroom"}},
            "entities":{},"portals":{"p":{"position":[0.,0.,0.],
            "connections":["a","b"],"kind":"doorway","geometry_edges":["left>right","right>left"]}}}}


def receipt(xs, result="arrived", y=0.):
    return record_history(fixture(),[{"position":[x,y,0.]} for x in xs],result,"right")


class NavigationProgressTests(unittest.TestCase):
    def test_only_measured_pair_reports_a_crossing(self):
        data=fixture()
        portal=data["semantic"]["portals"]["p"]
        steps=[{"position":[x,0.,0.]} for x in [-.5,-.25,0.,.25,.5]]
        def crossings():
            return [e for e in record_history(data,steps,"arrived","right")["events"]
                    if e["type"]=="cross_portal"]
        portal.update(connections=["a","b","c"],bound_regions=["a","c"])
        self.assertFalse(crossings())
        portal["bound_regions"]=["a","b"]
        self.assertEqual(len(crossings()),1)
        portal["geometry_edges"]=[]
        self.assertFalse(crossings())

    def test_crossing_from_actual_path_in_either_direction(self):
        for xs in ([-.5,-.25,0.,.25,.5],[.5,.25,0.,-.25,-.5]):
            events=[e for e in receipt(xs)["events"] if e["type"]=="cross_portal"]
            self.assertEqual(events,[{"type":"cross_portal","label":"doorway",
                                     "portal":"p","s_m":.5,
                                     "confidence":"executed_region_transition"}])

    def test_map_only_historical_receipt_omits_new_portal_inference(self):
        steps=[{"position":[x,0.,0.]} for x in [-.5,-.25,0.,.25,.5]]
        result=record_history(fixture(),steps,"arrived","right",observed_portal_history=False)
        self.assertFalse(any(e.get("confidence")=="executed_region_transition" for e in result["events"]))
        self.assertEqual(result["regions"],["a","b"])

    def test_approach_without_crossing_is_not_execution(self):
        for xs,y in (([-.5,-.25,0.],0.),([-.5,-.25,-.1,-.25,-.5],0.),
                     ([-.5,-.25,0.,.25,.5],1.)):
            self.assertFalse(any(e["type"]=="cross_portal" for e in receipt(xs,"collision",y)["events"]))

    def test_repeated_crossing_keeps_order(self):
        events=[e["s_m"] for e in receipt([-.5,-.25,0.,.25,.5,.25,0.,-.25,-.5])["events"]
                if e["type"]=="cross_portal"]
        self.assertEqual(events,[.5,1.5])

    def test_every_action_including_unmoved_stop_uses_one_call(self):
        opts=[{"id":"A","kind":"known"},{"id":"B","kind":"stop"},{"id":"C","kind":"replan"}]
        for expected in ("A","B","C"):
            requests=[]
            def call(req):
                requests.append(req)
                return {"scores":{o["id"]:float(o["id"]==expected) for o in opts},
                        "input_tokens":100,"output_tokens":1,"seconds":.5}
            picked,log=rank(SimpleNamespace(call=call),{},opts,"rgb.jpg")
            self.assertEqual(picked,expected)
            self.assertEqual(len(requests),1)
            self.assertEqual(log["input_tokens"],100)
            self.assertEqual(requests[0]["ids"],["A","B","C"])
            self.assertNotIn("stop_review",log)
            self.assertNotIn("Match the ordered instructions",requests[0]["system"])

    def test_invalid_scores_are_not_retried(self):
        opts=[{"id":"A","kind":"known"},{"id":"B","kind":"stop"}]
        calls=[]
        def worker(req):
            calls.append(req)
            return {"scores":{"A":float("nan"),"B":1.}}
        with self.assertRaises(ValueError):
            rank(SimpleNamespace(call=worker),{},opts,"rgb.jpg")
        self.assertEqual(len(calls),1)


if __name__=="__main__":
    unittest.main()
