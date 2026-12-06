"""Execution history and Qwen-owned STOP safeguards; no model weights needed."""
import unittest
from types import SimpleNamespace

from cognitive_vln.v3.navigation import record_history
from cognitive_vln.v3.map_only_policy import rank


def fixture():
    return {
        "geometry":{"nodes":{
            "left":{"position":[-.5,0.,0.],"regions":["a"]},
            "right":{"position":[.5,0.,0.],"regions":["b"]}},
            "edges":{}},
        "semantic":{"regions":{"a":{"label":"hall"},"b":{"label":"bathroom"}},
            "entities":{},"portals":{"p":{"position":[0.,0.,0.],
            "connections":["a","b"],"kind":"doorway","geometry_edges":[]}}}}


def receipt(xs, result="arrived", y=0.):
    return record_history(fixture(),[{"position":[x,y,0.]} for x in xs],result,"right")


class NavigationProgressTests(unittest.TestCase):
    def test_crossing_from_actual_path_in_either_direction(self):
        for xs in ([-.5,-.25,0.,.25,.5],[.5,.25,0.,-.25,-.5]):
            events=[e for e in receipt(xs)["events"] if e["type"]=="cross_portal"]
            self.assertEqual(events,[{"type":"cross_portal","label":"doorway",
                                     "portal":"p","s_m":.5,
                                     "confidence":"executed_region_transition"}])

    def test_approach_without_crossing_is_not_execution(self):
        for xs,y in (([-.5,-.25,0.],0.),([-.5,-.25,-.1,-.25,-.5],0.),
                     ([-.5,-.25,0.,.25,.5],1.)):
            self.assertFalse(any(e["type"]=="cross_portal" for e in receipt(xs,"collision",y)["events"]))

    def test_repeated_crossing_keeps_order(self):
        events=[e["s_m"] for e in receipt([-.5,-.25,0.,.25,.5,.25,0.,-.25,-.5])["events"]
                if e["type"]=="cross_portal"]
        self.assertEqual(events,[.5,1.5])

    def test_review_preserves_all_letters_and_accounts_for_tokens(self):
        opts=[{"id":"A","kind":"known"},{"id":"B","kind":"stop"},{"id":"C","kind":"replan"}]
        requests=[]
        for expected in ("A","B","C"):
            requests.clear()
            def call(req):
                requests.append(req)
                choice="B" if len(requests)==1 else expected
                return {"scores":{o["id"]:float(o["id"]==choice) for o in opts},
                        "input_tokens":100,"output_tokens":1,"seconds":.5}
            picked,log=rank(SimpleNamespace(call=call),{},opts,"rgb.jpg",review_unmoved_stop=True)
            self.assertEqual(picked,expected)
            self.assertEqual(log["calls"],2)
            self.assertEqual(log["input_tokens"],200)
            self.assertEqual(log["seconds"],1.)
            self.assertEqual(log["stop_review"]["initial_id"],"B")
            self.assertEqual([r["ids"] for r in requests],[["A","B","C"]]*2)
            self.assertEqual(requests[0]["prompt"],requests[1]["prompt"])
            self.assertEqual(requests[0]["image"],requests[1]["image"])

    def test_review_not_triggered_for_move_or_missing_movement(self):
        for options,scores in (
            ([{"id":"A","kind":"known"},{"id":"B","kind":"stop"}],{"A":1.,"B":0.}),
            ([{"id":"A","kind":"stop"},{"id":"B","kind":"replan"}],{"A":1.,"B":0.})):
            calls=[]
            def worker(req):
                calls.append(req)
                return {"scores":scores}
            _,log=rank(SimpleNamespace(call=worker),{},options,"rgb.jpg",review_unmoved_stop=True)
            self.assertEqual(len(calls),1)
            self.assertNotIn("stop_review",log)

    def test_review_error_keeps_original_qwen_selection(self):
        opts=[{"id":"A","kind":"known"},{"id":"B","kind":"stop"}]
        calls=[]
        def worker(req):
            calls.append(req)
            if len(calls)==2:
                raise TimeoutError("fixture")
            return {"scores":{"A":0.,"B":1.},"input_tokens":10,"output_tokens":1,"seconds":.1}
        picked,log=rank(SimpleNamespace(call=worker),{},opts,"rgb.jpg",review_unmoved_stop=True)
        self.assertEqual(picked,"B")
        self.assertEqual(log["stop_review"]["status"],"error")
        self.assertEqual(log["calls"],2)
        self.assertEqual(log["scores"],{"A":0.,"B":1.})


if __name__=="__main__":
    unittest.main()
