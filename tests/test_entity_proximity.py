"""Trusted archival bindings are preserved; pending detections are never targets."""
from copy import deepcopy
import unittest

from cognitive_vln.v3.entity_proximity import retain_trusted_bindings, restore_entity_approaches
from cognitive_vln.v3.navigation import Planner
from cognitive_vln.v3.map_only_policy import cached_mentions, query_anchors
from cognitive_vln.v3.candidate_ranker import passage_text


def fixture():
    nodes = {
        n: {"position": [float(i),0.,0.], "regions": ["room"], "floor":0,
            "adjacent": [], "roles": ["junction", "landmark", "semantic_goal"],
            "entities": ids, "navigation_attributes": {"can_stop": True, "approach_entities": ids}}
        for i,(n,ids) in enumerate((("far",["trusted"]),
                                    ("near",["trusted","reliable","pending"]),
                                    ("only_pending",["pending"])))
    }
    edges = {}
    for a,b in (("far","near"),("near","only_pending")):
        for u,v in ((a,b),(b,a)):
            e=u+">"+v
            nodes[u]["adjacent"].append(e)
            edges[e]={"from":u,"to":v,"length_m":1.}
    def obj(name,status,targets,**kwargs):
        return {"name":name,"category":name,"status":status,"region":"room",
                "position":[1.,.5,0.],"targets":targets,"anchor":targets[0]["node"] if targets else None,
                "coarse_anchor":"far","decision_anchor":None,"views":[],"threshold":None,"connections":[],**kwargs}
    near=lambda node: {"node":node,"kind":"near_landmark","approach_quality":"near"}
    es={
        "trusted":obj("sofa","confirmed",[near("far"),{**near("near"),"approach_role":"alternative"}]),
        "reliable":obj("stool","multi_view_detection",[near("near")],detector_evidence={"tier":"reliable"}),
        "pending":obj("bed","unconfirmed_detection",[near("near"),near("only_pending")],confidence=.99),
        "risk":obj("bed","confirmed",[near("near")],requires_instance_review=True),
        "no_landing":obj("chair","confirmed",[]),
    }
    return nodes,edges,es


def supported(target, **changes):
    target.update(status="observation_supported_landing", evidence_ref="frame:right",
                  visibility_method="rgbd_sightline", approach_range_m=.5, **changes)


class EntityProximityTests(unittest.TestCase):
    def test_closer_verified_primary_keeps_other_evidence_and_frozen_geometry(self):
        nodes,edges,entities=fixture()
        obj=entities["trusted"]
        supported(obj["targets"][1])
        obj.update(navigation_role="global_landmark",decision_anchor="far")
        original=deepcopy((nodes,edges,entities))
        overlay={eid:dict(e) for eid,e in entities.items()}
        mapped=dict(nodes)
        audit=retain_trusted_bindings(mapped,edges,overlay,{"far","near"})
        changed=overlay["trusted"]
        self.assertEqual(changed["anchor"],"near")
        self.assertEqual(changed["decision_anchor"],"near")
        self.assertEqual(changed["coarse_anchor"],"near")
        self.assertEqual([t["approach_role"] for t in changed["targets"]],["primary","alternative"])
        self.assertEqual({t["node"] for t in changed["targets"]},{"far","near"})
        self.assertEqual(changed["targets"][0]["evidence_ref"],"frame:right")
        self.assertEqual(audit["rebound"],1)
        self.assertEqual(audit["added"],0)
        self.assertEqual(audit["primary_changes"][0]["before_m"],1.)
        self.assertEqual(audit["primary_changes"][0]["after_m"],0.)
        self.assertEqual((nodes,edges,entities),original)
        self.assertEqual(set(mapped),set(nodes))
        self.assertEqual(retain_trusted_bindings(mapped,edges,overlay,{"far","near"})["rebound"],0)

    def test_non_high_primary_does_not_promote_geometry(self):
        nodes,edges,entities=fixture()
        obj=entities["trusted"]
        supported(obj["targets"][1])
        obj.update(navigation_role="global_landmark",decision_anchor="far")
        high={"far"}
        retain_trusted_bindings(nodes,edges,entities,high)
        self.assertEqual(obj["anchor"],"near")
        self.assertIsNone(obj["decision_anchor"])
        self.assertEqual(obj["coarse_anchor"],"far")
        self.assertEqual(high,{"far"})

    def test_reject_unsupported_or_unsafe_closer_primary(self):
        for reason in ("no_evidence","candidate","observation_only","cross_room","cross_floor","cannot_stop","cannot_traverse","unreachable","outside_near_range"):
            with self.subTest(reason=reason):
                nodes,edges,entities=fixture()
                obj=entities["trusted"]
                target=obj["targets"][1]
                supported(target)
                if reason=="no_evidence": target.pop("evidence_ref")
                if reason=="candidate": target["kind"]="candidate_landmark"
                if reason=="observation_only": target["approach_quality"]="observation_only"
                if reason=="cross_room": nodes["near"]["regions"]=["other"]
                if reason=="cross_floor": nodes["near"]["floor"]=1
                if reason=="cannot_stop": nodes["near"]["navigation_attributes"]["can_stop"]=False
                if reason=="cannot_traverse": nodes["near"]["navigation_attributes"]["can_traverse"]=False
                if reason=="unreachable": nodes["far"]["adjacent"]=[]
                if reason=="outside_near_range": target["approach_range_m"]=1.2
                audit=retain_trusted_bindings(nodes,edges,entities,{"far"})
                self.assertEqual(obj["anchor"],"far")
                self.assertEqual(audit["rebound"],0)

    def test_retain_trusted_original_landings_and_share_station(self):
        nodes,edges,entities=fixture()
        old=deepcopy(entities)
        audit=retain_trusted_bindings(nodes,edges,entities,{"far"})
        self.assertEqual(entities["trusted"],old["trusted"])
        self.assertEqual(entities["reliable"],old["reliable"])
        self.assertEqual(nodes["near"]["entities"],["reliable","trusted"])
        self.assertEqual(nodes["near"]["navigation_attributes"]["approach_entities"],["reliable","trusted"])
        self.assertEqual(entities["no_landing"]["targets"],[])
        self.assertEqual(audit["retained_near_records"],3)
        self.assertEqual(audit["added"],0)
        self.assertEqual(audit["rebound"],0)

    def test_defer_unconfirmed_even_high_score_and_pending_review(self):
        nodes,edges,entities=fixture()
        old=deepcopy(entities)
        audit=retain_trusted_bindings(nodes,edges,entities,{"far"})
        self.assertEqual(audit["deferred_entities"],2)
        for eid in ("pending","risk"):
            obj=entities[eid]
            self.assertEqual(obj["targets"],[])
            self.assertIsNone(obj["anchor"])
            self.assertIsNone(obj["coarse_anchor"])
            self.assertEqual(obj["deferred_navigation_binding"]["targets"],old[eid]["targets"])
            self.assertEqual(obj["position"],old[eid]["position"])
        self.assertEqual(nodes["only_pending"]["entities"],[])
        self.assertEqual(nodes["only_pending"]["roles"],["junction"])
        restore_entity_approaches(entities)
        self.assertEqual(entities,old)

    def test_overlay_isolation_idempotence_and_later_confirmation(self):
        nodes,edges,entities=fixture()
        before=deepcopy((nodes,entities))
        overlay,es=dict(nodes),{eid:dict(e) for eid,e in entities.items()}
        retain_trusted_bindings(overlay,edges,es,{"far"})
        self.assertEqual((nodes,entities),before)
        after=deepcopy((overlay,es))
        retain_trusted_bindings(overlay,edges,es,{"far"})
        self.assertEqual((overlay,es),after)
        es["pending"]["status"]="confirmed"
        retain_trusted_bindings(overlay,edges,es,{"far"})
        self.assertIn("pending",overlay["only_pending"]["entities"])
        self.assertEqual(es["pending"]["targets"],entities["pending"]["targets"])
        self.assertNotIn("deferred_navigation_binding",es["pending"])

    def test_restore_old_canonicalized_trusted_binding_without_guess(self):
        nodes,edges,entities=fixture()
        obj=entities["trusted"]
        old=deepcopy(obj["targets"])
        obj.update(approach_evidence=old,observation_anchor="far",navigation_anchor="near",
                   anchor="near",targets=[{"node":"near","kind":"candidate_landmark","proximity_link":True}])
        nodes["far"].update(entities=[],roles=["junction"],navigation_attributes={"approach_entities":[]})
        audit=retain_trusted_bindings(nodes,edges,entities,{"far"})
        self.assertEqual(obj["targets"],old)
        self.assertEqual(obj["anchor"],"far")
        self.assertEqual(obj["coarse_anchor"],"far")
        self.assertIn("trusted",nodes["far"]["entities"])
        self.assertEqual(audit["restored_legacy_entities"],1)

    def test_exact_pending_label_cannot_reactivate_navigation_target(self):
        nodes,edges,entities=fixture()
        retain_trusted_bindings(nodes,edges,entities,{"far"})
        planner=Planner.__new__(Planner)
        planner.nodes,planner.edges,planner.entities=nodes,edges,entities
        planner.regions={"room":{"category":"room","label":"room","anchors":["far"]}}
        planner.high={"far"}
        planner.policy="map_only";planner.layered_landmarks=True;planner.trusted_navigation_only=True
        planner.local_object_activation_m=2.3;planner.flight_connections={}
        planner.targets={}
        for eid,obj in entities.items():
            for t in obj["targets"]:
                planner.targets.setdefault(t["node"],[]).append((eid,t["kind"]))
        instruction="Walk past the sofa and stop by the bed."
        mentions=cached_mentions(planner,instruction)
        planner.possible_target_ids={eid for m in mentions for eid in m["objects"]}
        self.assertNotIn("pending",planner.possible_target_ids)
        self.assertNotIn("risk",planner.possible_target_ids)
        planner.update_target_scope({"near":1.,"far":0.,"only_pending":2.},"far")
        _,goals=query_anchors(planner,instruction,distances={"near":1.,"far":0.,"only_pending":2.},current="far")
        self.assertEqual(goals,{"near","far"})
        self.assertEqual(planner.place("only_pending")["targets"],[])
        option={"direction":"straight","distance_m":1.,"regions":["room"],"destination":planner.place("near"),"evidence":[]}
        self.assertIn("sofa",passage_text(planner,option))
        self.assertNotIn("bed",passage_text(planner,option))


if __name__=="__main__":
    unittest.main()
