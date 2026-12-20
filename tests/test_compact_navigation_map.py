from copy import deepcopy
from cognitive_vln.semantic.compact_map import compact_navigation_map
from cognitive_vln.semantic.evidence_trust import object_trust,semantic_hint
from cognitive_vln.semantic.approach_refine import verified_near_target

def test_compact_map_removes_history_and_keeps_native_geometry():
    n={"position":[0,0,0],"floor":0,"cell":[0,0],"adjacent":[],"regions":["r"],
       "entities":["sofa","bad"],"roles":["landmark"],"geometry_attributes":{"position":[0,0,0]},
       "navigation_attributes":{"can_stop":False,"approach_entities":["sofa"]},"evidence_refs":["f"]}
    obj={"name":"sofa","category":"sofa","position":[1,0,0],"region":"r","status":"uncertain",
         "source":"sam31","anchor":"g","views":[{"node":"old","frame":"f"}],"detections":[],
         "evidence_refs":["f"],"detector_evidence":{"tier":"candidate"},
         "targets":[{"node":"g","kind":"near_landmark","approach_range_m":.3,"approach_quality":"near",
          "status":"observation_supported_landing","visibility_method":"registered_observation","evidence_ref":"f"},
          {"node":"old","kind":"observe_landmark","approach_quality":"observation_only"}]}
    d={"schema_version":7,"source":{},"frames":{"f":{"rgb":"capture/a.jpg"}},
       "geometry":{"nodes":{"g":n,"old":{**n,"position":[2,0,0]}},"edges":{}},
       "decision_graph":{"nodes":["g"],"edges":{}},
       "semantic":{"entities":{"sofa":obj,"bad":{**obj,"status":"rejected"}},
                   "regions":{"r":{"nodes":["g","old"],"anchors":["g"],"entities":["sofa","bad"],"evidence_refs":["f"]}},
                   "relations":{},"online_landmark_hypotheses":{"tmp":{}}}}
    before=deepcopy(d);m=compact_navigation_map(d)
    assert d==before
    assert "frames" not in m and "online_landmark_hypotheses" not in m["semantic"]
    assert set(m["semantic"]["entities"])=={"sofa"}
    o=m["semantic"]["entities"]["sofa"]
    assert not set(o)&{"status","source","views","detections","detector_evidence","evidence_refs"}
    assert len(o["targets"])==1 and verified_near_target(o["targets"][0])
    assert not m["geometry"]["nodes"]["old"]["entities"]
    assert m["geometry"]["nodes"]["g"]["navigation_attributes"]=={"can_stop":False}
    assert m["geometry"]["nodes"]["g"]["position"]==n["position"]
    assert m["semantic"]["regions"]["r"]["entities"]==["sofa"]
    assert object_trust({**o,"status":"mapped"})=="possible"
    assert object_trust({**o,"_navigation_only":True})=="verified"
    assert semantic_hint({**o,"_navigation_only":True})=={}
    assert compact_navigation_map(m)==m


def test_per_node_name_winners_preserve_other_targets_and_regions():
    def obj(name, a, b):
        return dict(name=name, category="curtain", region="r", anchor="a",
                    navigation_role="global_landmark", decision_anchor="a", coarse_anchor="a",
                    targets=[dict(node=n, kind="near_landmark", approach_range_m=gap,
                                  geometry_verified=True, approach_role=role)
                             for n,gap,role in [("a",a,"primary"),("b",b,"alternative")]])
    rows = {"x":obj("Curtain", .1, .8), "y":obj(" curtain ", .6, .1),
            "z":obj("curtain", .9, .9), "other":obj("shower curtain", .5, .5)}
    data = dict(geometry=dict(nodes={"a":{}, "b":{}},edges={}),
                decision_graph=dict(nodes=["a","b"],edges={}),
                semantic=dict(entities=rows,regions={"r":{"entities":list(rows)}}))
    result = compact_navigation_map(data)
    nodes = result["geometry"]["nodes"]
    assert nodes["a"]["entities"] == ["other","x"]
    assert nodes["b"]["entities"] == ["other","y"]
    kept = result["semantic"]["entities"]
    assert kept["y"]["anchor"] == kept["y"]["decision_anchor"] == "b"
    assert kept["y"]["targets"][0]["approach_role"] == "primary"
    assert set(kept) == {"x","y","other"}
    assert result["semantic"]["regions"]["r"]["entities"] == ["x","y","other"]
    assert result == compact_navigation_map(result)
    rows["z"]["attributes"] = {"color":"blue"}
    assert compact_navigation_map(data)["geometry"]["nodes"]["a"]["entities"] == ["other","z"]
    rows["z"]["targets"][0]["geometry_verified"] = False
    assert compact_navigation_map(data)["geometry"]["nodes"]["a"]["entities"] == ["other","x"]


def test_export_prunes_unbound_instances_and_references_but_keeps_thresholds():
    from cognitive_vln.pipeline.point_landmarks import POINT_MODE
    from cognitive_vln.semantic.approach_refine import POINT_RAY
    rows = {
        "door": dict(targets=[dict(node="a", kind="threshold")]),
        "mirror": dict(localization_mode=POINT_MODE, targets=[
            dict(node="b", kind="near_landmark", physical_proximity_method=POINT_RAY)]),
        "archived": dict(localization_mode=POINT_MODE, anchor="a", views=[dict(node="a")],
                         targets=[dict(node="a", kind="observe_landmark")]),
        "stale": dict(targets=[dict(node="absent", kind="near_landmark")]),
        "candidate": dict(targets=[dict(node="a", kind="near_landmark", approach_quality="candidate_near")]),
        "unbound": dict(region="room", coarse_anchor="b", targets=[]),
    }
    edges = {"ab": dict(nearby_entity_ids=list(rows), events=[
        dict(type="near_landmark", entity="archived"), dict(type="cross_portal", entity="door"),
        dict(type="enter_region", region="room")])}
    data = dict(geometry=dict(nodes={"a":{}, "b":{}}, edges=edges),
                decision_graph=dict(nodes=["a","b"], edges=edges),
                semantic=dict(entities=rows, regions={"room":{"entities":list(rows)}},
                    region_groups={"group":{"entities":list(rows)}},
                    relations={"kept":dict(subject="mirror", object="room", type="in"),
                               "lost":dict(subject="stale", object="mirror", type="near"),
                               "direction":dict(subject="door", object="room", towards="candidate")}))
    before = deepcopy(data)
    result = compact_navigation_map(data)
    assert data == before
    sem = result["semantic"]
    assert set(sem["entities"]) == {"door","mirror"}
    assert result["geometry"]["nodes"]["a"]["entities"] == ["door"]
    assert result["geometry"]["nodes"]["b"]["entities"] == ["mirror"]
    assert sem["regions"]["room"]["entities"] == sem["region_groups"]["group"]["entities"] == ["door","mirror"]
    assert set(sem["relations"]) == {"kept"}
    for graph in ("geometry","decision_graph"):
        edge = result[graph]["edges"]["ab"]
        assert edge["nearby_entity_ids"] == ["door","mirror"]
        assert edge["events"] == edges["ab"]["events"][1:]
    assert compact_navigation_map(result) == result

    # Re-exporting a map after its last binding disappears must also clear references.
    sem["entities"]["mirror"]["targets"] = []
    again = compact_navigation_map(result)
    assert set(again["semantic"]["entities"]) == {"door"}
    assert not again["semantic"]["relations"]
    assert again["semantic"]["regions"]["room"]["entities"] == ["door"]
    assert again["decision_graph"]["edges"]["ab"]["nearby_entity_ids"] == ["door"]
    assert not again["geometry"]["nodes"]["b"]["entities"]
    assert "landmark" not in again["geometry"]["nodes"]["b"]["roles"]
