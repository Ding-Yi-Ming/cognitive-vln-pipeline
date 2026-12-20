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
    assert not kept["z"]["targets"] and kept["z"]["region"] == "r"
    assert all(kept["z"][k] is None for k in ("anchor","decision_anchor","coarse_anchor"))
    assert result == compact_navigation_map(result)
    rows["z"]["attributes"] = {"color":"blue"}
    assert compact_navigation_map(data)["geometry"]["nodes"]["a"]["entities"] == ["other","z"]
    rows["z"]["targets"][0]["geometry_verified"] = False
    assert compact_navigation_map(data)["geometry"]["nodes"]["a"]["entities"] == ["other","x"]
