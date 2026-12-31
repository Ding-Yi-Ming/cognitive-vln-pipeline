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


def test_confirmed_object_retains_same_side_reference_without_faking_arrival():
    from cognitive_vln.semantic.approach_refine import verified_near_target
    obj = dict(name="vase", region="r", anchor="a", status="confirmed",
               targets=[dict(node="a", kind="candidate_landmark", approach_quality="candidate_fallback",
                             same_region_no_wall=True, approach_range_m=1.45)])
    data = dict(geometry=dict(nodes={"a": {"regions": ["r"]}}, edges={}),
                decision_graph=dict(nodes=["a"], edges={}),
                semantic=dict(entities={"v": obj}, regions={"r": {"entities": ["v"]}}))
    result = compact_navigation_map(data)
    reference, = result["semantic"]["entities"]["v"]["targets"]
    assert reference["approach_quality"] == "nearest" and not verified_near_target(reference)
    assert result == compact_navigation_map(result)
    obj["targets"][0]["same_region_no_wall"] = False
    assert not compact_navigation_map(data)["semantic"]["entities"]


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


def test_final_direction_filter_keeps_inner_node_and_other_sides_after_name_selection():
    nodes = {n: dict(position=p, floor=1 if n == "up" else 0)
             for n,p in {"inner":[.8,0,0], "outer":[1.7,0,.03], "side":[0,0,1],
                         "up":[1.6,3,0], "portal":[1.5,0,0]}.items()}
    targets = [dict(node=n, kind="near_landmark", approach_role="primary" if n == "outer" else "alternative",
                    approach_range_m=.8 if n == "outer" else .3, geometry_verified=True)
               for n in ("outer", "side", "inner", "up")]
    targets.append(dict(node="portal", kind="threshold"))
    obj = dict(name="bed", anchor="outer", decision_anchor="outer", coarse_anchor="outer",
               position=[0,.6,0], targets=targets, navigation_role="global_landmark")
    data = dict(geometry=dict(nodes=nodes, edges={}), decision_graph=dict(nodes=list(nodes), edges={}),
                semantic=dict(entities={"b":obj}, regions={}))
    result = compact_navigation_map(data)
    bed = result["semantic"]["entities"]["b"]
    assert {t["node"] for t in bed["targets"]} == {"inner","side","up","portal"}
    assert bed["anchor"] == bed["decision_anchor"] == bed["coarse_anchor"] == "inner"
    assert result["geometry"]["nodes"]["outer"]["entities"] == []
    assert compact_navigation_map(result) == result
    # A second bed wins the inner node. The first can still use its outer candidate.
    data["semantic"]["entities"]["other"] = dict(name="bed", targets=[
        dict(node="inner", kind="near_landmark", approach_range_m=.1, geometry_verified=True)])
    bed = compact_navigation_map(data)["semantic"]["entities"]["b"]
    assert {t["node"] for t in bed["targets"]} == {"outer","side","up","portal"}


def test_redundant_direction_never_revives_same_name_loser_regardless_of_input_order():
    nodes = {n: dict(position=[x, 0, 0], floor=0)
             for n, x in [("left", -.2), ("inner", .2), ("outer", .9)]}
    def obj(name, x, stations):
        return dict(name=name, position=[x, .8, 0], targets=[
            dict(node=n, kind="near_landmark", geometry_verified=True, approach_range_m=gap)
            for n, gap in stations])
    rows = {"a": obj("Cup", 0, [("left", .2), ("inner", .2), ("outer", .6)]),
            "b": obj(" cup ", 1.6, [("outer", .7)]),
            "c": obj("plate", 1.6, [("outer", .7)])}
    data = dict(geometry=dict(nodes=nodes, edges={}), decision_graph=dict(nodes=[], edges={}),
                semantic=dict(entities=rows, regions={}))
    for _ in range(2):
        result = compact_navigation_map(data)
        bound = result["geometry"]["nodes"]
        assert bound["left"]["entities"] == bound["inner"]["entities"] == ["a"]
        assert bound["outer"]["entities"] == ["c"]
        assert "b" not in result["semantic"]["entities"]
        assert result == compact_navigation_map(result)
        data["semantic"]["entities"] = dict(reversed(list(rows.items())))
        rows["a"]["targets"].reverse()


def test_no_first_approach_priority_for_a_weaker_namesake():
    nodes = {"a": dict(position=[.2, 0, 0], floor=0), "b": dict(position=[0, 0, 1], floor=0)}
    def obj(*stations):
        return dict(name="chair", position=[0, .8, 0], targets=[
            dict(node=n, kind="near_landmark", approach_range_m=.5, geometry_verified=True)
            for n in stations])
    rows = {"first": obj("a", "b"), "second": obj("b")}
    rows["first"]["evidence_refs"] = ["f1", "f2"]
    data = dict(geometry=dict(nodes=nodes, edges={}), decision_graph=dict(nodes=[], edges={}),
                semantic=dict(entities=rows, regions={}))
    kept = compact_navigation_map(data)["geometry"]["nodes"]
    assert kept["a"]["entities"] == ["first"]
    assert kept["b"]["entities"] == ["first"]
    assert "second" not in compact_navigation_map(data)["semantic"]["entities"]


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


def test_final_node_rooms_override_grid_after_selection_and_refresh_membership():
    from cognitive_vln.pipeline.point_landmarks import POINT_MODE
    from cognitive_vln.semantic.approach_refine import POINT_RAY

    def near(node, gap=.4, **extra):
        return dict(kind="near_landmark", node=node, approach_range_m=gap, **extra)

    rows = {
        "first": dict(name="chair", region="A", targets=[near("a", .1)]),
        "second": dict(name="chair", region="A", region_binding={"method":"physical_region_cell"},
                       targets=[near("a"), near("b"), near("c"), near("a", approach_quality="candidate_near")]),
        "point": dict(name="mirror", localization_mode=POINT_MODE, region="A", views=[{"node":"a"}],
                      targets=[near("b", physical_proximity_method=POINT_RAY)]),
        "new": dict(name="sofa", region=None, targets=[near("b")]),
        "door": dict(targets=[dict(node="a", kind="threshold")]),
    }
    data = dict(source={"online_finalization":{"pending_core_region_count":1}},
                geometry=dict(nodes={n:{"regions":[r]} for n,r in zip("abc","ABB")}, edges={}),
                decision_graph=dict(nodes=[],edges={}),
                semantic=dict(entities=rows, regions={"A":{"entities":["first","second","point"]},"B":{}},
                    region_groups={"left":{"leaf_regions":["A"],"entities":["first","second","point"]},
                                   "right":{"leaf_regions":["B"]}},
                    relations={"old":dict(type="object_region",subject="second",object="A"),
                               "ok":dict(type="object_region",subject="first",object="A")}))
    before = deepcopy(data)
    result = compact_navigation_map(data)
    sem = result["semantic"]
    assert data == before
    assert {e:o["region"] for e,o in sem["entities"].items()} == {
        "first":"A", "second":"B", "point":"B", "new":"B", "door":"A"}
    assert sem["regions"]["A"]["entities"] == sem["region_groups"]["left"]["entities"] == ["first","door"]
    assert sem["regions"]["B"]["entities"] == sem["region_groups"]["right"]["entities"] == ["second","point","new"]
    assert set(sem["relations"]) == {"ok"}
    assert result["source"]["online_finalization"]["pending_core_region_count"] == 0
    assert compact_navigation_map(result) == result


def test_cross_room_landings_use_geometry_without_view_votes_or_gpt():
    def obj(region, method, x):
        return dict(region=region, region_binding={"method":method}, position=[x,1,0],
                    targets=[dict(node=n, kind="near_landmark") for n in "abc"])
    rows = {
        "footprint": obj("B", "physical_region_cell", .1),
        "outside": obj("C", "position_cell", .1),
        "review": obj("A", "online_gpt_region_fallback", 1.8),
        "tie": obj(None, "ambiguous", 1),
    }
    data = dict(geometry=dict(nodes={n:dict(regions=[r], position=[x,0,0])
                                    for n,r,x in [("a","A",0),("b","B",2),("c","A",-1)]}, edges={}),
                decision_graph=dict(nodes=[],edges={}),
                semantic=dict(entities=rows, regions={"A":{},"B":{},"C":{"entities":["outside"]}}))
    result = compact_navigation_map(data)
    sem = result["semantic"]
    assert {e:o["region"] for e,o in sem["entities"].items()} == {
        "footprint":"B", "outside":"A", "review":"B", "tie":None}
    assert sem["regions"]["C"]["entities"] == []
    assert all(len(o["targets"]) == 3 for o in sem["entities"].values())
    assert compact_navigation_map(result) == result
