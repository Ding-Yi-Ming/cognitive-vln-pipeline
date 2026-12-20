from copy import deepcopy

import numpy as np
import pytest

from cognitive_vln.pipeline.point_landmarks import POINT_MODE
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from cognitive_vln.semantic.approach_refine import POINT_PROXIMITY, POINT_RAY
from cognitive_vln.semantic.compact_map import compact_navigation_map


def scene():
    nodes = {}
    edges = {}
    for i, n in enumerate("abcd"):
        nodes[n] = dict(position=[i * .75, 0, 0], floor=0, regions=["room"], adjacent=[])
    for a, b in zip("abc", "bcd"):
        for u, v in ((a, b), (b, a)):
            edges[u+v] = {"from": u, "to": v, "length_m": .75}
            nodes[u]["adjacent"].append(u+v)
    return dict(geometry=dict(nodes=nodes, edges=edges), decision_graph=dict(nodes=[], edges={}),
                semantic=dict(entities={}, regions={"room": {}, "other": {}},
                              region_groups={"parent": {"leaf_regions": ["room"]}}, relations={}))


def obj(name, node, x, *, count=1, surface=None):
    row = dict(name=name, category=name, region="room", position=[x, 1, 0], anchor=node,
               evidence_refs=[str(i) for i in range(count)],
               targets=[dict(kind="near_landmark", node=node, approach_range_m=.3,
                             approach_role="primary", geometry_verified=True)])
    if surface is not None:
        row["detections"] = [dict(frame="f:front", values={
            GRAPH_FIELD: encode_surface(surface, GRAPH_VOXEL_M)})]
    return row


def test_global_names_use_final_rooms_all_pairs_and_clean_references_once():
    data = scene()
    # Both extremes are close to the best candidate, but far from each other.
    rows = dict(middle=obj("Table", "b", 1, count=3), left=obj(" table ", "a", 0),
                right=obj("TABLE", "c", 2), distinct=obj("side table", "b", 1))
    rows["left"]["region"] = "other"
    data["semantic"]["entities"] = rows
    data["semantic"]["relations"]["old"] = dict(subject="left", object="middle", type="near")
    for graph in (data["geometry"], data["decision_graph"]):
        graph["edges"]["ab"] = dict(data["geometry"]["edges"]["ab"], nearby_entity_ids=["left", "middle"],
                                    events=[dict(entity="left"), dict(entity="middle")])
    before = deepcopy(data)
    audit = {}
    m = compact_navigation_map(data, pruning_audit=audit)
    assert data == before
    assert audit["nearby_duplicates"] == {"left": "middle"}
    assert set(m["semantic"]["entities"]) == {"middle", "right", "distinct"}
    assert not m["semantic"]["relations"]
    assert not m["geometry"]["nodes"]["a"]["entities"]
    assert m["semantic"]["entities"]["middle"]["targets"][0]["node"] == "b"
    assert len(m["semantic"]["entities"]["middle"]["targets"]) == 1
    for table, key in (("regions", "room"), ("region_groups", "parent")):
        assert "left" not in m["semantic"][table][key]["entities"]
    for graph in ("geometry", "decision_graph"):
        edge = m[graph]["edges"]["ab"]
        assert edge["events"] == [{"entity": "middle"}] and edge["nearby_entity_ids"] == ["middle"]
    assert compact_navigation_map(m) == m


@pytest.mark.parametrize("case", ["boundary", "detour", "far", "floor", "region", "one_way",
                                  "disconnected", "threshold", "blocked"])
def test_both_distances_and_same_floor_room_are_required(case):
    data = scene()
    geo = data["geometry"]
    rows = dict(first=obj("chair", "a", 0), second=obj("chair", "c", 1.5))
    data["semantic"]["entities"] = rows
    if case == "detour":
        geo["edges"]["bc"]["length_m"] += .001
    elif case == "far":
        rows["second"]["position"][0] += .001
    elif case == "floor":
        geo["nodes"]["c"]["floor"] = 1
    elif case == "region":
        geo["nodes"]["c"]["regions"] = ["other"]
    elif case == "one_way":
        del geo["edges"]["cb"]
    elif case == "disconnected":
        geo["edges"].clear()
    elif case == "threshold":
        rows["second"]["targets"][0]["kind"] = "threshold"
    elif case == "blocked":
        geo["nodes"]["b"]["navigation_attributes"] = {"can_traverse": False}
    m = compact_navigation_map(data)
    assert set(m["semantic"]["entities"]) == ({"first"} if case == "boundary" else set(rows))


def test_verified_target_beats_point_and_clear_point_beats_occluded_point():
    data = scene()
    rows = dict(weak=obj("lamp", "a", .1, count=8), clear=obj("lamp", "b", .4))
    data["semantic"]["entities"] = rows
    for name, method in (("weak", POINT_PROXIMITY), ("clear", POINT_RAY)):
        rows[name]["localization_mode"] = POINT_MODE
        rows[name]["targets"][0]["physical_proximity_method"] = method
    assert set(compact_navigation_map(data)["semantic"]["entities"]) == {"clear"}
    rows["measured"] = obj("lamp", "c", .6)
    assert set(compact_navigation_map(data)["semantic"]["entities"]) == {"measured"}


def patch(x, z, count=10):
    return np.array([[x + i*.025, j*.025, z] for i in range(count) for j in range(count)])


def test_bounded_plane_filters_only_overlapping_measured_surfaces():
    data = scene()
    rows = dict(host=obj("television", "a", 0, surface=patch(0, -1, 20)),
                inside=obj("books", "b", 0, surface=patch(.1, -1, 6)),
                beside=obj("chair", "b", 0, surface=patch(1., -1)),
                front=obj("vase", "c", 0, surface=patch(.1, -.85)),
                point=obj("lamp", "d", 0))
    rows["point"].update(position=[.1, .1, -1], localization_mode=POINT_MODE)
    rows["point"]["targets"][0].update(physical_proximity_method=POINT_RAY)
    data["semantic"]["entities"] = rows
    rows["inside"]["detections"][0]["frame"] = "another:frame"
    audit = {}
    m = compact_navigation_map(data, pruning_audit=audit)
    assert set(m["semantic"]["entities"]) == set(rows) - {"inside"}
    assert audit["reflections"]["inside"]["host"] == "host"
    assert compact_navigation_map(m) == m
    rows["host"]["category"] = "cabinet"
    rows["host"]["name"] = "cabinet"
    assert "inside" in compact_navigation_map(data)["semantic"]["entities"]
    rows["host"]["detections"][0]["values"]["material_hint"] = "glass"
    assert "inside" not in compact_navigation_map(data)["semantic"]["entities"]
    rows["host"]["detections"][0]["values"]["possible_reflection"] = True
    assert "inside" in compact_navigation_map(data)["semantic"]["entities"]


def test_missing_surface_part_requires_both_host_mask_and_depth(tmp_path):
    data = scene()
    rows = dict(host=obj("mirror", "a", 0, surface=patch(-.5, -1)),
                inside=obj("stand", "b", .15, surface=patch(.1, -1, 6)))
    data["semantic"]["entities"] = rows
    rows["inside"]["detections"][0]["frame"] = "other:front"
    host = rows["host"]["detections"][0]["values"]
    host["polygon"] = [[.15,.3],[.75,.3],[.75,.6],[.15,.6]]
    data["capture_root"] = str(tmp_path)
    data["frames"] = {"f": {"views": {"front": dict(depth="d.npy", camera=dict(
        position=[0,0,0], rotation_xyzw=[0,0,0,1], fx=50, fy=50, cx=50, cy=50))}}}
    def keep():
        return "inside" in compact_navigation_map(data)["semantic"]["entities"]
    assert keep()
    np.save(tmp_path/"d.npy", np.full((100,100), .6))
    assert keep()
    np.save(tmp_path/"d.npy", np.ones((100,100)))
    assert not keep()
    host["polygon"] = [[.15,.3],[.48,.3],[.48,.6],[.15,.6]]
    assert keep()


def test_same_body_with_competing_labels_is_not_a_reflection():
    data = scene()
    rows = dict(host=obj("monitor", "a", 0, surface=patch(0, -1)),
                other=obj("picture", "b", 0, surface=patch(0, -1, 9)))
    data["semantic"]["entities"] = rows
    assert set(compact_navigation_map(data)["semantic"]["entities"]) == set(rows)
    rows["other"] = obj("picture", "b", 0, surface=patch(0, -1, 12))
    assert set(compact_navigation_map(data)["semantic"]["entities"]) == set(rows)


def test_inadequate_reflector_and_multiple_separate_hosts_do_not_trigger():
    data = scene()
    first, second = patch(0, -1), patch(1, -1)
    rows = dict(first=obj("mirror", "a", 0, surface=first),
                second=obj("television", "b", 1, surface=second),
                target=obj("rug", "c", .5, surface=np.vstack([first[:25], second[:25]])))
    data["semantic"]["entities"] = rows
    assert set(compact_navigation_map(data)["semantic"]["entities"]) == set(rows)
    rows["first"] = obj("mirror", "a", 0, surface=np.vstack([first, patch(0, -.8)]))
    rows["target"] = obj("rug", "c", 0, surface=first[:30])
    assert set(compact_navigation_map(data)["semantic"]["entities"]) == set(rows)
