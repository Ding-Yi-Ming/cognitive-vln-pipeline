"""Navigation evidence must distinguish floor proximity, observation and arrival."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from cognitive_vln.pipeline.point_landmarks import POINT_MODE
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic import sol_navigation as sol
from cognitive_vln.semantic.approach_refine import POINT_RAY
from cognitive_vln.semantic.compact_map import compact_navigation_map
from cognitive_vln.semantic.directional_bindings import PROTOCOL, _refresh_points
from cognitive_vln.semantic.map import route_evidence
from cognitive_vln.semantic.sol_context import directional_preview, history_entry, map_facts


def scene():
    free = np.ones((16, 3), dtype=bool)
    free[7, :] = False
    floor = Floor(0, 0., .1, [0, 0], free, ~free, free.astype(float), free)
    nodes = {n: dict(position=[x, 0., .15], floor=0, regions=["room"], adjacent=["e"],
                     roles=[], entities=["mirror"] if n != "right" else [])
             for n, x in [("left", .55), ("right", 1.15), ("camera", 1.45)]}
    obj = dict(name="mirror", category="mirror", position=[.85, 1., .15], region="room",
               status="confirmed", localization_mode=POINT_MODE, evidence_refs=["f:front"],
               anchor="left", targets=[dict(node="left", kind="near_landmark")],
               views=[dict(node="camera", frame="f:front")])
    data = dict(source={"directional_bindings": PROTOCOL}, frames={},
                geometry=dict(nodes=nodes, edges={}), decision_graph=dict(nodes=list(nodes), edges={}),
                semantic=dict(entities={"mirror": obj}, regions={"room": {"label": "hall"}}, portals={}))
    return data, floor, nodes, obj


def test_old_point_across_wall_is_replaced_with_same_side():
    data, f, nodes, obj = scene()
    f.binding_walls[7, :] = True
    f.occupied[8, :] = True  # permit the occupied endpoint itself
    f.free[8, :] = False
    nodes["left"]["position"][0] = .65
    _refresh_points(data, {0: f})
    assert obj["anchor"] == "right"
    assert obj["targets"][0]["physical_proximity_method"] == POINT_RAY
    assert nodes["left"]["entities"] == []
    assert nodes["right"]["entities"] == nodes["camera"]["entities"] == ["mirror"]
    facts, bindings = map_facts(data)
    assert bindings["right"] == {"near_point_estimate": ["mirror"]}
    assert facts["landmarks"]["mirror"]["requires_visual_confirmation"]
    ev = route_evidence(data, [[1.35, 0, .15], [1.15, 0, .15]], ["right"])
    assert ev[0]["type"] == "near_point_estimate" and ev[0]["requires_visual_confirmation"]


def test_high_point_keeps_observed_floor_and_rejects_walls_in_navigation():
    from cognitive_vln.semantic.retrieval import environment

    data, floor, nodes, obj = scene()
    floor.binding_walls[7, :] = True
    obj.update(position=[.85, 3.6, .15], threshold=None)
    upper = Floor.load({**floor.dictionary(), "id": 1, "y_m": 3.5})
    nodes["upstairs"] = dict(nodes["right"], position=[.85, 3.5, .15], floor=1)
    _refresh_points(data, {0: floor, 1: upper})
    assert obj["anchor"] == "right"
    assert obj["targets"][0]["physical_proximity_method"] == POINT_RAY
    data["semantic"]["relations"] = {}
    planner = SimpleNamespace(data=data, nodes=nodes, regions=data["semantic"]["regions"],
                              entities=data["semantic"]["entities"], floors=[floor, upper],
                              flight_connections={})
    nearby = environment(planner, "right", nodes["right"]["position"], [0,0,-1], False)["nearby"]
    assert [v["id"] for v in nearby] == ["mirror"]
    assert nearby[0]["requires_visual_confirmation"]
    floor.occupied[10, :] = True
    floor.binding_walls[10, :] = True
    _refresh_points(data, {0: floor, 1: upper})
    assert obj["approach_state"] == "observation_only"
    assert not any(t["kind"] == "near_landmark" for t in obj["targets"])


@pytest.mark.parametrize("unknown", [True, False])
def test_blocked_point_uses_nearest_safe_node_without_claiming_clearance(unknown):
    data, floor, nodes, obj = scene()
    floor.occupied[7, :] = not unknown
    floor.occupied[10, :] = True
    nodes["left"]["position"][0] = .65
    nodes["other"] = dict(nodes["right"], position=[.84, 0., .15], regions=["elsewhere"])
    nodes["unsafe"] = dict(nodes["right"], position=[.75, 0., .15])
    nodes["no_stop"] = dict(nodes["right"], position=[.86, 0., .15],
                            navigation_attributes={"can_stop": False})
    _refresh_points(data, {0: floor})
    assert obj["anchor"] == "left"
    target, = obj["targets"]
    assert target["physical_proximity_method"] == POINT_RAY
    assert target["requires_visual_confirmation"]
    assert target["approximate_range_m"] == .2
    assert map_facts(data)[1]["left"] == {"near_point_estimate": ["mirror"]}
    ev, = route_evidence(data, [[.15, 0., .15], [.65, 0., .15]], ["left"])
    assert ev["type"] == "near_point_estimate" and ev["requires_visual_confirmation"]
    compact = compact_navigation_map(data)
    kept, = compact["semantic"]["entities"]["mirror"]["targets"]
    assert kept["physical_proximity_method"] == POINT_RAY
    assert not kept.get("geometry_verified")
    assert compact_navigation_map(compact) == compact
    assert not compact["geometry"]["edges"]


def test_obstructed_representative_retries_retained_measurements_before_fallback():
    data, floor, nodes, obj = scene()
    floor.occupied[10, :] = True
    floor.binding_walls[[7, 10], :] = True
    def sample(ref, x, support, **flags):
        return dict(frame=ref, values=dict(center_xyz=[x, 1., .15],
                    depth_quality=dict(point_depth_pixels=support), **flags))
    obj["detections"] = [sample("f:front", .85, 500), sample("weak", .58, 3),
                         sample("good", 1.19, 100), sample("removed", .56, 1000),
                         sample("reflection", .57, 900, possible_reflection=True)]
    obj["evidence_refs"] += ["weak", "good", "reflection"]
    for _ in range(2):
        _refresh_points(data, {0: floor})
        assert obj["position"] == [1.19, 1., .15]
        assert obj["anchor"] == "right"
        target, = obj["targets"]
        assert target["point_ref"] == "good"
        assert target["physical_proximity_method"] == POINT_RAY
        assert target["approximate_range_m"] == .04


def test_missing_point_preserves_photograph_without_asserting_arrival():
    data, f, nodes, obj = scene()
    audit = {"point_approach_entities": 1}
    data["semantic_observation_audit"] = {"approach_refinement": audit}
    obj["position"] = None
    f.occupied[10, :] = True
    assert "left" not in map_facts(data)[1]  # unmodified legacy map
    path = [[.15, 0., .15], [.55, 0., .15]]
    assert not route_evidence(data, path, ["left"])
    _refresh_points(data, {0: f})
    assert obj["anchor"] == "camera"
    assert audit["point_approach_entities"] == 0 and audit["point_observation_only"] == 1
    assert obj["targets"][0]["approach_quality"] == "observation_only"
    assert obj["evidence_refs"] == ["f:front"]
    facts, bindings = map_facts(data)
    assert bindings["camera"] == {"observe_landmark": ["mirror"]}
    assert facts["landmarks"]["mirror"]["region"] is None
    assert facts["landmarks"]["mirror"]["viewpoint_regions"] == ["room"]
    assert not route_evidence(data, path, ["left"])
    obj["views"] = []
    _refresh_points(data, {0: f})
    assert obj["targets"] == [] and obj["anchor"] is None
    assert audit["point_observation_only"] == 0 and audit["point_without_approach_ids"] == ["mirror"]


def test_camera_in_another_room_is_only_an_observation_even_with_clear_ray():
    data, floor, nodes, obj = scene()
    obj["region"] = "different-room"
    _refresh_points(data, {0: floor})
    assert obj["anchor"] == "camera"
    assert obj["targets"][0]["kind"] == "observe_landmark"


def test_dimensions_are_observations_and_never_invent_point_extents():
    data, _, _, obj = scene()
    obj["landmark_extent"] = dict(is_observed_extent=True, footprint_xz=[[0., 1.], [2., 4.]],
                                  size_xyz_m=[2., .85, 3.])
    assert "observed_bounds_xz" not in map_facts(data)[0]["landmarks"]["mirror"]
    del obj["localization_mode"]
    info = map_facts(data)[0]["landmarks"]["mirror"]
    assert info["observed_size_xyz_m"] == [2., .85, 3.]
    assert info["observed_bounds_xz"] == [[0., 1.], [2., 4.]]
    obj["landmark_extent"]["is_observed_extent"] = False
    assert "observed_size_xyz_m" not in map_facts(data)[0]["landmarks"]["mirror"]


def test_door_description_reaches_candidate_and_history_without_inventing_crossing():
    data, floor, nodes, _ = scene()
    text = "Frosted sliding door beside the bed"
    door = dict(kind="door", description=text, position=[1.15, 0., .15],
                connections=["room"], geometry_edges=[], nearest_nodes=[
                    dict(node="right", region="room", distance_m=0.)])
    data["semantic"]["portals"]["p"] = door
    facts = map_facts(data)
    planner = SimpleNamespace(nodes=nodes, edges={}, floor=lambda p: floor)
    with patch.object(sol, "route_choices", return_value={"right": (.2, "right", [])}):
        ctx, _ = sol.decision_input(data, facts, "Find the exit", planner, None,
                                    [.95, 0., .15], [1., 0., 0.], 1., [])
    link, = ctx["nodes"]["right"]["nearest_openings"]
    assert link["description"] == text and link["binding_status"] == "semantic_only"
    preview = directional_preview(data, [[0., 0., .15], [1.4, 0., .15]], [1, 0, 0], [], [])
    assert preview["route_near_openings"] == {"p": 0.} and "crossings" not in preview
    log = dict(selected_id="right", result="arrived", position_after=door["position"],
               actual_travel="S 0.2m", forward_after=[1, 0, 0],
               executed=dict(moved_m=.2, regions=["room"], events=[], near_openings={"p": .1}))
    assert history_entry(log, facts[0]["portals"])["opening_descriptions"] == {"p": text}
    door["description"] = "door"
    assert map_facts(data)[0]["portals"]["p"]["description"] == "door in hall"


def test_distant_semantic_opening_requires_matching_rooms_and_never_proves_crossing():
    data, _, nodes, _ = scene()
    nodes["right"]["regions"] = ["living"]
    path = [[0., 0., 0.], [2., 0., 0.]]
    data["semantic"]["portals"] = {
        name: dict(kind="portal", position=[1., 0., z], connections=["room", room], geometry_edges=[])
        for name, z, room in [("bedside", .8, "living"), ("parallel", .8, "bath"), ("far", 2., "living")]}
    preview = directional_preview(data, path, [1, 0, 0], ["left", "right"], [])
    assert preview["route_near_openings"] == {"bedside": .8}
    assert "crossings" not in preview
