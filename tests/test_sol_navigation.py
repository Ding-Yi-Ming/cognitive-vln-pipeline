"""Synthetic layouts and a fake motor keep the Sol interface tests offline."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import pytest

from cognitive_vln.semantic import sol_navigation as nav
from cognitive_vln.semantic.directional_bindings import PROTOCOL
from cognitive_vln.semantic.sol_context import (directional_preview, history_entry, map_facts,
                                          movement_details, relative, route_preview, travel_sketch)


def layout():
    nodes = {key: {"position": [x, 0., 0.], "regions": [room], "roles": ["transit"]}
             for key, x, room in (("a", 0., "one"), ("b", 1., "one"), ("c", 2., "two"), ("d", 3., "two"))}
    edges = {"bc": {"from": "b", "to": "c", "length_m": 1., "path": [[1., 0., 0.], [2., 0., 0.]]}}
    door = {"kind": "portal", "description": "Painted arch beside a pillar",
            "connections": ["one", "two"], "geometry_edges": ["bc"], "position": [1.5, 0., 0.],
            "directions": {"bc": {"from_side": "a", "to_side": "b", "from_node": "b",
                                 "to_node": "c", "heading_xz": [1, 0]}},
            "nearest_nodes": [{"node": "b", "region": "one", "distance_m": .5}],
            "evidence_refs": ["private.jpg"]}
    obj = {"name": "bench", "status": "confirmed", "position": [1., .5, .4],
           "region": "one", "targets": [{"kind": "near_landmark", "node": "b"}],
           "landmark_extent": {"is_observed_extent": True, "footprint_xz": [[0, 0], [2, 1]]}}
    return {"geometry": {"nodes": nodes, "edges": edges},
            "decision_graph": {"nodes": ["c"], "edges": {}},
            "semantic": {"regions": {"one": {"label": "atrium"}, "two": {"label": "gallery"}},
                         "entities": {"o": obj, "bad": {"status": "rejected"}},
                         "portals": {"p": door}}, "goal": "private", "reference_path": "private"}


def test_turns_keep_reversals_and_ignore_small_raster_noise():
    path = [[0, 0, 0], [.03, 0, -.4], [0, 0, -1], [2, 0, -1], [2, 0, -2]]
    assert travel_sketch(path, [0, 0, -1]) == "S 1.0m R90 2.0m L90 1.0m"
    assert "180" in travel_sketch(path[:3] + [path[0]], [0, 0, -1])
    assert travel_sketch([path[0], path[0]], [0, 0, -1]) == ""
    assert relative([0, 0, -1], [0, 0, 0], [1, 0, 0])["bearing"] == "L90"


def test_semantic_door_is_not_an_edge_or_a_destination_region():
    data = layout()
    door = data["semantic"]["portals"]["p"]
    door.update(geometry_edges=[], context_regions=["other"])
    info, bindings = map_facts(data)
    p = info["portals"]["p"]
    assert p["regions"] == ["one", "two"]
    assert p["context_regions"] == ["other"]
    assert p["description"] == door["description"]
    assert p["nearest_nodes"] == door["nearest_nodes"]
    assert p["binding_status"] == "semantic_only"
    assert "directions" not in p and "private" not in str(info)
    assert set(info["landmarks"]) == {"o"}
    assert info["landmarks"]["o"]["observed_bounds_xz"] == [[0., 0.], [2., 1.]]
    assert bindings["b"]["near_landmark"] == ["o"]


def test_crossings_use_verified_edge_on_current_path():
    data = layout()
    data["semantic"]["entities"] = {}
    path = data["geometry"]["edges"]["bc"]["path"]
    preview = route_preview(data, path, [1, 0, 0], ["b", "c"], ["bc"])
    assert preview["crossings"] == [["p", "a", "b"]]
    assert preview["route_regions"] == [["one"], ["two"]]
    assert "crossings" not in route_preview(data, path, [1, 0, 0], ["b", "c"], [])


def test_decision_offers_all_high_and_nearby_without_target_leakage():
    data = layout()
    facts = map_facts(data)
    planner = SimpleNamespace(nodes=data["geometry"]["nodes"], edges=data["geometry"]["edges"],
                              floor=lambda point: None)
    with patch.object(nav, "route_choices", return_value={"b": (1., "b", [])}), \
            patch("cognitive_vln.semantic.sol_context.route_evidence", return_value=[
                {"type": "pass_landmark", "label": "arch", "side": "right"},
                {"type": "approach_landmark", "entity": "o", "side": "left"}]):
        ctx, choices = nav.decision_input(data, facts, "Find the arch", planner, None,
                                          [0, 0, 0], [0, 0, -1], 1., [])
    assert set(choices) == set(ctx["nodes"]) == {"a", "b", "c"}
    assert ctx["nodes"]["c"]["route_m"] is None
    assert "travel" not in ctx["nodes"]["c"]
    assert ctx["nodes"]["b"]["along"] == "arch R"
    assert ctx["nodes"]["b"]["end_near"] == {"o": "left"}
    assert "private" not in str(ctx)
    assert ctx["portals"]["p"]["bearing"] == "R90"


@pytest.mark.parametrize("attached, reply, expected", [
    (True, {"stop": True}, "stop"),
    (False, {"stop": True}, "stop"),
    (False, {"blocked": True}, "no_verified_path"),
    (False, {"stop": 1}, "no_verified_path"),
    (False, {"node": "b"}, "no_verified_path"),
])
@pytest.mark.parametrize("rgb", [False, True])
def test_history_and_current_frame_follow_actual_path(tmp_path, attached, reply, expected, rgb):
    data = layout()
    sim = Mock()
    sim.forward.return_value = [0, 0, -1]
    sim.pose.return_value = {"position": [0., 0., 0.]}
    motor = Mock()
    motor.steps = [sim.pose()]

    live = SimpleNamespace(local=None, last_views={"front": {"rgb": np.zeros((2, 2, 3), dtype=np.uint8)}})

    def execute(option):
        live.last_views["front"]["rgb"][:] = 187
        motor.steps.append({"position": [0, 0, -.5]})
        return "local_unverified"

    motor.execute.side_effect = execute
    teacher = Mock(root=tmp_path)
    teacher.json_request.side_effect = [{"node": "b"}, reply]
    route = {"b": (1., "b", [])}
    planner = SimpleNamespace(nodes=data["geometry"]["nodes"], edges={}, data=data,
                              start_attachment={}, attach_start=Mock(), floor=lambda point: None)
    cfg = {"decision": {"max_decisions": 2}, "evidence": {"local_object_activation_m": 1.}}
    with patch.object(nav, "Planner", return_value=planner), patch.object(nav, "Motor", return_value=motor), \
            patch.object(nav, "Live", return_value=live), patch.object(nav, "route_choices", side_effect=[route, route if attached else {}]), \
            patch("cognitive_vln.semantic.sol_context.route_evidence", return_value=[]), \
            patch.object(nav, "record_history", return_value={"regions": [], "moved_m": .5, "events": []}):
        result = nav.navigate(sim, SimpleNamespace(instruction="Enter the arch"), data,
                              [], cfg, teacher, map_facts(data), rgb_dir=tmp_path if rgb else None)
    assert result["terminal"] == expected
    assert result["stopped"] == (expected == "stop")
    assert motor.execute.call_count == 1
    assert result["steps"] == motor.steps
    assert teacher.reject_review.call_count == int(not attached and expected != "stop" and "blocked" not in reply)
    calls = teacher.json_request.call_args_list
    assert len(calls) == 2
    for i, call in enumerate(calls):
        images = call.args[2]
        log = result["decisions"][i]
        assert len(images) == log["scoring"]["image_count"] == int(rgb)
        if i == 1 and teacher.reject_review.called:
            assert teacher.reject_review.call_args.args == call.args
        else:
            assert teacher.accept_review.call_args_list[i].args[:3] == call.args
        if rgb:
            assert "There is no live image" not in call.args[0]
            assert images == [log["rgb_frame_at_decision"]]
            with Image.open(images[0]) as image:
                assert image.getpixel((0, 0)) == (187*i,)*3
        else:
            assert "rgb_frame_at_decision" not in log
    assert calls[0].args[1]["nodes"]["b"]["travel"] == "R90 1.0m"
    system = nav.SYSTEM if attached else nav.NO_ROUTE_SYSTEM
    assert calls[1].args[0] == (nav.with_current_rgb(system) if rgb else system)
    if not attached:
        assert "Pick any ID" not in calls[1].args[0]
        assert all(row["route_m"] is None for row in calls[1].args[1]["nodes"].values())
    actual = calls[1].args[1]["executed_history"][0]
    assert actual["travel"] == "S 0.5m" and actual["outcome"] == "local_unverified"


def test_invalid_shard_is_rejected_before_loading_any_scene():
    with pytest.raises(SystemExit):
        nav.main(["--config", "unused", "--map", "unused", "--output", "unused", "--shard", "2", "--shards", "2"])


def test_directional_facts_are_compact_and_independent_of_pose():
    data = layout()
    data["source"] = {"directional_bindings": PROTOCOL}
    obj = data["semantic"]["entities"]["o"]
    obj["targets"][0].update(approach_side="N", approach_range_m=.403)
    obj["targets"].append({"node": "c", "kind": "near_landmark", "approach_side": "E",
                           "approach_range_m": .81, "visibility_evidence_refs": ["private"]})
    planner = SimpleNamespace(nodes=data["geometry"]["nodes"], edges=data["geometry"]["edges"],
                              floor=lambda point: None)
    with patch.object(nav, "route_choices", return_value={"b": (1., "b", []), "c": (2., "b", ["bc"])}), \
            patch.object(nav, "route_preview", side_effect=AssertionError):
        for forward in ([0, 0, -1], [0, 0, 1]):
            ctx, choices = nav.decision_input(data, map_facts(data), "Reach the bench", planner, None,
                                              [0, 0, 0], forward, 1., [])
            assert ctx["phase"] == nav.DIRECTIONAL_POLICY and "private" not in str(ctx)
            assert set(choices) == set(ctx["nodes"]) == {"a", "b", "c"}
            assert ctx["nodes"]["b"]["landmark_bindings"] == {"near_side_m": {"o": ["N", .4]}}
            assert ctx["nodes"]["c"]["landmark_bindings"] == {"near_side_m": {"o": ["E", .81]}}
            assert ctx["nodes"]["c"]["route_regions"] == [["one"], ["two"]]
            assert "route_regions" not in ctx["nodes"]["b"]
    assert "near_side_m" in nav.DIRECTIONAL_SYSTEM
    assert "Pick any ID" not in nav.DIRECTIONAL_NO_ROUTE


def test_review_cue_uses_only_retained_evidence_and_marks_partial_bindings():
    data = layout()
    obj = data["semantic"]["entities"]["o"]
    obj["targets"][0].update(approach_side="E", approach_range_m=.25)
    obj["review_evidence"] = ["bad", "removed", "kept"]
    obj["vlm_annotation"] = {
        "status": "confirmed", "object_type": "partial_object",
        "evidence_refs": ["bad", "removed", "old", "kept"],
        "suspect_refs": ["bad"], "remove_refs": {"removed": "wrong mask"},
        "visual_cues": {"bad": "private", "removed": "private", "old": "private",
                        "kept": " Blue  upholstery. " + "Visible. " * 30}}
    assert "cue" not in map_facts(data)[0]["landmarks"]["o"]
    data["source"] = {"directional_bindings": PROTOCOL}
    static, bindings = map_facts(data)
    info = static["landmarks"]["o"]
    assert info["partial"] and info["cue"].startswith("Blue upholstery.")
    assert len(info["cue"]) <= 112 and "private" not in str(static)
    assert bindings["b"] == {"patch_side_m": {"o": ["E", .25]}}
    obj["vlm_annotation"]["status"] = "uncertain"
    assert "cue" not in map_facts(data)[0]["landmarks"]["o"]


def test_preview_shows_detour_and_requires_crossing_edge_near_smoothed_path():
    data = layout()
    path = [[1, 0, 0], [1, 0, 1], [2, 0, 1], [2, 0, 0]]
    preview = directional_preview(data, path, [1, 0, 0], ["b", "c"], ["bc"])
    assert relative(path[-1], path[0], [1, 0, 0])["bearing"] == "S"
    assert preview["travel"] == "R90 1.0m L90 1.0m L90 1.0m"
    assert "crossings" not in preview
    direct = [path[0], path[-1]]
    assert directional_preview(data, direct, [1, 0, 0], ["b", "c"], ["bc"])["crossings"] == [["p", "a", "b"]]
    assert "crossings" not in directional_preview(data, direct, [1, 0, 0], ["b"], [])


def test_progress_uses_actual_motion_and_observation_support():
    data = layout()
    data["source"] = {"directional_bindings": PROTOCOL}
    obj = data["semantic"]["entities"]["o"]
    obj["targets"][0].update(approach_side="E", approach_range_m=.25)
    data["semantic"]["entities"]["other"] = dict(obj, targets=[])
    data["semantic"]["entities"]["piece"] = dict(obj, vlm_annotation={
        "status": "confirmed", "object_type": "partial_object"})
    facts = map_facts(data)
    motion = {"nodes": ["b"], "events": [{"entity": "piece", "type": "pass_landmark"}],
              "moved_m": 2., "regions": ["one"]}
    path = [[2.3, 0, .4], [2.3, 0, .8], [2.3, 0, 1.2], [1.5, 0, 1.2]]
    assert movement_details(facts, motion, path) == {"side_trace": {"o": "E SE S"}}
    short = path[:2]
    motion.update(movement_details(facts, motion, short))
    entry = history_entry({"executed": motion, "selected_id": "c", "result": "local_unverified",
                           "actual_travel": "S 0.4m", "position_after": short[-1], "forward_after": [0, 0, 1]})
    assert entry["side_trace"] == {"o": "E"}
    near = movement_details(facts, {"events": []}, [[1.5, 0, .1]])
    assert near == {"near_openings": {"p": .1}}
    assert movement_details(facts, motion, [[1.5, 4, .1]]) == {}


@pytest.mark.parametrize("system", [nav.DIRECTIONAL_SYSTEM, nav.DIRECTIONAL_NO_ROUTE])
def test_rgb_directional_prompt_preserves_action_contract(system):
    visual = nav.with_current_rgb(system)
    assert "forward-facing RGB" in visual and "no live image" not in visual
    assert visual.split("\n\n", 1)[1] == system.split("\n\n", 1)[1]


def test_rgb_mode_fails_before_inference_if_front_is_missing(tmp_path):
    data = layout()
    sim = Mock()
    sim.pose.return_value = {"position": [0., 0., 0.]}
    sim.forward.return_value = [0, 0, -1]
    teacher = Mock(root=tmp_path)
    live = SimpleNamespace(local=None, last_views={"left": {"rgb": np.zeros((2, 2, 3))}})
    cfg = {"decision": {"max_decisions": 1}, "evidence": {}}
    context = {"phase": nav.DIRECTIONAL_POLICY, "nodes": {}}
    with patch.object(nav, "Planner"), patch.object(nav, "Motor"), patch.object(nav, "Live", return_value=live), \
            patch.object(nav, "decision_input", return_value=(context, {})), \
            pytest.raises(ValueError, match="front RGB"):
        nav.navigate(sim, SimpleNamespace(instruction="Wait"), data, [], cfg, teacher, map_facts(data), rgb_dir=tmp_path)
    teacher.json_request.assert_not_called()


def test_rgb_summary_cannot_reuse_text_run(tmp_path):
    asset = tmp_path / "source"
    asset.write_text('{"episodes":[]}')
    cfg = {"annotation": str(asset), "reference": str(asset), "teacher": {},
           "decision": {"max_decisions": 30}, "seed": 0, "gpu": 0, "sensors": {}}
    data = {**layout(), "source": {"scene": "example"}, "floor_maps": []}
    args = ["--config", str(asset), "--map", str(asset), "--output", str(tmp_path)]
    with patch.object(nav, "setup", return_value=(cfg, data, SimpleNamespace(path=asset), [])), \
            patch.object(nav, "Habitat"), patch.object(nav, "summarize"), \
            patch.object(nav, "annotation", return_value={"episodes": []}):
        nav.main(args)
        with pytest.raises(ValueError, match="run config differs"):
            nav.main(args + ["--current-rgb", "--summarize-only"])
