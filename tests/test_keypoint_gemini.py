"""External language must follow training-only poses, landmarks and physical routes."""

import math
import json

import numpy as np
import pytest

from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
import keypoint_gemini as g


def example():
    xyz = np.array([[0., 0., 0.], [0., 0., -3.], [3., 0., -3.], [6., 0., -3.]])
    graph = GeometryGraph(xyz, list("abcd"), range(4), dict(radius_m=4., min_move_m=.1))
    for a, b in ((0, 1), (1, 2), (2, 3)):
        graph.add(a, b, Edge(xyz[[a, b]].tolist(), 3.))
    e = dict(id="envdrop/1", scene="s", asset="mp3d/s/s.glb", start=xyz[0].tolist(),
             goal=xyz[3].tolist(), rotation=[0., 0., 0., 1.], anchors=xyz.tolist())
    route = dict(e, source="envdrop_route", anchors=[0, 1, 2, 3], nodes=[0, 1, 2, 3],
                 suffix=3, stops=[3], meters=9., geodesic=9., optimal=[3])
    return graph, e, route, [dict(kitchen=0.), dict(chair=.2), {}, dict(bedroom=0.)]


def test_gemini_heading_is_clockwise_from_negative_z():
    assert g.orientation(math.pi/2) == pytest.approx([0., -2**-.5, 0., 2**-.5])
    with pytest.raises(ValueError):
        g.orientation(90.)
    graph, e, row, names = example()
    text = "Turn left through the kitchen and enter the bedroom."
    for h in (0., -90.):
        assert g.assess(text, h, row, e["anchors"], graph.xyz, names)[1] is None
    _, proof = g.assess(text, 90., row, e["anchors"], graph.xyz, names)
    assert proof["turn_steps"] == [[0, 0]]
    assert [p for _, p in proof["landmark_steps"]] == [0, 3]


def test_order_direction_and_terminal_object_require_actual_progress():
    graph, e, row, names = example()

    def test(text):
        return g.assess(text, 0., row, e["anchors"], graph.xyz, names)[1]

    assert test("From the kitchen, turn right at the chair and enter the bedroom.")
    assert not test("From the kitchen, don't turn right at the chair and enter the bedroom.")
    assert not test("From the kitchen, pass through the dining table and enter the bedroom.")
    assert test("From the kitchen, pass the second light and enter the bedroom.")
    assert not test("From the kitchen, turn left at the chair and enter the bedroom.")
    assert test("From the kitchen, go to the right of the chair and enter the bedroom.")
    assert not test("From the kitchen, enter the bedroom and continue down the hall.")
    assert not test("From the kitchen, go to the bedroom and arrive at the balcony.")
    assert not test("From the kitchen, walk past the bedroom.")
    assert test("From the kitchen, walk to the bedroom and stop.")
    assert not test("From the chair, go ahead and enter the bedroom.")
    assert not test("Enter the kitchen, then go to the bedroom.")
    assert not test("From the kitchen, turn right and enter the bathroom.")
    assert test("From the kitchen, turn right and enter the red bedroom.")
    assert not test("Turn right toward the chair, the kitchen, then the bedroom.")
    names[0].clear()
    names[-1]["kitchen"] = 0.
    assert not test("Walk past the kitchen to reach the bedroom.")


def test_allow_partial_evidence_without_admitting_unverified_prose():
    graph, e, row, names = example()

    def why(text):
        return g.assess(text, 0., row, e["anchors"], graph.xyz, names)[0]

    assert why("Walk by the kitchen, past the brown rug and into the bedroom.") == "ordered"
    assert why("Move to the bedroom with the blue curtains.") == "terminal"
    assert why("Walk forward past the chair to the patio.") == "motion_landmark"
    assert why("Go forward down the hall, then turn right into the playroom.") == "motion"
    assert why("Go forward to the end of the hallway and stop.") == "insufficient"
    assert why("Go up the curved stairs from the kitchen to the bedroom.") == "stairs"
    assert why("Turn sharply left to pass the chair and enter the bedroom.") == "heading"
    assert why("Turn left toward the chair, then go to the bedroom.") == "heading"
    assert why("Move from the kitchen and enter the bathroom.") == "destination"


def test_full_path_join_rejects_ambiguous_and_reordered_routes(tmp_path, monkeypatch):
    _, e, _, _ = example()
    points = []
    for i, (x, y, z) in enumerate(e["anchors"]):
        pose = [0.]*12
        pose[3], pose[7], pose[11] = x, -z, y+1.5
        points.append(dict(pose=pose, height=1.5, included=True, image_id=str(i)))
    monkeypatch.setattr(g, "ETP", tmp_path)
    folder = tmp_path / "connectivity"
    folder.mkdir()
    (folder / "s_connectivity.json").write_text(json.dumps(points))
    paths = g.views("s", [e])
    assert paths[tuple("0123")] is e and tuple("0213") not in paths
    assert g.views("s", [e, dict(e, id="other")])[tuple("0123")] is None
    with pytest.raises(ValueError):
        g.views("s", [dict(e, scene="unseen")])


def test_reference_checks_keep_the_complete_demonstration():
    graph, e, row, _ = example()
    result = g.checked_route(e, row, graph)
    assert result["cost"] == result["entry_cost"] == 1
    for edit in (dict(stops=[0, 3]), dict(stops=[1, 3]), dict(stops=[2]),
                 dict(anchors=[0, 2, 1, 3]), dict(meters=3.), dict(optimal=[1, 3])):
        with pytest.raises(ValueError):
            g.checked_route(e, dict(row, **edit), graph)


def test_no_source_span_outside_training(tmp_path, monkeypatch):
    source = tmp_path / "test.jsonl"
    source.write_text('{"scan": "unseen"}\n')
    monkeypatch.setattr(g, "SOURCE", source)
    with pytest.raises(ValueError, match="outside"):
        g.spans({"train"})
