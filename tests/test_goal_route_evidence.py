"""Train-only map grounding must follow actual words, reachable sites and decision slots."""

import json
import re
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from goal_route_evidence import (
    attach_evidence,
    attach_row,
    plan_loss,
    positions,
    summarize,
    validate_decision,
)
from goal_route_language import actions, categories, mentions
from goal_route_referents import referent_loss
from prepare_route_evidence import (
    between,
    detect_motion,
    direction_mask,
    follows_motion,
    frame,
)
from prepare_route_language import fgr_spans, rxr_spans


def test_raw_references_require_the_correct_guide_and_view():
    record = dict(
        text_spans=["the chair"],
        text_spans_chars_start_indices=[2],
        text_spans_chars_end_indices=[11],
        landmark_source_pano_indices=[1],
        landmark_source_panos=["b"],
        landmark_angle_coords=[[0.0, 0.2, 0.3, 0.4]],
    )
    stats = Counter()
    assert rxr_spans("Go the chair", ["a", "b"], record, stats)[0][:3] == [3, 12, 1]
    assert stats["realigned_span"] == 1
    assert not rxr_spans("Go the chair, the chair", ["a", "b"], record, stats)
    with pytest.raises(ValueError):
        rxr_spans("Go the chair", ["a", "c"], record, stats)
    text = "Turn left. Stop."
    file = dict(
        instructions=[text],
        chunk_view=[[[1, 2], [2, 3]]],
        path=["a", "b", "c"],
        new_instructions=repr([[["turn", "left"], ["stop"]]]),
    )
    assert fgr_spans(text, file) == [[0, 9, 0, 1], [11, 15, 1, 2]]
    assert not fgr_spans("Turn right.", file)


@pytest.mark.parametrize(
    "phrase,move,side",
    [
        ("Turn to your right, you can see a staircase.", "right", None),
        ("On your left there is a couch.", None, "left"),
        ("Walk past the sink on the right.", "", "right"),
        ("Go to the left of the sofa.", None, None),
        ("Stand behind the bed.", None, None),
        ("There is a chair behind you.", None, "back"),
        ("The door is in front of you.", None, "forward"),
        ("The chairs on the left and right.", None, None),
        ("The stool to the left of you.", None, "left"),
        ("Go up the stairs.", "up", None),
        ("Look down the stairs.", None, None),
        ("Facing down the stairs, you can see a chair.", None, None),
        ("Once you're down the stairs, walk on.", None, None),
    ],
)
def test_role_depends_on_frame(phrase, move, side):
    assert [a["name"] for a in actions(phrase)] == ([move] if move else [])
    assert next(mentions(phrase))["bearing"] == side


def test_specific_and_multiple_word_objects():
    assert categories({"category": "coffee table", "aliases": None}, False) == {"coffee_table", "table"}
    assert not categories({"category": "coffee table"}, True)
    assert [m["name"] for m in mentions("Go to the dining room table. Wait by the sink.")] == [
        "dining_table",
        "sink",
    ]
    assert not list(mentions("Avoid the sink. Do not turn past the fridge."))
    assert not list(actions("Do not turn left."))
    assert not list(actions("Take the left door."))


def test_object_context_is_not_a_route_command():
    for text in (
        "There is a stool which is beside the bed.",
        "Look at the bed.",
        "A chair next to the bed.",
    ):
        assert not list(mentions(text))[-1]["relation"]
    for text in ("Walk to the bed.", "Head straight towards the bed.", "You are beside the bed."):
        assert list(mentions(text))[-1]["relation"]


def test_bodies_rotate_with_the_map_and_incoming_heading():
    xyz = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, -2.0], [-1.0, 0.0, -2.0], [-2.0, 0.0, -2.0]]
    )
    _, heading, _, _ = frame(xyz, [0.0, 0.0, 0.0, 1.0])
    assert direction_mask("forward", xyz[2] - xyz[0], heading[0])
    assert direction_mask("left", xyz[-1] - xyz[2], heading[2])
    assert direction_mask("right", np.array([0.0, 0.0, -1.0]), heading[-1])
    assert direction_mask("back", np.array([1.0, 0.0, 0.0]), heading[-1])
    assert not direction_mask("left", np.array([0.0, 0.0, -1.0]), heading[-1])
    text = "Go forward, turn left."
    ref = {"source": "r2r", "spans": [[0, 10, 0, 1], [12, 21, 1, 2]]}
    events = list(detect_motion(text, ref, [0, 2, 4], xyz, [0.0, 0.0, 0.0, 1.0]))
    assert [a["name"] for a, _ in events] == ["forward", "left"]
    assert [pair[:2] for a, pair in events] == [(0, 2), (2, 4)]
    assert (
        list(
            detect_motion("Turn right.", {"source": "r2r", "spans": []}, [], xyz, [0.0, 0.0, 0.0, 1.0])
        )[0][1]
        is None
    )
    rot = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    rotated = xyz @ rot.T
    _, heading2, _, _ = frame(rotated, [0.0, 2**-0.5, 0.0, 2**-0.5])
    assert direction_mask("forward", rotated[2] - rotated[0], heading2[0])
    assert direction_mask("left", rotated[-1] - rotated[2], heading2[2])


def test_a_parallel_route_that_follows_the_same_direction_is_protected():
    xyz = np.array(
        [[0.0, 0.0, 0.0], [-1.0, 0.0, 0.1], [-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.3, 0.0, 0.0]]
    )
    face = np.array([0.0, -1.0])
    assert follows_motion(xyz, 0, [1, 2], "left", face)
    assert follows_motion(xyz, 0, [4], "left", face)
    assert not follows_motion(xyz, 0, [3], "left", face)


def test_between_needs_a_gap_and_both_objects():
    a = [[0, 0, -0.5], [1, 1, 0.5]]
    b = [[2, 0, -0.5], [3, 1, 0.5]]
    assert between([1.5, 0.0, 0.0], a, b)
    for p in ([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.5, 0.0, 8.0]):
        assert not between(p, a, b)
    assert not between([1.5, 0.0, 0.0], a, a)


def test_token_join_includes_modifier_with_correct_special_token_indices():
    text = "chair on your left"
    mapping = [(0, 0)] + [m.span() for m in re.finditer(r"\S+", text)] + [(0, 0)]
    assert not positions(text, mapping, (1, 5))
    assert positions(text, mapping, (6, len(text))) == [2, 3, 4]
    cue = dict(
        kind="object",
        name="chair",
        positive=[8],
        negative=[2],
        span=[0, 5],
        modifier=[5, len(text)],
        bearing="left",
        step=2,
        via="ray",
    )
    row = dict(text=text, route=[5, 3, 4], offsets=[0, 2])
    label = dict(cues=[cue], plans=[], offsets=[0, 2])
    assert attach_row(row, label, [99, 1, 2, 3, 4, 98], mapping, None, 10) == 0
    assert cue["tokens"] == [1, 2, 3, 4]
    flags = summarize(row["cues"], [])
    assert {"object", "bearing", "space", "requested"} <= flags
    assert not flags.intersection({"motion", "all_three"})
    with pytest.raises(ValueError):
        attach_row(row, dict(label, offsets=[0, 1]), [99, 1, 2, 3, 4, 98], mapping, None, 10)
    cue["negative"] = [8]
    with pytest.raises(ValueError):
        attach_row(row, label, [99, 1, 2, 3, 4, 98], mapping, None, 10)


def test_coverage_does_not_count_bare_rooms_structures_or_generic_segments():
    simple = [
        dict(kind="room", name="kitchen", via="fgr"),
        dict(kind="structure", name="door", via="ray"),
        dict(kind="place", name="milestone", via="fgr2r"),
    ]
    assert "grounded" not in summarize(simple, [])
    simple.append(dict(kind="motion", name="left", via="order"))
    assert "grounded" in summarize(simple, [])
    assert "grounded_without_order" not in summarize(simple, [])
    simple.append(dict(kind="object", name="chair", via="ray", positive=[11], bearing="left"))
    assert "object_motion_relation" in summarize(simple, [])


def test_changed_inventory_cannot_import_another_split(tmp_path):
    (tmp_path / "coverage.json").write_text(json.dumps({"files": {"val_unseen": 1}}))
    with pytest.raises(ValueError, match="inventory"):
        attach_evidence({"train": None}, {"1": ("train", {})}, tmp_path, tmp_path, None)


def test_no_contradiction_of_valid_approaches_or_final_sites():
    index = SimpleNamespace(rows=[5, 6, 7, 9], column={5: 0, 6: 1, 7: 2, 9: 3})
    row = dict(labels=[0, 2], choices=[[0, 1], [2]], stops=[7, 9])
    for k, kind, positive, bad, good in [(0, "leg", 0, 1, 2), (1, "goal", 2, 3, 1)]:
        plan = dict(step=k, kind=kind, positive=[positive], negative=[good])
        validate_decision(plan, row, index)
        with pytest.raises(ValueError):
            validate_decision(dict(plan, negative=[bad]), row, index)
        with pytest.raises(ValueError):
            validate_decision(dict(plan, step=1 - k), row, index)


def test_auxiliary_gradients_treat_turns_as_waypoints_and_only_last_site_as_goal():
    scores = torch.zeros(4, 3, 6, requires_grad=True)
    goals = torch.zeros(2, 6, requires_grad=True)
    plans = [
        (0, dict(step=1, kind="leg", positive=[1], negative=[2], via="fgr")),
        (0, dict(step=2, kind="goal", positive=[2, 5], negative=[1, 3], via="terminal")),
    ]
    loss = plan_loss(scores, goals, plans)
    assert loss.item() == pytest.approx(np.log(2) / 2)
    ds, dg = torch.autograd.grad(loss, (scores, goals))
    assert ds[0, 1, 1] < 0 < ds[0, 1, 2] and dg[0, 2] < 0 < dg[0, 1]
    assert not ds[1:].count_nonzero() and not ds[0, 2].count_nonzero() and not dg[1].count_nonzero()
    assert not dg[0, 0] and not dg[0, 4]


def test_each_command_has_bounded_weight_in_the_actual_map_reader():
    torch.manual_seed(1)
    queries = torch.randn(2, 6, 8, requires_grad=True)
    kv = torch.randn(2, 8, 16, requires_grad=True)
    proj = ([queries], [kv], 2)
    cue = dict(positions=[2, 3], positive=[3], negative=[1, 0], weight=1.0)
    loss, _ = referent_loss(proj, [{}, {}], 4, records=[(0, cue)])
    twice, proof = referent_loss(
        proj, [{}, {}], 4, audit=True, records=[(0, dict(cue, weight=0.5))] * 2
    )
    assert torch.allclose(loss, twice)
    assert len(proof) == 2
    q, k = torch.autograd.grad(twice, (queries, kv))
    assert q[0, 2].norm() and q[0, 3].norm() and k[0, 3].norm() and k[0, 7].norm()
    assert not q[1].count_nonzero() and not k[1].count_nonzero() and not q[0, 0].count_nonzero()
