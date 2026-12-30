import random
import re
from collections import Counter, defaultdict
from types import SimpleNamespace as N

import numpy as np
import pytest
import torch
from keypoint_direction_cases import probes, right
from keypoint_direction_language import cloze, expressions, pool
from keypoint_direction_real import contrast_keys, swap_word
from keypoint_direction_score import check_view, heading_summary, summary
from keypoint_plan import departure
from keypoint_turn_pairs import FINISH, checked_forks, instruction_pairs
from scipy.spatial.transform import Rotation


@pytest.mark.parametrize("finish", FINISH)
@pytest.mark.parametrize("angle", [0., .7, -1.8, np.pi])
def test_reciprocal_training_poses_ground_the_last_turn_in_arrival_coordinates(angle, finish, monkeypatch):
    monkeypatch.setattr("keypoint_turn_pairs.FINISH", (finish,))
    f = np.array([np.sin(angle), -np.cos(angle)])
    fork = dict(start=0, pivot=1, left=2, right=3, forward=f.tolist())
    pairs = list(instruction_pairs(fork, random.Random(13)))
    assert len(pairs) == 5
    assert pairs[0]["texts"] == pairs[1]["texts"]
    assert pairs[0]["ends"] == pairs[1]["ends"][::-1]
    for pair in pairs:
        a, b = (re.findall(r"\w+|[^\w\s]", t) for t in pair["texts"])
        assert len(a) == len(b)
        assert [(x, y) for x, y in zip(a, b) if x != y] == [("left", "right")]
        pose = Rotation.from_quat(pair["rotation"])
        heading = pose.apply([0, 0, -1])[[0, 2]]
        if pair["via"]:
            assert pair["via"] == [1] and pair["start"] == 0
            if pair["kind"] in ("left", "right"):
                heading = pose.apply([-1 if pair["kind"] == "left" else 1, 0, 0])[[0, 2]]
            np.testing.assert_allclose(heading, f, atol=1e-6)
        else:
            assert pair["start"] == 1
        sign = 1 if pair["ends"][0] == 2 else -1
        np.testing.assert_allclose(heading, sign * f, atol=1e-6)


def test_turn_training_excludes_off_mesh_edges_and_overlapping_stop_regions():
    xyz = np.array([[0, 0, 4], [0, 0, 0], [-4, 0, 0], [4, 0, 0]], dtype=float)
    graph = N(xyz=xyz, edge=lambda a, b: N(path=[xyz[a], xyz[b]]))
    index = N(graph=graph, rows=range(4), path=lambda u, v: [v])
    surf = N(distance=lambda a, b: np.linalg.norm(a - b),
             pf=N(is_navigable=lambda x, tol: True))
    row = dict(start=0, pivot=1, left=2, right=3, forward=[0, -1])
    counts = Counter()
    item, = checked_forks(index, surf, [row], counts)
    assert item["left_stops"] == [2] and item["right_stops"] == [3]
    surf.pf.is_navigable = lambda x, tol: abs(x[0] - 2) > .1
    assert not list(checked_forks(index, surf, [row], counts))
    assert counts["mesh_rejected"] == 1
    xyz[3] = xyz[2]
    assert not list(checked_forks(index, surf, [row], counts))
    assert counts["ambiguous"] == 1


@pytest.mark.parametrize("angle", [0, 35, 90, 180, 270])
def test_pose_and_world_axes_match_real_departure_transform(angle):
    # Habitat local right = +x, forward = -z. Use the production departure() transform.
    rot = Rotation.from_euler("y", angle, degrees=True)
    world = rot.apply(
        [[0.0, 0.0, 4.0], [0.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    )
    f = rot.apply([0.0, 0.0, -1.0])[[0, 2]]
    site = {"start": 0, "pivot": 1, "left": 2, "right": 3, "forward": f.tolist()}
    assert np.allclose(right(f), world[3, [0, 2]] / 4.0)

    def routes(starts):
        x = np.zeros((len(starts), 1))
        return x, None, x.astype(int)

    for wording in (False, True):
        saves = defaultdict(list)
        for k, j, b, u, q, text, v, m in probes(site, wording):
            check_view(site, k, q, b, v, world)
            row = N(node=u, words=torch.ones(1, 2), rotation=q)
            idx = N(routes=routes, column={u: 0}, rows=[u])
            matrix = departure(idx, [row], "cpu", 117)[-1][0].numpy()
            target = v if m is None else m
            rel = (world[target] - world[u]) @ matrix
            if k in ("after_walk", "after_steps"):
                assert np.allclose(rel, [0.0, 0.0, -4.0], atol=1e-5)
            elif k in ("from_left", "from_right"):
                assert np.allclose(
                    rel, [(-4 if k == "from_left" else 4), 0.0, 0.0], atol=1e-5
                )
            elif k.startswith("direct_fb"):
                assert np.allclose(rel, [0.0, 0.0, (-4 if not b else 4)], atol=1e-5)
            else:
                assert np.allclose(rel, [(-4 if not b else 4), 0.0, 0.0], atol=1e-5)
            saves[k, j].append((u, tuple(q), v, text))
        assert len(saves) == (9 if wording else 7)
        for a, b in saves.values():
            assert a[:2] == b[:2] and a[2] != b[2] and a[3] != b[3]


def test_reverse_relation_and_composition_are_balanced():
    counts = defaultdict(Counter)
    for name, txt, options, answer in cloze():
        counts[name][answer] += 1
        assert txt.count("[MASK]") == 1
        if name == "inverse" and "chair is to the left of the desk" in txt:
            assert options[answer] == "right"
        if txt.startswith("I am facing north. I turn right by 90 degrees. I turn left"):
            assert options[answer] == "north"
    assert all(len(set(c.values())) == 1 for c in counts.values())
    train = {s for _, s, _ in expressions("fit")}
    assert not train.intersection(s for _, s, _ in expressions("eval"))
    x = torch.eye(4)
    assert torch.equal(pool(x, False), pool(x.flip(0), False))
    assert not torch.equal(pool(x, True), pool(x.flip(0), True))


def test_heading_comparison_distinguishes_physical_bias_from_word_and_pose():
    def example(flip, arm, correct):
        return dict(id=f"room:0:direct_lr:{flip}:{arm}", arm=arm, side=correct,
                    mass=.7 if correct else .1, opposite=.1 if correct else .7)

    keys = [(1, 0), (0, 1), (0, 0), (1, 1)]
    fixed = [example(f, a, f == a) for f, a in keys]
    assert heading_summary(fixed)["fixed_target"] == 1
    same_word = [example(f, a, a == 0) for f, a in keys]
    assert heading_summary(same_word)["fixed_target"] == 0
    correct = [example(f, a, True) for f, a in keys]
    assert heading_summary(correct) == dict(
        sites=1, fixed_target=0, all_preferred=1, all_side=1, tied_sites=0)
    fixed[0]["mass"] = fixed[0]["opposite"]
    assert heading_summary(fixed)["fixed_target"] == 0
    assert heading_summary(fixed)["tied_sites"] == 1
    with pytest.raises(ValueError, match="Incomplete heading"):
        heading_summary(fixed[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        heading_summary(fixed + [fixed[0]])


def test_pair_shift_can_be_positive_without_flipping_choice():
    template = {
        "kind": "direct_lr",
        "primary": False,
        "preferred": False,
        "positive": False,
        "side": False,
        "available": False,
        "hit": False,
        "opposite_hit": False,
        "via": True,
        "via_hit": False,
        "meters": 5.0,
        "end": 8,
        "more_side": False,
    }
    a = dict(
        template,
        id="site:0",
        arm=0,
        mass=0.8,
        opposite=0.2,
        support=0.7,
        against=0.2,
        preferred=True,
    )
    b = dict(
        template, id="site:1", arm=1, mass=0.4, opposite=0.6, support=0.4, against=0.5
    )
    result = summary([a, b])["direct_lr"]
    assert (
        result["targets_toward"] == 1
        and result["both_available"] == 0
        and result["both_preferred"] == 0
        and result["same_end"] == 1
    )
    with pytest.raises(ValueError, match="Incomplete pair"):
        summary([a])


def test_contrast_keys_retain_other_words_and_identify_opposite_quaternion_signs():
    def keys(text, w):
        return list(
            contrast_keys(
                {"text": text, "start": [0, 0, 0], "rotation": [0.0, 0.0, 0.0, w]}
            )
        )

    a = keys("Turn left! Now go RIGHT.", 1)
    b = keys("turn right, now go right", -1)
    assert len(a) == len(b) == 2
    assert a[0][:2] == b[0][:2] and a[0][2] != b[0][2]
    assert a[1][1] != b[1][1]


def test_only_one_explicit_turn_changes_and_other_landmarks_are_preserved():
    assert swap_word("Turn left. Pass the bed.") == "Turn right. Pass the bed."
    assert swap_word("Take a sharp right.") == "Take a sharp left."
    assert (
        swap_word("Turn to the left after the desk.")
        == "Turn to the right after the desk."
    )
    for x in (
        "Turn left, then right.",
        "I see a right angle.",
        "Stay on your left.",
        "Turn right away.",
    ):
        assert swap_word(x) is None
