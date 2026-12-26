from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_carry_renormalizes_only_feasible_points():
    from keypoint_intent import adjust_points, carry

    raw = torch.tensor([[0., .75, .25], [1., 0., 0.]])
    old = torch.tensor([[.9, 0., .1], [0., 1., 0.]])
    assert carry(raw, None, raw > 0) is raw
    assert torch.allclose(carry(raw, old, raw > 0), torch.tensor([[0., .375, .625], [1., 0., 0.]]))
    logits = torch.tensor([[-torch.inf, 0., 1.], [-torch.inf, -torch.inf, -torch.inf]])
    scores = adjust_points(logits, old)
    assert torch.equal(scores.isfinite(), logits.isfinite())
    assert torch.equal(scores[1], logits[1])
    assert not scores.isnan().any()
    assert torch.equal(adjust_points(logits, torch.zeros_like(old)), logits)


def test_plan_is_shifted_after_a_real_arrival():
    from keypoint_intent import prior_slots

    plans = [SimpleNamespace(nodes=p) for p in [[4, 4, 2, 4], [], [1, 1], [3, 6]]]
    assert list(prior_slots(plans, [0, 2, 3])) == [(0, 0, 2), (2, 3, 1)]
    with pytest.raises(ValueError):
        list(prior_slots(plans, [1]))


def test_lane_removal_preserves_correct_prior_and_current_node():
    from keypoint_intent import Intent

    state = Intent("both", 5)
    goals = torch.tensor([[.2,.8], [.6,.4], [.1,.9]])
    state.updated = goals
    y = SimpleNamespace(points=torch.zeros_like(goals),
                        scores=lambda origin, horizon: torch.stack([origin.float(), horizon.float()], 1))
    plans = [SimpleNamespace(nodes=p) for p in [[], [7,7,6], [6]]]
    state.advance(y, plans, [0, 2, 4], [1, 2])
    assert state.expected == ([2, 4], [7, 6])
    assert torch.equal(state.goal, goals[1:])
    assert torch.allclose(state.prior[0], torch.tensor([1.,2.]).softmax(0))
    assert state.prior[1].sum() == 0
    with pytest.raises(ValueError):
        state.revise(SimpleNamespace(current=torch.tensor([6, 7])), [2, 4])


def test_plan_retention_only_counts_episodes_with_another_move():
    from keypoint_intent_metrics import behavior

    row = dict(metrics=dict(success=False, missed=False, entered=False, never_entered=True),
               length_m=6., status="STOP",
               decisions=[dict(decision="GO_TO", plan=["a","b"]), dict(decision="STOP", plan=[])])
    one = behavior(row, lambda x: x == "b")
    assert one["hit"] and not one["later"] and not one["dropped"]
    row["decisions"].insert(1, dict(decision="GO_TO", plan=["c"]))
    two = behavior(row, lambda x: x == "b")
    assert two["later"] and two["dropped"] and not two["recovered"]


def test_first_decision_and_empty_history_are_checked():
    from keypoint_intent_metrics import check_pair

    def lane(point):
        trace = dict(raw_goal=1, used_goal=1, raw_point=point, prior_point=None)
        return dict(scene="s", nodes=[0, point], status="STOP", metrics=dict(success=False),
                    decisions=[dict(node=0, decision="GO_TO", selected=point, intent=trace)])
    assert check_pair(lane(1), lane(1), "control") is None
    with pytest.raises(ValueError):
        check_pair(lane(1), lane(2), "both")
    leaked = lane(1)
    leaked["decisions"][0]["intent"]["prior_point"] = 2
    with pytest.raises(ValueError):
        check_pair(lane(1), leaked, "route")


def test_final_comparison_uses_same_episode_keys_and_separates_long_routes():
    from keypoint_joint_review import compare

    cohort = {1: ("s", "long"), 2: ("s", "short"), 3: ("q", "nonfinite")}
    before, after = {1: False, 2: True, 3: False}, {3: False, 1: True, 2: False}
    result = compare(before, after, cohort)
    assert result["long"] == dict(n=1, before=0, after=1, gained=1, lost=0)
    assert result["all"]["n"] == 3
    assert result["all"]["gained"] == result["all"]["lost"] == 1
    assert result["building_deltas"] == {"s": 0, "q": 0}
    with pytest.raises(ValueError):
        compare(before, {9: True}, cohort)


def test_final_review_rejects_an_incomplete_or_failed_run(tmp_path):
    from keypoint_joint_review import await_verified

    (tmp_path / "runner.exit").write_text("0")
    (tmp_path / "verify.exit").write_text("1")
    with pytest.raises(ValueError):
        await_verified([tmp_path])
    (tmp_path / "verify.exit").write_text("0")
    with pytest.raises(ValueError):
        await_verified([tmp_path])
    (tmp_path / "summary.json").write_text("{}")
    await_verified([tmp_path])
