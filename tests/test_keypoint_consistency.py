import keypoint_consistency as audit
import pytest


def test_count_does_not_wrap_at_last_arm():
    assert audit.flips("010101001") == 7
    assert audit.flips("000000001") == 1
    assert audit.flips("000000000") == 0


def test_walks_measure_first_divergence_and_count_move_limit_as_failure():
    def trace(nodes, ne, won):
        return {"nodes": nodes, "ne": ne, "success": won, "entered": True}

    rows = [
        trace([0, 1, 3], 2.54, False),
        trace([0, 1, 3], 2.54, True),
        trace([0, 1, 5], 3.02, False),
        trace([0, 1, 5, 9], 0.9, True),
    ]
    result = audit.walk_stats(rows, lambda a, b: abs(a - b))
    assert result["span"] == 6
    assert result["transitions"] == {
        "flips": 3,
        "passed": 3,
        # The 3.02 m failure borders two successes. This counts transitions.
        "border": 2,
        "far": 0,
        "相同路径终止状态改变": 1,
        "先同路再分岔": 1,
        "失败路线沿相同路径提前结束": 1,
    }
    with pytest.raises(ValueError, match="starting node"):
        audit.walk_stats([*rows, trace([2, 9], 1, True)], lambda a, b: 1)


def test_fixed_anchor_and_eleven_additional_complete_blocks():
    row = {"scores": [0.5] * 50, "complete": [True] * 50, "chosen": {"5": 0}}
    hits = [0] * 50
    # First block ties the anchor, the second changes the chosen route.
    # The last partial block can affect coverage at 50 but cannot form a set.
    for i in (1, 5, 49):
        hits[i] = 1
    for i in (5, 49):
        row["scores"][i] = 1
    result = audit.regroup(row, hits)
    assert result["sampled_pattern"] == "010000000000"
    assert result["sampled_coverage"] == "110000000000"
    assert result["picked_sets"] == 1
    hits[0] = 1
    row["scores"][6] = 2
    row["complete"][6] = False
    assert audit.regroup(row, hits)["picked_sets"] == 12
    row["chosen"]["5"] = 1
    with pytest.raises(ValueError, match="first selection"):
        audit.regroup(row, hits)


def test_missing_start_or_goal_is_kept_out_of_navigation_subgroups():
    records = [
        {"access": name, "flips": 0, "hits": 0} for name in ("no_start", "no_goal_node")
    ]
    result = audit.report(records)
    assert result["groups"]["never"]["counts"]["n"] == 0
    assert result["flips"] == {0: 2}
    assert audit.label(records[0]) != audit.label(records[1])
    assert audit.label({"access": "reachable", "flips": 4, "hits": 3}) == "翻转至少4次"
