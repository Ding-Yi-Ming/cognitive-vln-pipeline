import keypoint_case_history as records
import pytest


def test_measures_turnover_even_with_zero_net_change():
    rows = {
        "1": {"scene": "a", "length": 15, "attached": False},
        "2": {"scene": "b", "length": 9, "attached": False},
    }
    for r in rows.values():
        r.update(hits=1, status="有成有败", core="有成有败", all_status="有成有败")
    h = {"before": {"1": 0, "2": 1}, "after": {"2": 0, "1": 1}}
    ret = records.aggregate(rows, h, "R", [("trial", "before", "after")])["paired"][0]
    assert ret["net"] == 0
    assert ret["won_ids"] == ["1"] and ret["lost_ids"] == ["2"]
    assert (ret["long_won"], ret["long_lost"]) == (1, 0)


def test_group_requires_matching_reference_and_pose():
    eps = {
        str(x): {
            "scene_id": "s",
            "trajectory_id": 5,
            "start_position": [0],
            "start_rotation": [1],
            "reference_path": [[1]],
            "goals": [2],
            "instruction": {"instruction_text": str(x)},
        }
        for x in range(3)
    }
    assert records.grouping(eps)["0"] == ["0", "1", "2"]
    eps["2"]["start_rotation"] = [0]
    with pytest.raises(ValueError):
        records.grouping(eps)


def test_versions_and_candidate_subgroups():
    assert len(set(records.PRIMARY)) == len(records.PRIMARY) == 9
    assert set(records.PRIMARY).isdisjoint(records.PILOTS)
    assert records.classify([1, 0]) == "有成有败"
    assert records.classify([0, 0]) == "全部失败"
    assert records.classify([1, 1]) == "全部成功"
    assert "五条全错" in records.candidate_shift(1, 0, 1, 0)
    assert "前后均有" in records.candidate_shift(1, 0, 1, 1)
    with pytest.raises(ValueError):
        records.candidate_shift(0, 1, 0, 0)
    with pytest.raises(ValueError):
        records.unique(["1", "1"], str)
    assert records.spreadsheet("=SUM(1)") == "'=SUM(1)"
