import keypoint_candidate_errors as errors
import keypoint_case_history as records
import pytest


def test_measures_turnover_even_with_zero_net_change():
    rows = {
        "1": {"scene": "a", "length": 15, "attached": False},
        "2": {"scene": "b", "length": 9, "attached": False},
    }
    for r in rows.values():
        r.update(hits=1, status="有成有败", core="有成有败")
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
    assert len(set(records.PRIMARY)) == len(records.PRIMARY) == 8
    assert "23.G11" not in records.PRIMARY
    assert records.classify([1, 0]) == "有成有败"
    assert records.classify([0, 0]) == "全部失败"
    assert records.classify([1, 1]) == "全部成功"
    with pytest.raises(ValueError):
        records.unique(["1", "1"], str)
    assert records.spreadsheet("=SUM(1)") == "'=SUM(1)"


def test_failure_modes_do_not_credit_passing_the_goal_as_success():
    options = [
        {"entered": False, "visited": False, "waypoint": False, "success": False}
        for _ in range(5)
    ]
    assert errors.classify(options, 0) == "never_near"
    options[2]["entered"] = True
    assert errors.classify(options, 0) == "passed_edge"
    options[2]["visited"] = True
    assert errors.classify(options, 0) == "passed_node"
    options[2]["waypoint"] = True
    assert errors.classify(options, 0) == "missed_waypoint"
    options[4]["success"] = True
    assert errors.classify(options, 0) == "wrong_pick"
    assert errors.classify(options, 4) == "success"
    assert errors.inspect({"nodes": [], "success": False}, None, {}, None, None) == {
        "outcome": "no_start",
        "options": [],
    }


def test_pairwise_failure_diagnosis_uses_winner_paths():
    def decision(nodes, hit):
        return {"nodes": list(nodes), "success": hit}

    right = decision("abc", True)
    assert "提前" in records.trajectory_change(right, decision("ab", False))
    assert "继续" in records.trajectory_change(decision("abcd", False), right)
    assert "分岔" in records.trajectory_change(right, decision("abd", False))
    assert "第一条" in records.trajectory_change(right, decision("adc", False))
    with pytest.raises(ValueError):
        records.trajectory_change(right, decision("xbc", False))


def test_frozen_generator_and_single_route_flips_are_not_double_counted():
    row = {"attached": True, "status": "有成有败", "core": "有成有败"}
    votes = dict.fromkeys(records.PRIMARY, 1)
    votes["27-small"] = 0
    assert records.turnover_reason(row, votes) == "选路翻转，单路线训练一致"
    votes["28-supervised"] = 0
    assert records.turnover_reason(row, votes) == "选路与单路线训练均翻转"
    votes["27-small"] = 1
    assert records.turnover_reason(row, votes) == "单路线训练翻转，选路一致"
    row.update(
        status="全部失败",
        candidate_hits=0,
        joint_any=0,
        entered=0,
        candidate_passed=False,
        joint_entered=0,
    )
    assert "没进入" in records.turnover_reason(row, votes)
    row.update(joint_entered=1)
    assert "未选路线" in records.turnover_reason(row, votes)
    row.update(candidate_hits=1)
    assert "未选中" in records.turnover_reason(row, votes)


def test_full_replay_can_reveal_a_missed_candidate(monkeypatch, tmp_path):
    table = {
        "i": {
            "scene": "s",
            "attached": 1,
            "status": "全部失败",
            "candidate_hits": 0,
            "candidate_passed": 0,
            "entered": 0,
        }
    }
    history = {"32": {"i": 0}, "35": {"i": 0}}

    def replay(path):
        wins = [False, path.name.startswith("35-"), False, False, False]
        return [
            {
                "id": "i",
                "scene": "s",
                "chosen": 0,
                "options": [{"success": w, "entered": w} for w in wins],
            }
        ]

    monkeypatch.setattr(records, "rows", replay)
    records.summarize_replays(table, history, tmp_path, "X")
    assert table["i"]["joint_hits"] == 0 and table["i"]["full_hits"] == 1
    assert "未选中" in table["i"]["evidence"]
    history["35"]["i"] = 1
    with pytest.raises(ValueError, match="winner for 35"):
        records.summarize_replays(table, history, tmp_path, "X")


def test_rivals_need_the_same_heading_and_disjoint_goal_balls():
    import keypoint_best_diagnosis as diagnostic

    eps = {
        str(k): {
            "trajectory_id": k,
            "scene_id": "a",
            "start_position": [0] * 3,
            "start_rotation": [rot],
            "goals": [{"position": [x, 0, 0]}],
        }
        for k, (x, rot) in enumerate([(0, 1), (6, 1), (4, 1), (9, 2)])
    }
    rivals = diagnostic.distinct_goals(eps)
    assert set(rivals["0"]) == {1}
    assert not rivals["3"]
    assert not rivals["2"]


def test_same_route_contrast_gives_a_single_vote_per_route():
    import keypoint_best_diagnosis as diagnostic

    table = {
        k: {
            "hits": hits,
            "words": words,
            "turns": 0,
            "goal_mentions": 1,
            "all_mentions": 2,
        }
        for k, (hits, words) in enumerate(
            [(0, 4), (0, 10), (8, 6), (0, 8), (1, 12), (1, 17)]
        )
    }
    result = diagnostic.paired_words(table, [(0, 1, 2), (3, 4, 5)], 8)
    assert result["counts"]["routes"] == 1
    assert result["means_won_lost"]["words"] == [6, 7]
