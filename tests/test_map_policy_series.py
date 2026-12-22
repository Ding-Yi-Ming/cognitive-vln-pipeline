import json

import pytest

from cognitive_vln.map_policy.series import (
    EPISODES,
    compare,
    decision,
    validation_rank,
)


@pytest.mark.parametrize(
    "counts,expected",
    [
        ([700], "continue"),
        ([700, 680], "continue"),
        ([700, 755, 957], "continue"),
        ([700, 829, 958], "continue"),
        ([700, 737, 774], "continue"),
        ([700, 900, 883], "continue"),
        ([700, 680, 884], "continue"),
        ([700, 850, 900, 990], "continue"),
        ([697] * 6, "continue"),
        ([697] * 7, "continue"),
        ([697, 696, 695, 694, 693, 692], "continue"),
        ([697, 696, 695, 694, 693, 692, 691], "continue"),
        ([697, 700, 710, 720, 730, 950, 913], "continue"),
        ([697, 700, 710, 720, 730, 700, 914], "continue"),
        ([697, 700, 710, 720, 730, 800, 920, 960], "continue"),
        ([697, 1472, 710, 720, 730], "continue"),
        ([697, 1472, 710, 720, 730, 735], "target_reached"),
        ([697, 700, 710, 720, 730, 1471], "continue"),
        ([697, 700, 710, 720, 730, 1472], "target_reached"),
        ([697, 700, 710, 720, 1460, 1465, 1472], "target_reached"),
    ],
)
def test_research_decision(counts, expected):
    assert decision(counts) == expected


def test_research_compares_only_main_full_results(tmp_path):
    def run(name, n):
        root = tmp_path / name
        (root / "data").mkdir(parents=True)
        (root / "revision.txt").write_text(name)
        entries = {str(i): {"scene": "building", "start": i} for i in range(EPISODES)}
        (root / "data/val_unseen-episodes.json").write_text(json.dumps(entries))
        result = {
            "epoch": 2,
            "rollout": {
                "episodes": EPISODES,
                "split": "val_unseen",
                "max_moves": 117,
                "counts": {"success": n},
                "success": n / EPISODES,
                "spl": 0.35,
                "ndtw": 0.5,
            },
        }
        reports = {
            "best_rollout": result,
            "best_supervised": {"rollout": {"success": 0.99}},
        }
        (root / "report.json").write_text(json.dumps({"checkpoints": reports}))
        return root

    dirs = [run("a", 670), run("b", 710), run("c", 700)]
    assert compare(dirs)["decision"] == "continue"
    dirs.extend(run(name, 700) for name in "def")
    report = compare(dirs)
    assert report["completed_rounds"] == report["minimum_rounds"] == 5
    assert report["decision"] == "continue"
    dirs.append(run("g", 700))
    report = compare(dirs)
    assert report["decision"] == "continue" and report["best"] == "b"
    assert compare([*dirs, run("h", 1472)])["decision"] == "target_reached"
    with pytest.raises(ValueError, match="continued after termination"):
        compare([*dirs, tmp_path / "h", run("i", 1510)])
    with pytest.raises(ValueError, match="duplicate"):
        compare(dirs[:1] * 2)
    roster = dirs[1] / "data/val_unseen-episodes.json"
    entries = json.loads(roster.read_text())
    entries["0"]["start"] = 123
    roster.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Different starts"):
        compare(dirs[:2])
    entries.pop("0")
    roster.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Incomplete"):
        compare(dirs[:2])


def test_selection_refuses_subset_missing_metrics_and_wrong_split():
    r = {
        "split": "val_unseen",
        "episodes": EPISODES,
        "counts": {"success": 1075},
        "success": 1075 / EPISODES,
        "spl": 0.55,
        "ndtw": 0.69,
    }
    assert validation_rank(r) > validation_rank(dict(r, spl=0.54, ndtw=0.9))
    assert validation_rank(r) > validation_rank(dict(r, ndtw=0.68))
    for invalid in [
        None,
        dict(r, episodes=106),
        dict(r, split="val_seen"),
        dict(r, success=1.0),
        dict(r, ndtw=float("nan")),
    ]:
        with pytest.raises(ValueError):
            validation_rank(invalid)
