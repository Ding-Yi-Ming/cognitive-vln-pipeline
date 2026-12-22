import json

import pytest

from cognitive_vln.map_policy.series import (
    EPISODES,
    compare,
    decision,
    module_retention,
)


@pytest.mark.parametrize(
    "net,expected",
    [(-1, "review"), (0, "review"), (1, "review"), (18, "review"), (19, "promote")],
)
def test_module_retention(net, expected):
    assert module_retention(net) == expected


@pytest.mark.parametrize("net", [True, 0.01, EPISODES + 1, -EPISODES - 1])
def test_module_retention_requires_success_counts(net):
    with pytest.raises(ValueError):
        module_retention(net)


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
        ([697] * 7, "pause_low_gain"),
        ([697, 696, 695, 694, 693, 692], "continue"),
        ([697, 696, 695, 694, 693, 692, 691], "pause_low_gain"),
        ([697, 700, 710, 720, 730, 950, 913], "pause_low_gain"),
        ([697, 700, 710, 720, 730, 700, 914], "continue"),
        ([697, 700, 710, 720, 730, 800, 920, 960], "pause_low_gain"),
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
        (root / "validation-subset.json").write_text(
            json.dumps({"building": list(range(106))})
        )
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
    assert report["first_gain_check_round"] == 6
    assert report["decision"] == "continue"
    dirs.append(run("g", 700))
    report = compare(dirs)
    assert report["decision"] == "pause_low_gain" and report["best"] == "b"
    with pytest.raises(ValueError, match="continued after termination"):
        compare([*dirs, run("h", 900)])
    with pytest.raises(ValueError, match="duplicate"):
        compare(dirs[:1] * 2)
    (dirs[1] / "validation-subset.json").write_text(
        json.dumps({"other": list(range(106))})
    )
    with pytest.raises(ValueError, match="selection subset"):
        compare(dirs[:2])
