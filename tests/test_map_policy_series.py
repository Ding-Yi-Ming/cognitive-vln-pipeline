import json

import pytest

from cognitive_vln.map_policy.series import EPISODES, compare, decision


@pytest.mark.parametrize(
    "counts,expected",
    [
        ([700], "continue"),
        ([700, 680], "continue"),
        ([700, 755, 957], "continue"),
        ([700, 829, 958], "continue"),
        ([700, 737, 774], "pause_low_gain"),
        ([700, 900, 883], "pause_low_gain"),
        ([700, 680, 884], "continue"),
        ([700, 850, 900, 990], "pause_low_gain"),
        ([1471], "continue"),
        ([1460, 1465, 1472], "target_reached"),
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
    report = compare(dirs)
    assert report["decision"] == "pause_low_gain" and report["best"] == "b"
    with pytest.raises(ValueError, match="duplicate"):
        compare(dirs[:1] * 2)
    (dirs[1] / "validation-subset.json").write_text(
        json.dumps({"other": list(range(106))})
    )
    with pytest.raises(ValueError, match="selection subset"):
        compare(dirs[:2])
