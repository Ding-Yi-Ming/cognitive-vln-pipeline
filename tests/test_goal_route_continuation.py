"""A validation dip must never select an old optimizer for the next round."""

from types import SimpleNamespace

import continue_goal_route as loop
import pytest
from goal_route_review import compare


def item(epoch, hits, official):
    return dict(
        epoch=epoch,
        rank=[official, 0.55, 0.65],
        best=[15, 0.55, 0.65],
        validation=dict(r2r=dict(precision=dict(hits=hits))),
    )


def test_three_dips_resume_latest_and_keep_both_records(tmp_path, monkeypatch):
    base = tmp_path / "sites09"
    base.mkdir()
    (base / "latest.pt").write_text("9")
    (base / "best.pt").write_text("8")
    root = tmp_path / "series"
    root.mkdir()
    status = loop.promote(root, base, item(9, 8, 14))
    args = SimpleNamespace(
        out=root,
        session="mock",
        demos=tmp_path,
        inputs=tmp_path,
        parent=tmp_path,
        distances=tmp_path,
        fit_args=[],
        rooms=tmp_path,
        cohort=tmp_path,
    )
    monkeypatch.setattr(loop, "wake_on_epoch", lambda *args: None)
    monkeypatch.setattr(loop, "snapshot", lambda *args: None)
    monkeypatch.setattr(loop, "training_rollouts", lambda *args: dict())
    monkeypatch.setattr(loop, "review", lambda prev, r, n, *args: item(n, 19 - n, 23 - n))
    monkeypatch.setattr(loop, "training_outputs", lambda *args: None)
    history = []

    def mock_stage(run, name, script, *args):
        if name == "collect":
            (run / "decisions").mkdir()
            assert (run / "latest.pt").samefile(args[2])
            history.append(int(args[2].read_text()))
        if name == "fit":
            epoch = args[args.index("--epochs") + 1]
            assert epoch == history[-1] + 1
            loop.replace(run / "latest.pt", epoch)

    monkeypatch.setattr(loop, "stage", mock_stage)
    prev = base
    for n in range(10, 14):
        prev, status = loop.run_epoch(args, prev, n, status)
        assert loop.read(prev / "done.exit") == 0
    assert history == [9, 10, 11, 12]
    assert loop.read(root / "latest.pt") == 13
    assert loop.read(root / "best-precision.pt") == 10
    assert loop.read(root / "best-official.pt") == 8
    assert loop.read(base / "latest.pt") == 9
    assert not (root / "focus10" / "latest.pt").exists()
    assert loop.read(root / "focus12" / "latest.pt") == 12
    (root / "user-paused.json").touch()
    with pytest.raises(SystemExit) as paused:
        loop.exit_if_paused(root)
    assert paused.value.code == 75


def test_paired_report_counts_strict_and_official_separately():
    def rows(distances):
        return {
            k: dict(ne=v, ok=v is not None and v < 3, passed=False) for k, v in enumerate(distances)
        }

    score = compare(rows([1.0, 0.5, 0.1, 2.0]), rows([0.7, 0.75, 0.1, None]))
    assert score["precision"] == dict(hits=2, gained=1, lost=1, kept=1, both_missed=1)
    assert score["official"] == dict(hits=3, gained=0, lost=1, kept=3, both_missed=0)
    with pytest.raises(ValueError, match="rosters"):
        compare(rows([0.5, 0.2]), rows([0.5]))
