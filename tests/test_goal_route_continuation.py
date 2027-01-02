"""A validation dip must never select an old optimizer for the next round."""

from types import SimpleNamespace

import continue_goal_route as loop
import pytest
from goal_route_review import compare, proof_checks


def item(epoch, hits, official):
    return dict(
        epoch=epoch,
        rank=[official, 0.55, 0.65],
        best=[15, 0.55, 0.65],
        validation=dict(r2r=dict(precision=dict(hits=hits))),
    )


@pytest.mark.parametrize("supervised", [False, True])
def test_three_dips_resume_latest_and_keep_both_records(tmp_path, monkeypatch, supervised):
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
        supervised_only=supervised,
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
            assert not supervised
            (run / "decisions").mkdir()
            loop.replace(run / "decisions/policy.json", {"selection_m": 3.0})
            assert (run / "latest.pt").samefile(args[2])
            history.append(int(args[2].read_text()))
        if name == "fit":
            assert ("--supervised-only" in args) == supervised
            assert ("--decisions" in args) != supervised
            if supervised:
                assert not (run / "decisions").exists()
                assert "--departure-grpo" not in args
                history.append(int((run / "latest.pt").read_text()))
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


def test_teacher_only_audit_rejects_broad_goals_and_policy_updates(tmp_path):
    (tmp_path / "labels").mkdir()
    loop.replace(tmp_path / "labels/a.json", {"1": dict(stops=[8], context_stops=[8, 10])})
    b = dict(
        ids=["1"],
        teacher=dict(sites=[[0]], graph_rows=[8, 10]),
        progress=dict(row=[0]),
        precise_choices=dict(chosen=[1], hit=[False], loss=[0.4]),
    )
    checks = [dict(scene="a", delta=dict(map=0.1), batches=[b])]
    audited = proof_checks(checks, tmp_path, supervised_only=True)
    assert audited["supervised_rejected_inside_3m"] == 1
    b["teacher"]["sites"] = [[0, 1]]
    with pytest.raises(ValueError, match="label mismatch"):
        proof_checks(checks, tmp_path, supervised_only=True)
    b["actions"] = []
    with pytest.raises(ValueError, match="policy update"):
        proof_checks(checks, tmp_path, supervised_only=True)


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
