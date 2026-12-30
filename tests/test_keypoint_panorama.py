from types import SimpleNamespace

import pytest
import torch

from keypoint_panorama_pool import replay
from keypoint_panorama_training import chunks, draw, mix_gradients, retention, MAX_RATIO


def test_microbatches_retain_every_task_and_are_weighted_by_size():
    for n in range(1, 33):
        parts = list(chunks(list(range(n))))
        assert [j for part in parts for j in part] == list(range(n))
        assert max(map(len, parts)) <= 16 and min(map(len, parts)) >= 1
        assert sum(sum(g)/len(g)*(len(g)/n) for g in parts) == pytest.approx((n-1)/2)


def test_cycle_visits_every_instruction_and_balances_same_route_wordings():
    rows = [dict(node=1, labels=[i], id=(i, j)) for i in range(11) for j in range(i + 1)]
    draws = [draw(rows, i, 4, "scene") for i in range(1, 9)]
    assert draws[0] == draw(rows, 1, 4, "scene")
    for cycle in (draws[:4], draws[4:]):
        assert sorted(r["id"] for batch in cycle for r in batch) == sorted(r["id"] for r in rows)
        assert max(map(len, cycle)) - min(map(len, cycle)) <= 1
        for i in range(11):
            counts = [sum(r["labels"] == [i] for r in batch) for batch in cycle]
            assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize("signal", [(0., 0.), (-100., -200.), (100., -200.), (.5, .5)])
def test_extra_gradient_cannot_reverse_or_replace_primary_gradient(signal):
    p, unused = (torch.nn.Parameter(torch.ones(2)) for _ in range(2))
    old = torch.tensor([1., 2.])
    p.grad = old.clone()
    extra = torch.tensor(signal)
    proof = mix_gradients([p, unused], [extra.clone(), torch.ones(2)], .2, True)
    assert proof["ratio"] <= MAX_RATIO + 1.e-5
    assert (p.grad-old).norm() <= old.norm() * (MAX_RATIO + 1.e-5)
    assert torch.dot(p.grad, old) > 0 and unused.grad is None
    if extra.norm() < 1:
        torch.testing.assert_close(p.grad, old+.2*extra)
    p.grad.zero_()
    mix_gradients([p], [torch.ones(2)], .2, False)
    assert not p.grad.count_nonzero()


def test_replay_converts_columns_before_executing_actions_and_validates_stop():
    index = SimpleNamespace(rows=[9, 12, 18], column={9: 0, 12: 1, 18: 2},
                            path=lambda u, v: {(9, 12): [12], (12, 18): [18]}[u, v])
    sample = dict(node=9, labels=[1, 2], choices=[[1], [2]], sites=[2])
    assert replay(index, sample) == [9, 12, 18]
    for change in [dict(sites=[0, 2]), dict(sites=[1]), dict(choices=[[2], [2]])]:
        with pytest.raises(ValueError):
            replay(index, dict(sample, **change))


def test_before_expansion_retention_distinguishes_lost_coverage_and_lost_ranking():
    baseline = dict.fromkeys(range(1839), "success")
    baseline[10] = "misrank"
    after = dict(baseline)
    after.update({10: "success", 11: "misrank", 12: "no_hit"})
    summary = retention(baseline, after)
    assert summary["kept"] == 1836 and summary["gained"] == 1
    assert summary["lost_to_coverage"] == summary["lost_to_ranking"] == 1
    del after[17]
    with pytest.raises(ValueError, match="Incomplete"):
        retention(baseline, after)


def test_expansion_resumes_the_last_epoch_and_preserves_both_pre_expansion_files(tmp_path, monkeypatch):
    import train_route_world as w
    work = w.update_dir(tmp_path, 10)
    (work / "B").mkdir(parents=True)
    folder = tmp_path / "B/joint"
    folder.mkdir(parents=True)
    (work / "revision.txt").write_text("new")
    for path in (tmp_path, tmp_path / "B"):
        w.t.write(path / "config.json", dict(mode=w.ORDERED))
    w.t.write(work / "config.json", dict(mode=w.ORDERED, panorama=dict(period=4),
                                          ordered_read=w.ARRIVAL_READ, branch_loss="same"))
    w.t.write(folder / "best.json", dict(tag="joint-07"))
    (folder / "best.pt").write_text("winner")
    (folder / "latest.pt").write_text("latest")
    rows = [dict(r2r=dict(counts=dict(success=n)), training=dict(revision="old")) for n in (1217, 1200)]
    w.t.write(tmp_path / "analysis-10.json", {"B": rows[-1]["r2r"]})
    arm = SimpleNamespace(folder=folder, rows=rows, opt=SimpleNamespace(param_groups=[]))
    ctx = SimpleNamespace()
    monkeypatch.setattr(w, "check_boundary", lambda *_: None)
    options = []
    monkeypatch.setattr(w.j, "restore_joint", lambda *a, **kw: options.append(kw) or {})
    w.resume_update(tmp_path, work, 10, ctx, arm)
    assert options == [dict(updated_objective=True)]
    assert ctx.panorama_anchor == "joint-07" and ctx.control == 1217
    assert ctx.panorama_after == 10 and ctx.objective_after == 10
    for name in ("best.pt", "latest.pt"):
        assert (work / ("before-" + name)).samefile(folder / name)
    assert w.t.read(tmp_path / "B/config.json")["panorama_after"] == 10
