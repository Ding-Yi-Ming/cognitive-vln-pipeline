"""Causal navigation, physical progress and R2R-only iteration."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_full_segment_matches_live_compaction_and_trains_both_gates():
    from keypoint_policy import Encoded, RollingNavigation

    torch.manual_seed(173)
    nav = RollingNavigation(dict(hidden_dim=16, action_dim=8, attention_heads=2, dropout=0.), 6)
    m = SimpleNamespace(local=torch.randn(7, 16), rows=torch.tensor([0, 2, 5, 6]),
                        xyz=torch.randn(7, 3))
    encoded = Encoded(m, nav.key(m.local[m.rows]))
    z = torch.randn(5, 16, requires_grad=True)
    ids = torch.tensor([0, 0, 1, 1, 1])
    words = torch.randn(2, 4, 16)
    current = torch.tensor([0, 2, 6, 5, 0])

    def predict(rows, episode, memory=None):
        n = len(rows)
        u = current[rows]
        pos = m.xyz[u]
        tokens = words[ids[rows]]
        x = dict(words=words[ids[rows].unique()], episode=torch.tensor(episode),
                 edges=torch.tensor([0, 2, 0, 1, 4])[rows], position=pos,
                 rotation=torch.eye(3).repeat(n, 1, 1), visits=torch.ones(n, 4),
                 accessible=torch.ones(n, 4, dtype=torch.bool),
                 geodesic=(pos[:, None] - m.xyz[m.rows]).norm(dim=-1),
                 departure=torch.zeros(n, 4, dtype=torch.long),
                 predecessor=torch.zeros(n, 4, dtype=torch.long))
        return nav(encoded, x, (None, tokens, torch.ones(n, 4, dtype=torch.bool)),
                   z[rows], u, None, memory)

    full = predict(list(range(5)), ids.tolist())
    first = predict([0, 2], [0, 1])
    second = predict([1, 3], [0, 1], first.memory)
    last = predict([4], [0], second.memory.select([1]))
    for rows, y in (([0, 2], first), ([1, 3], second), ([4], last)):
        for name in ("points", "goal", "length", "stop"):
            torch.testing.assert_close(getattr(full, name)[rows], getattr(y, name))
    scores = full.scores(torch.arange(5), torch.zeros(5, dtype=torch.long))
    torch.testing.assert_close(scores, full.points)
    (-scores[-1, 1] - full.goal[-1, 1]).backward()
    assert (nav.update_plan.context.weight.grad.norm(dim=1) > 0).all()
    assert (nav.update_plan.evidence.grad.norm(dim=1) > 0).all()
    assert (z.grad[:2] == 0).all() and (z.grad[2:].norm(dim=1) > 0).all()


def test_consumed_or_unreachable_prior_and_no_moves():
    from keypoint_policy import PlanMemory, PlanUpdate

    layer = PlanUpdate(4)
    logits = torch.tensor([[-torch.inf, 1., 2.], [-torch.inf] * 3, [-torch.inf, 0., 0.]])
    previous = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., .2, 0.]])
    memory = PlanMemory(previous, previous)
    scores = layer.moves(logits, previous, torch.arange(3), torch.zeros(3, 2), memory)
    torch.testing.assert_close(scores[0], logits[0].log_softmax(0))
    assert scores[1].isneginf().all()
    torch.testing.assert_close(scores[2].exp(), torch.tensor([0., .55, .45]))


def test_distance_only_ranks_legal_prefix_and_yields_to_success():
    from keypoint_supervision import progress_loss

    logits = torch.zeros(5, 4, requires_grad=True)
    meters = torch.tensor([[1., 3., 6., 8.]]).repeat(5, 1)
    legal = torch.tensor([[0, 1, 2, -1]]).repeat(5, 1)
    legal[-1, 1:] = -1
    values = progress_loss(logits.log_softmax(1), meters, legal, torch.tensor([2, -1, 1, 0, 2]))
    assert values[-2:].tolist() == [0., 0.]
    values.sum().backward()
    grad = logits.grad
    assert grad[0, 0] > 0 > grad[0, 2]
    assert grad[1, 0] < 0 < grad[1, 2]
    assert grad[2, 0] > 0 > grad[2, 2]
    assert grad[:, 3].abs().max() < 1e-7
    assert not grad[3:].any()


def test_preference_success_before_decision_count():
    from keypoint_feedback import compare_moves

    won, lost = dict(success=True, moves=5), dict(success=False, moves=2)
    assert compare_moves(won, lost) == "near"
    assert compare_moves(lost, won) == "far"
    assert compare_moves(lost, dict(success=False, moves=3)) is None
    assert compare_moves(won, dict(success=True, moves=4)) == "far"
    assert compare_moves(won, won) is None


def test_fast_pass_rejects_mixed_training_and_keeps_full_r2r():
    from train_k4 import r2r_manifest, r2r_pass
    from rxr_scratch_batches import Pool

    info = r2r_manifest(dict(train=["a"], unseen=["b"], diagnostic={"r2r": [], "rxr": []},
                             languages={"r2r-en": {}, "en-US": {}}))
    assert set(info["diagnostic"]) == {"r2r"} and set(info["languages"]) == {"r2r-en"}
    pool = Pool({str(i): SimpleNamespace(scene="a") for i in range(8)},
                {str(i): None for i in range(8)},
                {j: [str(2*j), str(2*j+1)] for j in range(4)}, {})
    [(src, (ids, groups))] = r2r_pass({"r2r": pool}, 173)
    assert src == "r2r" and set(ids) == set(pool.demos)
    assert {i for g in groups for i in g} == set(pool.texts)
    with pytest.raises(ValueError, match="R2R-only"):
        r2r_pass({"r2r": pool, "rxr": pool}, 173)
    pool.texts["rxr/xyz"] = None
    with pytest.raises(ValueError, match="R2R-only"):
        r2r_pass({"r2r": pool}, 173)


def test_r2r_epoch_has_no_rxr_dependency(tmp_path, monkeypatch):
    import train_k4

    def probes(c, net, maps, pools, output):
        output.mkdir()
        metrics = {str(i): {"success": i < 512} for i in range(1024)}
        (output / "metrics.json").write_text(json.dumps({"r2r": metrics}))
        return {"r2r": {"n": 1024, "success": .5}}

    def forbidden(*args):
        pytest.fail("R2R iteration unexpectedly invoked RxR validation")

    monkeypatch.setattr(train_k4, "probes", probes)
    monkeypatch.setattr(train_k4, "plan_statistics", lambda *args: {"episodes": 1839})
    monkeypatch.setattr(train_k4.c8_rxr_validation, "validate", forbidden)
    r2r = dict(split="val_unseen", episodes=1839, counts=dict(success=736),
               success=736/1839, spl=.31, ndtw=.5)
    ev = SimpleNamespace(run=lambda *args: r2r)
    seen = SimpleNamespace(run=lambda *args: dict(split="val_seen", episodes=778, counts={}))
    model = SimpleNamespace(eval=lambda: None)
    dest = tmp_path / "r2r-01"
    dest.mkdir()
    (dest / "fit.json").write_text("{}")
    rows = []
    train_k4.evaluate_epoch(tmp_path, {}, model, model, ev, seen, {"r2r": None}, rows, dest.name)
    assert "rxr" not in rows[0] and set(rows[0]["train_probe"]) == {"r2r"}
    assert train_k4.select_r2r(rows)["best_r2r"]["r2r"] == r2r
