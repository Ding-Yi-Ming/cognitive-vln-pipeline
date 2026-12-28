"""English-only sequential training and the two disjoint score tables."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import rxr_fit_pool
    import rxr_scratch_batches

    return rxr_fit_pool, rxr_scratch_batches


def test_alignment_checks_groups_before_transfers_and_keeps_labels(modules, monkeypatch):
    _, batches = modules
    for groups in ([["a", "b"]], [["a", "b"], ["c"]], [[], ["a", "b"]]):
        with pytest.raises(ValueError, match="Missing positive or negative"):
            batches.text_alignment(None, None, groups, "cpu")
    tokens = {k: torch.randn(n, 4, requires_grad=True) for n, k in enumerate("abcd", 1)}

    def language(values, mask):
        assert mask.sum(1).tolist() == [1, 2, 3, 4]
        return None, (values * mask.unsqueeze(-1)).sum(1)

    from contextlib import nullcontext
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    net = SimpleNamespace(reader=SimpleNamespace(language=language))
    actual = batches.text_alignment(net, SimpleNamespace(texts=tokens),
                                    [["a", "b"], [], ["c", "d"]], "cpu")
    expected = batches.contrastive(torch.stack([x.sum(0) for x in tokens.values()]),
                                   torch.tensor([0, 0, 2, 2]))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, tuple(tokens.values())),
                               torch.autograd.grad(expected, tuple(tokens.values())))


def test_english_only(modules):
    pool, _ = modules
    raw = [
        {
            "info": {"role": "guide"},
            "episode_id": i,
            "trajectory_id": 20,
            "scene_id": "p/home.glb",
            "instruction": {"instruction_text": "text", "language": lang},
        }
        for i, lang in enumerate(("en-US", "hi-IN", "en-IN", "te-IN"))
    ]
    assert set(pool.english_guides(raw)) == {"rxr/0", "rxr/2"}
    with pytest.raises(ValueError):
        pool.english_guides([*raw, raw[0]])


def test_full_source_pure_pass(modules):
    _, b = modules
    for prefix in ("rxr/", ""):
        routes = {
            (scene, i): [f"{prefix}{scene}-{i}-{j}" for j in range(3)]
            for scene in ("a", "b")
            for i in range(12)
        }
        demos = {
            i: SimpleNamespace(scene=s)
            for (s, r), ids in routes.items()
            for i in ids
            if r % 4
        }
        pool = b.Pool(demos, {}, routes, {})
        plan = b.schedule(pool, 173)
        assert plan == b.schedule(pool, 173)
        assert plan != b.schedule(pool, 174)
        assert Counter(i for ids, _ in plan for i in ids) == Counter(demos.keys())
        assert Counter(tuple(g) for _, groups in plan for g in groups) == Counter(
            map(tuple, routes.values())
        )
        assert all(
            len({demos[i].scene for i in ids}) == 1 and len(groups) >= 2
            for ids, groups in plan
        )


def test_alignment_excludes_self_and_needs_positives(modules):
    _, b = modules
    z = torch.tensor(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True
    )
    labels = torch.tensor([1, 1, 2, 2])
    loss = b.contrastive(z, labels)
    assert loss < b.contrastive(z, torch.tensor([1, 2, 1, 2]))
    loss.backward()
    assert z.grad.isfinite().all()
    for bad in (torch.tensor([1, 2, 2, 2]), torch.ones_like(labels)):
        with pytest.raises(ValueError):
            b.contrastive(z, bad)


def test_keep_sequences_intact(modules):
    _, b = modules
    segments = [SimpleNamespace(samples=range(i)) for i in (90, 110, 100, 60, 73, 102)]
    parts = list(b.chunks(segments))
    assert [x for group in parts for x in group] == segments
    assert all(sum(len(x.samples) for x in group) <= b.MAX_STATES for group in parts)


def row(phase, epoch, rxr=1150, r2r=500):
    return {
        "phase": phase,
        "tag": f"{phase}-{epoch:02d}",
        "rxr": {
            "n": 3669,
            "counts": {"success": rxr},
            "sr": rxr / 3669,
            "spl": 0.26,
            "ndtw": 0.47,
        },
        "r2r": {
            "split": "val_unseen",
            "episodes": 1839,
            "counts": {"success": r2r},
            "success": r2r / 1839,
            "spl": 0.25,
            "ndtw": 0.45,
        },
    }


def test_selection_transfers_best_not_last(modules):
    pool, _ = modules
    rows = [
        row("rxr", 1, 1800, 500),
        row("rxr", 2, 1500, 650),
        row("r2r", 1, 1610, 980),
        row("r2r", 2, 1700, 970),
    ]
    result = pool.select(rows)
    assert result["rxr_boundary"] == rows[0]
    assert result["rxr_last"] == rows[1]
    assert result["r2r_peak"] == result["best_r2r"] == rows[2]
    assert result["final"] == rows[3]
    assert result["rxr_change_during_r2r"] == pytest.approx(-100 / 3669)
    assert result["rxr_change_at_r2r_peak"] == pytest.approx(-190 / 3669)
    rows[1]["rxr"]["n"] = 100
    with pytest.raises(ValueError):
        pool.select(rows)


def test_rxr_plateau_restart_on_own_validation_only(modules):
    pool, _ = modules
    src = "rxr"
    rows = [row(src, i, r2r=500 + i) for i in range(1, 8)]
    assert not pool.phase_status(rows, src)["stop"]
    rows.append(row(src, 8))
    assert pool.phase_status(rows, src)["stop"]
    rows[-1][src]["spl"] += 0.001
    assert pool.phase_status(rows, src)["best"] == f"{src}-08"
    assert not pool.phase_status(rows, src)["stop"]
    for i in range(9, 13):
        rows.append(row(src, i))
        assert not pool.phase_status(rows, src)["stop"]
    rows.append(row(src, 13))
    assert pool.phase_status(rows, src)["stop"]
    rows[-1][src]["spl"] = rows[7][src]["spl"]
    rows[-1][src]["ndtw"] += 0.001
    assert pool.phase_status(rows, src)["stale"] == 0


@pytest.mark.parametrize("phase", ["r2r", "joint"])
def test_small_record_resets_five_consecutive_full_validations(modules, phase):
    pool, _ = modules
    rows = [row(phase, i, r2r=k, rxr=1000 + 100*i)
            for i, k in enumerate((991, 978, 1000), 1)]
    for n in (0, 1, 2):
        assert not pool.phase_status(rows[:n], phase)["stop"]
    status = pool.phase_status(rows, phase)
    assert not status["stop"] and status["best"] == phase + "-03"
    assert status["stale"] == 0
    for i in range(4, 8):
        rows.append(row(phase, i, r2r=998))
        assert not pool.phase_status(rows, phase)["stop"]
    assert pool.phase_status(rows, phase)["warning"]
    rows.append(row(phase, 8, r2r=1000))
    assert pool.phase_status(rows, phase)["stop"]
    rows[-1] = row(phase, 8, r2r=1001)
    assert not pool.phase_status(rows, phase)["stop"]
    rows[-1]["r2r"]["episodes"] = 1838
    with pytest.raises(ValueError, match="full val_unseen"):
        pool.phase_status(rows, phase)


@pytest.mark.parametrize("phase", ["r2r", "joint"])
def test_growth_compares_running_bests_and_preserves_rank_ties(modules, phase):
    pool, _ = modules
    rows = [row(phase, i, r2r=k) for i, k in enumerate((998, 1075, 1060, 1050, 1075), 1)]
    assert all(not pool.phase_status(rows[:n], phase)["stop"] for n in (2, 3, 4))
    rows[-1]["r2r"]["spl"] += .01
    status = pool.phase_status(rows, phase)
    assert not status["stop"] and status["best"] == phase + "-05"
    assert status["stale"] == 0
    rows[-1] = row(phase, 5, r2r=1085)
    assert not pool.phase_status(rows, phase)["stop"]


def test_continues_beyond_decay_window_and_resets_at_switch(modules):
    pool, _ = modules
    rows = [row("rxr", i, rxr=1000 + i) for i in range(1, 30)]
    assert not pool.phase_status(rows, "rxr")["stop"]
    rows.extend(row("rxr", i) for i in range(30, 35))
    # These rows improve once more (1150 > 1029) so only four stale epochs.
    assert not pool.phase_status(rows, "rxr")["stop"]
    rows.append(row("rxr", 35))
    assert pool.phase_status(rows, "rxr")["stop"]
    assert pool.phase_status(rows, "r2r")["epochs"] == 0
    rows.append(row("r2r", 1))
    assert pool.phase_status(rows, "r2r")["stale"] == 0
    with pytest.raises(ValueError):
        pool.phase_status(rows + [row("r2r", 3)], "r2r")
