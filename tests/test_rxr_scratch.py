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


def test_selection_is_paired_and_not_pooled(modules):
    pool, _ = modules

    def row(phase, k, sr):
        return {
            "phase": phase,
            "rxr": {"n": 3669, "sr": sr},
            "r2r": {
                "split": "val_unseen",
                "episodes": 1839,
                "counts": {"success": k},
                "success": k / 1839,
                "spl": 0.25,
                "ndtw": 0.45,
            },
        }

    rows = [row("rxr", 500, 0.6), row("r2r", 980, 0.3), row("r2r", 970, 0.4)]
    outcome = pool.select(rows)
    assert outcome["best_r2r"] == rows[1]
    assert outcome["final"] == rows[2]
    assert outcome["rxr_change_during_r2r"] == pytest.approx(-0.2)
    rows[1]["rxr"]["n"] = 100
    with pytest.raises(ValueError):
        pool.select(rows)
