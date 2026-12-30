"""Frozen replay is a diagnostic. No unseen labels enter fitting or selection."""

import pytest
import torch
from keypoint_frozen_ranking import choices, compress_batch, distinct_splits, expand_batch, outcomes, read_limited


def panel(scene, key):
    return dict(scene=scene, ids=[key], labels=torch.tensor([[0., 1., 0., 0., 0.]]),
                keep=torch.ones(1, 5, dtype=torch.bool), initial=torch.zeros(1, 5))


def test_split_separation_by_building_and_command():
    a = panel("A", "a")
    b = panel("B", "b")
    distinct_splits(dict(train=[a], select=[b]))
    distinct_splits(dict(train=[a], unseen=[panel("B", "a")]))
    with pytest.raises(ValueError):
        distinct_splits(dict(train=[a], unseen=[panel("A", "b")]))
    for broken in (panel("A", "b"), panel("B", "a")):
        with pytest.raises(ValueError):
            distinct_splits(dict(train=[a], select=[broken]))
    with pytest.raises(ValueError):
        distinct_splits(dict(train=[a, a]))
    with pytest.raises(ValueError):
        distinct_splits(dict(train=[a], select=[]))


def test_bad_stop_mask_or_label_rejected():
    b = panel("A", "a")
    b["keep"][0, 1] = False
    with pytest.raises(ValueError):
        distinct_splits(dict(train=[b]))
    b["keep"].fill_(True)
    b["labels"][0, 1] = .5
    with pytest.raises(ValueError):
        distinct_splits(dict(train=[b]))


def test_static_tables_compact_without_merging_pose_or_history():
    cols = torch.tensor([[0, 14, 1], [14, 0, 14]])
    inputs = [torch.randn(2, 3, 4) for _ in range(13)]
    inputs[0] = cols
    inputs[5] = torch.randn(15, 8)
    inputs[6] = torch.randn(15, 4)[cols]
    inputs[8] = torch.randn(15, 3, 4)[cols]
    saved, idx = compress_batch(inputs, inputs[5].clone())
    assert saved[8].size(0) == 3
    assert all(torch.equal(a, b) for a, b in zip(inputs, expand_batch(saved, idx), strict=True))
    with pytest.raises(ValueError):
        compress_batch(inputs, inputs[5] + 1)
    inputs[8][0, 0] += 1
    with pytest.raises(ValueError):
        compress_batch(inputs, inputs[5])


def test_limited_reader_throttles_each_chunk_and_honours_pause(tmp_path, monkeypatch):
    path = tmp_path / "batch.pt"
    value = torch.zeros((1 << 20) + 64, dtype=torch.uint8)
    torch.save(value, path)
    waits = []
    monkeypatch.setattr("keypoint_frozen_ranking.time.monotonic", lambda: 0.)
    monkeypatch.setattr("keypoint_frozen_ranking.time.sleep", waits.append)
    assert torch.equal(read_limited(path, tmp_path, 32), value)
    assert len(waits) == 2 and sum(waits) == pytest.approx(path.stat().st_size / 2**25)
    (tmp_path / "user-paused.json").write_text("{}")
    with pytest.raises(RuntimeError, match="Paused"):
        read_limited(path, tmp_path, 32)


def test_replay_keeps_unavoidable_failures_and_distinguishes_baselines():
    logits = torch.tensor([[0., 2., 0., 0., -2.], [1., 2., -1., 0., 0.], [0.] * 5, [1.] * 5])
    before = logits.clone()
    chosen = choices(logits, (1., 0.))
    assert chosen.tolist() == [1, 1, 0, 0]
    assert choices(logits, (1., 1.5)).tolist() == [1, 0, 0, 0]
    assert torch.equal(logits, before)
    hits = torch.tensor([[0, 1, 0, 0, 0], [1, 0, 0, 1, 0], [0] * 5, [1] * 5])
    old = torch.tensor([0, 1, 2, 3])
    result = outcomes(hits, chosen, old, torch.tensor([True, False, True, False]))
    assert result == dict(n=4, first=2, covered=3, old=1, success=2, changed=3, rescued=1,
                          lost=1, gained_vs_old=1, lost_vs_old=0, only_one=[1, 1], long=[1, 2])
