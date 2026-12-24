"""Test the C8 diagnostic without loading historical weights or a simulator."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from scripts.c8_generalization import (
    accepted,
    compare,
    paired_loss,
    summarize,
    training_batches,
)


def batch(stop, positive, *, repeat=False, reliable=True):
    return SimpleNamespace(
        inputs={"valid": torch.tensor([[True, True, True, False]])},
        targets={
            "positive": torch.tensor([positive], dtype=torch.bool),
            "stop": torch.tensor([stop]),
            "reliable": torch.tensor([reliable]),
        },
        records=[("123", {"label": {"repeat_stop": repeat}})],
    )


def policy(stop, moves):
    return SimpleNamespace(
        stop_logit=torch.tensor([stop], dtype=torch.float32).logit().requires_grad_(),
        moves=torch.tensor([moves], dtype=torch.float32, requires_grad=True),
    )


def log_policy(out, valid, threshold, temperature):
    stop = out.stop_logit.sigmoid()
    conditional = out.moves.masked_fill(~valid, -torch.inf).log_softmax(-1)
    return torch.cat(
        [
            stop.log()[:, None],
            torch.full_like(stop[:, None], -torch.inf),
            (1 - stop).log()[:, None] + conditional,
        ],
        dim=1,
    )


def test_alternate_choice_must_actually_be_correct_and_target_the_whole_set():
    b = batch(False, [1, 1, 0, 0])
    student = policy(0.1, [0, 0, 3, 999])
    peer = policy(0.1, [1, 3, 0, 999])
    loss, used = paired_loss(student, peer, b, 0.25, log_policy)
    assert used.item() and loss > 0
    loss.backward()
    grad = student.moves.grad[0]
    assert grad[0] == grad[1] < 0 and grad[2] > 0 and grad[3] == 0
    assert student.stop_logit.grad.item() > 0
    assert peer.moves.grad is None and peer.stop_logit.grad is None


@pytest.mark.parametrize(
    "case", ["wrong_peer", "equivalent", "repeat", "missing", "unreliable", "premature"]
)
def test_no_transfer_on_invalid_or_redundant_decisions(case):
    stop = case == "repeat"
    b = batch(
        stop,
        [0, 0, 0, 0] if stop or case == "missing" else [1, 1, 0, 0],
        repeat=stop,
        reliable=case != "unreliable",
    )
    student = policy(0.1, [2, 0, 0, 0] if case == "equivalent" else [0, 0, 2, 0])
    peer = policy(
        0.3 if stop or case == "premature" else 0.1,
        [0, 0, 3, 0] if case == "wrong_peer" else [0, 3, 0, 0],
    )
    loss, used = paired_loss(student, peer, b, 0.25, log_policy)
    assert not used.item() and loss == 0
    loss.backward()
    assert torch.equal(student.moves.grad, torch.zeros_like(student.moves))
    assert student.stop_logit.grad.item() == 0


def test_stop_threshold_is_separate_from_global_argmax():
    b = batch(True, [0, 0, 0, 0])
    student = policy(0.2, [3, 0, 0, 0])
    peer = policy(0.25, [9, 0, 0, 0])
    loss, used = paired_loss(student, peer, b, 0.25, log_policy)
    assert used.item()
    loss.backward()
    assert student.stop_logit.grad.item() < 0 and student.moves.grad.abs().sum() == 0


@pytest.mark.parametrize("stop", [True, False])
def test_reject_conflicting_or_padded_labels(stop):
    b = batch(stop, [1, 0, 0, 0] if stop else [0, 0, 0, 1])
    with pytest.raises(ValueError):
        accepted(torch.zeros(1, 6), torch.zeros(1), b, 0.25)


def test_empty_legal_set_does_not_invent_a_demonstration():
    b = batch(False, [0, 0, 0, 0])
    b.inputs["valid"].fill_(False)
    mass, correct, supervised = accepted(
        torch.tensor([[-1.0, -1.0, *([-torch.inf] * 4)]]), torch.zeros(1), b, 0.25
    )
    assert mass.item() == 0 and not correct.item() and not supervised.item()


def test_pairing_tracks_swaps_and_preserves_original_route_bands():
    keys = [("building", str(i)) for i in range(6)]
    tasks = {k: i // 3 for i, k in enumerate(keys)}
    base = {k: i == 0 for i, k in enumerate(keys)}
    changed = {k: i in [1, 4] for i, k in enumerate(keys)}
    runs = {"parent": base, "guarded": changed, "control": base}
    summary = summarize("val_seen", runs, tasks)["comparisons"]["guarded_vs_control"]
    assert summary["gained"] == 2 and summary["lost"] == 1 and summary["net"] == 1
    assert summary["all_failed"]["gained"] == 1 and summary["mixed"]["lost"] == 1
    with pytest.raises(ValueError):
        compare(base, {})
    with pytest.raises(ValueError):
        summarize("val_unseen", runs, tasks)


def test_no_validation_training(monkeypatch):
    monkeypatch.setattr(
        "scripts.c8_generalization.read",
        lambda _: {"train": [], "test": [], "val_unseen": []},
    )
    with pytest.raises(ValueError, match="training buildings"):
        training_batches(SimpleNamespace(split="val_seen"))
