"""Parity across scenes, variable lengths, equivalent actions and absent targets."""

import math
from types import SimpleNamespace

import pytest

from scripts.c8_dual_batches import dense_nll, paired_epochs

torch = pytest.importorskip("torch")


def test_balance_disjoint_buildings_and_rotation():
    roster = [("r2r", "a", str(i)) for i in range(7)] + [
        ("rxr", "b", "rxr/" + str(i)) for i in range(10)
    ]
    epochs = list(paired_epochs(roster, 3, 2, 2, 57))
    assert epochs == list(paired_epochs(list(reversed(roster)), 3, 2, 2, 57))
    for batches in epochs:
        assert all(len(x["a"]) == len(x["b"]) == 2 for x in batches)
        ids = [i for g in batches for vals in g.values() for i in vals]
        assert len(set(ids)) == 8
    assert len({i for b in epochs for g in b for i in g["a"]}) == 7
    assert len({i for b in epochs for g in b for i in g["b"]}) == 10
    with pytest.raises(ValueError):
        list(paired_epochs(roster, 2, 4, 2, 57))
    with pytest.raises(ValueError):
        list(paired_epochs([*roster, roster[0]], 2, 2, 2, 57))


def make():
    m = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [3.0, 4.0, 5.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -100.0],
            [1.0, 2.0, 3.0],
        ],
        requires_grad=True,
    )
    s = torch.zeros(5, requires_grad=True)
    valid = torch.ones_like(m, dtype=torch.bool)
    valid[3, -1] = False
    pos = torch.zeros_like(valid)
    pos[0, :2] = True
    pos[3, 0] = True
    x = {
        "words": torch.zeros(2, 3, 4),
        "episode": torch.tensor([0, 0, 0, 1, 1]),
        "valid": valid,
    }
    y = {
        "reliable": torch.ones_like(s, dtype=torch.bool),
        "stop": torch.tensor([False, False, True, False, True]),
        "positive": pos,
    }
    return SimpleNamespace(move_logits=m, stop_logit=s), SimpleNamespace(
        inputs=x, targets=y
    )


def test_dense_actions_preserve_per_instruction_weight():
    y, b = make()
    value = dense_nll(y, b)
    expected = torch.tensor(
        [math.log(2) + math.log(1.5) / 3, math.log(2) + math.log(2) / 2]
    )
    torch.testing.assert_close(value, expected)
    value.mean().backward()
    assert y.move_logits.grad[[1, 2, 4]].abs().sum() == 0
    assert (
        y.move_logits.grad[3, 2] == 0
        and y.stop_logit.grad[1] > 0
        and y.stop_logit.grad[2] < 0
    )
    assert y.move_logits.grad[0, 0] < 0 and y.move_logits.grad[0, 2] > 0
    torch.testing.assert_close(
        y.stop_logit.grad[:3].abs().sum(), y.stop_logit.grad[3:].abs().sum()
    )


@pytest.mark.parametrize("invalid", ["pad", "double", "contradict", "missing"])
def test_labels(invalid):
    y, b = make()
    if invalid == "pad":
        b.targets["positive"][3, -1] = True
    if invalid == "contradict":
        b.targets["positive"][4, 0] = True
    if invalid == "double":
        b.targets["stop"][1] = True
    if invalid == "missing":
        b.targets["stop"][4] = False
    with pytest.raises(ValueError):
        dense_nll(y, b)
