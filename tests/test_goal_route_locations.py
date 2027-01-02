"""Check direction and leakage of phrase-to-physical-site supervision."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from goal_route_locations import SiteTargets, localize, location_pairs


def memory():
    cost = np.ones((4, 4))
    cost[:, 3] = np.inf
    column = {5: 0, 4: 1, 2: 2, 9: 3}
    return SimpleNamespace(
        index=SimpleNamespace(column=column, tree=lambda u: (cost[column[u]], None, None)),
        links=torch.tensor([[7, 7, 7, 8, 8], [4, 2, 9, 4, 5]]),
        link_features=torch.tensor([[1.0], [1.0], [1.0], [0.0], [1.0]]),
        members=torch.tensor([[i in (5, 9)] for i in range(10)]),
        regions=torch.tensor([1]),
    )


def command():
    def cue(kind, name, p, v):
        return dict(
            kind=kind, name=name, step=p - 1, positions=[p], positive=[v], span=[p, p + 1], weight=0.25
        )

    row = dict(
        route=[5, 4, 2],
        cues=[
            cue("object", "chair", 1, 7),
            cue("object", "bed", 2, 8),
            cue("motion", "left", 3, 4),
            cue("room", "foyer", 4, 1),
        ],
    )
    SiteTargets(memory()).attach(row)
    return row


def test_locations_keep_reachable_approaches_and_prevent_false_pairs():
    row = command()
    assert [c["sites"] for c in row["cues"]] == [[1, 2], [0], [1], [0]]
    assert location_pairs([row, row]) == [1, 0, 2, 3, 5, 4, 6, 7]
    cue, other = row["cues"][:2]
    for key in ("positions", "name", "sites"):
        saved = other[key]
        other[key] = cue[key]
        assert location_pairs([row]) == list(range(4))
        other[key] = saved
    with pytest.raises(ValueError):
        SiteTargets(memory()).attach(dict(route=[5], cues=[dict(kind="motion", positive=[9])]))


def test_locations_use_encoded_context_and_existing_keys_without_mutating_route():
    row = command()
    net = SimpleNamespace(navigation=SimpleNamespace(query=torch.nn.Identity()))
    state = SimpleNamespace(
        task=torch.zeros(2, 5, 3, requires_grad=True),
        keys=torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [3.0, 3.0, 3.0]]] * 2,
            requires_grad=True,
        ),
        reachable=torch.tensor([[True, True, True, False]] * 2),
    )
    loss, records = localize(net, state, [row, dict(cues=[])], audit=True)
    assert torch.isfinite(loss)
    assert [p["mass"] for p in records] == pytest.approx([2 / 3, 1 / 3, 1 / 3, 1 / 3])
    assert records[0]["contrast_with"] == row["cues"][1]["span"]
    assert records[2]["contrast_with"] is None
    dt, dk = torch.autograd.grad(loss, (state.task, state.keys))
    assert dt[0, 1, 0] > 0 and dt[0, 1, 1] < 0 and dt[0, 2, 0] < 0 and dt[0, 3, 1] < 0
    assert dt[0, 0].count_nonzero() == 0 and dt[1].count_nonzero() == 0
    assert dk[:, 3].count_nonzero() == 0
    assert state.task.detach().count_nonzero() == 0
    empty, _ = localize(net, state, [dict(cues=[]), dict(cues=[])])
    assert empty.item() == 0


def test_distinct_pairs_reward_matching_words_and_not_a_constant_place_preference():
    row = command()
    row["cues"] = row["cues"][:2]
    net = SimpleNamespace(navigation=SimpleNamespace(query=torch.nn.Identity()))

    def measure(wrong):
        task = torch.tensor([[[0.0, 0.0], [0.0, 2.0], [2.0, 0.0]]])
        if wrong:
            task = task[:, [0, 2, 1]]
        state = SimpleNamespace(
            task=task,
            keys=torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]]),
            reachable=torch.tensor([[True, True, True]]),
        )
        return localize(net, state, [row], audit=True)

    ok, a = measure(False)
    bad, b = measure(True)
    assert ok < bad
    assert all(c["mass"] > c["rival_mass"] for c in a)
    assert all(c["mass"] < c["rival_mass"] for c in b)


def test_duplicating_one_label_cannot_multiply_its_gradient():
    row = command()
    c = dict(row["cues"][0], weight=1.0)
    net = SimpleNamespace(navigation=SimpleNamespace(query=torch.nn.Identity()))
    state = SimpleNamespace(
        task=torch.randn(1, 5, 3, requires_grad=True),
        keys=torch.randn(1, 4, 3, requires_grad=True),
        reachable=torch.tensor([[True, True, True, False]]),
    )
    once, _ = localize(net, state, [dict(cues=[c])])
    twice, _ = localize(net, state, [dict(cues=[dict(c, weight=0.5)] * 2)])
    assert torch.allclose(once, twice)
    a = torch.autograd.grad(once, (state.keys, state.task))
    b = torch.autograd.grad(twice, (state.keys, state.task))
    assert all(torch.allclose(x, y) for x, y in zip(a, b, strict=True))
    assert a[0].norm() > 0 and a[1].norm() > 0
