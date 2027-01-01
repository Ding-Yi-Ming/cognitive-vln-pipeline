"""Check target extraction, physical evidence and the exact map projection used in training."""

from types import SimpleNamespace

import pytest
import torch

from goal_route_referents import (attach_pairs, category, landmark_options, map_read, mention,
                                  pair_loss, referent_loss, token_positions)
from keypoint_layers import Block


@pytest.mark.parametrize("text,noun", [
    ("Exit bedroom to bathroom. Stop at sink.", "sink"),
    ("Take a right and wait by the couch.", "sofa"),
    ("Stand in front of the black sink and you're done.", "sink"),
    ("Walk past the counter. Stop near the kitchen table to your left.", "table"),
    ("Wait by the door next to the kitchen table.", None),
    ("Stop by the sink, then go straight.", None),
    ("Do not stop at the small bed.", None),
    ("Stop at the toilet paper.", None),
    ("Wait between the chair and the bed.", None),
    ("Walk through the kitchen and turn around.", None),
])
def test_explicit_final_referent(text, noun):
    hit = mention(text)
    assert (hit[0] if hit else None) == noun


def test_only_word_aligned_targets_on_actual_map_categories():
    assert category("Category: toilet paper.") is None
    assert category("Category: dining chair.") == "chair"
    assert category("Name: bed.\nCategory: bed frame.") is None
    offsets = [(0, 0), (0, 4), (5, 7), (8, 10), (10, 13), (0, 0)]
    assert token_positions(offsets, (8, 13)) == [3, 4]
    with pytest.raises(ValueError):
        token_positions(offsets, (9, 13))


def test_candidates_preserve_multiple_answers_and_ignore_other_legal_stops():
    # 1,2 local sinks. 3 is visible from a different valid stop. 4 is a
    # plausible wrong sink. 5 is unreachable. 6 is the nearer cabinet.
    index = SimpleNamespace(column={10: 0, 20: 1, 30: 2, 40: 3}, rows=[10, 20, 30, 40],
                            tree=lambda _: ([0, 1, 3, float("inf")], None, None))
    index._route_observations = (None, torch.tensor([[6, 1, 2], [3, -1, -1],
                                                    [4, -1, -1], [5, -1, -1]]), None)
    m = SimpleNamespace(index=index, links=torch.tensor([[1, 2, 3, 4, 5, 6], [10, 10, 20, 30, 40, 10]]),
                        link_features=torch.ones(6, 1), members=torch.ones(41, 1))
    row = dict(labels=[0], route=[30, 10], stops=[10, 20], text="Wait at sinks.")
    descriptions = [""] + ["Category: sink."]*5 + ["Category: cabinet."]
    rows = [("a", row, "sink", (8, 13)), ("b", dict(row, text="Wait at table."), "table", (8, 13))]
    items = list(landmark_options(m, rows, descriptions))
    assert len(items) == 1
    assert items[0][1] == dict(noun="sink", span=[8, 13], positive=[1, 2], local=[6], distant=[4])
    # The singular noun cannot establish which of two sinks to prefer.
    specific = [("a", dict(row, text="Wait at sink."), "sink", (8, 12))]
    assert not list(landmark_options(m, specific, descriptions))


def test_dining_table_does_not_label_side_or_generic_tables_as_either_answer():
    idx = SimpleNamespace(column={4: 0, 5: 1}, rows=[4, 5], tree=lambda _: ([0, 1], None, None))
    idx._route_observations = (None, torch.tensor([[0, 1, 2, 3], [0, 2, 3, -1]]), None)
    m = SimpleNamespace(index=idx, links=torch.tensor([[0, 1, 2, 3], [5, 4, 4, 4]]),
                        link_features=torch.ones(4, 1), members=torch.ones(6, 1))
    names = ["dining table", "side table", "table", "chair"]
    descriptions = [f"Category: {x}." for x in names]
    def get(text):
        r = dict(labels=[0], route=[5, 4], stops=[4, 5], text=text)
        return [x for _, x in landmark_options(m, [("a", r, *mention(text))], descriptions)]
    assert get("Wait by the round dining table.")[0]["positive"] == [0]
    assert get("Wait by the round dining table.")[0]["local"] == [3]
    assert get("Wait behind the end table.")[0]["positive"] == [1]
    assert not get("Wait at the first table.")
    assert not get("Wait by the coffee table.")
    m.members[0].zero_()
    assert not get("Wait by the dining table.")
    # A boundary anchor is still valid even with a different room identifier.
    m.links[1, 0] = 4
    assert get("Wait by the dining table.")[0]["positive"] == [0]


def test_existing_attention_uses_both_views_and_preserves_unsupervised_tokens():
    torch.manual_seed(5)
    block = Block(8, 2, 0)
    reader = SimpleNamespace(rounds=[[block]])
    words, source = torch.randn(3, 5, 8), torch.randn(3, 12, 8)
    expected = block(words, source)
    rows = [{}, {"landmark": dict(positive=[3], local=[0, 1], distant=[4], positions=[1, 2])},
            {"landmark": dict(positive=[2, 4], local=[3], distant=[], positions=[3])}]
    with map_read(reader, True) as projected:
        assert torch.equal(expected, block(words, source))
    assert not block.attend.query._forward_hooks and not block.attend.kv._forward_hooks
    loss, proof = referent_loss(projected, rows, 6, audit=True)
    assert [x["row"] for x in proof] == [1, 2]
    q, kv = projected[0][0], projected[1][0]
    # Compare with direct softmax on each token/head's eligible instances.
    scores = (q.reshape(3, 5, 2, 4).transpose(1, 2) @
              kv[..., :8].reshape(3, 12, 2, 4).permute(0, 2, 3, 1)) / 2
    for x in proof:
        pos = x["positive"]
        cols = pos + x["local"] + x["distant"]
        both = [c + s for c in cols for s in (0, 6)]
        w = scores[x["row"]][:, x["positions"]][:, :, both].softmax(-1)
        assert x["mass"] == pytest.approx(float(w[..., :2*len(pos)].sum(-1).mean().detach()))
    dq, dk = torch.autograd.grad(loss, (q, kv))
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all()
    assert not dq[0].count_nonzero() and not dq[:, 0].count_nonzero()
    assert not dk[..., 8:].count_nonzero() and not dk[:, [5, 11]].count_nonzero()
    assert dq[2, 3].norm() and dk[1, 9, :8].norm()
    with pytest.raises(RuntimeError), map_read(reader, True):
        raise RuntimeError("abort")
    assert not block.attend.query._forward_hooks


def test_only_identical_inputs_with_disjoint_goals_are_contrasted():
    maps = {"x": SimpleNamespace(index=SimpleNamespace(column={7: 2, 8: 3, 9: 4}))}
    def record(text, sites, heading=0):
        return "x", dict(text=text, source="r2r", route=[5, sites[0]], stops=sites,
                         raw_start=(0, 1, 0), rotation=[heading])
    samples = {"a": record("stop at sink", [7]), "b": record("stop at couch", [8,9]),
               "c": record("stop at chair", [7, 8]), "d": record("other", [9], 1)}
    assert attach_pairs(maps, samples) == {"r2r": 2}
    assert samples["a"][1]["co_start"] == {"peers":["b"], "negative":[3,4]}
    scores = torch.zeros(1, 5, requires_grad=True)
    loss = pair_loss(scores, torch.tensor([[2]]), [samples["a"][1]])
    loss.backward()
    assert scores.grad[0, 2] < 0 and (scores.grad[0, 3:] > 0).all()
    assert not scores.grad[0, :2].count_nonzero()
    repeated = {"a": record("same", [7]), "b": record("SAME.", [8])}
    assert not attach_pairs(maps, repeated)
    a, b = record("sink", [7]), record("sofa", [8])
    b[1]["raw_start"] = (.1, 1, 0)
    assert not attach_pairs(maps, {"a": a, "b": b})
