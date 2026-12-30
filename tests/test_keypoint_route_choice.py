"""Scorer study invariants, including changed candidate order and goal blindness."""

import torch
import pytest
from torch import nn

from collect_route_evidence import map_names, mentions, walk_inputs, walk_labels
from keypoint_route_choice import WalkReadout, suffixes, unpack, walk_loss
from train_route_choice import by_source, step
from keypoint_ranking import targets
from test_keypoint_verifier import case, MODEL, walk


def test_mentions_require_the_local_instance_and_complete_words():
    names = map_names(["Name: tub.\nAliases: bathtub.", "Category: table lamp.", "Name: piano."])
    span = mentions(names, ["Pass the piano. Stop at the bathtub.", "lamps tabletop", "Table lamp"], 3)
    assert span[..., 0].bool().tolist() == [[True, False, True], [False]*3, [False, True, False]]
    assert span[0, 2, 2] < span[0, 0, 1] and span[0, 0, 2] == 1


def fixture(*, truncated=False):
    torch.manual_seed(101)
    memory, state, groups, starts, scorer = case()
    if not truncated:
        groups[1][-1] = walk(2, 3, 5)
    features = scorer.inputs(state, groups, state.geometry[1], starts)
    captured = []
    hook = scorer.predict.register_forward_pre_hook(lambda _, data: captured.append(data[0]))
    with torch.no_grad():
        original = scorer(*features)
    hook.remove()
    snapshot = dict(model=MODEL, predict=scorer.predict.state_dict(), width=32)
    landmarks = memory.index._route_observations[1][features[0]]
    spans = torch.ones(2, len(memory.xyz), 3)
    x = walk_inputs(captured[0], features, landmarks, spans)
    stops = {0: {2}, 1: {4, 5}}
    labels, keep = targets(groups, starts, stops)
    rows = [dict(eid=s.eid, stops=stops[s.eid]) for s in starts]
    y = walk_labels(memory.index, features, groups, starts, rows, labels, keep)
    y.update(labels=labels, keep=keep)
    return x, y, snapshot, original


def test_incomplete_path_cannot_be_used_as_a_voluntary_stop():
    with pytest.raises(ValueError, match="Terminal and prefix targets disagree"):
        fixture(truncated=True)


def test_source_diagnostics_use_the_right_task_and_compare_to_the_same_baseline():
    panel = [dict(ids=["rxr/77", "5"], original=torch.tensor([0, 1]),
                  labels=torch.tensor([[1., 0.], [1., 0.]]))]
    split = by_source(panel, torch.tensor([[0., 1.], [1., 0.]]), (1., 0.))
    assert split["r2r"]["gained_vs_old"] == split["rxr_en"]["lost_vs_old"] == 1
    assert split["rxr_en"]["gained_vs_old"] == split["r2r"]["lost_vs_old"] == 0


def test_zero_initialized_comparison_matches_original_on_unpacked_walks():
    x, y, snapshot, original = fixture()
    assert not x.keys() & y.keys()
    assert x["hidden"].shape[0] == x["paths"].any(1).sum()
    for enabled in (False, True):
        model = WalkReadout(snapshot, enabled).eval()
        logits, _ = model(unpack(x))
        torch.testing.assert_close(logits, original, rtol=0, atol=0)
    assert not x["hidden"].requires_grad
    assert not y["supervise"].gather(1, x["last"])[y["keep"]].any()


def test_comparison_excludes_the_shared_prefix_but_keeps_a_shorter_stop():
    x, _, _, _ = fixture()
    paths, ends = x["paths"], x["last"]
    suffix, joint, first = suffixes(paths, ends)
    # First and second reach the same site after splitting, short stops at their fork.
    assert joint[0, 0, 1] == ends[0, 2] == first[0, 2, 0]
    assert suffix[0, 0, 1].sum() == 2
    assert suffix[0, 2, 0].sum() == 1
    assert not suffix[0, 0, 1, ends[0, 1]]
    assert ends[0, 0] != ends[0, 1]
    assert ends[0, 0] == ends[0, 3]


def test_order_and_duplicate_invariance_of_learned_comparison():
    x, _, snapshot, _ = fixture()
    model = WalkReadout(snapshot, True).eval()
    nn.init.normal_(model.comparison.relation[-1].weight)
    x = unpack(x)
    scores, _ = model(x)
    for order in ([3, 0, 4, 1, 2], [0, 1, 2, 3, 4, 0], [1, 1, 1, 1, 1]):
        reordered = dict(x, paths=x["paths"][:, order], last=x["last"][:, order])
        actual, _ = model(reordered)
        if order.count(1) == len(order):
            assert torch.isfinite(actual).all()
            assert torch.equal(actual, actual[:, :1].expand_as(actual))
        else:
            torch.testing.assert_close(actual, scores[:, order])


@pytest.mark.parametrize("enabled", [False, True])
def test_training_changes_only_the_readout_copy_and_uses_stop_targets(enabled):
    x, y, snapshot, _ = fixture()
    parent = {k: v.clone() for k, v in snapshot["predict"].items()}
    model = WalkReadout(snapshot, enabled)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    calibration = torch.tensor([.85, .91])
    x = unpack(x)
    loss, proof = step(model, opt, x, y, calibration, audit=True)
    assert proof["predict"] > 0 and torch.isfinite(loss)
    if enabled:
        assert proof["comparison"] > 0
    assert all(torch.equal(v, snapshot["predict"][k]) for k, v in parent.items())
    scores, steps = model(x)
    a = walk_loss(scores, steps, y, calibration)
    b = walk_loss(scores, steps, dict(y, prefix=~y["prefix"]), calibration)
    assert y["supervise"].any() and not torch.equal(a, b)
    # An adversarial change of labels cannot alter the forward pass.
    torch.testing.assert_close(scores, model(x)[0])
