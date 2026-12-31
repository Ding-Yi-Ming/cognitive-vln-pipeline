from collections import Counter
from types import SimpleNamespace as N

import pytest
import torch

import train_human_ordered as human
import train_joint_endpoints as joint
from keypoint_human_pool import partition


def example(src, eid, endpoint):
    return N(starts=[N(eid=eid)], rows=[dict(eid=eid, stops=[1])],
             source=src, labels=None if endpoint else torch.tensor([[1]]))


def test_every_batch_is_supervised_even_at_the_original_grpo_interval():
    data = [example("r2r", str(i), False) for i in range(13)]
    data += [example("rxr", f"rxr/{i}", False) for i in range(7)]
    expected = Counter(r2r=13, rxr=7)
    assert human.check_batches(data, expected, set()) == expected
    for epoch in (1, 2, 11):
        normal = list(joint.schedule(data, epoch))
        actual = list(joint.schedule(data, epoch, supervised_only=True))
        assert [id(b) for b, _, _ in actual] == [id(b) for b, _, _ in normal]
        assert len({id(b) for b, _, _ in actual}) == len(data)
        assert not any(rl for _, rl, _ in actual)
        assert any(rl for _, rl, _ in normal)
    with pytest.raises(ValueError, match="Leaked"):
        human.check_batches(data, expected, {"rxr/3"})
    with pytest.raises(ValueError, match="repeated"):
        human.check_batches(data + [data[0]], expected, set())
    with pytest.raises(ValueError, match="certified"):
        human.check_batches([example("rxr_endpoint", "rxr/1", True)], {}, set())


@pytest.mark.parametrize("rl,extra,recover", [(True, None, False), (False, (), False), (False, None, True)])
def test_fail_closed_before_any_policy_or_recovery_update(rl, extra, recover):
    arm = N(module=None, opt=None, recover=recover)
    with pytest.raises(ValueError, match="Unexpected reinforcement"):
        joint.update(N(supervised_only=True), arm, None, 1, rl, False, False, {}, extra=extra)


def test_partition_rejects_reused_validation_poses_and_impossible_targets():
    info = dict(train=list(range(61)), unseen=[61], held_out_rxr=["rxr/1"])
    row = dict(scene=0, attached=True, native_connected=True, reachable=False)
    with pytest.raises(ValueError, match="held out"):
        partition(info, dict(r2r={}, rxr={"rxr/1": row}))
    with pytest.raises(ValueError, match="Repair graph"):
        partition(info, dict(r2r={}, rxr={"rxr/2": row}))
    row.update(native_connected=False, reachable=True)
    with pytest.raises(ValueError, match="connectivity"):
        partition(info, dict(r2r={}, rxr={"rxr/2": row}))


def test_rates_are_indexed_by_complete_batches():
    opt = N(param_groups=[dict(name=k) for k in human.RATES])
    for step, expected in [(1, .1045), (200, 1.), (human.DECAY_EPOCHS * 2000, .1)]:
        human.set_rates(opt, step, batches=2000)
        for group in opt.param_groups:
            assert group["lr"] == pytest.approx(human.RATES[group["name"]] * expected)


def test_full_graph_direct_walk_and_reversed_segment_never_share_action_labels():
    from keypoint_human_pool import segment
    from keypoint_paths import PointIndex

    links = {u: {} for u in [0, 2, 4, 6]}
    for a, b in [(0, 2), (2, 4), (4, 2), (2, 6), (0, 6)]:
        links[a][b] = N(length=1.)
    index = PointIndex(N(links=links))
    targets = segment(index, [0, 2, 4, 2, 6], [4, 6], 117)
    assert targets["labels"] == [2, 3]
    assert targets["choices"][-1] == [3]
    assert targets["stops"] == [4, 6]
    with pytest.raises(ValueError, match="Unverified"):
        segment(index, [0, 2, 4, 2, 6], [6], 3)


def test_map_alignment_preserves_visits_and_rejects_a_wall():
    from keypoint_map_routes import fit, certificate

    links = {u: {} for u in range(3)}
    links[0][1] = N(length=1., path=[[0, 0, 0], [.5, 0, 0], [1, 0, 0]])
    links[1][0] = N(length=1.)
    assert fit(links, 0, [{0: 0.}, {1: 0.}, {0: 0.}]) == (0, 1, 0)
    assert fit(links, 0, [{2: 0.}]) is None
    g = N(links=links, xyz=[[0, 0, 0], [1, 0, 0]])
    mesh = N(distance=lambda a, b: float("inf") if a[0] == .5 else 0.)
    assert not certificate(g, [0, 1], g.xyz, mesh, 1.)


def test_short_projected_step_cannot_be_reversed_or_lateral():
    import math
    import numpy as np
    from keypoint_map_routes import short_move
    from keypoint_paths import PointIndex

    xyz = np.array([[0, 0, 0], [-.4, 0, 0], [0, 0, .4], [.4, 0, 0]])
    links = {u: {} for u in range(4)}
    mesh = N(distance=math.dist)
    trace = [[-.2, 0, 0], [.1, 0, 0], [.3, 0, 0]]
    e = dict(start=trace[0], goal=trace[-1])
    for u in (1, 2, 3):
        links[0][u] = N(path=[xyz[0], xyz[u]], length=.4)
        index = PointIndex(N(links=links, xyz=xyz))
        expected = [0, 3] if u == 3 else None
        assert short_move(index, mesh, 0, e, trace) == expected


def test_dense_trace_keeps_individual_anchor_visits():
    from keypoint_map_routes import track

    a, b, c = ([x, 0, 0] for x in range(3))
    e = dict(text="Pass through the door and come back.", id="a", start=a, goal=a,
             locations=[a, b, c, b, a], anchors=[a, b, c, b, a])
    assert track(e) == [a, b, b, c, c, b, b, a, a]
    with pytest.raises(ValueError, match="Broken"):
        track(dict(e, goal=c))


def test_resume_checks_roster_even_when_counts_match(tmp_path):
    before, after = tmp_path / "original", tmp_path / "next"
    for path in (before, after):
        (path / "B").mkdir(parents=True)
        human.t.write(path / "config.json", dict(batches=2, frame_pool=str(path), ordered_read=str(path)))
        human.t.write(path / "B/trainable.json", dict(map=19))
        human.t.write(path / "text-checks.json", dict(train=8))
        human.t.write(path / "roster.json", ["a", "b"])
    human.verify_inputs(before, after)
    human.t.write(after / "roster.json", ["b", "a"])
    with pytest.raises(ValueError, match="roster"):
        human.verify_inputs(before, after)
