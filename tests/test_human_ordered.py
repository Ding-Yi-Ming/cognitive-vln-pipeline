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
    data += [example("rxr_endpoint", f"rxr/{i}", True) for i in range(7)]
    expected = Counter(r2r=13, rxr_endpoint=7)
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
    with pytest.raises(ValueError, match="invented"):
        human.check_batches([example("rxr_endpoint", "rxr/1", False)], {}, set())


@pytest.mark.parametrize("rl,extra,recover", [(True, None, False), (False, (), False), (False, None, True)])
def test_fail_closed_before_any_policy_or_recovery_update(rl, extra, recover):
    arm = N(module=None, opt=None, recover=recover)
    with pytest.raises(ValueError, match="Unexpected reinforcement"):
        joint.update(N(supervised_only=True), arm, None, 1, rl, False, False, {}, extra=extra)


def test_partition_rejects_reused_validation_poses_and_impossible_targets():
    info = dict(train=list(range(61)), unseen=[61], held_out_rxr=["rxr/1"])
    row = dict(scene=0, attached=True, native_connected=True, reachable=False)
    with pytest.raises(ValueError, match="held out"):
        partition(info, [], dict(r2r={}, rxr={"rxr/1": row}))
    with pytest.raises(ValueError, match="Repair graph"):
        partition(info, [], dict(r2r={}, rxr={"rxr/2": row}))
    row.update(native_connected=False, reachable=True)
    with pytest.raises(ValueError, match="connectivity"):
        partition(info, [], dict(r2r={}, rxr={"rxr/2": row}))


def test_rates_are_indexed_by_complete_batches():
    opt = N(param_groups=[dict(name=k) for k in human.RATES])
    for step, expected in [(1, .1045), (200, 1.), (human.DECAY_EPOCHS * 2000, .1)]:
        human.set_rates(opt, step, batches=2000)
        for group in opt.param_groups:
            assert group["lr"] == pytest.approx(human.RATES[group["name"]] * expected)


def test_endpoint_only_reads_just_the_scenes_with_extra_commands(monkeypatch, tmp_path):
    # Two training buildings have complete demonstrations for all commands.
    # There is no endpoint-only text file for either of them.
    ctx = N(maps=N(allowed={"full", "extra"}, unseen={"val"}), data=[], inputs={},
            info={"held_out_rxr": []}, c={"policy": {"edge_budget": 117}},
            endpoint_maps=N(memories={"extra": N(index=N(column={1: 0}, graph=N(links={1: {}})))}))
    labels = {"rxr/1": dict(source="rxr", scene="extra", node=1, stops=[1])}
    monkeypatch.setattr(human.t, "read", lambda path: labels.copy() if path.name == "endpoints.json" else {"dense": []})
    monkeypatch.setattr(human.t.k.rxr_fit_pool, "jobs", lambda sc: [
        ("rxr", dict(id="rxr/1", scene=sc, text="Turn left.", rotation=[0, 0, 0, 1]))])
    def features(path):
        assert path.name == "train-extra.pt"
        return {"rxr/1": ("Turn left.", torch.zeros(3, 768))}
    monkeypatch.setattr(human.t, "load", features)
    assert len(human.endpoints(ctx, tmp_path, tmp_path)) == 1
    assert ctx.data[0][4:] == (None, None, None)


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
