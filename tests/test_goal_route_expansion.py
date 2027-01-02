"""Check the no-rehearsal boundary and precision supervision."""

import json
import random
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from goal_route_expansion import (batch_plan, demonstrated_history, full_routes,
                                  inputs, record_scores)
from goal_route_expansion_data import (precise_objects, reverie_rows, scale_landmark_index,
                                       scale_scene)
from goal_route_referents import category


def test_only_training_metadata_adapts_scale_object_names():
    labels = ["Node type: object.\nName: sink.", "Node type: region.\nName: kitchen."]
    idx = {"texts": labels, "rows": {}}
    new = scale_landmark_index(idx)
    assert category(new["texts"][0]) == "sink" and category(labels[0]) is None
    assert new["texts"][1] == labels[1] and idx["texts"] == labels


def test_arrival_history_is_a_strict_executable_prefix_in_map_columns():
    index = SimpleNamespace(column={5: 2, 6: 0, 7: 1}, path=lambda a, b: [b])
    row = dict(route=[5, 6, 7], points=[7], anchor="bed",
               cues=[dict(kind="place", name="sofa", step=1)])
    rng = random.Random(0)
    assert demonstrated_history(row, index, rng) == ([0], "landmark")
    assert demonstrated_history(dict(row, points=[6, 7]), index, rng) == ([0], "dispatch")
    assert demonstrated_history(dict(row, cues=[]), index, rng) == ([0], "interior")
    with pytest.raises(ValueError):
        demonstrated_history(dict(row, points=[7, 7]), index, rng)
    index.path = lambda a, b: [7, 6]
    with pytest.raises(ValueError):
        demonstrated_history(row, index, rng)


def test_external_training_only_differentiates_supervised_losses(monkeypatch):
    import goal_route_expansion as expansion
    from test_goal_route import make

    model, state = make(radius=3.)
    model.use_precision()
    model.lower = torch.nn.Identity()
    memory = state.map_memory
    memory.scene, memory.ids = "scene", list(range(len(memory.xyz)))
    rows = [dict(id=str(i), group="scale_prior", source_id=str(i), start=int(memory.rows[i]),
                 text="Find the bed", rotation=[0., 0., 0., 1.], labels=[4],
                 history=[2], history_kind="interior",
                 stops=[int(memory.rows[4])], cues=[]) for i in range(2)]
    targets = torch.tensor([[4], [4]])

    def forbidden(*args, **kwargs):
        pytest.fail("Policy sampling or reward computation in a supervised step")

    monkeypatch.setattr(expansion, "inputs", lambda *args: ([], targets, rows))
    monkeypatch.setattr(expansion, "encode", lambda *args: memory)
    monkeypatch.setattr(model, "forward", lambda *args: state)
    monkeypatch.setattr(model, "plan", forbidden)
    monkeypatch.setattr("goal_route_grpo.decision_credit", forbidden)
    monkeypatch.setattr("goal_route_grpo.goal_credit", forbidden)
    loss, terms, audit = expansion.step_loss(model, None, memory, rows, set(), audit=True)
    expected = (terms["goal"] + .5 * terms["competition"]
                + .25 * (terms["landmark"] + terms["phrase"]) + terms["route_aux"])
    torch.testing.assert_close(loss.detach(), expected)
    assert "grpo" not in audit and "grpo" not in terms
    assert audit["arrival"]["here"] == [2, 2]
    assert model.training and not model.lower.training
    loss.backward()
    assert model.navigation.query[-1].weight.grad.abs().max() > 0
    assert model.revise.weight.grad.norm() > 0


def test_old_and_new_scale_rows_share_a_strict_stop_without_replaying_a_duplicate(tmp_path):
    idx = SimpleNamespace(column={5: 1, 6: 0, 7: 2}, path=lambda a, b: [b])
    old = dict(row=1, scene="g", source="manual", text="Stop at the bed", ordered=False,
               rotation=[0., 0., 0., 1.], route=[5, 7], points=[7], stops=[6, 7],
               cues=[dict(step=1)], anchor_m=1.)
    extra = dict(old, row=2, stops=[7])
    folders = [tmp_path / s for s in ("previous", "extra")]
    menus = [{"scenes": {"g": {"selected": 1}}}] * 2
    for d, r in zip(folders, [old, extra], strict=True):
        (d / "rows").mkdir(parents=True)
        (d / "rows/g.jsonl").write_text(json.dumps(r) + "\n")
    m = SimpleNamespace(index=idx)
    verified = dict(scene="g", mode="surface", stops={"7": [7]})
    rows = scale_scene("g", "manual", folders, menus, {1}, m, verified)
    assert list(rows) == [1]
    assert rows[1]["stops"] == [7] and rows[1]["context_stops"] == [6, 7]
    assert rows[1]["labels"] == [2]
    with pytest.raises(ValueError):
        scale_scene("g", "manual", folders, menus, {1, 2}, m, verified)
    verified["stops"]["7"] = [6, 7]
    assert scale_scene("g", "manual", folders, menus, {1}, m, verified)[1]["stops"] == [6, 7]


def test_object_training_uses_official_heading_not_a_replayed_guide(tmp_path):
    point = dict(row=1, quality="near", same_official_room=True, reachable=True,
                 shared=False, object_range_m=.749)
    r = dict(id="x0", source="reverie", source_release="train_v2", scene="house",
             stronger_cue=True, point_room_category="bedroom", source_id="x", start=9,
             source_path=["a", "b"], path_id=2, text="Find the bed", strict=True,
             explicit_name=True, visual_cues=[], action_supervision=False,
             supervision="object_location_only", disjoint_outside_demo=True, object_row=4,
             entity="obj", category="bed", match=["bed"], rivals=[{"object_row": 8}],
             rotation=[0., -1., 0., 0.], stops=[1, 3, 5],
             points=[point, dict(point, row=3, object_range_m=.75), dict(point, row=5, shared=True)])
    assert precise_objects(r) == [1]
    release = [dict(id="x", heading=0., scan="house", path=["a", "b"], path_id=2,
                    instructions=["Find the bed"])]
    (tmp_path / "rev-v2.json").write_text(json.dumps(release))
    (tmp_path / "reverie-grounded.jsonl").write_text(json.dumps(r))
    row = reverie_rows(tmp_path, {"house"})["house"]["x0"]
    assert row["rotation"] == [0., 0., 0., 1.] and row["stops"] == [1]
    assert not {"route", "ref_id", "source_path", "labels"}.intersection(row)
    with pytest.raises(ValueError):
        reverie_rows(tmp_path, {"other"})


def test_each_external_instruction_once_without_collapsing_the_length_prior():
    rows = {i: dict(group="scale_prior", ordered=i != 0, id=str(i),
                    labels=[1, 2] if i < 8 else [2]) for i in range(500)}
    pool = {"test": rows}
    stages = batch_plan(pool, {"test": SimpleNamespace(xyz=range(3000))}, 4)
    assert sorted(i for step in stages for _, ids in step for i in ids) == list(rows)
    chosen = full_routes(pool, 7)
    assert len(chosen) == 14 and "0" not in chosen
    assert all(str(i) in chosen for i in range(1, 8))


def test_mixed_guide_or_segment_never_enters_the_bank():
    model = SimpleNamespace(bank=SimpleNamespace(rows=defaultdict(list)))
    memory = SimpleNamespace(scene="house", xyz=torch.zeros(2))
    def tokenize(*args, **kwargs):
        return dict(input_ids=[[2, 11, 3]], offset_mapping=[[(0, 0), (0, 3), (0, 0)]])
    for source in ("r2r", "rxr", "segment"):
        row = dict(scene="house", id="1", text="bed", group=source)
        with pytest.raises(ValueError):
            inputs(model, tokenize, memory, [row])
        assert not model.bank.rows


def test_report_keeps_train_precision_and_both_unseen_splits_distinct(tmp_path):
    dest = tmp_path / "epoch-17"
    dest.mkdir()
    (dest / "metrics.json").write_text(json.dumps({"episodes": 1839, "counts": {"success": 1200}}))
    rxr = tmp_path / "after/rxr-en"
    rxr.mkdir(parents=True)
    metric = {"all": {"n": 3669, "counts": {"success": 2100}}}
    (rxr / "result.json").write_text(json.dumps(metric))
    sample = dict(n=1024, radius=.75, hits=100)
    record_scores(tmp_path, sample, "previous", 17)
    data = json.loads((tmp_path / "scores.json").read_text())
    assert data["training_sample"] == sample
    assert data["r2r"]["success"] == 1200/1839 and data["rxr"]["success"] == 2100/3669
    assert data["r2r"]["radius"] == data["rxr"]["radius"] == 3
    metric["all"]["n"] = 300
    (rxr / "result.json").write_text(json.dumps(metric))
    with pytest.raises(ValueError):
        record_scores(tmp_path, sample, "previous", 17)
