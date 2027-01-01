import json
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from collect_goal_prefixes import initial_candidates
from goal_route_grpo import terminal_loss
from goal_route_tasks import ExtraTasks, object_goals, ordered_goals
from goal_route_trace import capture_decisions, summarize
from keypoint_paths import PointIndex
from keypoint_plan import decision_geometry, destination_choice
from test_goal_route import make


def test_read_only_evidence_follows_executed_revisions_without_changing_the_plan():
    model, state = make()
    model.eval()
    memory = state.map_memory
    ids = [f"node-{i}" for i in range(len(memory.xyz))]
    with torch.no_grad():
        model.navigation.count.weight.zero_()
        model.navigation.count.bias.fill_(-10)
        model.navigation.count.bias[1] = 10
        expected = model.plan(state)
        with capture_decisions(model) as observations:
            plans = model.plan(state)
        assert plans == expected and not hasattr(model, "recorded_decisions")
        assert len(observations) == 2
        runs = [dict(episode=str(i), policy_calls=1, departure_plan=[ids[p] for p in path],
                     nodes=[ids[memory.index.rows[state.here[i]]], ids[path[-1]]])
                for i, path in enumerate(plans)]
        trace = summarize(SimpleNamespace(ids=ids, index=memory.index), model.radius, runs,
                          observations)
        for i, path in enumerate(plans):
            row = trace[str(i)]
            assert len(row) == 2 and row[1]["here"] == ids[path[0]]
            assert row[-1]["goals"][0] == ids[path[-1]]


def test_mixed_outcomes_and_collapsed_branches_are_counted_separately():
    x = torch.zeros(2, 2, requires_grad=True)
    def branch(picks):
        first = torch.zeros_like(picks)
        ends = 1 - picks
        ends[0] = 1
        return first, ends, first[..., None]

    _, stats, _ = terminal_loss(x, torch.eye(2), torch.zeros(2, 1, dtype=torch.long),
                                torch.Generator().manual_seed(9), audit=True, draws=40,
                                rollout=branch)
    assert int(stats["all_miss_despite_initial"]) == 1
    assert int(stats["mixed_penalizes_valid"]) == int(stats["mixed_credits_invalid"]) == 1
    assert int(stats["different_goals_same_first"]) == 2


def test_departure_proposals_match_direct_dispatch_and_separate_neighbourhoods():
    model, state = make()
    model.eval()
    with torch.no_grad():
        model.navigation.count.weight.zero_()
        model.navigation.count.bias[0] = 20
        _, horizons, ends = model.plan(state, trace=True)
        proposals = initial_candidates(state, horizons, model.radius)
        assert [p[0] for p in proposals] == [state.index.rows[e] for e in ends]
        proposals = initial_candidates(state, [[2, 2], [1]], 3.)
        _, near = decision_geometry(state.index, state.here.device, 3.)
        greedy = destination_choice(state.destination, near)
        for i, picks in enumerate(proposals):
            cols = [state.index.column[u] for u in picks]
            assert cols[0] == greedy[i] and state.reachable[i, cols].all()
            assert len(set(cols)) == len(cols) <= 5
            assert torch.equal(near[cols][:, cols], torch.eye(len(cols)))


def test_raw_instance_sampling_is_sensitive_to_neighbouring_objects():
    x = torch.tensor([[0., 1., -torch.inf]], requires_grad=True)
    sites = torch.tensor([[0]])
    loss, _, proof = terminal_loss(x, None, sites, torch.Generator().manual_seed(9),
                                   audit=True, draws=40)
    assert proof["greedy"] == [1] and set(proof["picks"][0]) == {0, 1}
    grad, = torch.autograd.grad(loss, x)
    assert grad[0, 0] < 0 < grad[0, 1] and not grad[0, 2]


def test_instance_needs_training_pose_and_exclusive_bound_sites(tmp_path):
    graph = SimpleNamespace(links={0: {2: SimpleNamespace(length=1.)}, 2: {}, 4: {}})
    m = SimpleNamespace(index=PointIndex(graph), ids=["a", "chair", "b", "rival", "c"],
                        links=torch.tensor([[1, 3], [2, 4]]), link_features=torch.ones(2, 1),
                        valid=torch.ones(5).bool())
    demo = dict(source="r2r", trajectory="1", route=[0, 2], rotation=[0, 0, 0, 1], stops=[2])
    row = dict(id="x", scene="sc", source="reverie", source_release="train_v2", ref_id="r",
               path_id=1, text="Find the chair by the bed", point_room_category="bedroom",
               stronger_cue=True, explicit_name=True, strict=True, visual_cues=[], start=0,
               action_supervision=False, supervision="object_location_only", disjoint_outside_demo=1,
               stops=[2], target=2, entity="chair", object_row=1, rotation=demo["rotation"],
               rivals=[dict(object_row=3)], points=[dict(row=2, quality="near",
                       same_official_room=True, reachable=True, shared=False)])
    path = tmp_path / "rows"

    def get(**changes):
        path.write_text(json.dumps(dict(row, **changes)) + "\n")
        return object_goals(path, {"sc": m}, {"r": ("sc", demo)})

    assert get() == {"sc": {"x": row}}
    for change in (dict(scene="val"), dict(ref_id="held-out"), dict(start=4),
                   dict(rotation=[0, 1, 0, 0]), dict(action_supervision=True), dict(stops=[4]),
                   dict(source_release="test"), dict(entity="rival"), dict(visual_cues=["red"])):
        with pytest.raises(ValueError):
            get(**change)
    m.links[1, 1] = 2
    with pytest.raises(ValueError):
        get()


def test_new_task_schedule_keeps_all_and_only_approved_commands(tmp_path):
    scenes = {"sc": {i: dict(tier=("ordered" if i % 2 else "endpoint_only"),
                             source="manual") for i in range(111)}}
    selected = ordered_goals(scenes)
    assert list(selected["sc"]) == list(range(1, 111, 2))
    mem = {"sc": SimpleNamespace(xyz=torch.zeros(2200, 3))}
    tasks = ExtraTasks({"scale": (selected, mem)}, 4, 64, "cpu", 11, tmp_path / "schedule")
    by_scene = defaultdict(list)
    for parts in tasks.plans["scale"]:
        for sc, ids in parts:
            by_scene[sc].extend(ids)
    assert sorted(by_scene["sc"]) == sorted(selected["sc"])
    assert len(tasks.audit) == 1
