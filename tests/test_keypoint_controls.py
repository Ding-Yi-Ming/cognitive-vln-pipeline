from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_nested_routes_and_equal_budgets():
    from keypoint_controls import inventory, make_plans, route_sets
    from rxr_scratch_batches import Pool

    pools = {k: Pool({}, {}, defaultdict(list), {}) for k in ("r2r", "rxr")}
    keys = {}
    for name, pool in pools.items():
        for scene in "abcdefgh":
            for route in range(16):
                for label in range(3):
                    eid = f"{name}/{scene}/{route}/{label}"
                    pool.routes[scene, route].append(eid)
                    keys[eid] = (scene, route)
                    pool.demos[eid] = SimpleNamespace(scene=scene)
    subsets = route_sets(pools["r2r"])
    assert subsets["A1"] < subsets["A2"] < subsets["A3"]
    assert [len(subsets[k]) for k in ("A1", "A2", "A3", "A_buildings")] == [32,64,128,64]
    plans = make_plans(pools)
    budget = {k: inventory(pools,v) for k,v in plans.items()}
    assert {b["examples"] for b in budget.values()} == {768}
    assert {b["updates"] for b in budget.values()} == {96}
    assert len(budget["A_buildings"]["buildings"]) == 4
    assert budget["A_one"]["unique_action_ids"] == 128
    assert budget["A_many"]["unique_action_ids"] == 384
    for single, many in zip(plans["A_one"], plans["A_many"], strict=True):
        assert [keys[i] for i in single[1][0]] == [keys[i] for i in many[1][0]]
        assert single[1][1] == many[1][1] == []
    for src,(ids,groups) in plans["A1"]:
        assert all(keys[i] in subsets["A1"] for i in ids + sum(groups, []))


def test_exposure_does_not_count_untrained_instructions():
    from keypoint_controls import exposure

    pool = SimpleNamespace(demos={i:SimpleNamespace(scene=s) for i,s in enumerate("aaab")},
                           routes={1:[0,1],2:[2],3:[3]})
    result = exposure({"r2r":pool}, [("r2r",([0],[[0,1]]))],
                      {"r2r":{i:dict(success=i==0) for i in range(4)}})["r2r"]
    assert result["trained"]["success"] == 1
    assert result["other_instruction"]["text_seen"] == 1
    assert result["other_route"]["n"] == result["building_without_source_actions"]["n"] == 1


def test_success_label_split_and_goal():
    from keypoint_feedback import success_sets

    pool = SimpleNamespace(texts={"a":None}, demos={"a":SimpleNamespace(scene="s", route=[1,3])})
    data = {"records":{"a":["s",[3,4]]},"split":"val_unseen"}
    with pytest.raises(ValueError):
        success_sets(data,pool)
    data["split"] = "train"
    assert success_sets(data,pool) == {"a":{3,4}}
    data["records"]["a"] = ["s",[1]]
    with pytest.raises(ValueError):
        success_sets(data,pool)


def test_expert_rejoins_forward_and_masks_early_stops():
    from keypoint_paths import PointIndex
    from keypoint_feedback import correction, corrected_targets

    links = {i:{} for i in range(5)}
    for a,b in [(0,1),(1,2),(2,3),(4,0),(4,2)]:
        links[a][b] = links[b][a] = SimpleNamespace(length=1.)
    graph = SimpleNamespace(links=links)
    index = PointIndex(graph)
    base = SimpleNamespace(index=index, xyz=torch.zeros(5,3))
    route = (0,1,2,3)
    label = correction(graph,index,route,1,4,10)
    assert label[0] == (4,2,3)
    assert correction(graph,index,route,1,4,1) is None
    last = correction(graph,index,route,3,3,0)
    target = corrected_targets([(label,False),(label,True),(last,True)],"s",base)
    assert target["goal"].tolist() == [3,3,3]
    assert target["stop_mask"].tolist() == [True,False,True]
    assert target["legal"].tolist() == [[2,3],[2,3]]


def test_policy_gradient_uses_joint_move_probability():
    from keypoint_feedback import log_policy, return_weight

    stop = torch.zeros(2,requires_grad=True)
    points = torch.zeros(2,3,requires_grad=True)
    lp = log_policy(stop,points,torch.tensor([-1,2]))
    assert torch.allclose(lp.exp(),torch.tensor([.5,1/6]))
    (-lp.sum()).backward()
    assert stop.grad[0] < 0 < stop.grad[1]
    assert points.grad[0].abs().sum() == 0 and points.grad[1,2] < 0
    assert return_weight(True,5,0) > return_weight(False,5,0) > return_weight(False,5,8)


def test_diagnostic_hook_is_temporary():
    from keypoint_diagnose import intervention, summarize

    belief = torch.nn.Softmax(dim=1)
    net = SimpleNamespace(navigation=SimpleNamespace(belief=belief))
    logits = torch.zeros(1,2)
    with intervention(net,"goal",[0]):
        assert belief(logits).tolist() == [[1.,0.]]
    assert belief(logits).tolist() == [[.5,.5]]
    rows = [dict(baseline=dict(success=True)),dict(baseline=dict(success=False),goal=dict(success=True))]
    result = summarize(rows)
    assert result["goal"]["n"] == result["goal"]["gained"] == 1
    assert result["baseline"]["n"] == 2
