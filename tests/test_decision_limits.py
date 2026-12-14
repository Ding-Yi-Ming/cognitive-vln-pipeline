"""Test decision accounting independently of neural inference."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from cognitive_vln.io import read_json
from cognitive_vln.semantic import sol_navigation as nav
from cognitive_vln.semantic.decision_limits import DecisionGuard


@pytest.mark.parametrize("name", ["main", "gpt_only"])
def test_navigation_limit_is_separate_from_mapping_and_motor(name):
    cfg = read_json(f"configs/{name}.json")
    guard = DecisionGuard(cfg["decision"])
    assert guard.budget == cfg["execution"]["max_decisions"] == 30
    assert guard.max_stationary == guard.max_invalid == 3
    assert cfg["execution"]["max_actions"] == 500
    assert cfg["execution"]["max_travel_m"] == 125
    assert cfg["mapping"]["post_task_exploration"]["final_global_max_actions"] == 500


def test_identity_progress_and_replans():
    guard = DecisionGuard({"max_decisions": 30})
    def issue(goal, moved=0., label="A"):
        return guard.observe({"selected_id":label, "result":"arrived",
                              "executed":{"moved_m":moved}}, goal)
    for g in ("a", "b", "c", "c"):
        assert issue(g) is None
    assert issue("c", .25) is None
    assert issue("c") is None
    assert issue("c", label="B") is None
    assert issue("c", label="D") == "repeated_stationary_goal"
    for _ in range(2):
        assert guard.observe({"result":"replan"}) is None
    guard.observe({"result":"scanned"})
    assert [guard.observe({"result":"replan"}) for _ in range(3)] == [
        None, None, "repeated_replan"]


@pytest.mark.parametrize("actions, count, terminal", [
    ([{"node":"a"}]*3, 3, "repeated_stationary_goal"),
    ([{}, {"node":"missing"}, {"stop":0}], 3, "repeated_invalid_reply"),
    ([{"node":"a"}, {"node":"a"}, {"stop":True}], 3, "stop"),
    ([{"node":"a"}, {"node":"b"}]*15, 30, "decision_budget"),
])
def test_free_node_exit_conditions(actions, count, terminal, tmp_path):
    cfg = read_json("configs/main.json")
    motor, sim, model = Mock(), Mock(), Mock(root=tmp_path)
    sim.pose.return_value = {"position":[0.,0.,0.]}
    sim.forward.return_value = [0.,0.,-1.]
    motor.steps = [sim.pose()]
    motor.execute.return_value = "arrived"
    motor.recovery = None
    model.json_request.side_effect = actions
    opts = {g:{"route_m":0., "id":g} for g in "ab"}
    request = {"phase":"test", "nodes":opts, "high_level_nodes":[], "nearby_nodes":[]}
    with patch.object(nav, "Planner"), patch.object(nav, "Live"), \
            patch.object(nav, "Motor", return_value=motor), \
            patch.object(nav, "decision_input", return_value=(request,opts)), \
            patch.object(nav, "record_history", return_value={"moved_m":0.}):
        row = nav.navigate(sim, SimpleNamespace(instruction="Move"), {}, [], cfg, model, None)
    assert row["terminal"] == terminal
    assert len(row["decisions"]) == model.json_request.call_count == count
    assert row["stopped"] == (terminal == "stop")
    assert len(row["steps"]) == 1


def test_remote_blink_preserves_scores_and_caller_settings():
    from cognitive_vln.semantic.candidate_supplement import WorkerBlinkSupplement
    worker = Mock(meta={"gap": .15, "strategy": "clauses", "model": "blink"})
    worker.call.return_value = {"scores": [.82, .21]}
    ranker = WorkerBlinkSupplement(worker, gap=.1, strategy="full")
    assert ranker.score("turn", ["hall", "exit"]) == [.82, .21]
    worker.call.assert_called_once_with({"query":"turn", "passages":["hall","exit"]})
    assert ranker.meta == {"gap": .1, "strategy":"full", "model":"blink"}
