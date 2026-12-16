import json
import zipfile
from copy import deepcopy
from scripts.replay_model_projection import compare
from cognitive_vln.mapping.model_context import project_prompt_context,operation_keys
from cognitive_vln.mapping.token_ledger import context_metrics


def test_frozen_replay_counts_and_model_alias_filter(tmp_path):
    req={"phase":"TASK","frontier_catalog":[{"id":"g","goal_id":"native","gain_unknown":8}],
         "local_frontier_candidates":[{"id":"g"}],
         "known_frontier_routes":[{"id":"g","target_id":"F1","known_path_distance_m":1}],
         "navigation_targets":[{"id":"F1","frontier_id":"g","known_path_distance_m":1},
                               {"id":"P1","known_path_distance_m":1}],
         "operation_catalog":[{"operation":"EXECUTE_TASK_WAYPOINT","target_id":"F1","frontier_id":"g"},
                              {"operation":"EXECUTE_TASK_WAYPOINT","target_id":"P1"},
                              {"operation":"STOP","target_id":None}],
         "room_context":{"room_candidate_id":"r","room_viewpoint_candidates":[{"id":"F1"}]},
         "sensor_frontier_audit":{"raw_frontier_count":5,"primary_goal_count":1,"alternate_viewpoint_count":1,"diagnostic_goal_count":3},
         "mapping_context":{"known_path_frontier_approaches":[{"id":"g","large_internal":"x"*1000}]}}
    old=deepcopy(req)
    projected=project_prompt_context(req)
    assert req==old
    assert ("EXECUTE_TASK_WAYPOINT","F1") not in operation_keys(projected)
    assert ("EXECUTE_TASK_WAYPOINT","P1") in operation_keys(projected)
    m=context_metrics(req,projected)
    assert m["frontier_count_raw"]==5 and m["model_frontier_count"]==0
    assert m["model_observation_candidate_count"]==0
    req["cognition_event"]={"reasons":["ROOM_GAP_REASSESSMENT"]}
    visible=project_prompt_context(req)
    assert ("EXECUTE_TASK_WAYPOINT","F1") in operation_keys(visible)
    assert [r["id"] for r in visible["observation_candidates"]]==["F1"]
    assert all(t["id"]!="F1" for t in visible["navigation_targets"])
    assert "known_frontier_routes" not in visible
    z=tmp_path/"requests.zip"
    with zipfile.ZipFile(z,"w") as f:
        f.writestr("evidence/gpt/call-01/input.json",json.dumps({"system":"fixed","context":req,"images":["fixed.jpg"]}))
    row,=compare(z)
    assert row["images_unchanged"]==1 and row["after_text"]<row["before_text"]
    assert "not_tokenizer" in row["measurement"]
