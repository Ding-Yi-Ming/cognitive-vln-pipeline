from pathlib import Path
from cognitive_vln.semantic.landmark_mapping import prepare_fixed_detection

class Images:
    def path(self,frame,view,record):return Path(record["rgb"])
    def archived_fallback(self,frame,view,record):return Path(record["rgb"])
    def __exit__(self,*args):pass

def test_fixed_detector_respects_h3_and_preserves_online_evidence(tmp_path, monkeypatch):
    import json
    import inspect
    from cognitive_vln.semantic import landmark_mapping
    def forbidden(*args, **kwargs):
        raise AssertionError("fixed detection must not invoke a VLM discovery worker")
    monkeypatch.setattr(landmark_mapping,"prepare_discovery",forbidden)
    monkeypatch.setattr(landmark_mapping,"ModelWorker",forbidden)
    assert "all_valid" not in inspect.signature(prepare_fixed_detection).parameters
    def record(name,role="raw_observation"):
        return {"rgb":name+".jpg","depth":name+".npy","rgb_role":role,"camera":{}}
    # Explicit H3 plans avoid legacy depth/keyframe evaluation in this fixture.
    frames={"f":{"id":"f","views":{"front":record("front"),"left":record("left"),
        "right":record("right"),"back":record("back","geometry_only")},
        "semantic_acquisition":{"front":{"selected":True,"reason":"h3"},
                                "left":{"selected":False,"reason":"h3"},
                                "right":{"selected":False,"reason":"h3"}}}}
    frames["f"]["views"]["front"]["semantic_replaced_by"]="native"
    paths=prepare_fixed_detection({"mapping":{"render_primary_instances":True}},
        frames,Images(),tmp_path,tmp_path,dense=False,
        depth_loader=lambda _: (_ for _ in ()).throw(AssertionError("unexpected depth replay")),
        forced_refs={"f:right"},require_rgbd=True)
    assert set(paths)=={"f:front","f:right"}
    audit=json.loads((tmp_path/"vlm_discovery.json").read_text())
    assert audit["qwen_discovery_calls"]==0
    assert audit["reason"]=="selected_acquired_photos"
    assert audit["prompt_classes"]==landmark_mapping.full_offline_prompts()

def test_local_review_image_budget_preserves_single_large_instance():
    from cognitive_vln.semantic.offline_review_batching import local_batches
    def record(n):
        return {"views":["a","b"],"view_images":{"a":{},"b":{}},
                "survey_pages":[{} for _ in range(n)]}
    frozen={"evidence":{"a":record(10),"b":record(10),"c":record(30),"d":record(0)}}
    cfg={"review_views":2,"landmark_local_max_images":24}
    assert local_batches(frozen,["a","b","c","d"],cfg,4)==[["a"],["b"],["c"],["d"]]

def test_online_reuse_requires_exact_complete_unique_native_mask_agreement(monkeypatch):
    from cognitive_vln.semantic.online_review_reuse import collect_mask_seeds,reusable_verdicts
    from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD
    from cognitive_vln.semantic import landmark_mapping, landmark_geometry
    poly=[[0,0],[1,0],[1,1],[0,1]]
    ref="f:front"
    state={"evidence_index":{ref:{}},"working_landmarks":{"tmp":{
        "semantic_status":"gpt_assessed","visibility":"clear","detector_category":"chair",
        "image_points":{ref:[.5,.5]},"coarse_observations":{ref:{"ref":ref,"point":[.5,.5],"category":"chair","raw_mask_id":"mask"}}}}}
    seeds=collect_mask_seeds(state)
    assert "mask" in seeds
    row={"category":"__unlabeled__","position":[0,0,0],"attributes":[{"frame":ref,
        "values":{"raw_mask_id":"mask","polygon":poly,GRAPH_FIELD:"measured"}}]}
    monkeypatch.setattr("cognitive_vln.semantic.online_review_reuse.observation_domain",lambda _: "simulator")
    monkeypatch.setattr(landmark_mapping,"gpt_review_reasons",lambda *args: [])
    monkeypatch.setattr(landmark_geometry,"landmark_shape_risk",lambda *args: None)
    frozen={"instances":{"obj":row},"metadata":{"online_mask_seeds":seeds}}
    proposals={"obj":{"proposed_category":"chair","hint_agreement":1}}
    assert set(reusable_verdicts(frozen,proposals,["obj"],{},{}))=={"obj"}
    assert not reusable_verdicts(frozen,proposals,["obj"],{"conflict":{"target":"obj","reference":"other"}},{})
    row["attributes"][0]["values"]["raw_mask_id"]="unknown"
    assert not reusable_verdicts(frozen,proposals,["obj"],{}, {})


from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState
from cognitive_vln.semantic.offline_handoff import restore_online_semantics

def test_restore_online_knowledge_without_old_map_or_config(tmp_path):
    source = MapKnowledgeState(tmp_path/"source", "scene", {"review":1}, "sensor")
    source.program_update(working_landmarks={"lm":{"category":"chair"}},
                          working_regions={"r":{"category":"bedroom"}},
                          phase="freeze", geometry={"old":True})
    source.checkpoint()
    old_bytes = source.events.read_bytes()
    dest = MapKnowledgeState(tmp_path/"destination", "scene", {"review":2}, "sensor")
    assert restore_online_semantics(source.root,dest)
    assert dest.state["working_landmarks"] == source.state["working_landmarks"]
    assert dest.state["working_regions"] == source.state["working_regions"]
    assert dest.state["geometry"] == {}
    assert dest.state["phase"] == "explore_task"
    assert dest.state["run_id"] != source.state["run_id"]
    assert source.events.read_bytes() == old_bytes

def test_restore_rejects_another_scene(tmp_path):
    import pytest
    source = MapKnowledgeState(tmp_path/"source", "a", {}, "sensor")
    dest = MapKnowledgeState(tmp_path/"destination", "b", {}, "sensor")
    with pytest.raises(ValueError, match="identity mismatch"):
        restore_online_semantics(source.root,dest)
