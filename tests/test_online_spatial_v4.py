from cognitive_vln.semantic.candidate_resolver import resolve_candidates,evidence_fingerprint
from cognitive_vln.semantic.online_spatial_plan import online_region_plan
from cognitive_vln.semantic.instance_lineage import instance_lineage,observation_keys
from cognitive_vln.mapping.token_ledger import deduplicate_images,summarize

def evidence(ref):
    return {"rgb_sha256":"rgb:"+ref,"depth_sha256":"depth:"+ref,
            "camera_pose_world":{"position":[0,0,0]},"camera_intrinsics":{"fx":1},
            "binding_status":"bound","camera_region":"scope_0000"}

def state():
    return {"run_id":"run","revision":0,"working_regions":{},"working_portals":{},
            "working_relations":{},"working_entity_assessments":{},"knowledge_gaps":{},
            "evidence_index":{r:evidence(r) for r in ("f1:front","f2:front","f3:front")}}

def region(ref,action="create_candidate",rid=None,inside=True,category="bedroom"):
    return {"region_action":action,"region_id":rid,"region_category":category,
            "perspective":"camera_inside_candidate" if inside else "visible_only",
            "evidence_refs":[ref],"status":"candidate","features":[]}

def test_visible_only_never_becomes_partition_seed_and_id_is_stable():
    s=state()
    s.update(resolve_candidates(s,"t:1",{"scene_understanding":region("f1:front",inside=False)}))
    rid=next(iter(s["working_regions"]))
    assert not s["working_regions"][rid]["inside_evidence_refs"]
    assert online_region_plan(s,s["evidence_index"],{"scope_0000":{}})[0]=={}
    s.update(resolve_candidates(s,"t:2",{"scene_understanding":region("f2:front","same_region",rid)}))
    assert list(s["working_regions"])==[rid]
    patches,stable,selected,unresolved=online_region_plan(s,s["evidence_index"],{"scope_0000":{}})
    assert stable=={"scope_0000.r001":rid} and selected=={"f2:front"} and not unresolved
    assert patches["scope_0000"]["regions"][0]["category"]=="bedroom"

def test_same_category_rooms_are_distinct_and_conflicting_view_is_unresolved():
    s=state()
    s.update(resolve_candidates(s,"t:1",{"scene_understanding":region("f1:front")}))
    s.update(resolve_candidates(s,"t:2",{"scene_understanding":region("f2:front")}))
    assert len(s["working_regions"])==2
    s.update(resolve_candidates(s,"t:3",{"scene_understanding":region("f1:front")}))
    assert sum(v["semantic_status"]=="unresolved" for v in s["working_regions"].values())==2

def test_changed_evidence_is_not_reused():
    s=state();s.update(resolve_candidates(s,"t:1",{"scene_understanding":region("f1:front")}))
    rows={**s["evidence_index"],"f1:front":{**evidence("f1:front"),"rgb_sha256":"changed"}}
    patches,_,_,unresolved=online_region_plan(s,rows,{"scope_0000":{}})
    assert not patches and unresolved

def test_exact_mask_lineage_and_split_not_confirmed():
    row={"detections":[{"frame":"f1:front","values":{"polygon":[[0,0],[1,0],[1,1]]}}]}
    keys=observation_keys(row)
    current={"online:s1":{"signature":"v","mask_observation_keys":keys}}
    assert instance_lineage({},current,{"e1":row})["online:s1:v"]["canonical_id"]=="e1"
    assert instance_lineage({},current,{"e1":row,"e2":row})["online:s1:v"]["canonical_id"] is None

def test_image_dedup_and_missing_provider_usage(tmp_path):
    a,b,c=(tmp_path/x for x in ("a.jpg","b.jpg","c.jpg"))
    a.write_bytes(b"x");b.write_bytes(b"x");c.write_bytes(b"y")
    unique,aliases=deduplicate_images([a,b,c])
    assert unique==[a,c] and len(aliases)==1
    rows=[{"event":"request","request_id":"1","phase":"online","purpose":"TASK","task":"t","region_id":"r","images":[{"sha256":"x"}],"aliases":aliases},
          {"event":"request","request_id":"2","phase":"offline","purpose":"review","images":[{"sha256":"x"}]},
          {"event":"transport","request_id":"1","status":"ok","usage":{"prompt_tokens":30,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":10}}},
          {"event":"transport","request_id":"2","status":"ok","usage":None}]
    report=summarize(rows)
    assert report["gpt_calls"]==2 and report["input_tokens"]==30 and report["output_tokens"]==5
    assert report["usage_missing_calls"]==1 and report["repeated_image_inputs"]==1
    assert report["cache_read_tokens"]==10 and not report["usage_complete"]


def test_landmark_memory_reuses_explicit_identity_across_new_views():
    s=state()
    a={"visual_description":"curved sofa","proposed_category":"sofa","navigation_role":"route_landmark",
       "importance":"high","reason":"distinctive route cue","requested_detection":False,"status":"candidate",
       "evidence_refs":["f1:front"],"visual_attributes":["curved"]}
    s.update(resolve_candidates(s,"t:1",{"landmark_discovery":[a]}))
    ident=next(iter(s["working_landmarks"]))
    s.update(resolve_candidates(s,"new_task:1",{"landmark_discovery":[{**a,"landmark_id":ident,"evidence_refs":["f2:front"]}]}))
    assert list(s["working_landmarks"])==[ident]
    assert s["working_landmarks"][ident]["evidence_refs"]==["f1:front","f2:front"]
    assert s["working_landmarks"][ident]["canonical_entity_id"] is None
    s.update(resolve_candidates(s,"new_task:2",{"landmark_discovery":[{**a,"landmark_id":ident,"proposed_category":"bed","evidence_refs":["f3:front"]}]}))
    # An explicit GPT identity update is a committed semantic correction.
    assert s["working_landmarks"][ident]["semantic_status"]=="gpt_assessed"
    assert s["working_landmarks"][ident]["proposed_category"]=="bed"
    assert s["working_landmarks"][ident]["semantic_correction_history"][-1]["category"]=="sofa"

def test_exact_relation_reuses_record_across_tasks():
    s=state()
    rel={"subject_id":"entity","relation":"object_region","object_id":"room","evidence_refs":["f1:front"]}
    s.update(resolve_candidates(s,"t1:1",{"spatial_relations":[rel]}))
    s.update(resolve_candidates(s,"t2:1",{"spatial_relations":[{**rel,"evidence_refs":["f2:front"]}]}))
    assert len(s["working_relations"])==1
    assert next(iter(s["working_relations"].values()))["evidence_refs"]==["f1:front","f2:front"]
