"""Required SAM is driven by GPT's navigation landmarks, not physical size."""
from cognitive_vln.mapping.landmark_measurement import required_measurements, distinct_view_refs
from cognitive_vln.mapping.landmark_discovery import online_detection_category
from cognitive_vln.mapping.online_perception import OnlinePerception
from cognitive_vln.mapping.agent_prompts import JOINT_PROMPT, PERCEPTION_EVENT

def view(x, ref=None):
    out={"source":"measured_capture","rgb_sha256":"rgb","depth_sha256":"depth",
         "camera_pose_world":{"position":[x,0.,0.],"rotation_xyzw":[0.,0.,0.,1.]},
         "camera_intrinsics":{"fx":1.}}
    if ref:out["canonical_ref"]=ref
    return out

def landmark(category,refs,**kw):
    return {"semantic_status":"gpt_assessed","proposed_category":category,
            "image_points":{r:[.4,.5] for r in refs},"geometry_status":"pending",
            "importance":"medium","requested_detection":False,**kw}

def fixture():
    return {"evidence_index":{"a":view(0.),"alias":view(0.,"a"),"near":view(.01),
                              "b":view(.4),"c":view(.8),"d":view(1.2)},
            "working_landmarks":{},"joint_decisions":{},"perception_results":[],"entities":{}}

def test_all_navigation_landmarks_are_required_without_gpt_flag_or_size_gate():
    s=fixture()
    s["working_landmarks"]={"sign":landmark("sign",["a"]),"rug":landmark("area rug",["a"]),
        "rail":landmark("towel rail",["a"]),"chair":landmark("chair",["a"]),
        "wall":landmark("wall",["a"]),"uncertain":landmark("chair",["b"],semantic_status="unresolved")}
    jobs=required_measurements(s)
    assert len(jobs)==1 and jobs[0]["required_landmark_measurement"]
    assert set(jobs[0]["requested_categories"])=={"sign","area rug","towel rail","chair"}

def test_batch_canonical_and_near_duplicate_views_but_keep_multiview():
    s=fixture();s["working_landmarks"]={"sign":landmark("sign",["a","alias","near","b","c","d"]),
      "chair":landmark("chair",["alias","b"])}
    jobs=required_measurements(s)
    assert [x["frame_refs"][0] for x in jobs]==["alias","b","c"] or [x["frame_refs"][0] for x in jobs]==["a","b","c"]
    assert len(jobs)==3 and set(jobs[0]["requested_categories"])=={"chair","sign"}
    assert distinct_view_refs(["a","alias","near","b","c"],s["evidence_index"])==["a","b","c"]

def test_pending_and_completed_are_not_repeated_and_fusion_can_get_more_views():
    s=fixture();s["working_landmarks"]={"sign":landmark("sign",["a","b","c","d"])}
    jobs=required_measurements(s)
    s["joint_decisions"]={"x":{"perception_plan":[{"request_id":str(n),"request":j} for n,j in enumerate(jobs)]}}
    assert required_measurements(s)==[]
    s["perception_results"]=[{"request_id":str(n),"request":j,"status":"observed",
       "views":[{"ref":j["frame_refs"][0],"category_status":{"sign":"completed"}}]} for n,j in enumerate(jobs)]
    assert [j["frame_refs"] for j in required_measurements(s)]==[["d"]]
    s["working_landmarks"]["sign"].update(geometry_status="online_localized",measurement_view_count=3)
    assert required_measurements(s)==[]

def test_directed_out_of_vocabulary_labels_and_background():
    worker=object.__new__(OnlinePerception)
    for label in ("area rug","decorative screen","towel rail","door"):
        assert online_detection_category(label)==label
        assert label in worker._classes({"requested_categories":[label],"directed_landmark_categories":[label]})
    assert online_detection_category("wall") is None
    assert "wall" not in worker._classes({"requested_categories":["wall"],"directed_landmark_categories":["wall"]})

def test_prompt_distinguishes_navigation_value_from_size():
    assert "irrespective of navigation importance or size" in JOINT_PROMPT
    assert "ALL clearly recognizable independent objects" in PERCEPTION_EVENT
    assert "Do not seek a fixed number of views" in PERCEPTION_EVENT


def test_small_mask_exception_requires_actual_matching_gpt_point():
    from cognitive_vln.mapping.landmark_measurement import directed_mapping_proposals
    from cognitive_vln.sam31_detector import UNLABELED
    s=fixture()
    s["working_landmarks"]={"rail":landmark("towel rail",["a"])}
    good={"category":UNLABELED,"proposal_hint":"towel rail","proposal_source":"text",
          "polygon":[[.39,.49],[.41,.49],[.41,.51],[.39,.51]]}
    other={**good,"polygon":[[.1,.1],[.2,.1],[.2,.2],[.1,.2]]}
    wrong={**good,"proposal_hint":"sign"}
    active,_=directed_mapping_proposals({"class_agnostic":True,"detections":[good,other,wrong]},
                                       [],["towel rail","sign"],s,"a")
    assert active["detections"][0]["gpt_navigation_point_categories"]==["towel rail"]
    assert all("gpt_navigation_point_categories" not in x for x in active["detections"][1:])
