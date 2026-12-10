from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from cognitive_vln.reasoning import targeted_object_review as review
from cognitive_vln.pipeline.teacher import TeacherError


def obj(category, tier="reliable", status="multi_view_detection", score=.75, ref="f:front"):
    return {"category":category,"status":status,"confidence":score, "position":[0,1,1],
            "targets":[{"node":"n"}],"evidence_refs":[ref],
            "detector_evidence":{"tier":tier,"reasons":["label_disagreement"] if tier=="candidate" else []},
            "detections":[{"frame":ref,"values":{"category":category,"confidence":score,
                "polygon":[[.2,.2],[.8,.2],[.8,.8],[.2,.8]],"depth_supported_pixels":20,"mask_pixels":30}}]}


def test_review_selection_prioritizes_risk_and_ambiguous_core():
    rows={"desk":obj("desk"),"sofa":obj("sofa"),
          "good":obj("picture"),"chair":obj("chair","candidate","unconfirmed_detection",.55),
          "cup":obj("cup","candidate","unconfirmed_detection",.60),
          "old":obj("curtain",status="confirmed")}
    rows["old"]["review_evidence"]=rows["old"]["evidence_refs"]
    selected,reasons=review.review_candidates(rows,"sam31",review.DEFAULTS)
    assert selected==["desk","sofa","chair"]
    assert rows["desk"].get("requires_gpt_confirmation")
    assert rows["sofa"].get("requires_gpt_confirmation")
    assert "audited_reliable_core_error" in reasons["desk"] and "mandatory_core_visual_review" in reasons["sofa"]
    assert "requires_gpt_confirmation" not in rows["good"]
    assert reasons["chair"]==["label_disagreement"]


def test_validate_strict_entity_specific_visual_evidence():
    context={"a":{"category":"desk","views":["f:front"]}}
    valid={"entity_updates":{"a":{"status":"confirmed","evidence_refs":["f:front"]}}}
    assert review.validate_response(valid,context)==valid["entity_updates"]
    for invalid in [
        {"entity_updates":{"fake":{"status":"confirmed","evidence_refs":["f:front"]}}},
        {"entity_updates":{"a":{"status":"rejected","evidence_refs":["unknown:front"]}}},
        {"entity_updates":{"a":{"status":"corrected","category":"table","evidence_refs":["f:front"]}}},
        {"entity_updates":{}},
        {**valid,"new_entities":{}},
    ]:
        with pytest.raises(ValueError):
            review.validate_response(invalid,context)


def test_actual_images_mock_review_changes_only_selected_entities(tmp_path):
    image=tmp_path/"actual.jpg"; Image.new("RGB",(120,120),"#778899").save(image)
    entities={c:obj(c, "candidate", "unconfirmed_detection") for c in ("desk","sofa","curtain")}
    entities["picture"]=obj("picture")
    data={"source":{"scene":"test"},"semantic":{"entities":entities,"regions":{"r":{"category":"kitchen"}}},
          "frames":{"f":{"views":{"front":{"rgb":str(image)}}}}}
    cfg={"review":{"max_output_tokens":1000},"targeted_object_review":{"max_calls":1,"batch_size":3,"navigation_focused":False}}
    verdicts={"desk":"confirmed","sofa":"rejected","curtain":"uncertain"}
    def respond(_prompt,context,images):
        assert set(context["entities"])==set(verdicts)
        assert all(Path(p).is_file() for p in images)
        return {"entity_updates":{eid:{"status":verdicts[eid],"evidence_refs":["f:front"]} for eid in verdicts}}
    with patch.object(review,"MappingTeacher") as teacher:
        teacher.return_value.json_request.side_effect=respond
        audit=review.run_targeted_review(data,tmp_path,cfg,tmp_path/"review","sam31",image_paths={"f:front":image})
    assert audit["status"]=="completed" and audit["requests"]==1
    assert audit["counts"]=={"confirmed":1,"rejected":1,"uncertain":1}
    assert "sofa" not in entities and audit["updates"]["sofa"]["category"]=="sofa"
    assert entities["desk"]["category"]=="desk" and entities["desk"]["status"]=="confirmed"
    assert not entities["desk"]["requires_gpt_confirmation"]
    assert entities["curtain"]["status"]=="uncertain"
    assert entities["picture"]["status"]=="multi_view_detection"
    assert data["semantic"]["regions"]=={"r":{"category":"kitchen"}}
    assert (tmp_path/"review"/"audit.json").is_file()


def test_missing_api_is_audited_without_fabricated_confirmation(tmp_path):
    entities={"desk":obj("desk")}
    entities["desk"]["detections"][0]["values"]["possible_reflection"]=True
    data={"source":{"scene":"test"},"semantic":{"entities":entities}}
    with patch.object(review,"MappingTeacher",side_effect=TeacherError("no credentials")):
        audit=review.run_targeted_review(data,tmp_path,{"review":{"max_output_tokens":1000}},tmp_path/"review","sam31")
    assert audit["status"]=="unavailable" and not audit["updates"]
    assert entities["desk"]["status"]=="multi_view_detection"
    assert entities["desk"]["requires_gpt_confirmation"]

def test_sam_review_risk_list_includes_new_audit_categories():
    from cognitive_vln.mapping.landmark_tiers import CORE_OBJECTS
    assert set(review.RISK_CATEGORIES["sam31"]) == {
        "desk", "bench", "sofa", "bathtub", "stool", "curtain", "mirror",
        "cabinet", "bed", "coffee table", "table", "plant", "toilet",
        "shelf", "lamp", "television", "fireplace",
    }
    assert set(review.RISK_CATEGORIES["sam31"]) <= set(CORE_OBJECTS)
    rows = {c: obj(c, score=.95) for c in ("bed", "coffee table", "table", "plant", "picture")}
    selected, reasons = review.review_candidates(rows, "sam31", review.DEFAULTS)
    assert set(selected) == {"bed","table"}
    assert all(rows[k].get("requires_gpt_confirmation") for k in selected)
    assert all(not row.get("requires_gpt_confirmation") for k,row in rows.items() if k not in selected)
    assert "requires_gpt_confirmation" not in rows["picture"]

