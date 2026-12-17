"""Regression checks for compact visual inputs without weakening identity evidence."""
from cognitive_vln.semantic.landmark_mapping import (
    compact_validation_context, local_projection_required, _batch_evidence,
)
from cognitive_vln.semantic.offline_review_batching import local_batches


def test_compact_context_keeps_exact_mask_refs_but_not_metric_payload():
    info = {"position":[1,2,3], "extent":None,
            "primary_refs":["f:front"],"allowed_refs":["f:front"],
            "observation_surface_evidence":{"f:front":{}},
            "image_layout":[{"image":1,"ref":"f:front","role":"context"},
                            {"image":2,"ref":"f:front","role":"outlined_crop"}]}
    out=compact_validation_context({"a":info},include_metric=False)["a"]
    assert out=={"view_pairs":[["f:front",1,2]]}
    assert compact_validation_context({"a":info})["a"]["position_m"]==[1,2,3]


def test_projection_only_for_actual_risk_and_batch_cost():
    clean={"attributes":[]}
    risky={"attributes":[{"values":{"possible_reflection":True}}]}
    assert not local_projection_required(clean)
    assert local_projection_required(risky)
    assert local_projection_required({"attributes":[],"fusion_geometry_review_required":True})
    evidence={"views":["f"],"view_images":{"f":{}},"survey_pages":[],
              "projected_contexts":[{}]*4}
    frozen={"instances":{"a":clean,"b":clean,"c":risky},
            "evidence":{"a":evidence,"b":evidence,"c":evidence}}
    assert local_batches(frozen,["a","b","c"],
        {"review_views":1,"landmark_local_max_images":4},4)==[["a","b"],["c"]]
