"""Semantic trust is distinct from a geometrically verified approach."""
from ..mapping.landmark_tiers import core_risk_needs_visual_review, gpt_visual_confirmation

VERIFIED = {"confirmed", "corrected", "gpt_observed"}

def object_trust(obj, *, apply_core_policy=True):
    status = obj.get("status")
    if obj.get("_navigation_only") is True:return "verified"  # internal adapter for the final map; never serialized
    if status == "rejected":
        return "rejected"
    if obj.get("requires_instance_review") or (apply_core_policy and core_risk_needs_visual_review(obj)):
        return "possible"
    # The discovery-first audit may have a usable local label but still
    # require external review. Do not silently promote it to verified.
    annotation = obj.get("vlm_annotation") or {}
    if (annotation.get("protocol") == "vlm_discovery_metric_landmarks_v1"
            and annotation.get("requires_external_review")
            and not gpt_visual_confirmation(obj)):
        return "possible"
    if status in VERIFIED:
        return "verified"
    evidence = obj.get("detector_evidence") or {}
    if (obj.get("requires_gpt_confirmation") or status == "uncertain"
            or evidence.get("tier") == "candidate"):
        return "possible"
    if status == "multi_view_detection" and evidence.get("tier") == "reliable":
        return "reliable"
    # Missing detection provenance is never evidence of reliability.
    return "possible"

def usable_object(obj, possible_ids=(), eid=None):
    trust = object_trust(obj)
    return trust != "rejected" and (trust != "possible" or eid in possible_ids)

def semantic_hint(obj):
    if obj.get("_navigation_only") is True:
        return ({"localization_quality":obj.get("localization_quality","approximate"),"requires_visual_confirmation":True}
                if obj.get("localization_mode")=="semantic_point_only_v1" else {})
    trust = object_trust(obj)
    return {"semantic_confidence": trust,
            **({"localization_quality":obj.get("localization_quality","approximate"),
                "requires_visual_confirmation":True} if obj.get("localization_mode") == "semantic_point_only_v1" else {}),
            **({"status":obj.get("status","unconfirmed_detection"),
                "requires_visual_confirmation":True} if trust=="possible" else {})}
