"""Semantic trust is distinct from a geometrically verified approach."""
VERIFIED = {"confirmed", "corrected", "gpt_observed"}

def object_trust(obj):
    status = obj.get("status")
    if status == "rejected":
        return "rejected"
    if status in VERIFIED:
        return "verified"
    evidence = obj.get("detector_evidence") or {}
    if (obj.get("requires_gpt_confirmation") or status == "uncertain"
            or evidence.get("tier") == "candidate"):
        return "possible"
    if status == "multi_view_detection" and evidence.get("tier") == "reliable":
        return "reliable"
    # Legacy maps with no detector metadata retain their historically mapped
    # objects; an explicit unconfirmed observation never becomes trusted.
    if not evidence and status in (None, "mapped"):
        return "mapped"
    return "possible"

def usable_object(obj, possible_ids=(), eid=None):
    trust = object_trust(obj)
    return trust != "rejected" and (trust != "possible" or eid in possible_ids)

def semantic_hint(obj):
    trust = object_trust(obj)
    return {"semantic_confidence": trust,
            **({"status":obj.get("status","unconfirmed_detection"),
                "requires_visual_confirmation":True} if trust=="possible" else {})}
