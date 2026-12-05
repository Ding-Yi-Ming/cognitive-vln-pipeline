"""Task-independent GPT review triage; never uses held-out navigation instructions."""
from .evidence_trust import object_trust

# Stable large landmarks and functional fixtures are not deferred simply
# because their evidence is weak. Decorative/secondary objects can still be
# useful when sensor evidence is strong.
SECONDARY = frozenset({"lamp","curtain","picture","sign","vase","flower",
                       "plant","mat","runner carpet","sculpture"})

def low_value_weak(row):
    """Weak secondary proposals are retained as candidates, not certified."""
    if row.get("category") not in SECONDARY:
        return False
    if object_trust(row,apply_core_policy=False) in {"verified","reliable"}:
        return False
    evidence = row.get("detector_evidence") or {}
    # Keep multi-view corroboration and meaningful competing landmark labels.
    competing = set(evidence.get("observed_labels", [])) | set(evidence.get("alternative_labels", []))
    for detection in row.get("detections", []):
        v=detection.get("values", {})
        if v.get("category"):
            competing.add(v["category"])
        competing.update(a["category"] for a in v.get("alternative_categories", [])
                         if isinstance(a, dict) and a.get("category"))
    if any(label not in SECONDARY and label != row.get("category") for label in competing):
        return False
    return evidence.get("independent_winner_views",0) < 2

def review_priority(row):
    """Rank offline evidence, before new mandatory core-label certification.

    The semantic gate is for publishing trustworthy landmarks, not for
    downgrading spatial-review priority of otherwise reliable observations.
    """
    return (low_value_weak(row), object_trust(row,apply_core_policy=False) not in {"verified","reliable"},
            row.get("category") in SECONDARY, not bool(row.get("targets")))
