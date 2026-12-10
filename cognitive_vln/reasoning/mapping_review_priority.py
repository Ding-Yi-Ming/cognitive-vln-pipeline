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
    if trusted_core_spatial(row) or object_trust(row,apply_core_policy=False) in {"verified","reliable"}:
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
    return (low_value_weak(row), not trusted_core_spatial(row) and object_trust(row,apply_core_policy=False) not in {"verified","reliable"},
            row.get("category") in SECONDARY, not bool(row.get("targets")))


def trusted_core_spatial(row):
    """Potential high-layer core item, independent of its outstanding gates.

    A pending instance/label decision is not evidence that the measured object
    is low-value. Weak single-view proposals still use the ordinary budget.
    """
    from ..mapping.landmark_tiers import is_core_review_category
    return (is_core_review_category(row.get("category")) and row.get("position") is not None
            and row.get("status") != "rejected"
            and (row.get("status") in {"confirmed", "corrected", "gpt_observed"}
                 or (row.get("detector_evidence") or {}).get("tier") == "reliable"))


class SpatialReviewQueue:
    """Ordinary cap plus count-derived coverage and one invalid-response retry.

    Prioritize required IDs. Only required work may use overflow requests;
    never expand the weak/ordinary review budget. Missing images or a valid
    uncertain verdict remain explicit blockers, not reasons to fabricate facts.
    """
    def __init__(self, ordered, required, base_calls, batch_size):
        from collections import deque
        from math import ceil
        ordered=list(ordered)
        self.required=set(required)&set(ordered)
        self.base=base_calls
        self.batch_size=batch_size
        self.initial=deque([k for k in ordered if k in self.required]+
                           [k for k in ordered if k not in self.required])
        self.retries=deque()
        self.retried=set()
        batches=ceil(len(self.required)/batch_size)
        self.limit=max(base_calls,batches)+batches

    def pop(self, number):
        if self.initial and (number<=self.base or self.initial[0] in self.required):
            return self.initial.popleft()
        if self.retries:
            return self.retries.popleft()
        return None

    def retry(self, ids):
        for key in sorted(ids):
            if key in self.required and key not in self.retried:
                self.retried.add(key)
                self.retries.append(key)

    def metrics(self, reviewed, presented, requests, attempts):
        reviewed=set(reviewed);presented=set(presented)
        used=max(requests,attempts)
        return {"mandatory_ids":sorted(self.required),
                "mandatory_count":len(self.required),
                "mandatory_presented_ids":sorted(self.required&presented),
                "mandatory_reviewed_ids":sorted(self.required&reviewed),
                "mandatory_unreviewed_ids":sorted(self.required-reviewed),
                "mandatory_retry_ids":sorted(self.retried),
                "ordinary_max_calls":self.base,"effective_max_calls":self.limit,
                "ordinary_budget_used":min(self.base,used),
                "additional_calls_used":max(0,used-self.base)}
