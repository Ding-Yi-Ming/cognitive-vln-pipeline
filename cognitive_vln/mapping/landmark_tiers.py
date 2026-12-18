"""Fixed high-value indoor landmark shortlist, drawn from training frequencies.

Families are ordered by the equally weighted R2R-CE, RxR-English and REVERIE
training instruction incidence in docs/object_vocabulary_stats.csv. These are
historical language categories, not measured frequencies of individual fine
detector labels. The small list is a selectable detection experiment, not a
new semantic equivalence or an automatic second inference pass.
"""

# Large furniture/fixtures and highly frequent, visible mid-sized landmarks.
# No room categories (kitchen, bathroom, bedroom, etc.): GPT owns regions.
# sink/toilet/stove/shower denote physical fixtures, not rooms or area types.
# Keep visually useful chair/table/stool subtypes; avoid structural surfaces.
# Include every R2R-CE training top-30 family: sign, vase and flower are
# additionally selected even though they may be small or movable.
# Pool table is explicitly retained as a distinctive large navigation landmark
# despite its lower aggregate frequency. No held-out instructions used.
CORE_LANDMARK_FAMILIES = (
    ("table", ("table", "coffee table", "dining table")),
    ("chair", ("chair", "armchair")),
    ("sofa", ("sofa",)),
    ("picture", ("picture",)),
    ("bed", ("bed",)),
    ("sink", ("sink",)),
    ("cabinet", ("cabinet",)),
    ("mirror", ("mirror",)),
    ("counter", ("counter",)),
    ("plant", ("plant",)),
    ("shelf", ("shelf", "bookshelf")),
    ("television", ("television",)),
    ("lamp", ("lamp",)),
    ("rug", ("runner carpet", "mat")),
    ("toilet", ("toilet",)),
    ("fireplace", ("fireplace",)),
    ("bathtub", ("bathtub",)),
    ("desk", ("desk",)),
    ("curtain", ("curtain",)),
    ("stool", ("stool", "bar stool")),
    ("shower", ("shower",)),
    ("stove", ("stove",)),
    ("bench", ("bench",)),
    ("refrigerator", ("refrigerator",)),
    ("sculpture", ("sculpture",)),
    ("washing machine", ("washing machine",)),
    ("piano", ("piano",)),
    ("pool table", ("pool table",)),
    ("sign", ("sign",)),
    ("vase", ("vase",)),
    ("flowers", ("flower",)),
    # Independent, fixed or distinctive landmarks selected from training
    # incidence and navigation value, not simply the most frequent small items.
    ("oven", ("oven",)),
    ("clock", ("clock",)),
    ("chandelier", ("chandelier",)),
    ("table tennis table", ("table tennis table",)),
    ("fountain", ("fountain",)),
    ("exercise machine", ("treadmill",)),
    ("fire extinguisher", ("fire extinguisher",)),
    ("water dispenser", ("water cooler",)),
)

CORE_OBJECTS = tuple(prompt for _, labels in CORE_LANDMARK_FAMILIES for prompt in labels)

# Importance is a semantic policy, not a detector prompt or identity rule.
# These independent types inherit navigation value without changing their labels.
# Keep parts and incidental small siblings (e.g. picture frame, alarm clock) out.
CORE_SUBTYPE_PARENT = {
    "painting":"picture", "poster":"picture", "side table":"table",
    "nightstand":"table", "dresser":"cabinet", "wardrobe":"cabinet",
    "vanity":"cabinet", "potted plant":"plant", "recliner":"chair",
    "rocking chair":"chair", "office chair":"chair", "table lamp":"lamp",
    "wall lamp":"lamp", "light fixture":"lamp", "bunk bed":"bed",
    "crib":"bed", "wall clock":"clock", "bath mat":"mat",
    "doormat":"mat", "shower curtain":"curtain", "ottoman":"stool",
    "step stool":"stool",
}
CORE_REVIEW_SUBTYPES = frozenset(CORE_SUBTYPE_PARENT)
# Semantic labels outside the official prompt profile:
# rug is the family's general label, floor/ceiling lamps and dining chair
# are independent landmark subtypes. TV stands need their own visual evidence
# and do not become core merely by being associated with a television.
CORE_SEMANTIC_EXTRA = frozenset({"rug", "floor lamp", "ceiling light", "dining chair"})
MANDATORY_GPT_CATEGORIES = frozenset({
    "curtain", "shower curtain", "mirror", "blind", "window blind",
    "cabinet", "dresser", "wardrobe", "tv stand",
    "table", "coffee table", "dining table", "side table", "nightstand",
    "glass table", "glass cabinet", "glass door", "glass panel", "glass partition",
})


def is_core_review_category(category):
    """Single importance policy for semantic tiers, review and coarse nodes."""
    if not category:
        return False
    from .object_vocabulary import known_object_category, normalize_label
    name = known_object_category(category) or normalize_label(category)
    return name in CORE_OBJECTS or name in CORE_REVIEW_SUBTYPES or name in CORE_SEMANTIC_EXTRA


def mandatory_gpt_category(category):
    """Risk list overrides even unanimous Qwen/multi-view agreement."""
    from .object_vocabulary import known_object_category, normalize_label
    name = normalize_label(category)
    canonical = known_object_category(category) or name
    return name in MANDATORY_GPT_CATEGORIES or canonical in MANDATORY_GPT_CATEGORIES

# Definite false categories in the 7dd6c66/a5e1d01 manual SAM audits, plus
# mirror (same physical fixture fragmented across observations). These are
# navigation-risk categories, not detector AP or an expansion of the vocabulary.
SAM_CORE_RISK_OBJECTS = frozenset({
    "desk", "curtain", "sofa", "shelf", "bed", "cabinet", "sink",
    "bathtub", "bench", "fireplace", "lamp", "television", "chair",
    "table", "sculpture", "mirror",
}) & frozenset(CORE_OBJECTS)


# v3 names the class independently; the program derives the category check.
# None of these is independent GPT evidence. Old maps remain readable.
LOCAL_QWEN_VALIDATION_PROTOCOLS = frozenset({
    "sam_single_target_verification_v3",
    "fixed_category_visual_validation_v1",
    "fixed_category_visual_validation_v2_reason_schema",
    "independent_category_visual_validation_v3",
})


def gpt_visual_confirmation(obj):
    """A confirmed status alone is not an auditable visual verdict."""
    if obj.get("status") not in {"confirmed", "corrected", "gpt_observed"}:
        return False
    refs = set(obj.get("evidence_refs") or [])
    review = obj.get("review_evidence")
    # Local VLM review is not an independent GPT verdict. New annotations
    # explicitly requesting external review may enter the candidate layer,
    # but cannot bypass the existing high-value landmark gate.
    requires_external = (obj.get("vlm_annotation") or {}).get("requires_external_review", False)
    annotation = obj.get("vlm_annotation") or {}
    local_only = (annotation.get("validation_protocol") in LOCAL_QWEN_VALIDATION_PROTOCOLS
                  and annotation.get("review_stage") in {"qwen", "siglip2"}
                  and obj.get("gpt_object_review") != "confirmed")
    if not local_only and (not requires_external or obj.get("gpt_object_review") == "confirmed") and (
            isinstance(review, list) and review and all(isinstance(r,str) and r in refs for r in review)):
        return True
    # A validated instance partition already judged both category and identity.
    partition = obj.get("instance_review_evidence")
    if obj.get("gpt_instance_review") in {"merged","kept"} and isinstance(partition,dict) and partition:
        return all(isinstance(values,list) and values and
                   all(isinstance(r,str) and r in refs for r in values)
                   for values in partition.values())
    return False


def local_visual_confirmation(obj):
    """A locally validated label is trusted by the routing policy, not a GPT verdict."""
    ann=obj.get("vlm_annotation") or {}
    checks=ann.get("checks") or {}
    refs=set(ann.get("evidence_refs") or [])
    actual=set(obj.get("evidence_refs") or obj.get("views") or [])
    if ann.get("review_stage") == "siglip2":
        from ..semantic.siglip_review import PROTOCOL
        return (ann.get("semantic_protocol") == PROTOCOL
                and ann.get("validation_protocol") == "sam_single_target_verification_v3"
                and ann.get("local_validation_passed") is True and ann.get("status") == "confirmed"
                and ann.get("requires_external_review") is False and not ann.get("issues")
                and not ann.get("suspect_refs") and checks.get("category_correct") is True
                and bool(obj.get("category")) and ann.get("category") == obj["category"] == ann.get("proposed_category")
                and len(refs) >= 2 and refs <= actual)
    if ann.get("validation_protocol") == "sam_single_target_verification_v3":
        # Keep the three original checks intact. Only a validated correction
        # or a committed mask repair can resolve an explicit negative.
        checks=dict(checks)
        if checks.get("category_correct") is False and ann.get("corrected_category")==ann.get("category"):
            checks["category_correct"]=True
        if checks.get("mask_correct") is False and ann.get("local_mask_repaired") and ann.get("remove_refs"):
            checks["mask_correct"]=True
        label_supported = bool(ann.get("category")) and ann.get("qwen_category")==obj.get("category")==ann["category"]
    elif ann.get("validation_protocol") == "independent_category_visual_validation_v3":
        from ..semantic.local_category_agreement import category_check
        from ..semantic.cross_category_review import PAIR_CORRECTION_PROTOCOL
        label_supported = (ann.get("qwen_category")==obj.get("category")==ann.get("category")
                           and (category_check(ann.get("proposed_category"), ann.get("qwen_category")) is True
                                or ann.get("pair_category_correction")==PAIR_CORRECTION_PROTOCOL))
    else:
        label_supported = ann.get("proposed_category")==obj.get("category")==ann.get("category")
    return (ann.get("validation_protocol") in LOCAL_QWEN_VALIDATION_PROTOCOLS
            and ann.get("local_validation_passed") is True
            and ann.get("review_stage")=="qwen" and ann.get("status")=="confirmed"
            and ann.get("requires_external_review") is False
            and label_supported
            and all(checks.get(k) is True for k in ("category_correct","mask_correct","instance_consistent"))
            and not ann.get("issues") and not ann.get("suspect_refs")
            and bool(refs) and refs<=actual)


def core_risk_needs_visual_review(obj, *, sam31=False):
    """Fail closed for risky SAM landmarks, including maps without a review run."""
    # Enforce the new mandatory rule on newly annotated maps. Do not
    # retroactively downgrade previously exported confirmed maps merely because
    # a newer binary reads them; rerunning annotation performs the new review.
    ann=obj.get("vlm_annotation") or {}
    if (sam31 or str(obj.get("source","")).startswith("sam31")) and ann.get("mandatory_gpt_required"):
        return not gpt_visual_confirmation(obj)
    return ((sam31 or str(obj.get("source","")).startswith("sam31"))
            and (obj.get("category") in SAM_CORE_RISK_OBJECTS or
                 (is_core_review_category(obj.get("category")) and
                  (obj.get("vlm_annotation") or {}).get("requires_external_review", False)))
            and not gpt_visual_confirmation(obj) and not local_visual_confirmation(obj))
