"""Independent Qwen classification: closed vocabulary and review-only agreement.

Do not change detector classes, the global taxonomy, or geometry identity gates.
A soft navigation retrieval relationship alone is not evidence of semantic agreement.
"""
from ..v2.object_vocabulary import BASE_OBJECTS, known_object_category, normalize_label

# Alphabetical, identical for every candidate and both review stages. The model
# is never told which of these classes SAM proposed.
REVIEW_CLASSES = tuple(sorted(BASE_OBJECTS))
REVIEW_CLASS_SET = frozenset(REVIEW_CLASSES)
REVIEW_VOCABULARY_PROMPT = "Allowed physical object categories (choose one, or null): " + ", ".join(REVIEW_CLASSES)

# Only broad/specific names that can denote the same physical carrier. Do not
# treat siblings as interchangeable (e.g. armchair vs rocking chair), parts as
# whole objects (picture frame vs picture), or navigation-distinct chair/stool
# as equivalent merely because the retrieval ontology links them.
_COMPATIBLE = {
    "picture": ("painting", "poster"),
    "chair": ("armchair", "recliner", "rocking chair", "office chair", "dining chair"),
    "stool": ("bar stool", "step stool"),
    "table": ("coffee table", "dining table", "side table", "nightstand"),
    "cabinet": ("dresser", "wardrobe"),
    "shelf": ("bookshelf",),
    "lamp": ("floor lamp", "table lamp", "wall lamp"),
    "curtain": ("shower curtain",),
    "plant": ("potted plant",),
    "pillow": ("cushion",),
    "clock": ("wall clock",),
    "bed": ("bunk bed",),
    "mat": ("bath mat", "doormat"),
}
COMPATIBLE_PAIRS = frozenset(frozenset((parent, child))
    for parent, children in _COMPATIBLE.items() for child in children
    if parent in REVIEW_CLASS_SET and child in REVIEW_CLASS_SET)
PROTOCOL = "closed_vocabulary_review_agreement_v1"


def review_category(value):
    """Return a canonical selected class; reject unlisted and unknown concepts."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("invalid independent category")
    name = normalize_label(value)
    canonical = name if name in REVIEW_CLASS_SET else known_object_category(name, strip_modifiers=False)
    if canonical not in REVIEW_CLASS_SET:
        raise ValueError("independent category outside review vocabulary")
    return canonical


def category_agreement(proposed, observed):
    """Exact alias, vetted same-carrier family, mismatch, or unavailable."""
    try:
        a, b = review_category(proposed), review_category(observed)
    except ValueError:
        return None
    if not a or not b:
        return None
    if a == b:
        return "exact"
    if frozenset((a, b)) in COMPATIBLE_PAIRS:
        return "compatible_family"
    return "mismatch"


def category_check(proposed, observed):
    agreement = category_agreement(proposed, observed)
    return None if agreement is None else agreement != "mismatch"
