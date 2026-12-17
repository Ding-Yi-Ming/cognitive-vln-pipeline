"""Independent Qwen classification and vetted same-carrier name relations.

Do not change detector classes or the global taxonomy. Post-review name
compatibility is not evidence of geometric identity.
A soft navigation retrieval relationship alone is not evidence of semantic agreement.
"""
from ..mapping.object_vocabulary import BASE_OBJECTS, known_object_category, normalize_label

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
    "rug": ("bath mat", "mat", "runner carpet"),
}
# GPT can return historical semantic names outside SAM/Qwen's closed prompt
# list (e.g. dining chair and rug). Share the vetted name relationships with
# post-review logic without widening the 240-class Qwen vocabulary.
SEMANTIC_COMPATIBLE_PAIRS = frozenset(frozenset((parent, child))
    for parent, children in _COMPATIBLE.items() for child in children)
COMPATIBLE_PAIRS = frozenset(p for p in SEMANTIC_COMPATIBLE_PAIRS if p <= REVIEW_CLASS_SET)
PROTOCOL = "closed_vocabulary_review_agreement_v2_vetted_descriptive_aliases"


def same_carrier_names(a, b):
    """Names may describe the same body, not proof that two IDs are identical."""
    a, b = normalize_label(a), normalize_label(b)
    if a and a == b:
        return True
    a = known_object_category(a, strip_modifiers=False)
    b = known_object_category(b, strip_modifiers=False)
    return bool(a and b and (a == b or frozenset((a, b)) in SEMANTIC_COMPATIBLE_PAIRS))


OPEN_GPT_CATEGORY_PROMPT = ("Name the actual physical object with a short ordinary English noun phrase. "
    "The detector vocabulary is not a whitelist; use the accurate name even when it is new. "
    "Do not invent objects or return instructions, vague fragments or a scene description. "
    "Use null when identity cannot be established.")


def gpt_category(value):
    """Preserve a validated open GPT name; never require detector-list membership."""
    if value is None:
        return None
    from .verified_instance_labeling import _category
    if _category(value) is None:
        raise ValueError("invalid GPT physical object category")
    return normalize_label(value)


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


# These are detector/closed-review equivalents only. They do not rename
# an online GPT category or prove two different instances have the same ID.
_REVIEW_ALIASES={"ceiling light":"light fixture","base cabinet":"cabinet",
                 "sheer curtains":"curtain","sheer curtain":"curtain",
                 "sofa cushion":"cushion","bed pillow":"pillow",
                 "abstract painting":"painting"}

def category_agreement(proposed, observed):
    """Exact alias, vetted same-carrier family, mismatch, or unavailable."""
    try:
        a=review_category(_REVIEW_ALIASES.get(normalize_label(proposed),proposed))
        b=review_category(_REVIEW_ALIASES.get(normalize_label(observed),observed))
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

