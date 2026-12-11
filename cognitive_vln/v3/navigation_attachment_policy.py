"""Allowed semantic carrier/detail pairs for shared navigation, not identity.

The vocabulary is not modified: every child, including a core landmark,
remains independently searchable. Membership only permits geometry and
visibility verification; it does not infer attachment from category.
"""
from collections import defaultdict

from ..v2.object_vocabulary import BASE_OBJECTS


TABLES = frozenset({"table", "coffee table", "dining table", "side table", "nightstand"})
SEATS = frozenset({"sofa", "chair", "armchair", "bench", "recliner", "rocking chair",
                   "office chair", "stool", "bar stool", "ottoman"})
BEDS = frozenset({"bed", "bunk bed", "crib"})
STORAGE = frozenset({"cabinet", "dresser", "shelf", "bookshelf", "stand"})
WORKTOPS = frozenset({"desk", "counter", "vanity"})
SURFACES = TABLES | STORAGE | WORKTOPS
KITCHEN = TABLES | STORAGE | {"counter"}
WASH = {"sink", "vanity", "counter", "cabinet", "shelf", "bathtub"}

# Ordinary supported objects, fitted components, and containers. Explicit
# fine labels in the official full vocabulary keep their original semantics.
# Standing lamps, wall pictures, separate devices, etc. can only share when
# their actual measured geometry establishes the specified relationship.
ATTACHMENT_GROUPS = (
    ("bedding", {"pillow", "cushion", "blanket"}, BEDS | SEATS),
    ("table textiles", {"tablecloth"}, TABLES | {"altar", "desk", "counter"}),
    ("tabletop decoration",
     {"vase", "flower", "plant", "potted plant", "flowerpot", "lamp", "table lamp",
      "sculpture", "picture", "painting", "picture frame", "ornament", "candle",
      "candle holder", "globe", "trophy", "clock", "alarm clock"},
     SURFACES | {"altar", "piano", "fireplace"}),
    ("plants and containers", {"flower", "plant"}, {"vase", "flowerpot", "potted plant"}),
    ("plant container", {"flowerpot"}, {"potted plant", "plant"}),
    ("electronics",
     {"television", "monitor", "computer", "laptop", "keyboard", "computer mouse",
      "tablet", "printer", "speaker", "telephone", "router", "projector", "camera",
      "microphone", "headphone", "remote control"}, SURFACES),
    ("portable electronics", {"remote control", "tablet", "laptop", "headphone"}, BEDS | SEATS),
    ("reading and desk objects",
     {"book", "paper", "folder", "pen", "stapler", "envelope", "calculator",
      "paper cutter", "scissors", "calendar"}, SURFACES | {"piano"}),
    ("reading on seating", {"book", "paper"}, BEDS | SEATS),
    ("kitchenware",
     {"bowl", "plate", "cup", "bottle", "drinking glass", "pot", "pan", "cutting board",
      "basket", "teapot", "pitcher", "jar", "box", "tray", "knife", "fork", "spoon",
      "chopstick", "spatula", "ladle", "colander", "fruit", "cutlery", "napkin",
      "tin can", "food", "paper towel"}, KITCHEN),
    ("cookware on stove", {"pot", "pan", "kettle"}, {"stove", "grill"}),
    ("small kitchen appliances",
     {"microwave", "coffee machine", "kettle", "toaster", "blender", "rice cooker",
      "food processor", "mixer", "grinder"}, KITCHEN),
    ("fitted sink", {"sink"}, {"counter", "vanity"}),
    ("fitted stove", {"stove"}, {"counter"}),
    ("kitchen storage", {"bottle", "jar", "tin can"}, {"wine rack", "spice rack"}),
    ("dishes and food on a tray",
     {"bowl", "plate", "cup", "drinking glass", "bottle", "fruit", "food", "cutlery",
      "fork", "knife", "spoon", "chopstick", "napkin"}, {"tray"}),
    ("washroom supplies",
     {"towel", "soap dispenser", "soap", "toothbrush", "toothpaste", "hair dryer",
      "comb", "razor", "facial tissue holder", "dispenser", "paper towel",
      "bottle", "cup", "scrubbing brush"}, WASH),
    ("plumbing components", {"faucet"}, {"sink", "bathtub", "counter", "vanity"}),
    ("shower components", {"shower head", "shower curtain", "towel"}, {"shower", "bathtub"}),
    ("toilet supplies", {"toilet paper", "facial tissue holder"}, {"toilet", "vanity", "dispenser"}),
    ("hanging textiles", {"towel", "bathrobe"}, {"towel rack", "coatrack", "wardrobe"}),
    ("personal items",
     {"toy", "shoe", "bag", "backpack", "hat", "clothing", "glove", "scarf",
      "belt", "wallet", "key", "mask", "cloth", "bathrobe", "suitcase"},
     SURFACES | BEDS | SEATS | {"wardrobe"}),
    ("clothes storage",
     {"clothes hanger", "clothing", "hat", "scarf", "bathrobe", "bag", "umbrella"},
     {"wardrobe", "coatrack"}),
    ("laundry", {"clothing", "towel", "blanket", "basket", "box"}, {"washing machine", "ironing board"}),
    ("ironing", {"iron"}, {"ironing board", "counter", "table"}),
    ("games and hobbies", {"ball"}, {"pool table", "table tennis table", "foosball"}),
    ("small tools", {"hammer", "screwdriver", "tape measure", "scissors"}, SURFACES),
)


def _carrier_index():
    index = defaultdict(set)
    for name, children, parents in ATTACHMENT_GROUPS:
        unknown = (set(children) | set(parents)) - set(BASE_OBJECTS)
        if unknown:
            raise ValueError(f"Unknown navigation attachment categories in {name}: {sorted(unknown)}")
        for child in children:
            index[child].update(parents - {child})
    return {child: frozenset(parents) for child, parents in index.items() if parents}


DETAIL_CARRIERS = _carrier_index()
CARRIER_CATEGORIES = frozenset().union(*DETAIL_CARRIERS.values())


# Geometry prompt policy, distinct from the 240-class language vocabulary.
# Only high-risk, non-core carrier details are deferred. Do not infer an
# attachment from a category or create a new landmark from these attributes.
ATTRIBUTE_ONLY_PROMPTS = frozenset({"pillow", "cushion", "blanket", "tablecloth", "picture frame"})
CARRIER_ATTRIBUTE_PARENTS = {
    "cushions": BEDS | SEATS,
    "blanket": BEDS | SEATS,
    "tablecloth": TABLES | {"altar", "desk", "counter"},
    "frame": frozenset({"picture", "painting", "poster", "mirror"}),
}
CARRIER_ATTRIBUTE_PROMPT = """Optional visual_attributes: for a confirmed carrier only, report clearly visible
attached details as short factual noun phrases (e.g. gold cushions, blue blanket,
white tablecloth, ornate wooden frame). Use keys cushions, blanket, tablecloth,
frame; each value is {"value":"gold cushions","evidence_ref":"actual supporting frame:view"}.
Return {} or omit this optional field when nothing is clearly supported. A detail
must actually be on or part of THIS carrier, not merely somewhere nearby. Never
invent a color, count, material, detail or supporting ref. The main category
remains the physical carrier, not a combined descriptive category. These five
detail types are deliberately not standalone geometry prompts in normal mapping.
Do not change geometry or invent new IDs to represent them."""


def validate_carrier_attributes(value, category, refs):
    """Validate optional details independently of the core object's verdict."""
    import re
    from .semantic_atoms import atom
    from ..v2.object_vocabulary import known_object_category, normalize_label
    carrier = known_object_category(category) or normalize_label(category or "")
    if not isinstance(value, dict) or len(value) > len(CARRIER_ATTRIBUTE_PARENTS):
        raise ValueError("invalid visual_attributes mapping")
    nouns = {"cushions": r"\\b(?:cushions?|pillows?)\\b",
             "blanket": r"\\b(?:blankets?|quilts?|duvets?|comforters?|bedspreads?)\\b",
             "tablecloth": r"\\b(?:tablecloths?|table cloths?)\\b",
             "frame": r"\\bframes?\\b"}
    out = {}
    for key, entry in value.items():
        if carrier not in CARRIER_ATTRIBUTE_PARENTS.get(key, ()):
            raise ValueError("detail incompatible with carrier: " + str(key))
        if not isinstance(entry, dict) or set(entry) != {"value", "evidence_ref"}:
            raise ValueError("invalid visual attribute record")
        phrase, ref = entry["value"], entry["evidence_ref"]
        if (not atom(phrase, 5) or not re.search(nouns[key], phrase, re.I)
                or re.search(r"\\b(?:no|not|without|possibly|maybe|likely|or)\\b", phrase, re.I)
                or not isinstance(ref, str) or ref not in refs):
            raise ValueError("unsupported visual attribute or evidence ref")
        out[key] = {"value": phrase.strip().lower(), "evidence_ref": ref}
    return out


def attach_visual_attributes(verdict, value, refs):
    """Bad optional metadata must never erase a valid core landmark."""
    if not value or verdict.get("status") != "confirmed":
        return verdict
    try:
        checked = validate_carrier_attributes(value, verdict.get("category"), refs)
        if checked:
            verdict["visual_attributes"] = checked
    except (ValueError, TypeError) as error:
        verdict["visual_attribute_error"] = str(error)
    return verdict
