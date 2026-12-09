"""Offline object prompts and semantic admission; geometry is a separate channel."""
import re
from collections import Counter

from .landmark_tiers import CORE_OBJECTS, CORE_REVIEW_SUBTYPES

from .official_object_terms import (PREFERRED_LABELS, FINE_OBJECT_PARENTS, FINE_SYNONYMS,
                                    OFFICIAL_LABEL_SOURCES, SOURCE_URLS, SOURCE_BLOBS,
                                    ADDITIONAL_OFFICIAL_OBJECTS, OFFICIAL_SYNONYMS, OFFICIAL_FAMILY_HINTS)

OBJECT_PROTOCOL = "atomic_objects_text_prompt_v1"

# Historical 212-class inventory; all of its concepts and language forms are retained.
LEGACY_BASE_OBJECTS = (
    # furniture
    "bed", "table", "cabinet", "sofa", "chair", "stool", "bench", "desk", "shelf", "counter",
    "rack", "crib", "stand", "altar",
    # electronics lighting
    "television", "monitor", "computer", "laptop", "keyboard", "printer", "speaker",
    "remote control", "telephone", "clock", "lamp", "chandelier", "fan", "projector",
    "projection screen", "computer mouse", "tablet", "router", "power strip",
    "electrical outlet", "light switch", "thermostat", "air conditioner", "heater",
    "extension cord", "headphones", "camera", "microphone", "video game console",
    # kitchen appliances
    "refrigerator", "oven", "microwave", "stove", "dishwasher", "sink", "coffee machine",
    "kettle", "toaster", "blender", "range hood", "rice cooker", "food processor",
    "water dispenser", "air fryer", "coffee grinder", "mixer", "electric grill",
    # kitchen objects
    "bowl", "plate", "cup", "bottle", "drinking glass", "pot", "pan", "cutting board",
    "basket", "teapot", "pitcher", "jar", "box", "tray", "utensil holder", "knife block",
    "knife", "fork", "spoon", "chopsticks", "spatula", "ladle", "colander", "paper towel roll",
    "fruit", "cutlery", "napkin", "tablecloth", "tin can", "food",
    # bathroom
    "toilet", "bathtub", "shower", "curtain", "mirror", "towel", "soap dispenser",
    "toothbrush", "tissue box", "toilet paper", "paper towel dispenser", "soap", "toothpaste",
    "faucet", "shower head", "toilet brush", "hair dryer", "rug", "weighing scale", "bag",
    "comb", "razor", "plunger",
    # cleaning laundry
    "trash can", "washing machine", "dryer", "vacuum cleaner", "iron", "ironing board", "mop",
    "broom", "dustpan", "bucket", "clothes hanger",
    # decoration
    "book", "picture", "sculpture", "vase", "plant", "flowers", "candle", "blinds", "ornament",
    "calendar", "board", "sign", "flower pot", "candle holder", "fountain", "globe", "wreath",
    "ceiling light", "trophy",
    # textiles personal
    "pillow", "blanket", "toy", "shoes", "suitcase", "backpack", "hat", "clothing", "umbrella",
    "gloves", "scarf", "belt", "wallet", "key", "bookend", "mask", "cloth",
    # recreation tools
    "piano", "pool table", "exercise machine", "treadmill", "fire extinguisher", "aquarium",
    "guitar", "violin", "drum", "ping pong table", "foosball table", "dartboard", "dumbbell",
    "bicycle", "skateboard", "ball", "tennis racket", "golf club", "ladder", "hammer",
    "screwdriver", "scissors", "tape measure", "sewing machine", "wheelchair", "walker",
    "stroller", "cat tree", "bird cage", "cart", "car", "rope", "basketball hoop", "cello",
    "saxophone", "trumpet",
    # stationery
    "paper", "folder", "pen", "stapler", "envelope", "tape dispenser", "calculator",
    "pen holder", "paper shredder", "paper cutter",
    # fixtures
    "fireplace", "smoke detector", "fire alarm", "intercom", "doorbell",
)

# Historical 187-class ablation, retained for coverage/comparison only.
# Do NOT use these mappings to rename detector observations.
COARSE_GROUPS = {
    "bed": ("crib",),
    "table": ("altar",),
    "chair": ("stool",),
    "ceiling light": ("chandelier",),
    "blender": ("food processor",),
    "cup": ("drinking glass", "utensil holder", "pen holder"),
    "kettle": ("teapot",),
    "box": ("knife block",),
    "cutlery": ("spatula", "ladle", "chopsticks"),
    "cloth": ("tablecloth", "napkin"),
    "ornament": ("bookend", "wreath"),
    "candle": ("candle holder",),
    "bag": ("backpack",),
    "clothing": ("gloves", "scarf", "belt"),
    "exercise machine": ("treadmill",),
    "paper": ("folder", "envelope"),
}
COARSE_CATEGORY = {child: parent for parent, children in COARSE_GROUPS.items() for child in children}
COARSE_BASE_OBJECTS = tuple(dict.fromkeys(COARSE_CATEGORY.get(c, c) for c in LEGACY_BASE_OBJECTS))
PREVIOUS_BASE_OBJECTS = tuple(PREFERRED_LABELS.get(c, c) for c in LEGACY_BASE_OBJECTS) + tuple(FINE_OBJECT_PARENTS)
OFFICIAL_OBJECTS = frozenset(c for c, sources in OFFICIAL_LABEL_SOURCES.items()
                             if sources and set(sources) <= {"RAM", "LVIS", "COCO"})
BASE_OBJECTS = tuple(c for c in PREVIOUS_BASE_OBJECTS if c in OFFICIAL_OBJECTS) + ADDITIONAL_OFFICIAL_OBJECTS
if not set(BASE_OBJECTS) <= OFFICIAL_OBJECTS:
    raise ValueError("default object prompts must have an official reference source")
# Profiles partition the full list; separate fine-label review priority does not
# introduce an extra detector pass or class relabeling.
if len(CORE_OBJECTS) != len(set(CORE_OBJECTS)) or not set(CORE_OBJECTS) <= set(BASE_OBJECTS):
    raise ValueError("core landmarks must be unique members of the official full vocabulary")
if not CORE_REVIEW_SUBTYPES <= set(BASE_OBJECTS) or CORE_REVIEW_SUBTYPES & set(CORE_OBJECTS):
    raise ValueError("review subtypes must be distinct members of the full vocabulary")
DETAIL_OBJECTS = tuple(c for c in BASE_OBJECTS if c not in CORE_OBJECTS)
VOCABULARY_TIERS = {"full": BASE_OBJECTS, "core": CORE_OBJECTS, "detail": DETAIL_OBJECTS}
VOCABULARY_REVISION = "strict_official_reference_objects_v6_semantic_importance"

# Structure, surfaces and region names are not independent navigation items.
# Match the head noun, not a substring: wall clock, floor lamp and kitchen
# cabinet are valid independently localized objects.
NON_OBJECT_HEADS = frozenset("""
    interior interiors exterior exteriors scene scenes room rooms area areas
    space spaces environment environments hallway hallways corridor corridors
    furniture furnishings decor decoration decorations design appearance
    landing landings lobby lobbies foyer foyers kitchen kitchens bedroom bedrooms
    bathroom bathrooms restroom restrooms garage garages balcony balconies
    basement basements attic attics patio patios porch porches
    floor floors flooring wall walls wallpaper ceiling ceilings
    surface surfaces material materials texture textures tile tiles carpet carpets
    rug rugs mat mats color colors colour colours
    door doors doorway doorways entrance entrances exit exits opening openings
    passage passages partition partitions divider dividers window windows
    stairs stair staircase staircases stairway stairways stairwell stairwells
    steps step ramp ramps railing railings handrail handrails banister banisters
    beam beams column columns pillar pillars roof roofs
    aisle aisles threshold thresholds frame frames jamb jambs corner corners
    strip strips edge edges panel panels enclosure enclosures post posts rail rails
    fittings fitting end ends seating vent vents
    water pool pools glass paint plaster concrete marble wood hardwood brick ceramic metal granite
""".split())
NON_OBJECT_PHRASES = {
    "indoor", "indoors", "outdoor", "outdoors", "home", "house", "building",
    "wood", "hardwood", "marble", "concrete", "brick", "ceramic", "metal",
    "white", "black", "red", "blue", "green", "brown", "grey", "gray",
    "dark brown", "light brown", "white painted", "wood grain",
    "glass panel", "glass barrier", "door frame", "window frame", "door handle",
    "door knob", "baseboard", "skirting board", "wall corner", "living space",
}
# Many raw dataset names map to the same visible type. The map records the
# canonical type only, never asserts the specific subtype from a synonym.
ALIAS_GROUPS = {
    "air conditioner": (
        "ac unit", "air conditioning unit",
    ),
    "altar": (
        "altar table",
    ),
    "aquarium": (
        "fish aquarium", "fish tank",
    ),
    "backpack": (
        "rucksack",
    ),
    "bag": (
        "briefcase", "duffel bag", "garbage bag", "hand bag", "handbag", "luggage bag",
        "paper bag", "plastic bag", "purse", "shopping bag", "toiletry bag", "tote bag",
        "trash bag",
    ),
    "ball": (
        "basketball",
    ),
    "basket": (
        "fruit basket", "hamper", "laundry basket", "laundry hamper",
    ),
    "basketball hoop": (
        "basketball net", "basketball rim",
    ),
    "bathtub": (
        "bath", "bath tub", "hot tub", "jacuzzi", "tub",
    ),
    "bed": (
        "bed canopy", "bed frame", "bedframe", "bedstead", "bunk bed", "canopy bed", "cot",
        "daybed", "footboard", "headboard", "hospital bed", "pet bed",
    ),
    "bench": (
        "church bench", "church pew", "pew", "weight bench", "window seat",
    ),
    "bicycle": (
        "bike",
    ),
    "blanket": (
        "bed sheet", "bedding", "bedspread", "comforter", "duvet", "quilt", "sheet",
    ),
    "blinds": (
        "window shade", "window shutter",
    ),
    "board": (
        "black board", "blackboard", "bulletin board", "bulletin boards", "chalkboard",
        "clipboard", "display board", "message board", "notice board", "noticeboard", "pinboard",
        "white board", "whiteboard",
    ),
    "book": (
        "books", "catalog", "diary", "magazine", "newspaper", "notebook", "notepad", "phone book",
        "photo album", "photograph album", "textbook", "writing pad",
    ),
    "bottle": (
        "cleaner bottle", "cleaning bottle", "cosmetic bottle", "detergent", "detergent bottle",
        "glass bottle", "perfume bottle", "plastic bottle", "shampoo", "shampoo bottle",
        "soap bottle", "water bottle", "wine bottle",
    ),
    "bowl": (
        "fruit bowl", "pet bowl",
    ),
    "box": (
        "cardboard box", "cd case", "container", "crate", "desk organizer", "dog crate",
        "file box", "file organizer", "first aid box", "first aid kit", "food container",
        "guitar case", "instrument case", "lunch box", "mail box", "mailbox", "mailboxes",
        "medicine box", "plastic box", "shoe box", "storage bin", "storage box",
        "storage container", "tool box", "toolbox", "wooden box",
    ),
    "cabinet": (
        "armoire", "bathroom cabinet", "bedside cabinet", "bureau", "cabinetry", "cabinets", "chest",
        "chest of drawers", "china cabinet", "closet cabinet", "credenza", "cupboard",
        "curio cabinet", "display cabinet", "drawer", "drawer cabinet", "drawers", "dresser",
        "file cabinet", "filing cabinet", "kitchen cabinet", "media cabinet", "sideboard",
        "storage chest", "wall cabinet", "wardrobe", "wardrobe closet",
    ),
    "camera": (
        "security camera",
    ),
    "candle holder": (
        "candle stick",
    ),
    "car": (
        "automobile", "truck", "van", "vehicle",
    ),
    "cart": (
        "hand truck", "rolling cart", "serving cart", "shopping cart", "trolley", "utility cart",
    ),
    "ceiling light": (
        "ceiling lights",
    ),
    "cello": (
        "violoncello",
    ),
    "chair": (
        "accent chair", "arm chair", "armchair", "bean bag", "computer chair", "desk chair",
        "dining chair", "folding chair", "folding chairs", "gaming chair", "lounge chair",
        "office chair", "recliner", "reclining chair", "rocking chair", "sofa chair",
        "swivel chair",
    ),
    "clock": (
        "alarm clock", "grandfather clock", "mantel clock", "wall clock",
    ),
    "cloth": (
        "drop cloth", "fabric cloth",
    ),
    "clothes hanger": (
        "coat hanger",
    ),
    "clothing": (
        "bathrobe", "blouse", "clothes", "coat", "dress", "garment", "jacket", "jeans", "pants",
        "robe", "shirt", "suit", "sweater", "t shirt", "trousers", "tshirt", "uniform",
        "white robes",
    ),
    "coffee machine": (
        "coffee maker", "coffee pot",
    ),
    "computer": (
        "computer tower",
    ),
    "computer mouse": (
        "mouse",
    ),
    "counter": (
        "bar counter", "bathroom counter", "bathroom vanity", "breakfast bar", "closet island",
        "counter top", "countertop", "island", "kitchen counter", "kitchen island", "vanity",
        "vanity counter", "worktop",
    ),
    "cup": (
        "glass cup",
        "coffee cup", "coffee mug", "mug", "tea cup", "teacup",
    ),
    "curtain": (
        "curtains", "drape", "drapery", "shower curtain", "shower curtains", "wall hanging",
        "window curtain",
    ),
    "cutlery": (
        "utensils",
    ),
    "cutting board": (
        "chopping board",
    ),
    "desk": (
        "computer desk", "reception desk", "workstation", "writing desk",
    ),
    "dishwasher": (
        "dish washer",
    ),
    "doorbell": (
        "door bell",
    ),
    "drinking glass": (
        "goblet", "tumbler", "water glass", "wine glass", "wineglass",
    ),
    "dryer": (
        "tumble dryer",
    ),
    "dumbbell": (
        "dumbbells",
    ),
    "electrical outlet": (
        "electrical socket", "outlet", "plug socket", "power outlet", "power plug", "power socket",
        "receptacle", "socket",
    ),
    "exercise machine": (
        "elliptical", "elliptical machine", "elliptical trainer", "exercise bike",
        "exercise equipment", "exercising machine", "fitness machine", "gym equipment",
        "rowing machine", "stationary bike", "weight machine",
    ),
    "fan": (
        "ceiling fan",
    ),
    "faucet": (
        "tap",
    ),
    "fire alarm": (
        "firealarm",
    ),
    "flower pot": (
        "flowerpot", "plant pot", "planter", "planter pot",
    ),
    "flowers": (
        "bouquet", "floral arrangement", "flower", "flower arrangement", "flower bouquet",
    ),
    "folder": (
        "folder file",
    ),
    "food": (
        "bread", "cake", "cookie", "sandwich", "snack",
    ),
    "fruit": (
        "apple", "banana", "grapes", "lemon", "orange", "peach", "pear",
    ),
    "hair dryer": (
        "hairdryer",
    ),
    "heater": (
        "heater radiator", "radiator",
    ),
    "lamp": (
        "bedside lamp", "desk lamp", "floor lamp", "light fixture", "pendant lamp",
        "pendant light", "sconce", "spotlight", "table lamp",
    ),
    "light switch": (
        "electrical switch", "light switch plate", "light switches", "lightswitch",
        "lightswitches", "switch plate",
    ),
    "mask": (
        "face mask",
    ),
    "microwave": (
        "microwave oven",
    ),
    "mirror": (
        "door mirror", "vanity mirror",
    ),
    "monitor": (
        "computer monitor",
    ),
    "ornament": (
        "centerpiece", "decorative item", "decorative object", "knickknack", "trinket",
    ),
    "oven": (
        "conventional oven",
    ),
    "pan": (
        "frying pan",
    ),
    "paper": (
        "document", "notepaper", "paper sheet",
    ),
    "paper cutter": (
        "guillotine paper cutter", "paper trimmer",
    ),
    "paper towel dispenser": (
        "paper dispenser", "tissue dispenser", "toilet paper dispenser",
        "toilet seat cover dispenser",
    ),
    "paper towel roll": (
        "kitchen roll", "paper towel", "paper towels",
    ),
    "pen": (
        "ballpoint pen", "felt tip pen", "marker", "marker pen", "pencil",
    ),
    "piano": (
        "electric piano", "grand piano", "keyboard piano", "upright piano",
    ),
    "picture": (
        "abstract art", "art print", "artwork", "canvas", "framed art", "framed artwork",
        "framed painting", "framed photo", "framed picture", "framed wall art", "painting",
        "photo", "photo frame", "photograph", "picture frame", "picture frames", "portrait",
        "poster", "print", "wall art", "wall picture",
    ),
    "pillow": (
        "cushion", "throw pillow",
    ),
    "ping pong table": (
        "table tennis table",
    ),
    "pitcher": (
        "jug", "water jug", "water pitcher",
    ),
    "plant": (
        "artificial plant", "bonsai", "cactus", "fake plant", "fern", "flowering plant",
        "houseplant", "indoor plant", "palm", "potted flower", "potted plant", "potted tree",
    ),
    "plate": (
        "decorative plate", "dinner plate",
    ),
    "plunger": (
        "rubber plunger", "toilet plunger",
    ),
    "pool table": (
        "billiard table", "billiards table", "snooker table",
    ),
    "pot": (
        "cooking pot", "saucepan",
    ),
    "printer": (
        "copier", "copy machine", "fax machine", "photocopier", "printer scanner",
    ),
    "rack": (
        "closet rod", "clothes drying rack", "clothes rack", "clothing rack", "coat rack",
        "coat stand", "curtain rod", "dish rack", "display rack", "drying rack", "hanger rack",
        "paper towel holder", "paper towel rack", "shoe rack", "shower curtain rod",
        "toilet paper holder", "toilet roll holder", "toilet tissue holder", "towel bar",
        "towel rack", "towel rail", "towel ring", "wine rack",
    ),
    "range hood": (
        "extractor hood",
    ),
    "refrigerator": (
        "freezer", "fridge", "fridge freezer", "icebox", "mini fridge", "mini refrigerator",
        "refridgerator",
    ),
    "remote control": (
        "remote", "remote controller", "tv remote",
    ),
    "rope": (
        "cordon rope", "red rope",
    ),
    "rug": (
        "area carpet", "area rug", "area rugs", "bath mat", "bathroom mat", "carpet rug",
        "cowhide", "door mat", "doormat", "floor mat", "floor rug", "mat", "rugs", "runner",
        "throw rug", "yoga mat", "yoga mats",
    ),
    "saxophone": (
        "sax",
    ),
    "sculpture": (
        "figurine", "statue", "statuette",
    ),
    "shelf": (
        "book case", "book shelf", "bookcase", "bookshelf", "shelving", "storage shelf",
        "wall shelf",
    ),
    "shoes": (
        "boots", "flats", "footwear", "sandal", "sandals", "shoe", "slippers", "sneaker",
        "sneakers",
    ),
    "shower": (
        "shower cabin", "shower enclosure", "shower stall",
    ),
    "shower head": (
        "showerhead",
    ),
    "sign": (
        "exit sign", "nameplate", "room number", "signboard", "street sign", "warning sign",
    ),
    "sink": (
        "basin", "bathroom sink", "vanity sink", "wash basin", "wash bowl", "washbasin",
        "washbowl", "washing basin",
    ),
    "smoke detector": (
        "smoke alarm",
    ),
    "soap dispenser": (
        "hand sanitizer dispenser", "liquid soap dispenser", "sanitizer dispenser", "soap pump",
    ),
    "sofa": (
        "corner sofa", "couch", "divan", "love seat", "loveseat", "sectional", "sectional couch",
        "sectional sofa", "settee", "sitting area sofa",
    ),
    "stand": (
        "display stand", "music stand", "pedestal", "tripod",
    ),
    "stool": (
        "bar stool", "barstool", "counter stool", "foot stool", "footstool", "ottoman",
    ),
    "stove": (
        "cook top", "cooktop", "electric range", "gas range", "hob", "range",
    ),
    "stroller": (
        "pram", "pushchair",
    ),
    "suitcase": (
        "luggage",
    ),
    "table": (
        "bedside stand", "bedside table", "breakfast table", "coffee table",
        "coffee tables", "console table", "dining table", "dining tables", "dressing table",
        "end table", "folding table", "night stand", "nightstand", "round table", "side table",
        "tabletop", "work table",
    ),
    "telephone": (
        "cell phone", "cellphone", "landline", "mobile", "mobile phone", "phone", "smart phone",
        "smartphone",
    ),
    "television": (
        "flat screen", "flat screen tv", "t v", "television screen", "television set", "tv",
    ),
    "tin can": (
        "tin",
    ),
    "tissue box": (
        "box of tissue", "box of tissues", "kleenex box", "tissue holder", "tissue paper box",
        "tissues box",
    ),
    "toilet": (
        "commode", "toilet bowl",
    ),
    "toilet paper": (
        "toilet paper roll", "toilet paper rolls", "toilet roll", "toilet rolls", "toilet tissue",
        "toilet tissues",
    ),
    "towel": (
        "bath towel", "cloth towel", "face towel", "hand towel", "hand towels", "wash cloth",
        "washcloth",
    ),
    "toy": (
        "doll", "plush toy", "stuffed animal", "stuffed toy", "teddy bear",
    ),
    "trash can": (
        "bin", "garbage bin", "garbage can", "garbage container", "recycle bin", "recycling bin",
        "rubbish bin", "trash bin", "trashcan", "waste basket", "waste bin", "wastebasket",
        "wastebin",
    ),
    "tray": (
        "dish tray", "food tray", "plastic tray", "serving plate", "serving tray", "soap dish",
    ),
    "trophy": (
        "award", "cup trophy", "medal",
    ),
    "vase": (
        "flower vase",
    ),
    "washing machine": (
        "washer", "washing and drying machine",
    ),
    "water dispenser": (
        "drinking fountain", "water cooler", "water fountain dispenser",
    ),
    "weighing scale": (
        "bathroom scale", "scale",
    ),
}
LEGACY_ALIASES = {alias: category for category, aliases in ALIAS_GROUPS.items() for alias in aliases}

MODIFIERS = frozenset("""
    red blue green white black brown yellow gray grey beige orange pink purple
    dark light bright striped painted decorative upholstered tufted illuminated
    curved round rectangular long short large small double single two three
    glass wooden wood stone metal frosted tiled open narrow
    bedroom bathroom kitchen living dining media room bedside
    mounted wall ceiling recessed pendant framed sectional canopy
""".split())
# Regular and selected irregular plurals of canonical labels and aliases.
# This is a lookup, never a new prompt class.
def _plural(word):
    if word in {"shelf", "knife", "mouse", "cactus", "leaf"}:
        return {"shelf": "shelves", "knife": "knives", "mouse": "mice",
                "cactus": "cacti", "leaf": "leaves"}[word]
    if word.endswith(("s", "sh", "ch", "x", "z")):
        return word + "es"
    if len(word) > 1 and word.endswith("y") and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word + "s"


def _label_forms(name):
    yield name
    words = name.split()
    if words and words[-1] not in {"shoes", "clothes", "blinds", "scissors", "flowers",
                                  "headphones", "gloves", "chopsticks", "clothing", "paper",
                                  "cutlery", "soap", "toothpaste", "tissues"}:
        yield " ".join([*words[:-1], _plural(words[-1])])


LEGACY_KNOWN_OBJECTS = {}
for _alias, _category in LEGACY_ALIASES.items():
    for _form in _label_forms(_alias):
        LEGACY_KNOWN_OBJECTS.setdefault(_form, _category)
for _category in LEGACY_BASE_OBJECTS:
    for _form in _label_forms(_category):
        LEGACY_KNOWN_OBJECTS[_form] = _category
KNOWN_OBJECTS = {form: PREFERRED_LABELS.get(category, category)
                 for form, category in LEGACY_KNOWN_OBJECTS.items()}
for _alias, _category in FINE_SYNONYMS.items():
    for _form in _label_forms(_alias):
        KNOWN_OBJECTS[_form] = _category
# Exact selected types (and their inflections) take precedence over broad aliases.
for _category in PREVIOUS_BASE_OBJECTS:
    for _form in _label_forms(_category):
        KNOWN_OBJECTS[_form] = _category
# Convert only equivalent language names, not broader/narrower types.
KNOWN_OBJECTS = {form: OFFICIAL_SYNONYMS.get(category, category)
                 for form, category in KNOWN_OBJECTS.items()}
for _category in BASE_OBJECTS:
    for _form in _label_forms(_category):
        KNOWN_OBJECTS[_form] = _category
# Preserve the legacy lookup and spelling while recognizing the irregular plural.
KNOWN_OBJECTS["bookshelves"] = "bookshelf"
# Ambiguous TV furniture/attached support is not a synonym of cabinet.
# Preserve the specific semantic label; no extra official detector prompt.
for _alias, _category in {"tv stand": "tv stand", "television stand": "tv stand",
                          "lighting fixture": "light fixture", "window blind": "blind"}.items():
    for _form in _label_forms(_alias):
        KNOWN_OBJECTS[_form] = _category
ALIASES = {form: category for form, category in KNOWN_OBJECTS.items() if form not in BASE_OBJECTS}

# Only genuinely useful broad retrieval relationships, never class equivalences.
OBJECT_PARENTS = {**FINE_OBJECT_PARENTS, **OFFICIAL_FAMILY_HINTS, "stool": "chair", "crib": "bed",
                  "chandelier": "ceiling light", "backpack": "bag",
                  "glove": "clothing", "scarf": "clothing", "belt": "clothing",
                  "treadmill": "exercise machine", "drinking glass": "cup"}


def object_family_terms(label):
    name = known_object_category(label, strip_modifiers=False) or normalize_label(label)
    terms = [name] if name else []
    while name in OBJECT_PARENTS:
        name = OBJECT_PARENTS[name]
        terms.append(name)
    return terms


def object_category_relation(a, b):
    """Exact identity or a soft ancestor/descendant hint; siblings are not equal."""
    a, b = object_family_terms(a), object_family_terms(b)
    if a and b:
        if a[0] == b[0]:
            return "exact"
        if a[0] in b[1:] or b[0] in a[1:]:
            return "family_hint"
    return None


def detector_prompt_candidates(label, vocabulary=BASE_OBJECTS):
    """Exact official prompt or soft family candidates; never an unrelated substitute."""
    allowed = tuple(c for c in vocabulary if c in OFFICIAL_OBJECTS)
    canonical = known_object_category(label) or normalize_label(label)
    if canonical in allowed:
        return [canonical]
    return [c for c in allowed if object_category_relation(canonical, c) == "family_hint"]


def object_prompt_audit(classes):
    """Exact membership in the checked reference tables, not model accuracy."""
    rows = {c: list(OFFICIAL_LABEL_SOURCES.get(c, ())) for c in classes}
    yolo = sum(bool(set(src) & {"RAM", "LVIS", "COCO"}) for src in rows.values())
    actual = set(rows)
    tier = next((name for name, labels in VOCABULARY_TIERS.items() if actual == set(labels)), "custom")
    return {"prompt_count": len(rows), "yolo_reference_count": yolo,
            "vocabulary_tier": tier,
            "landmark_layers": {"core_total": len(CORE_OBJECTS), "detail_total": len(DETAIL_OBJECTS),
                                "full_total": len(BASE_OBJECTS),
                                "review_priority_subtypes": sorted(CORE_REVIEW_SUBTYPES),
                                "active_core": [c for c in CORE_OBJECTS if c in actual],
                                "active_detail_count": len(actual & set(DETAIL_OBJECTS))},
            "non_official_count":len(rows)-yolo, "unindexed_labels": [c for c, src in rows.items() if not src],
            "label_sources": rows, "reference_urls": SOURCE_URLS, "reference_blobs": SOURCE_BLOBS}


HAZARD_CLASSES = ("swimming pool", "water surface", "water", "glass door",
                  "glass wall", "glass partition", "glass panel",
                  "glass shower door", "glass shower partition", "glass railing", "glass window")


def normalize_label(label):
    if not isinstance(label, str):
        return ""
    return " ".join(label.lower().replace("_", " ").replace("-", " ").split())


def known_object_category(label, *, strip_modifiers=True):
    """A known specific or general label; unknowns never become a guessed class."""
    name = normalize_label(label)
    if not name:
        return None
    if name in KNOWN_OBJECTS:
        return KNOWN_OBJECTS[name]
    if not strip_modifiers:
        return None
    words = name.split()
    while len(words) > 1 and words[0] in MODIFIERS:
        words.pop(0)
        if (category := KNOWN_OBJECTS.get(" ".join(words))) is not None:
            return category
    return None


def plausible_object_mention(words, start, end):
    """Exclude a few ambiguous bare words from unstructured instruction lookup."""
    name = " ".join(words[start:end])
    if name == "stand":
        return start > 0 and words[start-1] in {"a", "an", "the", "this", "that", "wooden", "metal"}
    if name in {"locker", "lockers", "storage locker", "storage lockers"}:
        if end < len(words) and words[end] in {"room", "rooms", "area", "areas"}:
            return False
    if name == "bath":
        # A bare "bath" in a route often means a bathroom, not a tub.
        return False
    return True


def mentioned_object_categories(text, *, legacy=False):
    """Known whole-word phrases only; useful as category-level retrieval hints."""
    lookup = LEGACY_KNOWN_OBJECTS if legacy else KNOWN_OBJECTS
    words = re.findall(r"[a-z0-9]+", normalize_label(text))
    i = 0
    while i < len(words):
        for end in range(min(len(words), i + 5), i, -1):
            name = " ".join(words[i:end])
            if name in lookup and plausible_object_mention(words, i, end):
                yield lookup[name]
                i = end
                break
        else:
            i += 1


def object_category(label):
    """Normalize known types; retain independent unknown nouns for opt-in legacy mode."""
    name = normalize_label(label)
    if not name or len(name) > 64 or len(name.split()) > 5:
        return None
    if not re.fullmatch(r"[a-z0-9]+(?:[ '][a-z0-9]+)*", name):
        return None
    if (known := known_object_category(name)) is not None:
        return known
    if (name in NON_OBJECT_PHRASES or name.split()[-1] in NON_OBJECT_HEADS
            or re.search(r"\b(?:unknown|unidentified|unclassified|unspecified|uncertain|with|behind|beside|left|right|near|through)\b", name)):
        return None
    words = name.split()
    while len(words) > 1 and words[0] in MODIFIERS:
        words.pop(0)
    name = " ".join(words)
    if (name in NON_OBJECT_PHRASES or name.split()[-1] in NON_OBJECT_HEADS
            or name in {"seat", "light", "lighting", "shade"}):
        return None
    return name


def observed_cues(traces, frames):
    """Only visual cues linked to acquired views; never parse navigation instructions."""
    for trace in traces:
        for decision in trace.get("decisions", []):
            frame = frames.get(decision.get("frame"), {})
            choice = decision.get("choice", {})
            for view, labels in choice.get("cues", {}).items():
                if view in frame.get("views", {}):
                    yield from labels
            for view, labels in choice.get("survey_cues", {}).items():
                captured = (decision.get("route_survey") or {}).get("frames", {}).get(view)
                if "front" in frames.get(captured, {}).get("views", {}):
                    yield from labels
            if frame.get("views"):
                yield from choice.get("room_features", [])


def prompt_vocabulary(mapping, traces, frames):
    tier = mapping.get("detector_vocabulary_tier", "full")
    if not isinstance(tier, str) or tier not in VOCABULARY_TIERS:
        raise ValueError("mapping.detector_vocabulary_tier must be full, core or detail")
    if tier != "full" and "detector_classes" in mapping:
        raise ValueError("choose a vocabulary tier or detector_classes, not both")
    if tier != "full" and str(mapping.get("detector_weights", "")).endswith("-pf.pt"):
        raise ValueError("core/detail vocabulary tiers require a text-prompt detector")
    base = mapping.get("detector_classes", VOCABULARY_TIERS[tier])
    if not isinstance(base, (list, tuple)) or not base:
        raise ValueError("mapping.detector_classes must be a nonempty list of object names")
    # Explicit overrides are also restricted to the verified indoor subset.
    # A known language alias can select a verified name, never introduce a new prompt.
    classes = []
    for label in base:
        category = object_category(label)
        if not category:
            continue
        raw = normalize_label(label)
        prompt = raw if raw in OFFICIAL_OBJECTS else category
        if prompt not in OFFICIAL_OBJECTS:
            raise ValueError(f"unverified object prompt {label!r}; use a verified official object name")
        if prompt not in classes:
            classes.append(prompt)
    # Fixed default: prompts depend on our inventory/config, not on GPT or task text.
    # Explicit opt-in retains the earlier visual-cue expansion for ablations.
    expand = mapping.get("detector_expand_observed_cues", False)
    if not isinstance(expand, bool):
        raise ValueError("mapping.detector_expand_observed_cues must be a boolean")
    if expand and tier != "full":
        raise ValueError("core/detail vocabulary tiers must remain fixed (disable observed-cue expansion)")
    if expand:
        extras = Counter(c for label in observed_cues(traces, frames)
                         if (c := object_category(label)) in OFFICIAL_OBJECTS)
        classes.extend(c for c in sorted(extras, key=lambda c: (-extras[c], c)) if c not in classes)
    if not classes:
        raise ValueError("no valid independent object categories for mapping")
    return classes


def detector_request(image, weights, classes, **kwargs):
    request = {"image": str(image), **kwargs}
    if not str(weights).endswith("-pf.pt"):
        request["classes"] = list(classes)
    return request


def filter_detections(response, permitted=None, *, preserve_prompt_labels=False):
    """Archive excluded records separately; never turn them into approach nodes."""
    kept, excluded = [], []
    allowed = set(permitted) if permitted is not None else None
    for row in response.get("detections", []):
        raw = normalize_label(row.get("category"))
        normalized = object_category(raw)
        category = (raw if preserve_prompt_labels or (allowed is not None and raw in allowed)
                    else normalized) if normalized is not None else None
        if category is None or (allowed is not None and category not in allowed):
            excluded.append(row)
        else:
            kept.append({**row, "category": category, **({"raw_category": raw} if raw != category and not preserve_prompt_labels else {})})
    return {**response, "detections": kept}, excluded



def sam31_mapping_detections(response, permitted):
    """Range-check all valid SAM proposals, including the per-image display cap.

    The top-N detector response is useful for live grounding, but must not
    crowd out a nearby object in offline mapping before its RGB-D range is known.
    """
    overflow = response.get("max_detections_excluded", [])
    raw = {**response, "detections": [*response.get("detections", []),
           *[{**row, "from_detection_cap": True} for row in overflow]]}
    if response.get("class_agnostic") is True:
        from ..sam31_detector import UNLABELED
        if any(r.get("category") != UNLABELED for r in raw["detections"]):
            raise ValueError("automatic SAM returned a semantic category")
        return raw, []
    return filter_detections(raw, permitted)

