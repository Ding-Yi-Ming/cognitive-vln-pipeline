"""Offline object prompts and semantic admission; geometry is a separate channel."""
import re
from collections import Counter

OBJECT_PROTOCOL = "atomic_objects_text_prompt_v1"

# A portable starting vocabulary, not a closed class set or a list of target
# instructions. Expand it with actual visual mapping cues below.
BASE_OBJECTS = (
    "bed", "bunk bed", "nightstand", "dresser", "wardrobe", "sofa", "armchair",
    "chair", "stool", "bench", "ottoman", "table", "coffee table", "dining table",
    "desk", "side table", "bookshelf", "shelf", "cabinet", "counter", "kitchen island",
    "television", "monitor", "computer", "laptop", "keyboard", "printer", "speaker",
    "remote control", "telephone", "clock", "wall clock", "lamp", "floor lamp",
    "chandelier", "ceiling fan", "fan", "piano", "fireplace", "radiator",
    "refrigerator", "oven", "microwave", "stove", "dishwasher", "sink",
    "coffee machine", "kettle", "toaster", "bowl", "plate", "cup", "mug",
    "bottle", "wine glass", "drinking glass", "pot", "pan", "cutting board", "fruit basket",
    "toilet", "bathtub", "shower", "shower curtain", "mirror", "towel",
    "soap dispenser", "toothbrush", "tissue box", "trash can", "laundry basket",
    "washing machine", "dryer", "vacuum cleaner", "iron", "ironing board",
    "book", "magazine", "picture frame", "painting", "poster", "sculpture",
    "vase", "potted plant", "flowers", "candle", "basket", "box", "suitcase",
    "backpack", "coat rack", "shoe rack", "shoes", "curtain", "blinds",
    "pillow", "cushion", "blanket", "toy", "pool table", "exercise bike",
    "treadmill", "fire extinguisher", "water dispenser", "aquarium",
)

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
ALIASES = {
    "couch": "sofa", "settee": "sofa", "tv": "television", "fridge": "refrigerator",
    "washbasin": "sink", "wash basin": "sink", "garbage can": "trash can",
    "rubbish bin": "trash can",
    "dining chair": "chair", "bedside table": "nightstand", "bedside lamp": "lamp",
    "window curtain": "curtain", "window shade": "blinds", "window shutter": "blinds",
    "vanity sink": "sink", "bathroom sink": "sink", "bathroom vanity": "vanity",
    "kitchen counter": "counter", "bar counter": "counter", "bar stool": "stool",
    "counter stool": "stool", "sectional sofa": "sofa", "canopy bed": "bed",
    "framed artwork": "artwork", "framed painting": "painting", "framed wall art": "wall art",
    "light fixture": "lamp", "pendant light": "lamp", "spotlight": "lamp",
    "cabinetry": "cabinet", "drawer cabinet": "cabinet",
    "sitting area sofa": "sofa", "vanity counter": "vanity",
    "vanity mirror": "mirror", "door mirror": "mirror", "hand towel": "towel",
    "bed canopy": "bed",

}
# Preserve meaningful multiword nouns in the starting vocabulary (e.g. wall
# clock, floor lamp); visual qualifiers are not new detector classes.
OBJECT_EXCEPTIONS = {"picture frame", "bed frame", "wall art"}
MODIFIERS = frozenset("""
    red blue green white black brown yellow gray grey beige orange pink purple
    dark light bright striped painted decorative upholstered tufted illuminated
    curved round rectangular long short large small double single two three
    glass wooden wood stone metal frosted tiled open narrow
    bedroom bathroom kitchen living dining media room bedside
    mounted wall ceiling recessed pendant framed sectional canopy
""".split())
PLURALS = {
    "chairs":"chair", "armchairs":"armchair", "curtains":"curtain",
    "stools":"stool", "cabinets":"cabinet", "tables":"table", "lamps":"lamp",
    "counters":"counter", "mirrors":"mirror", "lights":"light",
    "spotlights":"spotlight", "shutters":"shutter", "drawers":"drawer",
}
HAZARD_CLASSES = ("swimming pool", "water surface", "water", "glass door",
                  "glass wall", "glass partition", "glass panel")


def normalize_label(label):
    if not isinstance(label, str):
        return ""
    return " ".join(label.lower().replace("_", " ").replace("-", " ").split())


def object_category(label):
    """Accept open noun phrases; reject redundant region/structure/property labels."""
    name = normalize_label(label)
    if not name or len(name) > 64 or len(name.split()) > 5:
        return None
    if not re.fullmatch(r"[a-z0-9]+(?:[ '][a-z0-9]+)*", name):
        return None
    if name in BASE_OBJECTS or name in OBJECT_EXCEPTIONS:
        return name
    if (name in NON_OBJECT_PHRASES or
            (name.split()[-1] in NON_OBJECT_HEADS and not name.endswith(("picture frame","bed frame")))
            or re.search(r"\b(?:unknown|unidentified|unclassified|unspecified|uncertain|with|behind|beside|left|right|near|through)\b", name)):
        return None
    words=name.split()
    words[-1]=PLURALS.get(words[-1],words[-1])
    name=" ".join(words)
    if name in ALIASES:
        return ALIASES[name]
    # Match the most specific known noun after removing only leading visual
    # modifiers. Unknown independent nouns remain open-vocabulary candidates.
    while len(words)>1 and words[0] in MODIFIERS:
        if " ".join(words) in BASE_OBJECTS or " ".join(words) in OBJECT_EXCEPTIONS:
            break
        words.pop(0)
    name=" ".join(words)
    if name in NON_OBJECT_PHRASES or name.split()[-1] in NON_OBJECT_HEADS and name not in OBJECT_EXCEPTIONS:
        return None
    # Generic "seating" often refers to the room or an entire furniture group.
    if name in {"seating","seat","light","lighting","worktop","shade"}:
        return None
    return ALIASES.get(name, name)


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
    base = mapping.get("detector_classes", BASE_OBJECTS)
    if not isinstance(base, (list, tuple)) or not base:
        raise ValueError("mapping.detector_classes must be a nonempty list of object names")
    classes = list(dict.fromkeys(c for label in base if (c := object_category(label))))
    extras = Counter(c for label in observed_cues(traces, frames) if (c := object_category(label)))
    classes.extend(c for c in sorted(extras, key=lambda c: (-extras[c], c)) if c not in classes)
    if not classes:
        raise ValueError("no valid independent object categories for mapping")
    return classes


def detector_request(image, weights, classes, **kwargs):
    request = {"image": str(image), **kwargs}
    if not str(weights).endswith("-pf.pt"):
        request["classes"] = list(classes)
    return request


def filter_detections(response, permitted=None):
    """Archive excluded records separately; never turn them into approach nodes."""
    kept, excluded = [], []
    allowed = set(permitted) if permitted is not None else None
    for row in response.get("detections", []):
        category = object_category(row.get("category"))
        if category is None or (allowed is not None and category not in allowed):
            excluded.append(row)
        else:
            kept.append({**row, "category": category})
    return {**response, "detections": kept}, excluded
