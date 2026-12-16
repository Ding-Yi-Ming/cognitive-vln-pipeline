"""Open-vocabulary semantic proposals; map only supported SAM prompts."""
def is_background_category(label):
    from .object_vocabulary import normalize_label
    return normalize_label(label) in {"wall","walls","floor","floors","ceiling","ceilings","generic wall surface","generic floor surface","generic ceiling surface","ordinary background texture"}


def normalize_detection_category(label):
    from .object_vocabulary import BASE_OBJECTS,normalize_label,known_object_category,object_category
    from .official_object_terms import FINE_OBJECT_PARENTS,OFFICIAL_FAMILY_HINTS
    if not isinstance(label,str):return None
    name=normalize_label(label)
    if is_background_category(name):return None
    if name in BASE_OBJECTS:return name
    # Keep GPT fine semantics separate; these unambiguous descriptive
    # phrases select an existing detector prompt, not an object relabel.
    descriptive={"four poster bed":"bed","four-poster bed":"bed","canopy bed":"bed",
                 "sunburst mirror":"mirror","glass dining table":"dining table","glass coffee table":"coffee table",
                 "curved sofa":"sofa","curved sectional sofa":"sofa","sectional sofa":"sofa","breakfast counter":"counter"}
    for candidate in (known_object_category(name),object_category(name),FINE_OBJECT_PARENTS.get(name),OFFICIAL_FAMILY_HINTS.get(name),descriptive.get(name)):
        if candidate in BASE_OBJECTS:return candidate
    return None

# The online GPT-directed prompts supplement, not replace, the fixed offline vocabulary.
def online_detection_category(label):
    standard=normalize_detection_category(label)
    if standard:return standard
    if not isinstance(label,str) or is_background_category(label):return None
    from .object_vocabulary import normalize_label,object_category
    import re
    name=normalize_label(label)
    special={"entrance door":"door","entry door":"door","area rug":"area rug",
             "decorative screen":"decorative screen","towel rail":"towel rail",
             "door":"door","doorway":"doorway","glass partition":"glass partition",
             "frosted glass partition":"frosted glass partition","glass door":"glass door"}
    if name in special:return special[name]
    if re.fullmatch(r"[a-z0-9]+(?:[ '’-][a-z0-9]+){0,4}",name) and object_category(name):
        return name
    return None
