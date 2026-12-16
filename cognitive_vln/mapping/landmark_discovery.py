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
