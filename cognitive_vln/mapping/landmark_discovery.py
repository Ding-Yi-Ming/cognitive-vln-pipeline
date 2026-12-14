"""Open-vocabulary semantic proposals; map only supported SAM prompts."""
def normalize_detection_category(label):
    from .object_vocabulary import BASE_OBJECTS,normalize_label,known_object_category,object_category
    from .official_object_terms import FINE_OBJECT_PARENTS,OFFICIAL_FAMILY_HINTS
    if not isinstance(label,str):return None
    name=normalize_label(label)
    if name in BASE_OBJECTS:return name
    for candidate in (known_object_category(name),object_category(name),FINE_OBJECT_PARENTS.get(name),OFFICIAL_FAMILY_HINTS.get(name)):
        if candidate in BASE_OBJECTS:return candidate
    return None
