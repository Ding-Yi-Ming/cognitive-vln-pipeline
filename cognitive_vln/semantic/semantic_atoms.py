"""Small, evidence-bound semantic facts; compose labels instead of storing prose."""
import re

from ..mapping.semantic import concepts

REGION_NAMING_PROTOCOL = "atomic_region_names_v1"
GENERIC = {"room", "area", "space"}
ROOM_SYNONYMS = {"theatre room": "theater room",
                 "home cinema": "theater room", "home theater": "theater room",
                 "tv / theater room": "theater room", "washroom": "bathroom",
                 "restroom": "bathroom", "hall": "hallway"}
# A direction relative to the robot or a neighboring room is not an identity.
POSITION_WORDS = re.compile(r"\b(?:left|right|behind|ahead|opposite|beside|next to|in front of|near|through|past|across|adjacent|side of|north|south|east|west)\b", re.I)


def atom(value, max_words=5):
    """Allow open vocabulary noun phrases, not sentences or positional descriptions."""
    return (isinstance(value, str) and 0 < len(value.strip()) <= 64 and
            0 < len(value.split()) <= max_words and
            bool(re.fullmatch(r"[\w]+(?:[ '\-/][\w]+)*", value.strip(), re.UNICODE)) and
            not POSITION_WORDS.search(value) and
            not re.search(r"\b(?:unknown|unclassified|unidentified|uncertain|unspecified)\b", value, re.I) and
            value.strip().casefold() not in {"n/a", "none"})


def room_category(value):
    key = " ".join(value.strip().lower().split()) if isinstance(value, str) else ""
    key = ROOM_SYNONYMS.get(key, key)
    catch_all = re.search(r"\b(?:mixed(?:[- ](?:use|function|functional))?|multi[- ]?functional) (?:room|area|space|zone)\b", key)
    descriptive = re.match(r"(?:small|large|tiny|huge|spacious|narrow|luxurious|cozy|decorated|furnished|carpeted|tiled|brightly lit|window[- ]side) ", key)
    if not atom(key, 4) or "/" in key or catch_all or descriptive or re.search(
            r"\b(?:with|containing|having|and|or|unknown|unclassified|unidentified|uncertain|unspecified)\b", key):
        raise ValueError("region category must be a short room type, or room/area with separate features")
    return key


def room_features(values):
    if not isinstance(values, list) or len(values) > 3 or any(
            not atom(v, 5) or v.strip().casefold() in GENERIC for v in values):
        raise ValueError("region features must be up to three short observed objects or visual features, not positions")
    return list(dict.fromkeys(v.strip().lower() for v in values))


def region_fields(category, features):
    category = room_category(category)
    features = room_features(features)
    if category in GENERIC and not features:
        raise ValueError("a room of uncertain purpose requires at least one observed visual feature")
    # The label is the category alone, even when the room function is unknown.
    # Distinguishing observations belong to features, never to a composed name.
    return {"category": category, "features": features, "label": category}


def region_search_text(region):
    return " ".join([region["category"], region["label"], *region.get("features", [])])


def relevant_features(region, instruction):
    if region["category"] in GENERIC:
        # Preserve legacy comparison packets for old frozen composed labels.
        return list(region.get("features", [])) if region.get("label")==region["category"] else []
    terms = concepts(instruction)
    return [v for v in region.get("features", []) if concepts(v) & terms]


def entity_attributes(obj, instruction):
    """Emit only observed distinguishing attributes that match this instruction."""
    terms = concepts(instruction)
    return {k: v for k, v in obj.get("attributes", {}).items() if concepts(v) & terms}
