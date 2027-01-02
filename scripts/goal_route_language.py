"""Grounded language from the *training* episode only. No model or scoring dependencies."""

import re
from collections import defaultdict

# Keep the specific noun, even when its parent class could also be found on the map.
OBJECTS = """
door doorway doorways doors doorframe
window windows
stairs stair stairs staircase stairway stairwell
arch archway arches archways
rail railing railings banister bannister handrail
pillar pillars column columns
rug rugs carpet carpets mat doormat
sofa sofas couch couches loveseat
chair chairs
armchair armchairs
table tables
bed beds
stool stools barstool barstools
bench benches
plant plants planter planters
vase vases
sculpture statue statues sculptures
picture painting paintings photo photos photograph photographs pictures portrait portraits artwork
fireplace fireplaces
pool
piano
sign signs
cabinet cabinets cupboard cupboards
dresser dressers
bookshelf bookshelves bookcase bookcases
shelf shelves shelving
fridge refrigerator refrigerators
microwave
oven ovens
stove stovetop
island
counter counters countertop countertops
sink sinks washbasin
mirror mirrors
box boxes
tv television
toilet toilets
bathtub tub
shower showers
lamp lamps
chandelier chandeliers
curtain curtains
pillow pillows
desk desks
nightstand nightstands
towel towels
ottoman ottomans
fan
washer
dryer
basket baskets
treadmill
computer laptop
car cars
guitar
dishwasher
light lights
clock clocks
"""
ROOMS = """
bedroom bedrooms
kitchen kitchens
bathroom bathrooms restroom washroom
hallway corridor passageway hall
entryway foyer
office study
closet closets
garage
balcony
patio
laundry
lounge
porch
"""
MULTI = {
    "door way": "door",
    "door frame": "door",
    "double doors": "door",
    "hand rail": "rail",
    "chest of drawers": "dresser",
    "arm chair": "armchair",
    "love seat": "sofa",
    "coffee table": "coffee_table",
    "dining table": "dining_table",
    "dining room table": "dining_table",
    "kitchen table": "kitchen_table",
    "side table": "side_table",
    "end table": "side_table",
    "pool table": "pool_table",
    "night stand": "nightstand",
    "bedside table": "nightstand",
    "bar stools": "stool",
    "bar stool": "stool",
    "kitchen island": "island",
    "counter top": "counter",
    "bath tub": "bathtub",
    "light fixture": "light",
    "washing machine": "washer",
    "trash can": "bin",
    "garbage can": "bin",
    "sitting room": "living room",
    "dining room": "dining room",
    "living room": "living room",
    "family room": "family room",
    "laundry room": "laundry",
    "dining area": "dining room",
    "living area": "living room",
    "meeting room": "meeting room",
    "entry way": "entryway",
    "bath room": "bathroom",
    "bed room": "bedroom",
    "hall way": "hallway",
}
VOCAB = {w: line.split()[0] for line in (OBJECTS + ROOMS).splitlines() for w in line.split()}
VOCAB.update(MULTI)
ROOM = {line.split()[0] for line in ROOMS.splitlines() if line.strip()} | {
    "dining room",
    "living room",
    "family room",
    "meeting room",
}
STRUCTURE = {"door", "window", "stairs", "rail", "pillar", "arch"}
PARENT = {
    "coffee_table": "table",
    "kitchen_table": "table",
    "side_table": "table",
    "dining_table": "table",
    "armchair": "chair",
}
EXTRA = {
    "door": "door frame|door / frame|detached door|sliding door|door back side|bathroom door|closet door",
    "window": "wall window|window frame|window / frame",
    "stairs": "step|staircase|stairs behind",
    "rug": "floor mat|carpet / rug",
    "sofa": "l shape sofa|sofa set",
    "chair": "highchair|office chair|dining chair|lounge chair",
    "table": "standing table|dinner table|reading table|small table|tea table",
    "sink": "sink / basin|vessel sink|toilet sink|washbasin top|water basin",
    "cabinet": "medicine cabinet|bath cabinet|fancy cabinet|wine cabinet",
    "plant": "potted plant|flowering plant",
    "picture": "picture frame|framed picture|photo frame",
    "shelf": "wall shelf|shelf with clutter",
    "tv": "tv screen",
    "lamp": "table lamp|floor lamp",
    "counter": "counter /otherroom|kitchen counter",
    "island": "kitchen island",
    "laundry": "laundry room / mudroom|laundry room",
    "hallway": "corridor / hallway",
    "bathroom": "toilet",
    "closet": "walk in closet",
    "office": "office / study",
}
ALIASES = defaultdict(set)
for key, values in EXTRA.items():
    for value in values.split("|"):
        ALIASES[value].add(key)


def categories(record, room):
    labels = set()
    for label in [record.get("category", ""), record.get("name", ""), *(record.get("aliases") or [])]:
        if not label:
            continue
        key = re.sub("[-_]+", " ", label.lower().strip())
        labels.update(ALIASES.get(key, ()))
        if key in VOCAB:
            labels.add(VOCAB[key])
    labels.update(PARENT[t] for t in list(labels) if t in PARENT)
    return {t for t in labels if (t in ROOM) == room}


NOUN = re.compile(
    r"\b(?:" + "|".join(re.escape(s) for s in sorted(VOCAB, key=lambda x: (-len(x), x))) + r")\b", re.I
)
NONOBJECT = re.compile(
    r"^\s+(?:room|paper|seat|knob|handle|stand|switch|wood|colored|fixture|cover|frame)\b"
)
MOVE = re.compile(
    r"\b(?:(?:turn|veer|bear|go|head|walk|move|proceed|continue|take|make|step|keep|rotate|"
    r"walk straight and turn|turning|going|walking|moving|make a turn|swing|take a turn)"
    r"\s+(?:(?:slight|slightly|a|the|your|sharp|hard|immediate|immediately|directly|"
    r"straight|back|to|rightwards|little|bit|90|degrees|around to)\s+){0,6}"
    r"(?P<direction>left|right|straight|forward|forwards|ahead|backwards|backward|around|back)\b"
    r"|(?P<vertical>upstairs|downstairs)\b"
    r"|(?P<stair>up|down)\s+(?:(?:the|these|a|flight of|set of|wooden|spiral|carpeted)\s+){0,4}"
    r"(?:stairs|steps|stairway|staircase|stairwell)\b)",
    re.I,
)
BEARING = re.compile(
    r"^\s*(?:,?\s*(?:is |will be |are |will remain |should be |will stay ))?"
    r"(?:(?:right |directly |immediately |slightly |just )?(?:on |to |at )"
    r"(?:the |your )(?P<side>left|right)\b(?: hand)?(?: side)?(?: of you)?(?!\s+of)|"
    r"(?:right |directly |just |straight )?(?P<axial>in front of you|ahead of you|behind you|straight ahead)\b)"
)
PRE_BEARING = re.compile(
    r"\b(?P<side>(?:on|to) your (?:left|right)|in front of you|behind you)"
    r"[, ]+(?:(?:there|you|is|will|see|a|the|be|can|find|an|large|small) +){1,8}$"
)
# Do not equate "object on your left" with turning left, nor object-facing with body-facing.
RELATION = re.compile(
    r"\b(?P<kind>in between|between|in front of|behind|(?:on|to) the (?:left|right) of|"
    r"next to|in front|beside|adjacent to|close to|by|past|pass|passing|passed|before|after|near|through|into|"
    r"alongside|across from|facing|towards?|at|to|reach|approach|enter)\s+"
    r"(?:(?:the|an?|this|that|two|three|first|second|last|open|big|large|white|wooden|double|"
    r"black|brown|sliding|tall|red|small|glass|gray|grey|green|blue|long|closed|kitchen|dining) +){0,5}$"
)
NEGATED = re.compile(r"\b(?:avoid|not|never|don.t|ignore|without|instead of)\b[^.!?,;]{0,48}$")


def walk_relation(prefix, relation):
    """A noun can describe another object rather than the traveller's location."""
    if not relation:
        return False
    left = prefix[: relation.start()].rstrip()
    kind = relation["kind"]
    if kind in {"to", "toward", "towards"}:
        return bool(
            re.search(
                r"\b(?:go|going|move|moving|walk|walking|head|heading|proceed|continue|step|travel|"
                r"make your way|take (?:a|one|two|three) steps?)"
                r"(?:\s+(?:forward|forwards|straight|directly|left|right|ahead|over|up|back|down)){0,3}$",
                left,
            )
        )
    if re.search(
        r"\b(?:look|looking|see|facing|face|stare|staring|looks|placed|situated|located|"
        r"hanging|which is|that is|there is|there are|it is|you see|you can see|is|sits|lies)"
        r"(?:\s+(?:right|immediately|just|directly|closely|slightly)){0,2}$",
        left,
    ):
        return False
    # "A stool beside a bed" describes the stool. Keep both object mentions.
    if kind not in {"into", "through", "past", "between", "in between"}:
        anchor = list(NOUN.finditer(left))
        if anchor and anchor[-1].end() == len(left):
            return False
    return True


def mentions(text):
    lower = text.lower()
    for m in NOUN.finditer(text):
        a, b = m.span()
        noun = VOCAB[m[0].lower()]
        if (
            NONOBJECT.match(lower[b:])
            or NEGATED.search(lower[:a])
            or (noun == "pool" and lower[b:].startswith(" table"))
        ):
            continue
        context = lower[max(0, a - 65) : a]
        rel = RELATION.search(context)
        side = BEARING.match(lower[b:])
        if side and re.match(
            r"\s*(?:(?:side|hand) )?(?:of\b|and (?:on )?(?:the )?(?:right|left)\b|to (?:the|your) (?:left|right)\b|,?\s*or\b)",
            lower[b + side.end() :],
        ):
            side = None
        prior = PRE_BEARING.search(context)
        # "Turn to your right, you will see a bed" describes the action before
        # observing the bed. It gives no side in the new frame.
        if prior and (
            side
            or re.search(
                r"\b(?:turn|turning|rotate|face|look|go|veer|move|walk|head|step|continue|proceed)"
                r"(?:\s+(?:a|little|bit|slightly|sharp|immediately|around|back|directly|once|again)){0,4}\s+$",
                context[: prior.start()],
            )
        ):
            prior = None
        bearing, loc = None, None
        if side or prior:
            match = side or prior
            name = (side["side"] or side["axial"]) if side else prior["side"]
            bearing = (
                "back"
                if "behind" in name
                else "left"
                if "left" in name
                else "right"
                if "right" in name
                else "forward"
            )
            off = b if side else a - len(context)
            loc = [off + match.start(), off + match.end()]
        k = rel["kind"] if walk_relation(context, rel) else ""
        role = "room" if noun in ROOM else "structure" if noun in STRUCTURE else "object"
        yield dict(
            span=[a, b],
            name=noun,
            kind=role,
            relation=k,
            bearing=bearing,
            modifier=loc,
            relation_start=a - len(context) + rel.start() if rel else a,
        )


def actions(text):
    lower = text.lower()
    for m in MOVE.finditer(lower):
        k = m["direction"] or m["vertical"] or m["stair"]
        if NEGATED.search(lower[: m.start()]) or re.match(
            r"\s+(?:of|next to|beside|behind|by|before|after|side|hand)\b", lower[m.end() :]
        ):
            continue
        # Facing down a staircase and being at its foot are observations.
        # A change in elevation elsewhere on the walk cannot turn them into actions.
        if (m["stair"] or m["vertical"]) and not re.search(
            r"\b(?:go|going|walk|walking|head|heading|climb|climbing|move|moving|proceed|run|"
            r"continue|come|step|turn|take the stairs|make your way|travel|ascend|descend|follow)"
            r"(?: (?:straight|directly|back|right|left|all the way|a few steps|slightly)){0,2}\s+$",
            lower[: m.start()],
        ):
            continue
        if k in ("around", "back") and not re.match(r"(?:turn|rotate|turning|go back|walk back)", m[0]):
            continue
        if (
            k in ("left", "right")
            and m[0].startswith(("take", "make"))
            and "turn" not in m[0]
            and re.match(r"\s+(?:door|exit|entrance|path|passage|corridor)\b", lower[m.end() :])
        ):
            continue
        direction = (
            "up"
            if k in ("upstairs", "up")
            else "down"
            if k in ("downstairs", "down")
            else k
            if k in ("left", "right")
            else "forward"
            if k in ("straight", "forward", "forwards", "ahead")
            else "back"
        )
        yield dict(span=list(m.span()), name=direction, kind="motion")
