"""Conservative English clause and destination analysis for ordered landmarks."""
import re

from .instruction_progress import ORDINAL
from .ordered_retrieval import words

STOP = {"wait", "stop", "stand", "stay", "halt", "finish"}
SKIP = STOP | set("once onto upon stepped have has follow travel proceed beyond along set "
                  "bottom top other middle far entering very corner third fourth "
                  "edge start need goes lead open until standing".split())
# Only fall back between room names if the map lacks the requested one.
ROOM_NAMES = (("living room", "sitting room", "sitting area", "lounge"),
              ("patio", "deck", "terrace", "porch", "veranda"),
              ("backyard", "yard", "garden"))
SPELLING = {"hall way": "hallway", "door way": "doorway", "stair case": "staircase",
            "stairwell": "stairs", "dinning": "dining", "slider": "sliding door",
            "1st": "first", "2nd": "second", "3rd": "third", "4th": "fourth"}
MOVEMENT = {"enter", "into", "onto", "inside", "leave", "exit", "through", "past",
            "pass", "passed", "across", "beyond", "from", "towards", "toward"}


def normalize(instruction, semantic):
    text = " ".join(words(instruction))
    labels = {r[k].casefold() for r in semantic["regions"].values()
              for k in ("category", "label") if r.get(k)}
    changes = dict(SPELLING)
    for family in ROOM_NAMES:
        target = next((s for s in family if s in labels), None)
        if target:
            changes.update({s: target for s in family if s not in labels})
    for source, target in changes.items():
        if source not in labels:
            text = re.sub(r"\b" + source + r"\b", target, text)
    return text


def relation(gap):
    for word in reversed(gap):
        if word in {"leave", "exit", "out"}:
            return "exit"
        if word in {"pass", "past", "passed", "beyond"}:
            return "pass"
        if word in {"enter", "into", "inside", "onto"}:
            return "enter"
        if word in {"through", "across", "from", "before", "facing"}:
            return word
        if word in STOP or word in {"by", "near", "toward", "towards", "to", "at", "go", "walk", "turn"}:
            break
    return "approach"


def assign_roles(cues, tokens):
    """Assign roles *after* grounding, so unmatched filler cannot own the stop."""
    prev = 0
    stop = max((j for j, w in enumerate(tokens) if w in STOP), default=-1)
    for i, cue in enumerate(cues):
        start = cue["index"]
        gap = tokens[prev:start]
        motion = relation(gap)
        role = "start" if not i and motion in {"from", "exit"} else "via"
        cue.update(role=role, motion=motion)
        if tokens[start] in {"stairs", "step", "steps", "stair", "stairway", "staircase"} and (
                "bottom" in gap or "top" in gap):
            cue["end_of_flight"] = "bottom" if "bottom" in gap else "top"
        if "first" in gap and tokens[start] in {"step", "steps", "stair", "stairs"}:
            cue["end_of_flight"] = "first_step"
        prev = cue["end"]
    if not cues:
        return
    end = len(cues)-1
    for i in range(1, len(cues)):
        if cues[i]["motion"] == "facing" and stop >= 0 and stop < cues[i]["index"]:
            end = i-1
            for c in cues[i:]:
                c["role"] = "orientation"
            break
    cues[end]["role"] = "stop" if stop >= 0 else "destination"
    # "stop on the other side of the table facing the wall" and "toilet in
    # the bathroom": the qualifier must not replace the requested landing.
    for i in range(end, 0, -1):
        a, b = cues[i-1], cues[i]
        gap = tokens[a["end"]:b["index"]]
        if (set(words(a["phrase"])) & {"door", "doors", "doorway", "threshold", "entrance"}
                and gap and gap[0] == "to" and a["index"] > stop >= 0):
            b["role"] = "qualifier"
        elif (set(gap) & {"by", "near", "with", "next", "beside", "in", "of", "between", "at"}
              and not set(gap) & (MOVEMENT | STOP | {"then", "turn", "go", "walk", "continue"})):
            b["role"] = "qualifier"
        elif "and" in gap and stop >= 0 and a["index"] > stop and not set(gap) & MOVEMENT:
            b["role"] = "qualifier"
        else:
            break
        a["role"] = "stop" if stop >= 0 else "destination"


def focus_index(cues):
    return next((i for i, c in enumerate(cues) if c.get("role") in {"destination", "stop"}), len(cues)-1)


def terminal_rewards(cues, layers):
    """Evaluate modifiers at the same endpoint, not at unrelated earlier stops."""
    focus = focus_index(cues)
    for i in range(focus):
        if cues[i]["role"] == "start":
            layers[i] = {n: .35*s for n, s in layers[i].items()}
    joint = {n: 1.8*s for n, s in layers[focus].items()}
    for i in range(focus+1, len(cues)):
        if cues[i]["role"] == "qualifier":
            for n, s in layers[i].items():
                joint[n] = joint.get(n, 0.) + .95*s
    # Co-locate all terminal descriptors. Only the final layer pays the reward.
    for i in range(focus, len(layers)-1):
        layers[i] = {}
    layers[-1] = joint


ORDER = re.compile(r"\b(?:(first|second|third|fourth|last) )?(?:open |closed |glass |wooden )?"
                   r"(doorway|door|entry|entrance|opening|room|\w+room)"
                   r"(?: on (?:the |your )?(left|right))?\b")
INDIRECT = re.compile(r"\broom (?:that is )?(?:the )?(first|second|third|fourth|last)"
                      r" on (?:the |your )?(left|right)\b")


def opening_request(text, semantic):
    other = INDIRECT.search(text)
    if other:
        return dict(number=ORDINAL[other[1]], rooms=[], side=other[2])
    for match in ORDER.finditer(text):
        number, name, side = match.groups()
        if not number and not side:
            continue
        rooms = sorted(k for k, r in semantic["regions"].items()
                       if name in {r["category"].casefold(), r["label"].casefold()})
        if name.endswith("room") and name != "room" and not rooms:
            continue
        return dict(number=ORDINAL.get(number), rooms=rooms, side=side)
    return None
