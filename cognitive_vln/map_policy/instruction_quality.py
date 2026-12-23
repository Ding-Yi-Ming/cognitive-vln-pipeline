"""Conservative training-only review of conflicting paraphrases.

Keep every raw episode and geometric replay. Withhold a description from
optimization only with both a conflicting demonstration and supporting
evidence in other wording of the same route. Do not rewrite directions.
"""

import math
import re
from collections import defaultdict


def opening(text):
    """Only immediate commands. A turn at a landmark can occur much later."""
    match = re.match(
        r"^(?:turn (?:to (?:the |your )?)?|(?:make|take) a )(left|right|around) "
        r"(?:(?:and )?(?:walk|go|head|enter|pass|exit|cross|continue)|into|through)\b",
        text,
    )
    if match:
        return match[1]
    if re.match(r"^(?:walk|move|go|head) (?:straight|forward)\b", text):
        return "forward"


def stair_cue(text):
    up = re.search(
        r"\b(?:upstairs|ascend|up (?:the )?(?:steps|stairs|staircase))\b", text
    )
    down = re.search(
        r"\b(?:downstairs|descend|down (?:the )?(?:steps|stairs|staircase))\b", text
    )
    if bool(up) != bool(down):
        return "up" if up else "down"


def first_angles(e):
    """Relative bearing in degrees, right positive, for the anchor and actual motion."""
    start, path = e["start"], e["locations"]
    q = e["rotation"]
    heading = -2 * math.atan2(q[1], q[3])
    one = next((p for p in path if math.dist(p, start) >= 1), path[-1])
    return [
        (math.degrees(math.atan2(p[0] - start[0], start[2] - p[2]) - heading) + 180)
        % 360
        - 180
        for p in (e["anchors"][1], path[1], one)
    ]


def opposite_stair_motion(e, cue):
    """Require both endpoints and the entire elevation trace to contradict the cue."""
    sign = 1 if cue == "up" else -1
    if sign * (e["goal"][1] - e["start"][1]) > -1:
        return False
    heights = [p[1] * sign for p in e["locations"]]
    low = heights[0]
    for h in heights:
        if h - low > 0.2:
            return False
        low = min(low, h)
    return heights[0] - heights[-1] >= 1


def review_training(train):
    """Return a ledger keyed by training ID. No held-out split enters this call."""
    held = {}
    for scene, episodes in train.items():
        routes = defaultdict(list)
        for e in episodes:
            routes[e["trajectory"]].append(e)
        for route, rows in routes.items():
            if len(rows) < 3:
                continue
            words = {
                e["id"]: " ".join(re.findall("[a-z0-9]+", e["text"].lower()))
                for e in rows
            }
            starts = {k: opening(t) for k, t in words.items()}
            stairs = {k: stair_cue(t) for k, t in words.items()}
            angles = first_angles(rows[0])
            for e in rows:
                key = e["id"]
                cue = starts[key]
                reason, support = "", []
                if cue in ("left", "right"):
                    sign = 1 if cue == "right" else -1
                    if all(-135 <= sign * angle <= -60 for angle in angles):
                        other = "right" if cue == "left" else "left"
                        support = [k for k, v in starts.items() if v == other]
                        reason = "opposite_first_turn"
                elif cue == "around" and all(abs(a) <= 15 for a in angles):
                    support = [k for k, v in starts.items() if v == "forward"]
                    reason = "turn_around_on_forward_path"
                elif (
                    stairs[key]
                    and re.match(
                        r"^(?:ascend|descend) (?:the )?(?:stairs|steps)\b", words[key]
                    )
                    and opposite_stair_motion(e, stairs[key])
                ):
                    support = [k for k, v in stairs.items() if v and v != stairs[key]]
                    reason = "opposite_stair_direction"
                if len(support) >= len(rows) // 2:
                    held[key] = dict(
                        scene=scene,
                        trajectory=route,
                        reason=reason,
                        supporting_ids=support,
                        first_angles=angles,
                        elevation_m=e["goal"][1] - e["start"][1],
                    )
            if not any(e["id"] not in held for e in rows):
                raise ValueError(
                    f"No training description retained for {scene}/{route}"
                )
    return held
