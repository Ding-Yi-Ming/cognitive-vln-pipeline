"""Optional instruction-conditioned height prior on already reachable routes."""
import re

from ..mapping.elevation import MAX_STEP_M
from ..mapping.stair_graph import MIN_STAIR_FLIGHT_RISE_M
from .ordered_retrieval import words


# Keep "up to the stairs", "down the hallway" and "by the stairs" as
# approach/landmark phrases. A count of walking steps alone is ambiguous.
_STAIRS = r"(?:stairs?|staircase|stairway|stairwell|steps?|ramp|flight|flights|floor|level)"
_DETERMINER = r"(?:(?:the|a|an|first|second|next|short|long|few|small|large|set|of|one|two|three|four|five|\d+) ){0,5}"
_TRANSITION = re.compile(
    rf"\b(?:(?P<up>upstairs|ascend(?:ing)?|(?:up|climb(?:ing)?(?: up)?) {_DETERMINER}{_STAIRS})"
    rf"|(?P<down>downstairs|descend(?:ing)?|(?:down|climb(?:ing)? down) {_DETERMINER}{_STAIRS}))\b"
)


def elevation_intent(instruction):
    """Ordered explicit changes of height. Repeated wording need not imply two floors."""
    directions = []
    for match in _TRANSITION.finditer(" ".join(words(instruction))):
        direction = 1 if match.lastgroup == "up" else -1
        if not directions or directions[-1] != direction:
            directions.append(direction)
    return directions


def height_penalty(path, directions):
    """Soft cost in landmark-score units, never a traversability decision.

    An unrequested rise or descent beyond one step is a detour signal. For
    explicit transitions measure progress in the requested order, allowing
    partial flights and stair starts. No assumed storey count or floor IDs.
    """
    y = [point[1] for point in path]
    if not directions:
        return min(1.5, .5 * max(0., max(y) - min(y) - MAX_STEP_M))
    # A greedy extremum can consume a later flight of the same direction.
    # Maximize cumulative capped progress over ordered split points instead.
    rise = MIN_STAIR_FLIGHT_RISE_M
    # Each successive segment starts where the previous one ended. Score
    # signed *net* gain, so an up-then-down route does not end upstairs.
    def credit(change):
        return min(1., max(-1., change / rise))

    if len(directions) == 1:
        return 1. - credit(directions[0] * (y[-1] - y[0]))
    previous = [credit(directions[0] * (h - y[0])) for h in y]
    for direction in directions[1:]:
        previous = [max(previous[j] + credit(direction * (h - y[j]))
                        for j in range(i+1)) for i, h in enumerate(y)]
    return 1. - previous[-1] / len(directions)


def choose_by_height(instruction, routes):
    """Preserve the candidate list and the original graph scores for comparison."""
    directions = elevation_intent(instruction)
    costs = {r["id"]: height_penalty(r["path"], directions) for r in routes}
    scores = {r["id"]: r["score"] - costs[r["id"]] for r in routes}
    return max(routes, key=lambda r: scores[r["id"]]), dict(
        mode="graph_height", calls=0, directions=directions, penalties=costs, combined=scores)
