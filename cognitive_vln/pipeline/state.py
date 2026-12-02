"""Deterministic, resettable instruction progress predicates and safety gates."""
import re
from collections import Counter
from dataclasses import asdict, dataclass

from ..habitat import direction, signed_turn


TURN = r"(?:turn|take)(?:\s+a)?\s+(left|right)(?:\s+([0-9]+)\s+degrees)?\b"
WALK = r"\b(?:walk|go|continue|head|move)\s+(straight(?:\s+ahead)?|forward|ahead)\b"
METERS = r"(?:about\s+)?(\d+(?:\.\d+)?)\s*(?:meters?|metres?|m)\b"
ORDINAL = r"\b(?:enter|go\s+into|take)\s+(?:the\s+)?(first|second|third|fourth)\s+(?:room|door(?:way)?)\s+on\s+(?:your|the)\s+(left|right)"
EXIT = r"\b(?:exit|leave|(?:walk|go)\s+out\s+of)\s+(?:the|this|your)\s+room\b"
PASS = r"\b(?:walk\s+past|go\s+past|pass)\s+(?:the|a)\s+([a-z]+(?:\s+[a-z]+){0,2})"
ENTER = r"\b(?:enter|go\s+into)\s+(?:the|a)\s+(kitchen|bedroom|bathroom|living room|office|hallway|dining room)"
WORDS = re.compile(r"[a-z]+")
IGNORED = set("a an and as at be beside by continue down end for from go in into it left move near of on one or past right room stop straight take that the then there this through to turn until up walk when with you your".split())


@dataclass(frozen=True)
class Predicate:
    kind: str
    label: str = ""
    ordinal: int = 0
    degrees: float = 0.
    meters: float = 0.


def parse(instruction):
    text = instruction.lower()
    matches = []
    for expression, build in (
        (TURN, lambda m: Predicate("turn", m[1], degrees=float(m[2] or 0))),
        (ORDINAL, lambda m: Predicate("ordinal_entry", m[2], ["first", "second", "third", "fourth"].index(m[1]) + 1)),
        (EXIT, lambda m: Predicate("exit_region")),
        (PASS, lambda m: Predicate("pass_landmark", re.split(r"\s+(?:and|then|on)\b", m[1])[0])),
        (ENTER, lambda m: Predicate("enter_region", m[1])),
    ):
        matches.extend((m.start(), m.end(), build(m)) for m in re.finditer(expression, text))
    for m in re.finditer(WALK, text):
        number = re.match(r"\s+" + METERS, text[m.end():])
        if number and 0.5 <= float(number[1]) <= 30.:
            matches.append((m.start(), m.end() + number.end(), Predicate("distance", meters=float(number[1]))))
    for m in re.finditer(r"\bwalk\s+" + METERS + r"\s+in\s+that\s+direction\b", text):
        matches.append((m.start(), m.end(), Predicate("distance", meters=float(m[1]))))
    matches.sort(key=lambda item: item[0])
    remainder = text
    for start, end, _ in reversed(matches):
        remainder = remainder[:start] + " " * (end - start) + remainder[end:]
    fully = not re.sub(r"\b(?:and|then|stop|please)\b|[.!,;\s]", "", remainder)
    tasks = [row[2] for row in matches]
    return tasks, bool(tasks and fully)


def words(text):
    return set(WORDS.findall(text.lower())) - IGNORED


class TaskState:
    def __init__(self, instruction, forward, enabled):
        self.instruction = instruction
        self.phases, self.complete_parse = parse(instruction) if enabled else ([], False)
        self.index = 0
        self.heading = forward
        self.progress_m = 0.
        self.distance_m = 0.
        self.decisions = 0
        self.scan_count = 0
        self.completed = []
        self.stage_conflicts = 0
        self.portals = {}
        self.words = words(instruction)
        self.target_words = words(re.split(r"[.!;]|\bthen\b", instruction)[-1]) or words(instruction)
        self.history = Counter()
        self.current_labels = []

    @property
    def active(self):
        return self.phases[self.index] if self.index < len(self.phases) else None

    @property
    def hard(self):
        return self.complete_parse and all(phase.kind in {"turn", "distance"} for phase in self.phases)

    def advance(self, event, heading):
        self.completed.append({"predicate": asdict(self.active), "evidence": event})
        self.index += 1
        self.progress_m = 0.
        self.heading = heading
        self.portals.clear()

    def preferred(self, forward, local_step):
        if self.active and self.active.kind == "turn":
            goal = (self.active.degrees or 60.) * (1 if self.active.label == "left" else -1)
            return goal - signed_turn(self.heading, forward), None
        if self.active and self.active.kind == "distance":
            return -signed_turn(self.heading, forward), max(.25, min(local_step, self.active.meters - self.progress_m))
        return None, None

    def observe(self, delta_m, heading, events, actual_change):
        self.distance_m += delta_m
        phase = self.active
        if phase and phase.kind == "turn":
            turned = signed_turn(self.heading, heading)
            required = max(0., phase.degrees - 7.5) if phase.degrees else 40.
            if abs(turned) >= required and direction(turned) == phase.label:
                self.advance({"angle_deg": turned, "source": "actual_heading"}, heading)
                phase = self.active
        if phase and phase.kind == "distance" and actual_change:
            if abs(signed_turn(self.heading, heading)) <= 30.:
                self.progress_m += delta_m
            if self.progress_m >= phase.meters - .16:
                self.advance({"m": self.progress_m, "source": "actual_motion"}, heading)
        for event in events:
            phase = self.active
            if phase is None or event["confidence"] < .6 or event["status"] != "observed":
                continue
            if event["type"] == phase.kind and (not phase.label or set(phase.label.split()) <= words(" ".join(event["labels"]))):
                self.advance(event, heading)
            elif phase.kind == "ordinal_entry" and event["entity_id"] and (
                    event["type"] == "cross_portal" or
                    event["type"] == "pass_landmark" and event.get("entity_kind") == "portal"):
                side = event["side"]
                if event["type"] == "cross_portal" and side not in {"left", "right"}:
                    side = direction(signed_turn(self.heading, event["reference_tangent_xyz"]))
                ident = event["entity_id"]
                if side == phase.label:
                    self.portals.setdefault(ident, len(self.portals) + 1)
                if event["type"] == "cross_portal" and ident in self.portals:
                    if self.portals[ident] == phase.ordinal:
                        self.advance(event, heading)
                    else:
                        self.stage_conflicts += 1

    def stop_allowed(self):
        if self.distance_m < .49 or self.hard and self.active or self.complete_parse and self.active and self.stage_conflicts:
            return False
        if self.complete_parse and self.active and self.active.kind not in {"turn", "distance"}:
            # Semantic hypotheses may support ranking, but never count as confirmed task completion.
            return self.decisions >= 3
        return True

    def hard_blocked(self, row, forward):
        if row["kind"] == "stop":
            return not self.stop_allowed()
        if self.hard and self.active and row["kind"] in {"known", "frontier"} and self.active.kind == "distance":
            angle = signed_turn(self.heading, forward) + row["angle_deg"]
            return abs((angle + 180) % 360 - 180) > 20
        return False

    def describe(self):
        return {"completed": self.index, "total": len(self.phases), "active": asdict(self.active) if self.active else None,
                "strict_motion": self.hard, "stage_m": round(self.progress_m, 2), "m": round(self.distance_m, 2),
                "steps": self.decisions, "visible": self.current_labels[:8]}
