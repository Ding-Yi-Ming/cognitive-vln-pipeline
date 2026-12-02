"""Fixed candidate scorers. The local model has a single text-only forward pass."""
import json
from abc import ABC, abstractmethod

from ..habitat import signed_turn
from .state import words


class CandidateScorer(ABC):
    @abstractmethod
    def score(self, instruction, state, candidates, forward):
        """Return (scores by allowed ID, optional telemetry)."""


class Rules(CandidateScorer):
    def score(self, instruction, state, candidates, forward):
        scores = {}
        phase = state.active
        labels_here = words(" ".join(state.current_labels))
        for row in candidates:
            kind = row["kind"]
            if kind == "stop":
                score = -2.7
                if state.hard and phase is None:
                    score = 20.
                elif state.complete_parse and state.phases and phase is None:
                    score = 4.
                elif labels_here & state.target_words and state.distance_m > 1.:
                    score = 1.1
                elif state.distance_m >= 3. and row["repeat"]:
                    score = -.7
            elif kind == "scan":
                score = -1.6 - .17 * row["repeat"]
                if phase and phase.kind == "turn" and state.hard:
                    score = 15.
            else:
                event_words = words(" ".join(label for e in row["events"] for label in e["labels"]))
                endpoint_words = words(" ".join(row["landmarks"] + row["regions"]))
                match = len((event_words | endpoint_words) & state.words)
                score = .22 + .27 * min(4, match) + .08 * min(2., row["distance_m"])
                score += .13 if kind == "known" else 0.
                score -= .75 * row["repeat"] + abs(row["angle_deg"]) / 140
                if phase and phase.kind == "distance":
                    angle = signed_turn(state.heading, forward) + row["angle_deg"]
                    score += 1.3 - abs((angle + 180) % 360 - 180) / 35.
                    score -= .55 * abs(row["distance_m"] - min(1., phase.meters - state.progress_m))
                elif phase and phase.kind == "turn":
                    score += 1.5 if row["direction"] == phase.label else -.6
                elif phase:
                    useful = [e for e in row["events"] if
                              (phase.kind == e["type"] or phase.kind == "ordinal_entry" and e["type"] == "cross_portal")
                              and (not phase.label or phase.label in e["labels"] or phase.label == e["side"])]
                    score += sum(.8 * e["confidence"] / (1. + e["s_m"]) for e in useful[:3])
            scores[row["id"]] = round(score, 5)
        return scores, {}


class LocalQwen(CandidateScorer):
    def __init__(self, worker, planner, settings):
        self.worker, self.planner, self.settings = worker, planner, settings
        self.rules = Rules()

    def score(self, instruction, state, candidates, forward):
        baseline, _ = self.rules.score(instruction, state, candidates, forward)
        identifiers = [row["id"] for row in candidates]
        if (len(identifiers) < 2 or self.settings["bypass_exact_motion"] and state.hard
                or all(row["kind"] in {"scan", "stop"} for row in candidates)):
            return baseline, {"mode": "deterministic_bypass"}
        request = {"ids": identifiers, "system": (
            "Rank only the lettered choices for the next step of indoor navigation. "
            "Prefer the stated instruction, ordered path evidence, unvisited branches, and confirmed stopping. "
            "A scan turns in place to see more. Choose one letter."),
            "prompt": json.dumps({"instruction": instruction, "state": state.describe(),
                                  "choices": [self.planner.candidate_evidence(row) for row in candidates]},
                                 ensure_ascii=False, separators=(",", ":")) + "\nBest letter:"}
        result = self.worker.call(request)
        logits = result["scores"]
        if set(logits) != set(identifiers):
            raise ValueError("Qwen returned scores outside the provided legal options")
        best = max(logits.values())
        spread = self.settings["logit_clip"]
        scores = {ident: baseline[ident] + self.settings["qwen_weight"] * max(-spread, logits[ident] - best)
                  for ident in identifiers}
        return scores, {"mode": "qwen_logits", "logits": logits, "rule_scores": baseline, "input": request, **{
            name: result[name] for name in ("input_tokens", "output_tokens", "seconds", "peak_gpu_mib", "peak_rss_mib")}}
