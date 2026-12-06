"""Instruction-conditioned retrieval of existing map facts, not reasoning.

The Blink supplement still owns only additional verified route proposals.
This optional second retrieval operates on the *final offered options*, with
no authority to modify, reorder, mask, select, or stop any action.
"""
from time import perf_counter

import numpy as np

from .candidate_supplement import MODEL_ID, DEFAULT_GAP, SEMANTIC_EVIDENCE_PROTOCOL, split_instruction
from .evidence_trust import object_trust


def _facts(planner, option, events):
    """Return typed, verbatim facts; keep location and confidence distinct."""
    facts = []
    for rid in option.get("regions", []):
        region = planner.regions.get(rid)
        if not region:
            continue
        facts.append(("region", {"scope": "destination_region", "label": region["label"], "region_id": rid}))
        for feature in region.get("features", []):
            facts.append(("feature", {"scope": "destination_region_feature", "label": feature, "region_id": rid}))
    for target in option.get("destination", {}).get("targets", []):
        if not target.get("name") or target.get("semantic_confidence") == "rejected":
            continue
        fact = {"scope": "destination_landmark", "label": target["name"]}
        for key in ("entity", "kind", "semantic_confidence", "requires_visual_confirmation"):
            if key in target:
                fact[key] = target[key]
        entity = planner.entities.get(target.get("entity"), {})
        if entity.get("region"):
            fact["region_id"] = entity["region"]
        facts.append(("landmark", fact))
    for hint in getattr(planner, "coarse_object_hints", {}).get(option["goal"], []):
        if hint.get("object") and hint.get("semantic_confidence") != "rejected":
            fact = {"scope": "coarse_target_hint", "label": hint["object"],
                    "kind": "waypoint_toward_object_not_arrival"}
            if "semantic_confidence" in hint:
                fact["semantic_confidence"] = hint["semantic_confidence"]
            facts.append(("landmark", fact))
    for onward in option.get("onward", []):
        if onward.get("label"):
            facts.append(("region", {"scope": "onward_region", "label": onward["label"],
                                     "region_id": onward["region"], "distance_m": onward["m"]}))
    for event in events:
        kind, label = event.get("type"), event.get("label")
        if not label:
            continue
        if kind == "enter_region":
            channel = "region"
        elif kind == "cross_portal":
            channel = "portal"
        elif kind in {"approach_landmark", "pass_landmark", "observe_landmark", "see_landmark", "candidate_landmark"}:
            channel = "landmark"
        else:
            continue
        fact = {"scope": "route_event", "label": label, "kind": kind}
        if event.get("region"):
            fact["region_id"] = event["region"]
        if event.get("s_m") is not None:
            fact["s_m"] = event["s_m"]
        if event.get("entity"):
            entity = planner.entities.get(event["entity"])
            trust = object_trust(entity) if entity is not None else "rejected"
            if trust not in {"verified", "reliable"}:
                continue
            fact.update(entity=event["entity"], semantic_confidence=trust)
        facts.append((channel, fact))
    # Preserve the first actual occurrence of repeated route facts.
    unique = {}
    for channel, fact in facts:
        key = (channel, fact["scope"], fact["label"], fact.get("region_id"),
               fact.get("entity"), fact.get("kind"))
        unique.setdefault(key, (channel, fact))
    return list(unique.values())


def retrieve(ranker, planner, options, instruction, events_by_id, *, limit=2):
    """Rank labels in separate semantic channels across offered options.

    The relative score gap is a retrieval heuristic, not a similarity
    calibration. A flat/single-label channel adds no discriminatory hint.
    Original evidence and all movement/STOP/REPLAN options remain untouched.
    """
    clauses = split_instruction(instruction)
    option_facts = {o["id"]: _facts(planner, o, events_by_id.get(o["id"], []))
                    for o in options if o["kind"] in {"known", "local"}}
    labels = list(dict.fromkeys(f["label"] for facts in option_facts.values() for _, f in facts))
    by_channel = {}
    for facts in option_facts.values():
        for channel, fact in facts:
            by_channel.setdefault(channel, set()).add(fact["label"])
    if not clauses or not labels or not any(len(v) > 1 for v in by_channel.values()):
        return clauses, {}, {"queries": len(clauses), "labels": len(labels), "scoring_calls": 0}
    batch = getattr(ranker, "score_many", None)
    if callable(batch):
        scores = np.asarray(batch(clauses, labels), dtype=float)
        calls = 1
    else:
        # Compatible with an external model worker exposing the existing score API.
        scores = np.asarray([ranker.score(clause, labels) for clause in clauses], dtype=float)
        calls = len(clauses)
    if scores.shape != (len(clauses), len(labels)) or not np.isfinite(scores).all():
        raise ValueError("invalid Blink semantic evidence score matrix")
    gap = float(getattr(ranker, "gap", DEFAULT_GAP))
    if not 0 <= gap <= 1:
        raise ValueError("invalid Blink evidence gap")
    ix = {label: i for i, label in enumerate(labels)}
    eligible = {}
    for j, row in enumerate(scores):
        for channel, available in by_channel.items():
            if len(available) < 2:
                continue
            values = row[[ix[label] for label in sorted(available)]]
            peak, median = float(values.max()), float(np.median(values))
            if peak <= 0 or peak <= median + 1e-7:
                continue
            threshold = peak - gap * (peak - median)
            for label in available:
                score = float(row[ix[label]])
                if score >= threshold and score > 0:
                    eligible[(j, channel, label)] = score
    matches = {}
    for oid, facts in option_facts.items():
        candidates = []
        for channel, fact in facts:
            hits = [(score, j) for j in range(len(clauses))
                    if (score := eligible.get((j, channel, fact["label"]))) is not None]
            if hits:
                score, j = max(hits, key=lambda x: (x[0], -x[1]))
                candidates.append((score, j, channel, fact))
        candidates.sort(key=lambda row: (-row[0], row[1], row[2], row[3]["label"]))
        # Compact hints: prioritize distinct evidence channels before repeating
        # any channel; never limit or remove actual navigation options.
        selected = []
        seen_channels = set()
        for row in candidates:
            if row[2] not in seen_channels:
                selected.append(row)
                seen_channels.add(row[2])
        selected = selected[:limit]
        for row in candidates:
            if len(selected) >= limit:
                break
            if row not in selected:
                selected.append(row)
        if selected:
            matches[oid] = [{**fact, "clause": j, "score": round(score, 6)}
                            for score, j, _, fact in selected]
    return clauses, matches, {"queries": len(clauses), "labels": len(labels), "scoring_calls": calls}


def enrich(planner, options, payload, instruction, events_by_id, *, compact):
    """Attach relevance hints only when the configured supplement is Blink."""
    ranker = getattr(planner, "candidate_supplement", None)
    if getattr(ranker, "meta", {}).get("model") != MODEL_ID:
        return
    ranking_log = getattr(planner, "candidate_ranking", None)
    log = {"protocol": SEMANTIC_EVIDENCE_PROTOCOL}
    if isinstance(ranking_log, dict) and "error" in ranking_log:
        # Do not retry a failed/possibly timed-out proposal model in the same decision.
        ranking_log["semantic_evidence"] = {**log, "status": "skipped",
                    "reason": "candidate_supplement_error", "hint_count": 0, "seconds": 0.}
        return
    start = perf_counter()
    try:
        clauses, matches, stats = retrieve(ranker, planner, options, instruction, events_by_id,
                                           limit=2 if compact else 4)
        log.update(stats, status="ok", matches=matches, hint_count=sum(map(len, matches.values())))
        if matches:
            rows = {row["id"]: row for row in payload["candidates"]}
            hints = {oid: [{k: v for k, v in fact.items() if k != "score"} for fact in facts]
                     for oid, facts in matches.items() if oid in rows}
            payload["semantic_retrieval"] = {
                "source": "Blink text similarity",
                "clauses": clauses,
                "note": "Related evidence only; clause indices are zero-based. Not synonym, route correctness, or arrival.",
            }
            # Numerical scores are diagnostic only; Qwen sees original
            # labels, scope, confidence and their related clause.
            for oid, facts in hints.items():
                rows[oid]["related_evidence"] = facts
    except Exception as error:
        # Evidence retrieval is optional. Preserve the complete original prompt
        # and all candidates if the encoder fails.
        log.update(status="error", error=f"{type(error).__name__}: {error}", hint_count=0)
    finally:
        log["seconds"] = perf_counter() - start
        if isinstance(ranking_log, dict):
            ranking_log["semantic_evidence"] = log
