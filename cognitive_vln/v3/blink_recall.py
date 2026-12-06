"""Atomic map-label recall *before* candidate selection.

Use only checked routes and existing map facts. Embedding scores are retrieval
signals, not logical equivalence or arrival evidence. No Qwen prompt fields.
"""
from collections import defaultdict
from itertools import zip_longest
from math import dist

import numpy as np

from .evidence_trust import object_trust
from ..v2.geometry import graph_distances
from ..v2.semantic import LOCAL_OBJECT_ACTIVATION_M


PROTOCOL = "blink_atomic_candidate_recall_v1"
_TRUST = {"verified": 0, "reliable": 1, "possible": 2}
_CHANNELS = ("landmark", "region", "feature")


def _records(planner, pool):
    """Index literal region/feature/object labels by existing reachable goal.

    Reuse the mapper's physical target/anchor association. Far low-level
    landmarks may recall their existing coarse anchor, not a new approach.
    Possible objects remain possible; rejected objects never enter the index.
    """
    checked = {o["goal"]: o for o in pool if o["kind"] in {"known", "local"}}
    regions = planner.regions
    entities = planner.entities
    trusts = {eid: object_trust(obj) for eid, obj in entities.items()}
    records = []
    def add(goal, channel, instance, label, priority=0, trust="verified", **extra):
        if not label or goal not in checked or trust not in _TRUST:
            return
        records.append(dict(goal=goal, channel=channel, instance=instance,
                            label=label, priority=priority, trust=trust, **extra))

    for goal, option in checked.items():
        for rid in option.get("regions", []):
            region = regions.get(rid)
            if not region:
                continue
            priority = int(goal not in region.get("anchors", []))
            for label in dict.fromkeys((region.get("label"), region.get("category"))):
                if label not in {"room", "area", "unknown"}:
                    add(goal, "region", rid, label, priority)
            for label in region.get("features", []):
                add(goal, "feature", rid, label, priority)
        # All already-visible destination labels, including local candidates.
        for target in option.get("destination", {}).get("targets", []):
            eid = target.get("entity")
            obj = entities.get(eid)
            trust = trusts[eid] if obj is not None else target.get("semantic_confidence")
            add(goal, "landmark", eid or target.get("name"), target.get("name"),
                trust=trust, mode="visible")
        for hint in getattr(planner, "coarse_object_hints", {}).get(goal, []):
            add(goal, "landmark", hint.get("object"), hint.get("object"),
                priority=2, trust=hint.get("semantic_confidence"), mode="visible")

    # Lexical activation can hide a semantically related object from place().
    # Index existing target records independently, preserving the same local
    # vs coarse scope. The selected node may expose its *original* map record
    # using the ordinary at_destination/coarse_target_hints fields.
    layered = getattr(planner, "layered_landmarks", False)
    radius = getattr(planner, "local_object_activation_m", float("inf"))
    for eid, obj in entities.items():
        trust = trusts[eid]
        if trust not in _TRUST:
            continue
        for t in obj.get("targets", []):
            node = t["node"]
            if node not in checked or checked[node]["kind"] != "known":
                continue
            active = (eid, t["kind"]) in getattr(planner, "decision_targets", {}).get(node, [])
            direct = (active or not layered or checked[node]["distance_m"] <= radius or
                      trust != "possible" and obj.get("decision_anchor") == node)
            goal = node if direct else obj.get("coarse_anchor")
            if goal not in checked or checked[goal]["kind"] != "known":
                continue
            priority = (0 if t.get("approach_role") == "primary" else 1) if direct else 2
            add(goal, "landmark", eid, obj.get("name"), priority, trust,
                entity=eid, kind=t["kind"], mode="destination" if direct else "coarse")
    return checked, records


def rank_atomic(ranker, planner, pool, clauses, *, gap, original=(), previous=()):
    """Compare each plain clause with deduplicated atomic labels.

    Separate semantic channels reuse the gap with per-channel/global background.
    Prefer one representative per distinct mapped instance before additional
    approaches to that instance. No fixed candidate quota or weak-score refill.
    """
    checked, records = _records(planner, pool)
    labels = list(dict.fromkeys(r["label"] for r in records))
    rows = [{"clause": clause, "eligible": [], "matched_objects": []} for clause in clauses]
    if not clauses or len(labels) < 2:
        return rows, {"labels": len(labels), "scoring_calls": 0}
    batch = getattr(ranker, "score_many", None)
    if callable(batch):
        scores = np.asarray(batch(clauses, labels), dtype=float)
        calls = 1
    else:
        scores = np.asarray([ranker.score(q, labels) for q in clauses], dtype=float)
        calls = len(clauses)
    if scores.shape != (len(clauses), len(labels)) or not np.isfinite(scores).all():
        raise ValueError("invalid atomic candidate score matrix")
    index = {label: i for i, label in enumerate(labels)}
    channels = {ch: sorted({r["label"] for r in records if r["channel"] == ch})
                for ch in _CHANNELS}
    excluded = set(original) | set(previous)
    for row, values in zip(rows, scores):
        queues = []
        matched_objects = {}
        for channel, names in channels.items():
            if not names:
                continue
            subset = values[[index[n] for n in names]]
            # Use global background as well as the channel median. A tiny
            # channel can consist mostly of synonyms (e.g. toilet/washroom);
            # its median alone would be nearly the peak and reject them.
            # Flat scores everywhere still abstain, and singleton channels
            # need contrast against other map labels.
            peak = float(subset.max())
            background = min(float(np.median(subset)), float(np.median(values)))
            if peak <= 0 or peak <= background + 1e-7:
                continue
            cutoff = peak - gap * (peak - background)
            matches = defaultdict(dict)
            for fact in records:
                if fact["channel"] != channel:
                    continue
                score = float(values[index[fact["label"]]])
                if score < cutoff or score <= 0:
                    continue
                # Reuse all distinct physical instances even when their label
                # is identical; avoid spending the first round on one room.
                ident, goal = fact["instance"], fact["goal"]
                if goal not in excluded and fact.get("mode") in {"destination", "coarse"}:
                    key0 = (goal, fact["entity"], fact["kind"], fact["mode"])
                    matched_objects.setdefault(key0, {**fact, "score": score})
                key = (-score, _TRUST[fact["trust"]], fact["priority"],
                       checked[goal]["distance_m"], goal, fact.get("mode") == "visible")
                former = matches[ident].get(goal)
                if former is None or key < former[0]:
                    matches[ident][goal] = (key, {**fact, "score": score})
            represented = {ident for ident, members in matches.items() if set(members) & excluded}
            groups = [sorted((v for g, v in members.items() if g not in excluded), key=lambda v: v[0])
                      for ident, members in sorted(matches.items(), key=lambda item:
                          (item[0] in represented, min(v[0] for v in item[1].values())))
                      if members]
            # First cover unrepresented instances; then alternatives in
            # distance/approach order. Group selection is still score-gated.
            ordered = [v[1] for round_ in zip_longest(*groups) for v in round_ if v is not None]
            if ordered:
                queues.append(ordered)
        # First cover each semantic channel, not just the noun with the most
        # associated nodes. Preserve all qualified goals for the budget merge.
        row["matched_objects"] = list(matched_objects.values())
        queues.sort(key=lambda q: -q[0]["score"])
        seen = set()
        for round_ in zip_longest(*queues):
            for fact in round_:
                if fact is not None and fact["goal"] not in seen:
                    row["eligible"].append(fact)
                    seen.add(fact["goal"])
    return rows, {"labels": len(labels), "scoring_calls": calls}


def merge_goals(atomic, route, capacity, *, accept=None):
    """Fairly interleave semantic and path recall; return source per addition."""
    streams = [iter(atomic), iter(route)]
    sources = ("atomic", "route")
    picked = {}
    while len(picked) < capacity:
        changed = False
        for source, stream in zip(sources, streams):
            goal = next((g for g in stream if g not in picked and
                         (accept is None or accept(g, picked))), None)
            if goal is None:
                continue
            picked[goal] = source
            changed = True
            if len(picked) >= capacity:
                break
        if not changed:
            break
    return picked


def distinct_goals(planner, pool, baseline, atomic_rows):
    """Drop duplicate poses without removing different mapped landmarks.

    Close to the robot, reuse the rule planner's 0.31 m duplicate radius.
    Beyond the local activation range, cluster same-region goals within half
    that range in checked graph travel distance (not just straight-line).
    Never discard unique destination evidence or a different route/region.
    Preserve all base moves; skipped aliases consume no action label.
    """
    by_goal = {o["goal"]: o for o in pool}
    by_goal.update({o["goal"]: o for o in baseline})
    base = [o["goal"] for o in baseline if o["kind"] in {"known", "local"}]
    scoped = defaultdict(set)
    for row in atomic_rows:
        for fact in row.get("matched_objects", []):
            if fact.get("mode") == "destination":
                scoped[fact["goal"]].add((fact["entity"], fact["kind"]))
            elif fact.get("mode") == "coarse":
                scoped[fact["goal"]].add((fact["label"], "coarse_travel"))
    def signature(o, include_recalled):
        goal = o["goal"]
        landmarks = {(t.get("entity", t.get("name")), t.get("kind"))
                     for t in o.get("destination", {}).get("targets", [])}
        landmarks.update((t.get("object"), "coarse_travel")
                         for t in getattr(planner, "coarse_object_hints", {}).get(goal, []))
        if include_recalled:
            landmarks.update(scoped[goal])
        # Keep different region instances and ordered structural path clues.
        route = tuple((e["type"], e.get("region", e.get("portal", e.get("label"))))
                      for e in o.get("evidence", [])
                      if e["type"] in {"enter_region", "cross_portal", "elevation_transition"})
        return (frozenset(o.get("regions", [])), frozenset(landmarks), route)
    local_range = getattr(planner, "local_object_activation_m", LOCAL_OBJECT_ACTIVATION_M)
    coarse_radius = local_range / 2
    nodes = getattr(planner, "nodes", {})
    edges = getattr(planner, "edges", {})
    blocked = getattr(planner, "blocked", ())
    cost_cache = {}
    skipped = {}
    def accept(goal, picked):
        candidate = by_goal[goal]
        for other in [*base, *picked]:
            if other == goal:
                skipped[goal] = {"representative": other, "reason": "same_node"}
                return False
            existing = by_goal[other]
            separation = dist(candidate["path"][-1], existing["path"][-1])
            if separation < 1e-6:
                skipped[goal] = {"representative": other, "reason": "same_pose"}
                return False
            if separation >= .31 and separation > coarse_radius:
                continue
            # Compare the actual map evidence, not Blink score or just names.
            new_regions, new_landmarks, new_route = signature(candidate, True)
            old_regions, old_landmarks, old_route = signature(existing, other in picked)
            if (separation < .31 and new_regions == old_regions and
                    new_landmarks == old_landmarks and new_route == old_route):
                skipped[goal] = {"representative": other, "reason": "near_duplicate",
                                 "separation_m": separation}
                return False
            # Only distant, mutually nearby and reachable map goals can use
            # a coarse representative. Distinct room/route/target evidence
            # must remain separate even if their coordinates are nearby.
            if (candidate["kind"] != "known" or existing["kind"] != "known" or
                    min(candidate["distance_m"], existing["distance_m"]) <= local_range or
                    separation > coarse_radius or not new_regions or new_regions != old_regions or
                    new_route != old_route or not new_landmarks <= old_landmarks or
                    goal not in nodes or other not in nodes or
                    nodes[goal].get("floor") != nodes[other].get("floor")):
                continue
            if other not in cost_cache:
                cost_cache[other], _ = graph_distances(nodes, edges, other, blocked)
            travel = cost_cache[other].get(goal, float("inf"))
            if travel <= coarse_radius:
                skipped[goal] = {"representative": other, "reason": "coarse_cluster",
                                 "separation_m": separation, "graph_distance_m": travel}
                return False
        return True
    return accept, skipped
