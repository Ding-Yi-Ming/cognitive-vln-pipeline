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


PROTOCOL = "blink_unified_compact_ranking_v3"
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
            proximity = t.get("proximity_link", False)
            if proximity:
                # Near the destination region, use the actual same-room
                # station even if lexical activation missed the synonym.
                direct = direct or obj.get("region") in getattr(planner,"current_region_ids",set())
                proxy = t.get("coarse_proxy")
            else:
                proxy = obj.get("coarse_anchor")
            goal = node if direct else proxy
            if goal not in checked or checked[goal]["kind"] != "known":
                continue
            priority = (0 if t.get("approach_role") == "primary" else 1) if direct else 2
            add(goal, "landmark", eid, obj.get("name"), priority, trust,
                entity=eid, kind=t["kind"], mode="destination" if direct else "coarse",
                **({"proximity_link": True} if proximity else {}))
    return checked, records


def decode_label_matches(indexed, clauses, matrix, *, gap, original=(), previous=()):
    """Decode atomic label evidence from the unified Blink score matrix."""
    checked, records = indexed
    labels = list(dict.fromkeys(r["label"] for r in records))
    rows = [{"clause": clause, "eligible": [], "matched_objects": [], "matches": []} for clause in clauses]
    if not clauses or len(labels) < 2:
        return rows, {"labels": len(labels)}
    scores = np.asarray(matrix, dtype=float)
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
                row["matches"].append({**fact, "score": score})
                if goal not in previous and fact.get("mode") in {"destination", "coarse"}:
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
    return rows, {"labels": len(labels)}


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


# Only unambiguous motion-only fragments abstain from object/room matching.
# A fragment with an unknown noun still goes through semantic retrieval.
_MOTION_WORDS = set("walk go move head turn take veer bear continue proceed step keep straight forward backwards backward back left right around ahead to the a your and slightly just".split())


def select_unified_goals(planner, current, instruction, history, pool, baseline,
                         route_rows, rows, capacity, previous, *, gap, reserve=0):
    """Rank checked moves, then add a small, diverse set of missing candidates.

    All route/atomic scores are interpreted within their own clause/channel.
    Existing rule moves and both control actions survive even if ranking is
    wrong. This is retrieval, not a completion or action classifier.
    """
    from .ordered_retrieval import words, completed_region_occurrences
    from collections import Counter

    offered = {o["goal"]: o for o in [*pool, *baseline]}
    base = {o["goal"] for o in baseline}
    moves = {g: o for g, o in offered.items() if o["kind"] in {"known", "local"}}
    nodes = getattr(planner, "nodes", {})
    entities = getattr(planner, "entities", {})
    regions = getattr(planner, "regions", {})
    mentions = getattr(planner, "target_retrieval", {}).get("mentions", [])
    current_regions = set(nodes.get(current, {}).get("regions", []))
    passed = completed_region_occurrences(mentions, planner, current_regions, history)
    tokens = words(instruction)
    pos = 0
    active = []
    # Never compare a room's similarity against an object's peak. The atomic
    # decoder has already applied an adaptive score band within each channel.
    for row in rows:
        piece = words(row["clause"])
        start = next((i for i in range(pos, len(tokens))
                      if tokens[i:i+len(piece)] == piece), None)
        end = start+len(piece) if start is not None else None
        if end is not None:
            pos = end
        facts = row.get("matches", row["eligible"]+row["matched_objects"])
        facts = [f for f in facts if f["goal"] in moves]
        if piece and set(piece) <= _MOTION_WORDS:
            facts = []
        active.append((start, end, facts))

    deferred, kept_late = {}, set()
    all_strong = {f["goal"] for _, _, fs in active for f in fs}
    for g in all_strong | {r["goal"] for row in route_rows for r in row["eligible"]}:
        if g not in moves:
            continue
        prior = set(moves[g].get("regions", [])) & passed.keys()
        if not prior:
            continue
        cutoff = max(passed[rid] for rid in prior)
        late = [(f, fs) for _, end, fs in active if end is None or end > cutoff
                for f in fs if f["goal"] == g]
        if any(not any(x["goal"] != g and x["channel"] == f["channel"] and
                       x["label"] == f["label"] and
                       current_regions & set(moves[x["goal"]].get("regions", []))
                       for x in fs) for f, fs in late):
            kept_late.add(g)
            continue
        deferred[g] = {"regions": sorted(prior), "reason": "earlier_region_with_later_route_evidence"}

    # Evidence-based ordinals, not cross-view raw cosine scores. Prefer real
    # mapped targets of outstanding mentions, then corroborated recall, then
    # a route or semantic hint alone. The final clause participates on equal
    # terms with the earlier clauses; actual progress softens completed ones.
    mention_rank = {}
    unique_pending = set()
    for m in mentions:
        if m.get("encountered_on_route"):
            continue
        ids = set(m.get("objects", [])) | set(m.get("regions", []))
        if len(ids) == 1:
            unique_pending.update(ids)
        for i, g in enumerate(m.get("ranked_nodes", [])):
            if g in moves:
                mention_rank[g] = max(mention_rank.get(g, 0.), 1/(1+i*.18))
        for g in m.get("region_consistent_nodes", []):
            if g in moves:
                mention_rank[g] = max(mention_rank.get(g, 0.), 1.)

    def fact_key(f):
        # The decoder may return many points for one instance. Prefer its
        # primary/trusted approach and checked graph distance before aliases.
        return (_TRUST.get(f.get("trust"), 2), f.get("priority", 0),
                moves[f["goal"]]["distance_m"], f["goal"])

    def meaningful(f, piece, clause_mentions):
        ident = f["instance"]
        label_words = set(words(f["label"])) - _MOTION_WORDS - {"room", "area", "the", "of", "in", "on"}
        # Existing lexical matches are a corroborating signal, not a veto
        # against synonyms. A matched region or landmark can still be novel.
        explicit = (any(ident in m.get("objects", []) or ident in m.get("regions", [])
                        for m in clause_mentions) or bool(label_words & set(piece)))
        return explicit

    route_support = defaultdict(float)
    route_wins = Counter()
    route_per_clause = []
    for row in route_rows:
        eligible = [f["goal"] for f in row["eligible"] if f["goal"] in moves]
        route_per_clause.append(eligible)
        if eligible:
            route_wins[eligible[0]] += 1
        for i, g in enumerate(eligible):
            route_support[g] = max(route_support[g], 1/(1+i*.4))

    semantic_support = defaultdict(float)
    direct_support = defaultdict(float)
    physical_support = defaultdict(float)
    match_groups = defaultdict(list)
    matched_claims = defaultdict(set)
    for ci, (start, end, facts) in enumerate(active):
        piece = words(rows[ci]["clause"])
        clause_mentions = [m for m in mentions if start is not None and
                           start <= m.get("word_index", -1) < end]
        completed = bool(clause_mentions) and all(m.get("encountered_on_route") for m in clause_mentions)
        # Rank distinct labels only inside each channel, then rank physical
        # representatives. Do not let repeated nodes amplify the score.
        for ch in _CHANNELS:
            channel = [f for f in facts if f["channel"] == ch]
            labels = sorted({f["label"] for f in channel},
                            key=lambda label: (-max(f["score"] for f in channel if f["label"] == label), label))
            ranks = {label: i for i, label in enumerate(labels)}
            # When equally matching several physical instances, prefer a
            # trusted reachable representative, not a distant repeat of
            # the same name. Keep all identities eligible.
            label_instances = defaultdict(dict)
            for f in channel:
                rank = fact_key(f)
                former = label_instances[f["label"]].get(f["instance"])
                if former is None or rank < former:
                    label_instances[f["label"]][f["instance"]] = rank
            instance_ranks = {label: {ident: i for i, (ident, _) in enumerate(
                sorted(members.items(), key=lambda item: item[1]))}
                for label, members in label_instances.items()}
            groups = defaultdict(list)
            for f in channel:
                groups[f["instance"]].append(f)
            for ident, group in groups.items():
                # One best approach per distinct physical instance; keep
                # all alternatives available for audited fallback/replan.
                choices = {}
                for f in group:
                    g = f["goal"]
                    key = (ranks[f["label"]], fact_key(f))
                    if g not in choices or key < choices[g][0]:
                        choices[g] = (key, f)
                ordered = [f for _, f in sorted(choices.values(), key=lambda x: x[0])]
                group_key = (ci, ch, ident)
                explicit_group = any(meaningful(f, piece, clause_mentions) for f in ordered)
                for i, f in enumerate(ordered):
                    g = f["goal"]
                    explicit = meaningful(f, piece, clause_mentions)
                    trust = _TRUST.get(f.get("trust"), 2)
                    label_rank = ranks[f["label"]]
                    # Region/feature evidence describes a place, not arrival.
                    # A specific primary approach is stronger. An unmatched
                    # channel's best label remains a weak fallback.
                    specific_feature = ch == "feature" and len(set(words(f["label"])) & set(piece) -
                                                               _MOTION_WORDS - {"room","area","the"}) >= 2
                    weight = (1. if explicit else .62) * (1. if ch == "landmark" else .85 if ch == "region" else .95 if specific_feature else .65)
                    weight *= (1. if trust == 0 else .90 if trust == 1 else .64)
                    weight *= (1. if not completed else .50)
                    weight /= (1+.25*label_rank+.20*i+.15*f.get("priority", 0)+
                               .22*instance_ranks[f["label"]][ident])
                    semantic_support[g] = max(semantic_support[g], weight)
                    if explicit and (ch == "landmark" and f.get("mode") in {"destination", "visible"} or ch == "region"):
                        direct_support[g] = max(direct_support[g], weight)
                    if explicit and ch == "landmark" and trust < 2 and f.get("mode") in {"destination","visible"} and f.get("priority",0)==0:
                        physical_support[g] = max(physical_support[g], weight)
                    matched_claims[g].add((ch, ident))
                # A clause contributes each physical identity once. Preserve
                # weak functional matches as a second channel when no exact
                # target is represented, not as unlimited extra candidates.
                match_groups[group_key] = [(f, explicit_group) for f in ordered]

    visited = Counter(g for receipt in history.get("movements", [])
                      if receipt.get("moved_m", 0.) > .24
                      for g in set(receipt.get("nodes", [])) |
                      ({receipt.get("target")} if receipt.get("result") == "arrived" else set()))
    def repeated(g):
        # Soft penalty only: returning to a still-outstanding explicit target
        # may be required. Never mark a room complete from the proposed path.
        return bool(visited[g] and g not in kept_late and
                    not any(i in unique_pending for _, i in matched_claims[g]))

    baseline_order = {o["goal"]: i for i, o in enumerate(baseline)}
    def relevance(g):
        # Score for selecting additions. An independent route winner with
        # support from multiple clauses is valuable even if the map has no
        # exact destination object (e.g. a doorway or a transit station).
        r, a, m = route_support[g], semantic_support[g], mention_rank.get(g, 0.)
        direct = direct_support[g]
        return (1.05*r + 1.15*a + .55*direct + .35*m
                + .32*min(2, route_wins[g])
                - (.65 if repeated(g) else 0.) - (1.5 if g in deferred else 0.))

    def order_key(g):
        return (-relevance(g), baseline_order.get(g, len(baseline)),
                moves[g]["distance_m"], g)

    def display_score(g):
        # A strong retrieval match may move up, but arbitrary weak matches
        # may not overthrow the historical geometry-first rule order. Use
        # the rule's ordinal as a prior (never Qwen logits or reference data).
        r, a, m = route_support[g], semantic_support[g], mention_rank.get(g, 0.)
        direct = direct_support[g]
        prior = 1.25/(1+.16*baseline_order[g]) if g in base else 0.
        if physical_support[g] >= .65:
            # Among independently mapped matching physical targets, let
            # trust/primary approach and distance rank break the tie rather
            # than letting a long route-text match overwhelm the object.
            evidence = 2.05*physical_support[g] + .15*m + .12*r
        else:
            evidence = .48*r + .28*a + .85*direct + .26*m + .35*min(2, route_wins[g])
        return (prior + evidence - (.65 if repeated(g) else 0.) -
                (1.5 if g in deferred else 0.))

    def display_key(g):
        return (-display_score(g), baseline_order.get(g, len(baseline)), moves[g]["distance_m"], g)

    covered = set(base)
    excluded = base | set(previous)
    accept, duplicates = distinct_goals(planner, pool, baseline, rows)
    selected = []
    rejected = {}
    represented_regions = {rid for g in base if g in moves for rid in moves[g].get("regions", [])}
    represented_entities = {t.get("entity") for g in base if g in moves
                            for t in moves[g].get("destination", {}).get("targets", []) if t.get("entity")}
    # One new representative per same unconfirmed category/region, not one
    # slot per uncertain detection. Reliable distinct identities stay separate.
    weak = set()
    def weak_group(f):
        if f["channel"] != "landmark" or f.get("trust") in {"verified", "reliable"}:
            return None
        return (f["label"], entities.get(f["instance"], {}).get("region") or
                tuple(sorted(moves[f["goal"]].get("regions", []))))

    def missing(f):
        g, ident, ch = f["goal"], f["instance"], f["channel"]
        if ch in {"region", "feature"}:
            # A covered room does not imply its object is covered. A nearby
            # primary object approach is considered separately below.
            anchors = set(regions.get(ident, {}).get("anchors", []))
            return ident not in represented_regions or (g in anchors and not anchors & covered)
        if ident not in represented_entities:
            return True
        primary = {t["node"] for t in entities.get(ident, {}).get("targets", [])
                   if t.get("approach_role") == "primary"}
        return g in primary and not primary & covered

    def available(g):
        return g in moves and g not in excluded and g not in covered and g not in deferred

    def choose(g, source, fact=None):
        if not available(g) or not accept(g, selected):
            return False
        selected.append(g)
        sources[g] = source
        covered.add(g)
        represented_regions.update(moves[g].get("regions", []))
        represented_entities.update(t.get("entity") for t in moves[g].get("destination", {}).get("targets", []) if t.get("entity"))
        if fact:
            if fact["channel"] == "landmark":
                represented_entities.add(fact["instance"])
            else:
                represented_regions.add(fact["instance"])
            if weak_group(fact) is not None:
                weak.add(weak_group(fact))
        return True

    sources = {}
    # At most one useful new route per clause, unless a different physical
    # target is supported by atomic recall. A route dominated by an already
    # offered route from the same clause and destination region adds noise.
    route_offered = set()
    def route_signature(g):
        o = moves[g]
        structural = tuple((e["type"], e.get("region", e.get("portal", e.get("label"))))
                           for e in o.get("evidence", [])
                           if e["type"] in {"enter_region", "cross_portal", "elevation_transition"})
        return (tuple(sorted(o.get("regions", []))), structural, o.get("direction"))

    def candidates_for_selection():
        candidates = []
        for ci, eligible in enumerate(route_per_clause):
            if ci in route_offered or not eligible:
                continue
            already = [g for g in eligible if g in covered]
            for g in eligible:
                if not available(g):
                    continue
                # Never suppress an informative top route merely because
                # another path has the same coarse region and heading.
                if not route_wins[g] and any(route_signature(g) == route_signature(other)
                                              for other in already):
                    rejected.setdefault(g, "covered_route_signature")
                    continue
                if accept(g, selected):
                    candidates.append((g, "route", None, ci))
                    break
        for (ci, ch, ident), group in match_groups.items():
            for f, explicit in group:
                g = f["goal"]
                if not available(g) or not missing(f):
                    continue
                if weak_group(f) is not None and weak_group(f) in weak:
                    continue
                if ch == "feature" and not explicit and not route_support[g] and not mention_rank.get(g):
                    rejected.setdefault(g, "unsupported_feature")
                    continue
                if accept(g, selected):
                    candidates.append((g, "atomic", f, ci))
                    break
        return candidates

    # Reserve diversity, NOT a fixed route prefix. If there is both a new
    # informative route and a strong missing semantic anchor, retain one of
    # each before spending spare capacity on further alternatives.
    candidates = candidates_for_selection()
    def route_choice_key(c):
        # Multi-clause route evidence, then earlier outstanding clause. Do
        # not let weak same-name atomic matches displace this route anchor.
        ci=c[3]
        start, end, _ = active[ci] if ci < len(active) else (None,None,[])
        mm=[m for m in mentions if start is not None and start<=m.get("word_index",-1)<end]
        complete=bool(mm) and all(m.get("encountered_on_route") for m in mm)
        return (complete, -route_wins[c[0]], ci, order_key(c[0]))

    if capacity >= 2:
        route_choices = [c for c in candidates if c[1] == "route" and route_wins[c[0]]]
        if route_choices:
            g, source, fact, ci = min(route_choices, key=route_choice_key)
            if choose(g, source, fact):
                route_offered.add(ci)
        semantic_choices = [c for c in candidates_for_selection() if c[1] == "atomic" and
                            (direct_support[c[0]] >= .5 or
                             c[2]["channel"] == "region" and c[0] in regions.get(c[2]["instance"], {}).get("anchors", []))]
        if semantic_choices and len(selected) < capacity:
            # If the strongest concrete match is distant, keep a nearby
            # canonical room alternative using its own channel score band.
            # This is useful when the map labels the room function but not
            # the exact requested object.
            def semantic_key(c):
                g, _, f, ci=c
                room_anchor=f["channel"]=="region" and g in regions.get(f["instance"],{}).get("anchors",[])
                # Region alternatives with independent evidence for the
                # same clause should survive a pure far-object match.
                nearby_room = room_anchor and not f["instance"] in current_regions
                return (-relevance(g), not nearby_room, moves[g]["distance_m"],g)
            g, source, fact, ci = min(semantic_choices, key=semantic_key)
            choose(g, source, fact)

    while len(selected) < capacity:
        candidates = candidates_for_selection()
        if not candidates:
            break
        candidates.sort(key=lambda item: (order_key(item[0]), item[1] != "atomic"))
        g, source, fact, ci = candidates[0]
        if choose(g, source, fact) and source == "route":
            route_offered.add(ci)

    # A soft one-slot escape hatch for a still missing clause winner or
    # canonical functional room anchor. Never refill weak similarity hits.
    if len(selected) == capacity and reserve > 0:
        extra = [c for c in candidates_for_selection() if
                 (c[1] == "route" and route_wins[c[0]] and
                  not any(g in covered for g in route_per_clause[c[3]][:1])) or
                 (c[1] == "atomic" and c[2]["channel"] == "region" and
                  c[0] in regions.get(c[2]["instance"], {}).get("anchors", []))]
        if extra:
            # A same-clause nearby room fallback provides distinct evidence
            # when a much farther exact-object candidate was already added.
            def functional_fallback(c):
                g,source,f,ci=c
                if source!="atomic" or f["channel"]!="region":
                    return False
                same_clause=[x for x in selected if any(
                    q["goal"]==x and q["channel"]=="landmark" and q.get("trust") in {"verified","reliable"}
                    for q in active[ci][2])]
                return bool(same_clause) and any(moves[g]["distance_m"] < moves[x]["distance_m"] for x in same_clause)
            g, source, fact, ci = min(extra, key=lambda c: (not functional_fallback(c), order_key(c[0])))
            choose(g, source, fact)

    # On explicit REPLAN only, recover a deferred alternative if no fresh
    # candidate survived. It is not permanently prohibited.
    if previous and not selected and capacity:
        for g in sorted(set(deferred)-excluded, key=order_key):
            if accept(g, selected):
                selected.append(g); sources[g] = "deferred_fallback"; covered.add(g)
                break
    overflow = sorted((all_strong | set(route_support)) - covered - set(previous), key=order_key)
    # Abstain rather than reorder from a flat/noisy encoder result.
    move_goals = [g for g in [*baseline_order, *selected] if g in moves]
    informative = any(route_support.values()) or any(semantic_support.values())
    ordered_moves = sorted(move_goals, key=display_key) if informative else move_goals
    evidence = defaultdict(list)
    for _, _, fs in active:
        for f in fs:
            if ((f["goal"] in selected or (f.get("proximity_link") and f["goal"] in base))
                    and f.get("mode") in {"destination","coarse"} and
                    "entity" in f and f not in evidence[f["goal"]]):
                evidence[f["goal"]].append(f)
    return selected, {"overflow_goals": overflow,
                      "duplicate_goals_skipped": {g: v for g, v in duplicates.items() if g not in covered},
                      "progress": {"passed_regions": passed, "deferred_goals": deferred,
                                   "mentions": [{"text": m["text"], "word_index": m["word_index"],
                                                 "encountered_on_route": bool(m.get("encountered_on_route"))}
                                                for m in mentions if "text" in m],
                                   "retained_later_matches": sorted(kept_late)},
                      "strong_semantic_goals": len(all_strong),
                      "novel_semantic_goals": [g for g in selected if sources[g] == "atomic"],
                      "sources": sources, "ordered_move_goals": ordered_moves,
                      "selected_evidence": dict(evidence),
                      "ranking_scores": {g: round(display_score(g), 6) for g in ordered_moves},
                      "selection_scores": {g: round(relevance(g), 6) for g in ordered_moves},
                      "repeat_demoted_goals": [g for g in ordered_moves if repeated(g)],
                      "pruned_reasons": {g: v for g, v in rejected.items() if g not in covered}}
