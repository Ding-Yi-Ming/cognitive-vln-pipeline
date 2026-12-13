"""Rank the union of ordered and contextual walks on the same evidence.

The fixed-walk DP specializes LM-Nav's ordered landmark recurrence to a
directed chain. Rank fusion follows Cormack et al. (SIGIR 2009), k=60,
as in https://github.com/castorini/pyserini/blob/master/pyserini/fusion/_base.py.
Here the ranked items are complete walks; rank ties share a position.
"""
from copy import copy

from .entrance_context import entrance_evidence, destination_context
from .landmark_routes import WALK_COST, heading_preference
from .route_elevation import elevation_intent, height_penalty
from .route_relations import score_walk, spatial_plan


def align_walk(nodes, layers):
    """Best nondecreasing matches, with the final cue fixed at the endpoint.

    A repeated visit to the same node is a distinct position. Travel cost is
    constant for this walk, so prefix maxima suffice. Prefer later ties.
    """
    if not nodes or not layers:
        raise ValueError("need a walk and at least one cue")
    scores = [0.] * len(nodes)
    tables = []
    for layer in layers:
        best = 0
        parent = []
        for j, score in enumerate(scores):
            if score >= scores[best]:
                best = j
            parent.append(best)
        scores = [scores[parent[j]] + layer.get(n, 0.) for j, n in enumerate(nodes)]
        tables.append(parent)
    pos = len(nodes)-1
    matched = []
    for parent in reversed(tables):
        matched.append(nodes[pos])
        pos = parent[pos]
    return scores[-1], matched[::-1]


def fuse_walks(walks):
    """Each interpretation votes once for each walk, even if both proposed it."""
    for row in walks:
        row["ranks"] = {}
        for name, score in row["scores"].items():
            # An endpoint with multiple possible walks must not crowd out
            # other destinations. Count each better endpoint only once.
            better = {other["goal"] for other in walks
                      if other["scores"][name] > score}
            row["ranks"][name] = 1 + len(better)
        row["fused"] = sum(1./(60+r) for r in row["ranks"].values())
    return sorted(walks, key=lambda x: (-x["fused"], tuple(x["ranks"].values()), x["goal"]))


def joint_proposals(index, instruction, planner, start, forward, point, local, generate,
                    *, entrance_aware=False):
    """Share both MiniLM calls and both sets of graph fields with generation."""
    plain = copy(index)
    plain.contextual = plain.roles = False
    cost = dict(calls=0, input_tokens=0, compute_seconds=0.)
    views, pool, origins = {}, {}, {}
    for name, view in (("ordered", plain), ("spatial", index)):
        grounded = view.ground(instruction, planner)
        cues, layers, extra = grounded
        for key, value in extra.items():
            cost[key] += value
        if not layers:
            continue
        views[name] = cues, layers
        routes, _, _ = generate(view, instruction, planner, start, forward, point, local,
                                grounded=grounded)
        origins[name] = [r["goal"] for r in routes]
        for route in routes:
            # Preserve distinct smoothed walks to the same goal. The motor
            # must receive the original anchors of the winning proposal.
            key = route["goal"], tuple(route["edges"]), tuple(map(tuple, route["path"]))
            pool.setdefault(key, (route, []))[1].append(name)
    if not pool:
        return [], [], cost, None
    focus = "spatial" if "spatial" in views else "ordered"
    cues = views[focus][0]
    plan = spatial_plan(instruction, cues, index) if "spatial" in views else None
    request = destination_context(instruction, cues, index) if plan and entrance_aware else None
    directions = elevation_intent(instruction)
    walks = []
    for i, (route, sources) in enumerate(pool.values()):
        edges = [planner.edges[k] for k in route["edges"]]
        goal = route["goal"]
        nodes = [start]+[e["to"] for e in edges]
        if nodes[-1] != goal or any(e["from"] != n for e, n in zip(edges, nodes)):
            raise ValueError("discontinuous candidate")
        prior = heading_preference(instruction, forward, planner.nodes[start]["position"],
                                   planner.nodes[goal]["position"])
        prior -= WALK_COST * sum(e["length_m"] for e in edges)
        prior -= height_penalty(route["path"], directions)
        scores, matches, evidence = {}, {}, {}
        for name, (_, layers) in views.items():
            raw, matched = align_walk(nodes, layers)
            matches[name] = matched
            scores[name] = prior + raw
            if name == "spatial":
                evidence = score_walk(plan, dict(route, matched=matched), cues, index, planner, forward)
                scores[name] += sum(evidence["adjustments"].values())
        if request:
            details = entrance_evidence(request, nodes, evidence["openings"], index, planner)
            evidence["entrance"] = details
            if "local_order" in details["adjustments"]:
                scores["spatial"] -= evidence["adjustments"].pop("ordinal", 0.)
            for key in scores:
                scores[key] += sum(details["adjustments"].values())
        walks.append(dict(goal=goal, sources=sources, scores={k: round(s, 6) for k, s in scores.items()},
                          alignments=matches, evidence=evidence, walk=i))
    ranked = fuse_walks(walks)
    original = list(pool.values())
    selected, results = {}, []
    for item in ranked:
        goal = item["goal"]
        if goal in selected:
            continue
        selected[goal] = item["fused"]
        route = original[item["walk"]][0]
        results.append(dict(route, proposal_sources=item["sources"], joint_walk=item["walk"]))
    meta = dict(mode="joint_routes", calls=0, combined=selected, plan=plan, entrance_request=request,
                proposals=origins, walks=ranked, queries={k: v[0] for k, v in views.items()})
    return results, cues, cost, (results[0], meta)
