"""Ground instruction phrases on reviewed map observations, then search complete routes."""
from collections import defaultdict
from math import cos, radians

import numpy as np

from ..habitat import signed_turn
from ..mapping.geometry import graph_distances
from ..mapping.semantic import ALIASES
from .embedding_search import FUNCTION_WORDS
from .instruction_roles import SKIP, assign_roles, normalize, terminal_rewards
from .landmark_context import build_context, contextual_bonus, qualify
from .landmark_search import align, backtrack, propagate
from .landmark_weights import ORIGINAL
from .ordered_retrieval import instruction_mentions, words
from .sol_context import map_facts

WALK_COST = ORIGINAL.walk
OPENINGS = (ALIASES["door"] - {"exit"}) | {"doorways", "doors", "entryway", "gate"}
FILLER = FUNCTION_WORDS | set("take stand reach get keep once make way veer face facing "
                              "step steps slightly next down towards again ahead straight "
                              "end side inside outside first last second one two three here "
                              "other cross along another between passed spot when just "
                              "immediately done behind front direction".split())


def landmarks(instruction, semantic, *, contextual=False, roles=False):
    """Keep the map's alias and taxonomy rules. Also retain unmatched noun phrases."""
    filler = FILLER | SKIP if roles else FILLER
    tokens = words(instruction)
    groups = semantic.get("region_groups", {})
    matches = instruction_mentions(instruction, semantic["entities"], semantic["regions"], groups)
    at = {row["word_index"]: row for row in matches}
    result = []
    previous_end = 0
    i = 0
    while i < len(tokens):
        if i in at:
            row = at[i]
            end = i + len(words(row["text"]))
            rooms = set(row["regions"])
            rooms.update(r for gid in row["groups"] for r in groups[gid]["leaf_regions"])
            ids = rooms | set(row["objects"])
        elif (roles and tokens[i] in {"step", "stair"} and i and
              tokens[i-1] in {"first", "last", "second", "bottom", "top"}):
            ids = {r for r, row in semantic["regions"].items() if row["category"] in ALIASES["stairs"]}
            end = i+1
        elif tokens[i] in OPENINGS:
            ids, end = set(semantic.get("portals", {})), i + 1
        elif tokens[i] in filler:
            i += 1
            continue
        else:
            ids, end = set(), i + 1
            while end < len(tokens) and tokens[end] not in filler | OPENINGS and end not in at:
                end += 1
            if end in at or (end < len(tokens) and tokens[end] in OPENINGS):
                i = end  # adjectives are included with the following head
                continue
        left = i
        while left > max(i-3, previous_end) and tokens[left-1] not in filler | OPENINGS:
            left -= 1
        phrase = " ".join(tokens[left:end])
        if ids or phrase not in {"room", "area", "space", "foot"}:
            cue = {"phrase": phrase, "ids": sorted(ids), "index": i}
            if contextual:
                cue["end"] = end
                if i in at and at[i].get("preferred_regions"):
                    cue["preferred_regions"] = at[i]["preferred_regions"]
            result.append(cue)
        previous_end = end
        i = end
    return result


def _encode(worker, texts):
    vectors, tokens, seconds, calls = [], 0, 0., 0
    for i in range(0, len(texts), 128):
        batch = texts[i:i+128]
        response = worker.call({"texts": batch})
        vectors.extend(response["vectors"])
        calls += 1
        tokens += response["input_tokens"]
        seconds += response["seconds"]
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) != len(texts) or not np.isfinite(matrix).all():
        raise ValueError("invalid landmark embeddings")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("empty landmark embedding")
    return matrix / norms, dict(calls=calls, input_tokens=tokens, compute_seconds=seconds)


def heading_preference(instruction, forward, origin, endpoint, *, weight=ORIGINAL.heading):
    """A soft prior only for explicit initial headings, never a geometric veto."""
    prefix = ' '.join(words(instruction)[:3])
    delta = np.subtract(endpoint, origin)
    if np.linalg.norm(delta[[0, 2]]) < .1:
        return 0.
    angle = signed_turn(forward, delta)
    for phrase, target in (("turn around", 180), ("turn left", 90), ("turn right", -90),
                           ("walk straight", 0), ("go straight", 0), ("walk forward", 0)):
        if prefix.startswith(phrase):
            return weight * cos(radians(angle-target))
    return 0.


class LandmarkIndex:
    """Read-only corpus. A node may only claim the map's existing physical bindings."""

    def __init__(self, data, encoder=None, *, contextual=False, roles=False, weights=ORIGINAL):
        self.weights = weights
        self.roles = roles
        self.contextual = contextual or roles
        self.semantic = data["semantic"]
        self.encoder = encoder
        facts, bindings = map_facts(data)
        self.names, self.documents = {}, {}
        self.links = defaultdict(dict)
        self.local = defaultdict(list)
        for rid, row in facts["regions"].items():
            name = row["label"]
            self.names[rid] = name
            self.documents[rid] = ", ".join([name, *row.get("features", [])])
            for n in self.semantic["regions"][rid]["nodes"]:
                self.links[rid][n] = 1.
        for eid, row in facts["landmarks"].items():
            self.names[eid] = row["name"]
            self.documents[eid] = " ".join([row["name"], row.get("cue", ""),
                                             *map(str, row.get("attributes", {}).values())]).strip()
        for n, links in bindings.items():
            for kind, entities in links.items():
                if kind not in {"near_side_m", "patch_side_m", "near_landmark", "near_point_estimate"}:
                    continue  # a viewpoint alone does not establish a landing
                for eid in entities:
                    quality = weights.weak_binding if kind in {"patch_side_m", "near_point_estimate"} else 1.
                    self.links[eid][n] = quality
                    self.local[n].append(eid)
        for pid, row in facts["portals"].items():
            self.names[pid] = "doorway " + " ".join(row.get("room_labels", []))
            self.documents[pid] = row["description"]
            for link in row.get("nearest_nodes", []):
                n = link["node"]
                self.links[pid][n] = 1 / (1 + weights.portal * link["distance_m"])
                self.local[n].append(pid)
        self.ids = sorted(k for k in self.links if self.links[k])
        if not self.ids:
            raise ValueError("no mapped landmark approaches")
        if self.contextual:
            self.context = build_context(facts, bindings, self.links, self.local, self.documents)
        self.cost = dict(calls=0, input_tokens=0, compute_seconds=0.)
        if encoder:
            texts = [self.documents[k] for k in self.ids]
            # Keep the final partial batch identical to ordered search. With
            # dynamic padding, adding longer context rows to it can perturb a
            # near-tie in alignment, changing the motor's smoothing anchors.
            self.embeddings, self.cost = _encode(encoder, texts)
            if self.contextual:
                self.enriched, extra = _encode(encoder, [self.context[k]["text"] for k in self.ids])
                for key, value in extra.items():
                    self.cost[key] += value

    def ground(self, instruction, planner):
        if self.roles:
            instruction = normalize(instruction, self.semantic)
        cues = landmarks(instruction, self.semantic, contextual=self.contextual, roles=self.roles)
        if self.contextual:
            qualify(cues, self, words(instruction))
        stats = dict(calls=0, input_tokens=0, compute_seconds=0.)
        if self.encoder and cues:
            matrix, stats = _encode(self.encoder, [c["phrase"] for c in cues])
            similarity = matrix @ self.embeddings.T
            if self.contextual:
                contextual = matrix @ self.enriched.T
        # Reverse relaxation gives distance *to* an approach on the directed graph.
        reverse = {n: {"adjacent": []} for n in planner.nodes}
        edges = {}
        for key, edge in planner.edges.items():
            if key not in planner.blocked:
                reverse[edge["to"]]["adjacent"].append(key)
                edges[key] = {"to": edge["from"], "length_m": edge["length_m"]}
        layers, retained = [], []
        for i, cue in enumerate(cues):
            direct = set(cue["ids"]) & self.links.keys()
            phrase = set(words(cue["phrase"]))
            seeds = {}
            for j, key in enumerate(self.ids):
                if direct and key not in direct:
                    continue
                lexical = len(phrase & set(words(self.documents[key]))) / max(1, len(phrase))
                dense = float(similarity[i, j]) if self.encoder else 0.
                if not direct and max(lexical, dense) < .43:
                    continue
                value = self.weights.match(direct, lexical, dense)
                if self.contextual and direct:
                    rich = float(contextual[i, j]) if self.encoder else 0.
                    value += contextual_bonus(cue, self.context[key], dense, rich)
                for n, quality in self.links[key].items():
                    seeds[n] = max(seeds.get(n, 0.), value * quality)
            if not seeds:
                continue
            # Allow an intermediate mention beside the route, using graph distance
            # instead of carrying an object through the wall to a nearby node.
            field, _ = propagate(reverse, edges, seeds, self.weights.proximity)
            layers.append({n: max(0., score) for n, score in field.items()})
            retained.append(cue)
        if layers and self.roles:
            assign_roles(retained, words(instruction))
            terminal_rewards(retained, layers)
        elif layers:
            # A terminal relation often refers to more than one landmark,
            # e.g. a chair next to a counter. Reward staying close to both.
            tokens = words(instruction)
            if len(layers) > 1:
                between = tokens[retained[-2]["index"]+1:retained[-1]["index"]]
                if set(between) & {"by", "next", "beside", "near", "with", "between", "of"}:
                    for n in layers[-1]:
                        layers[-1][n] += self.weights.relation * layers[-2].get(n, 0.)
            layers[-1] = {n: self.weights.terminal * score for n, score in layers[-1].items()}
        return retained, layers, stats

    def routes(self, instruction, planner, start, forward, limit=10, *, grounded=None):
        cues, rewards, stats = grounded if grounded is not None else self.ground(instruction, planner)
        if not rewards:
            return [], cues, stats
        nodes, edges = planner.nodes, planner.edges
        scores, tables = align(nodes, edges, start, rewards, self.weights.walk, planner.blocked)
        for n in scores:
            scores[n] += heading_preference(instruction, forward, nodes[start]["position"],
                                            nodes[n]["position"], weight=self.weights.heading)
        # Diversity on navigable distance. A nearby point behind a wall can be
        # a distinct alternative. No arbitrary generated node IDs.
        suppressed, routes = set(), []
        for n in sorted(scores, key=lambda key: (-scores[key], key)):
            if n in suppressed or not nodes[n].get("navigation_attributes", {}).get("can_stop", True):
                continue
            walk, matched = backtrack(edges, tables, n)
            if not walk and n == start and len(cues) > 1:
                continue
            routes.append(dict(goal=n, edges=walk, matched=matched, score=round(scores[n], 4)))
            if len(routes) == limit:
                break
            distances, _ = graph_distances(nodes, edges, n, planner.blocked)
            suppressed.update(v for v, distance in distances.items() if distance < 1.65)
        return routes, cues, stats
