"""Bounded candidate construction from permitted map and live RGB-D geometry."""
from collections import Counter, defaultdict
from math import dist

import numpy as np

from ..habitat import direction, heading_vector, signed_turn
from .world import clearance, length, projection, vector


def yaw_from_forward(forward):
    return signed_turn([0, 0, -1], forward)


class Planner:
    def __init__(self, world, level, cfg):
        self.world, self.level, self.cfg = world, level, cfg
        self.visits = Counter()
        self.blocked = set()
        self.collision_cells = {}
        self.revision = 0
        self.live_free, self.live_occupied = set(), set()
        self.known_blocked_cells = set()
        if level != "A":
            for edge in world.edges.values():
                if edge["status"] == "blocked":
                    first, last = edge["polyline"][0], edge["polyline"][-1]
                    for a, b in zip(edge["polyline"], edge["polyline"][1:]):
                        self.known_blocked_cells.update(world.grid.key(point)
                            for point in clearance(a, b, world.grid.radius_m)
                            if min(dist(point, first), dist(point, last)) > 1.5 * world.grid.cell_m)

    def seen(self, free, occupied):
        self.revision += 1
        self.live_free, self.live_occupied = free, occupied

    def block(self, candidate, position):
        self.blocked.add(candidate["key"])
        if candidate["edges"]:
            nearest = min(candidate["edges"], key=lambda ident: min(
                dist(point, position) for point in self.world.edges[ident]["polyline"]))
            self.blocked.add(nearest)

    def collision(self, key):
        self.collision_cells[key] = self.revision + 15

    def allowed(self, path, local, *, block_live=True):
        grid = self.world.grid
        for a, b in zip(path, path[1:]):
            swept = clearance(a, b, grid.radius_m)
            origin = grid.key(a)
            for point, key in zip(swept, grid.keys(swept)):
                k = tuple(key)
                if k != origin and block_live and (
                        k in self.known_blocked_cells or self.collision_cells.get(k, 0) > self.revision or k in self.live_occupied
                        or local.state(point) == "occupied" and k not in self.live_free):
                    return False
                if local.state(point) == "free" or k in self.live_free:
                    continue
                if self.level == "A" or grid.state(point) != "free":
                    return False
        return True

    def association(self, position, local):
        world = self.world
        node = world.nearest(position)
        if node:
            start = world.nodes[node]["position"]
            if dist(position, start) < .12 or self.allowed([position, start], local):
                return [(node, [], [position, start], [])]
        matches = []
        for ident, edge in world.edges.items():
            if edge["status"] != "observed" or ident in self.blocked:
                continue
            path = edge["polyline"]
            if min(dist(p, position) for p in path) > .48:
                continue
            match = projection(position, path)
            if match is None:
                continue
            offset, along, _, height = match
            if offset > .25 or height > .3 or not .14 < along < edge["length_m"] - .13:
                continue
            cumulative = 0.
            for i, (a, b) in enumerate(zip(path, path[1:])):
                span = dist(a, b)
                if cumulative + span >= along:
                    snapped = (np.asarray(a) + vector(a, b) * (along - cumulative) / span).tolist()
                    remaining = self.pieces([position, snapped, *path[i+1:]])
                    events = self.edge_evidence(edge, along)
                    if self.allowed(remaining, local):
                        matches.append((offset, ident, (edge["to"], [ident], remaining, events)))
                    break
                cumulative += span
        return [row[2] for row in sorted(matches)[:4]]

    @staticmethod
    def pieces(points):
        return [p for i, p in enumerate(points) if not i or dist(points[i-1], p) > .035]

    def edge_evidence(self, edge, strip_m=0.):
        if self.level < "D":
            return []
        events = edge.get("events")
        if events is None:
            events = self.world.edge_events(edge)
        return [dict(event, s_m=event["s_m"] - strip_m) for event in events if event["s_m"] + 1e-8 >= strip_m]

    def semantics(self, goal):
        if self.level < "C":
            return [], []
        seen = []
        regions = []
        position = self.world.nodes[goal]["position"]
        for entity in self.world.entities.values():
            labels = [entity["category"]]
            for row in entity["attributes"]:
                labels.extend(row["values"].get(k) for k in ("alias", "category") if row["values"].get(k))
            if entity["kind"] == "room":
                if goal in entity["anchors"]:
                    regions.extend(labels)
            elif (goal in entity["anchors"] or entity["position"] is not None and
                  dist(position, entity["position"]) < 1.8):
                seen.extend(labels)
        return sorted(set(regions)), sorted(set(seen))

    def joined(self, before, after, edge, events):
        offset = length(before)
        shifted = [dict(event, s_m=event["s_m"] + offset) for event in self.edge_evidence(edge)]
        if self.level >= "D" and len(before) >= 2 and offset > .23:
            previous = vector(*before[-2:])
            angle = signed_turn(previous, edge["start_tangent_xyz"])
            if abs(angle) >= 28:
                shifted.insert(0, {"type": "turn", "s_m": offset, "side": direction(angle), "labels": [],
                                   "entity_id": None, "status": "observed", "confidence": 1.,
                                   "source": "topology_tangent", "angle_deg": angle,
                                   "reference_tangent_xyz": previous.tolist(), "evidence_refs": edge["evidence_refs"]})
        return self.pieces(before + after[1:]), events + shifted

    def describe(self, key, kind, path, arcs, events, regions, landmarks, forward, coverage=1.):
        first = next((p for p in path[1:] if dist(path[0], p) >= .18), path[-1])
        angle = signed_turn(forward, vector(path[0], first)) if len(path) >= 2 else 0.
        return {"key": key, "kind": kind, "path": path, "edges": arcs, "events": events, "regions": regions,
                "landmarks": landmarks, "distance_m": length(path), "angle_deg": angle,
                "direction": direction(angle), "repeat": self.visits[key], "coverage": coverage,
                "status": "observed" if kind == "known" else "locally_observed" if kind == "frontier" else "n/a"}

    def known(self, position, forward, local):
        if self.level == "A":
            return []
        starts = self.association(position, local)
        result = defaultdict(list)
        max_depth = self.cfg["lookahead"] if self.level >= "E" else 1
        queue = [(node, edges, path, events, (node,)) for node, edges, path, events in starts]
        for _ in range(max_depth + 1):
            next_queue = []
            for node, edges, path, events, visited in queue:
                if edges:
                    key = "/".join(edges)
                    regions, landmarks = self.semantics(node)
                    if key not in self.blocked and edges[0] not in self.blocked:
                        result[edges[0]].append(self.describe(
                            key, "known", path, edges, events, regions, landmarks, forward))
                if len(edges) >= max_depth:
                    continue
                for ident in sorted(self.world.outgoing.get(node, [])):
                    edge = self.world.edges[ident]
                    if (edge["status"] != "observed" or edge["to"] in visited or ident in self.blocked
                            or not self.allowed(edge["polyline"], local)):
                        continue
                    extended, augmented = self.joined(path, edge["polyline"], edge, events)
                    if length(extended) <= self.cfg["max_candidate_m"]:
                        next_queue.append((edge["to"], [*edges, ident], extended, augmented, (*visited, edge["to"])))
            queue = sorted(next_queue, key=lambda row: (self.visits[row[1][0]], length(row[2]), row[1]))[
                :self.cfg["beam_width"]]
        groups = list(result.values())
        groups.sort(key=lambda group: (group[0]["repeat"], abs(group[0]["angle_deg"]), group[0]["key"]))
        # Keep the adjacent edge alongside deeper alternatives, interleaving first-edge branches.
        return [g[i] for i in range(max(map(len, groups), default=0)) for g in groups if i < len(g)]

    def local(self, position, forward, local, preferred, step_length):
        candidates = []
        yaw = yaw_from_forward(forward)
        angles = [0, -30, 30, -60, 60, -90, 90, 180]
        if preferred is not None:
            angles = [preferred, *[angle for angle in angles if abs(angle - preferred) > 13]]
        for angle in angles:
            for size in dict.fromkeys([step_length, self.cfg["local_step_m"], .50, .25]):
                target = (np.asarray(position) + size * heading_vector(yaw + angle)).tolist()
                path = [position, target]
                key = f"local:{local.key(target)}"
                if key not in self.blocked and self.allowed(path, local):
                    coverage = float(np.mean([self.world.grid.state(p) == "free"
                                              for p in clearance(*path, self.world.grid.radius_m)])) if self.level != "A" else 0.
                    node = self.world.nearest(target) if self.level >= "C" and coverage > .99 else None
                    regions, labels = self.semantics(node) if node else ([], [])
                    candidates.append(self.describe(key, "frontier", path, [], [], regions, labels, forward, coverage))
                    break
        return candidates

    def candidates(self, position, forward, local, *, preferred=None, step_length=None, scan=True):
        cfg = self.cfg
        known = self.known(position, forward, local)
        step_length = step_length if step_length is not None else cfg["local_step_m"]
        nearby = self.local(position, forward, local, preferred, step_length)
        quota = cfg["candidates"] - 1
        if scan:
            quota -= 1
        reserved = min(3, len(nearby)) if known else len(nearby)
        selected = known[:max(0, quota - reserved)]
        selected.extend(nearby[:quota - len(selected)])
        if scan:
            selected.append(self.describe("scan", "scan", [position], [], [], [], [], forward))
        selected.append(self.describe("stop", "stop", [position], [], [], [], [], forward))
        for index, row in enumerate(selected):
            row["id"] = chr(ord("A") + index)
        return selected

    def candidate_evidence(self, candidate):
        row = candidate
        events = []
        for event in row["events"][:self.cfg["max_event_evidence"]]:
            events.append({"type": event["type"], "name": " ".join(event["labels"]), "side": event["side"],
                           "m": round(event["s_m"], 1), "status": event["status"]})
        length_m = row["distance_m"]
        evidence = {"id": row["id"], "kind": row["kind"], "m": round(length_m, 2),
                    "turn": row["direction"], "angle": round(row["angle_deg"]),
                    "rooms": row["regions"][:5], "landmarks": row["landmarks"][:6], "events": events,
                    "geometry": row["status"], "seen": round(row["coverage"], 2), "repeats": row["repeat"],
                    "known_m": round(length_m * row["coverage"], 2),
                    "unmapped_m": round(length_m * (1. - row["coverage"]), 2)}
        if self.level >= "D" and events:
            evidence["event_confidence"] = round(min(e["confidence"] for e in row["events"]), 2)
            evidence["key_evidence"] = list(dict.fromkeys(
                f"{e['type']}:{e['side'] or ''}:{e['name']}" for e in events))
        return evidence
