"""Train-only object mentions, body-frame bearings and executed turns on the semantic map."""

import json
import math
import re
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from goal_route_language import actions, categories, mentions
from keypoint_model import GeometryGraph, GraphInputs
from keypoint_wait import exit_if_paused
from prepare_goal_precision import fingerprint
from rxr_fit_pool import jobs
from scipy.spatial.transform import Rotation


def read(path):
    return json.loads(path.read_bytes())


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-7)


def body_axes(vector, face):
    # Habitat uses -Z forward, right-handed Y-up. Positive lateral means right.
    forward = (vector * face).sum(-1)
    side = vector[..., 1] * face[..., 0] - vector[..., 0] * face[..., 1]
    return side, forward


def direction_mask(direction, delta, face):
    side, front = body_axes(delta[..., ::2], face)
    radius = np.hypot(side, front)
    if direction in ("up", "down"):
        return delta[..., 1] * (1 if direction == "up" else -1) >= 0.34
    if direction in ("left", "right"):
        return (side * (1 if direction == "right" else -1) >= 0.55 * radius) & (radius >= 0.55)
    return (front * (1 if direction == "forward" else -1) >= 0.77 * radius) & (radius >= 0.55)


def frame(xyz, rotation):
    distance = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1).cumsum()]

    def at(offset):
        return np.stack([np.interp(distance + offset, distance, v) for v in xyz.T], axis=1)

    incoming = xyz - at(-1.5)
    incoming[0] = -Rotation.from_quat(rotation).as_matrix()[:, 2]
    tangent = unit(incoming[:, ::2])
    return distance, tangent, at(1.6) - xyz, at(1.1) - xyz


def offsets(row, index):
    order, walk = [0], [row["route"][0]]
    for c in row["labels"]:
        walk.extend(index.path(walk[-1], int(index.rows[c])))
        order.append(len(walk) - 1)
    if walk != row["route"]:
        raise ValueError("Supervision and executor disagree")
    return order


def views(anchors, xyz):
    gap = np.linalg.norm(np.asarray(anchors)[:, None] - xyz[None], axis=2)
    indices = gap.argmin(1)
    return [int(u) if d[u] <= 1.2 else None for d, u in zip(gap, indices, strict=True)]


def intervals(span, source, at, distance, text_len):
    """A language alignment is a corridor, never a new stopping site."""
    a, b = span
    if source["source"] == "r2r":
        for x, y, l, r in source["spans"]:
            if a < y and b > x and at[l] is not None and at[r] is not None and at[l] < at[r]:
                return distance[at[l]], distance[at[r]], "fgr", None
    else:
        for x, y, j, yaw, _, width, _ in source["spans"]:
            if a < y and b > x and at[j] is not None:
                k = at[j]
                return distance[k], distance[k], "panorama", (j, yaw, width)
    mid = distance[-1] * ((a + b) * 0.5 / text_len)
    return mid, mid, "order", None


def detect_motion(text, source, at, xyz, rotation):
    """Only accept text directions with physical support in the correct traversal order."""
    dist, incoming, far, near = frame(xyz, rotation)
    candidates = list(actions(text))
    last = -1
    for action in candidates:
        name, span = action["name"], action["span"]
        lo, hi, how, _ = intervals(span, source, at, dist, len(text))
        if how == "order":
            if span[0] < 12:
                lo = hi = 0.0
            slack = max(2.0, min(4.0, dist[-1] * 0.18))
        else:
            slack = 1.8
        ok = direction_mask(name, far, incoming) & direction_mask(name, near, incoming)
        ok &= (dist >= lo - slack) & (dist <= hi + slack) & (dist[-1] - dist >= 1.0)
        ok &= (np.arange(len(dist)) == 0) | (dist >= 1.0)
        ok &= np.arange(len(dist)) > last
        if span[0] < 5:
            ok[1:] = False
        valid = np.flatnonzero(ok)
        if not len(valid):
            yield action, None
            continue
        center = (lo + hi) * 0.5
        if how == "fgr":
            center = lo
        k = int(valid[np.abs(dist[valid] - center).argmin()])
        last = k
        target = int(np.minimum(len(dist) - 1, np.searchsorted(dist, dist[k] + 1.4)))
        if not direction_mask(name, xyz[target] - xyz[k], incoming[k]):
            yield action, None
            continue
        yield action, (k, target, how)


def between(point, bounds1, bounds2):
    """Require a measurable gap on the ground plane and proximity to both extents."""
    a, b = np.asarray(bounds1)[:, ::2], np.asarray(bounds2)[:, ::2]
    p = np.asarray(point)[::2]
    lower, upper = np.minimum(a[1], b[1]), np.maximum(a[0], b[0])
    separated = upper - lower > 0.08
    if (
        not separated.any()
        or not ((lower[separated] <= p[separated]) & (p[separated] <= upper[separated])).all()
    ):
        return False
    d = [np.linalg.norm(p - np.clip(p, *box)) for box in (a, b)]
    return max(d) <= 2.6 and min(d) >= 0.04


class Scene:
    def __init__(self, cfg, sc, records):
        graph = GeometryGraph.load(cfg, sc)
        m = GraphInputs(cfg, sc).memory(graph, "cpu")
        self.index = m.index
        self.xyz = np.asarray(graph.xyz)
        self.scene = sc
        self.links = defaultdict(set)
        for u, p in m.links[:, m.link_features[:, -1].bool()].T.tolist():
            self.links[u].add(p)
        self.names = defaultdict(set)
        self.eligible = {"room": set(), "object": set()}
        self.extents = {}
        members = m.members.numpy().astype(bool)
        self.regions = {r: j for j, r in enumerate(m.regions.tolist())}
        self.kind = {}
        sem = records["semantic"]
        objects = {**sem["entities"], **records["context_landmarks"]}
        for u, key in enumerate(m.ids):
            room = u in self.regions
            item = sem["regions"].get(key) if room else objects.get(key)
            if not item or not m.valid[u] or (not room and not self.links[u]):
                continue
            names = categories(item, room)
            if not names:
                continue
            self.kind[u] = names
            for name in names:
                self.names[name].add(u)
            self.eligible["room" if room else "object"].add(u)
            if room:
                self.links[u] = {
                    int(x)
                    for x in np.flatnonzero(members[:, self.regions[u]])
                    if int(x) in self.index.column
                }
            elif item.get("landmark_extent", {}).get("bounds_xyz"):
                self.extents[u] = item["landmark_extent"]["bounds_xyz"]
        self.cost = self.index.distances()[0]
        self.point_ids = self.index.rows
        self.col = self.index.column
        # Approach edges are checked at extraction, without guessing across walls.
        self.on_path = defaultdict(dict)
        for u in self.kind:
            if not self.links[u]:
                continue
            column = np.array([self.col[v] for v in self.links[u]])
            ds = self.cost[:, column].min(1)
            for ix in np.flatnonzero(ds < (0.01 if u in self.regions else 2.6)):
                self.on_path[int(self.point_ids[ix])][u] = round(float(ds[ix]), 3)

    def annotate(self, row, source, task, stats, segments):
        text, route = row["text"], row["route"]
        if (
            task["scene"] != self.scene
            or task["text"] != text
            or task["rotation"] != row["rotation"]
            or str(task["trajectory"]) != row["trajectory"]
            or source["source"] != row["source"]
            or len(task["anchors"]) != source["size"]
        ):
            raise ValueError(f"Bad training join for {task['id']}")
        where = offsets(row, self.index)
        xyz = self.xyz[route]
        dist, face, _, _ = frame(xyz, row["rotation"])
        at = views(task["anchors"], xyz)
        points = set(route)
        near = defaultdict(list)
        for j, v in enumerate(route):
            for u, d in self.on_path[v].items():
                near[u].append((j, d))
        output, rejected = [], []

        def skip(cue, reason):
            rejected.append([*cue["span"], cue["kind"], cue["name"], reason])
            stats["skip/" + reason] += 1

        for cue in mentions(text):
            a, b = cue["span"]
            kind, name = cue["kind"], cue["name"]
            stats["mentions/" + kind] += 1
            group = self.names.get(name, set())
            if not group:
                skip(cue, "absent")
                continue
            lo, hi, how, pano = intervals([a, b], source, at, dist, len(text))
            radius = 3.5 if how != "order" else max(3.0, dist[-1] * 0.24)
            terminal = re.search(
                r"\b(?:stop|stand|wait|pause|halt|remain|destination)\b[^.;!?]{0,70}$", text[:a], re.I
            )
            if terminal and not re.search(
                r"\b(?:walk|turn|move|continue|go|exit|enter|pass|head|proceed)\b",
                text[terminal.start() :],
                re.I,
            ):
                lo = hi = dist[-1]
                how, radius = "terminal", 1.5
            possible = {}
            for u in group.intersection(near):
                support = [(j, d) for j, d in near[u] if lo - radius <= dist[j] <= hi + radius]
                if not support:
                    continue
                if how == "terminal":
                    support = [(j, d) for j, d in support if j == len(route) - 1]
                if not support:
                    continue

                def score(t, lo=lo, hi=hi):
                    return (
                        t[1] + 0.25 * max(lo - dist[t[0]], dist[t[0]] - hi, 0),
                        abs(dist[t[0]] - (lo + hi) * 0.5),
                    )

                possible[u] = min(support, key=score)
            if not possible:
                skip(cue, "outside_corridor")
                continue
            positives = set(possible)
            # An official panorama supplies a bearing to the landmark, not a waypoint.
            if pano and kind != "room":
                j, yaw, width = pano
                delta = self.xyz[list(sorted(possible))] - np.asarray(task["anchors"][j])
                angles = np.arctan2(delta[:, 0], -delta[:, 2])
                fits = np.abs(np.angle(np.exp(1j * (angles - yaw)))) <= min(width / 2 + 0.12, 1.0)
                plausible = {u for u, ok in zip(sorted(possible), fits, strict=True) if ok}
                if plausible:
                    positives = plausible
                    how = "ray" if how != "terminal" else "terminal"
                elif len(positives) > 1 or (
                    np.linalg.norm(delta[0, ::2]) > 1.0 and np.cos(angles[0] - yaw) < 0.0
                ):
                    skip(cue, "bearing_disagreement")
                    continue
            side = cue["bearing"]
            confirmed = {}
            if side and kind != "room":
                stats["mentions/bearing"] += 1
                for u in positives:
                    valid = [
                        j
                        for j, d in near[u]
                        if lo - radius <= dist[j] <= hi + radius
                        and (how != "terminal" or j == len(route) - 1)
                        and abs(dist[j] - dist[possible[u][0]]) <= 0.8
                        and direction_mask(side, self.xyz[u] - xyz[j], face[j])
                    ]
                    if valid:
                        confirmed[u] = min(valid, key=lambda j: abs(dist[j] - (lo + hi) * 0.5))
                if confirmed:
                    positives = set(confirmed)
            reference = min(positives, key=lambda u: (possible[u], u))
            j = confirmed.get(reference, possible[reference][0])
            competitors = self.eligible["room" if kind == "room" else "object"]
            other = sorted(competitors.intersection(self.on_path[route[j]]) - group)[:10]
            opposite = []
            if confirmed:
                # Supervise the actual side among instances of the same class.
                # Only contrast objects accessible from the same part of the walk
                # with opposite bearings across all accepted reference poses.
                inverse = {"left": "right", "right": "left", "forward": "back", "back": "forward"}[side]
                opposite = sorted(
                    u
                    for u in group - positives
                    if all(
                        u in self.on_path[route[k]]
                        and direction_mask(inverse, self.xyz[u] - xyz[k], face[k])
                        for k in set(confirmed.values())
                    )
                )[:8]
            if len(other) < 4:
                other += sorted(competitors - group - set(other))[:6]
            # Never declare another plausible local instance to be the wrong one.
            far = sorted(group - near.keys())[:12]
            if not other and not far and not opposite:
                skip(cue, "no_contrast")
                continue
            evidence = dict(
                span=[a, b],
                kind=kind,
                name=name,
                via=how,
                positive=sorted(positives),
                negative=opposite + other + far,
                step=int(j),
                relation=cue["relation"],
                relation_start=cue["relation_start"],
            )
            if confirmed:
                evidence["opposite"] = opposite
                evidence.update(
                    bearing=side,
                    modifier=cue["modifier"],
                    witness=[confirmed[k] for k in sorted(positives)],
                )
            elif side:
                skip(dict(cue, kind="bearing", name=side), "unverified_bearing")
            output.append(evidence)
        for cue, pair in detect_motion(text, source, at, xyz, row["rotation"]):
            stats["mentions/motion"] += 1
            if pair is None:
                skip(cue, "no_matching_motion")
                continue
            j, k, how = pair
            here = self.col[route[j]]
            allowed = self.cost[here]
            delta = self.xyz[self.point_ids] - xyz[j]
            mask = (allowed >= 1.0) & (allowed < 3.2) & (np.abs(delta[:, 1]) < 1.65)
            dmask = direction_mask(cue["name"], delta, face[j])
            neg = [
                int(v)
                for v in self.point_ids[mask & ~dmask]
                if v not in points and np.linalg.norm(self.xyz[v] - xyz[k]) >= 1.0
            ]
            if not neg:
                skip(cue, "no_motion_contrast")
                continue
            neg.sort(key=lambda v: abs(float(allowed[self.col[v]]) - (dist[k] - dist[j])))
            output.append(dict(cue, positive=[route[k]], negative=neg[:12], step=k, origin=j, via=how))
        output.extend(self.landmarks(text, route, output, segments, dist))
        return output, rejected, where, self.contrast(row, output, where, face)

    def landmarks(self, text, route, cues, segments, dist):
        """Provide spatial phrase -> graph-site labels, without making it a goal."""
        result = []
        point_set = set(route)

        def add(span, name, step, positive, avoid, via, entities=()):
            center = route[step]
            dd = self.cost[self.col[center]]
            alt = np.flatnonzero((dd >= 1.8) & (dd <= 5.0))
            negative = [
                int(n)
                for n in self.point_ids[alt]
                if n not in avoid and n not in point_set and n not in positive
            ]
            if positive and negative:
                result.append(
                    dict(
                        span=list(span),
                        name=name,
                        kind="place",
                        positive=sorted(positive),
                        negative=negative[:12],
                        step=step,
                        via=via,
                        entities=list(entities),
                    )
                )

        for seg in segments:
            k = seg["offset"]
            if (
                seg["target"] != route[k]
                or not text.startswith(seg["text"])
                or seg["start"] != route[0]
                or seg["target"] not in seg["stops"]
            ):
                raise ValueError("Inconsistent prefix location")
            prefix = seg["text"].rstrip(" ,.!?")
            clause = re.split(r"[,;.?!]", prefix)[-1].strip()
            if clause:
                add(
                    (len(prefix) - len(clause), len(prefix)),
                    "milestone",
                    k,
                    set(seg["stops"]),
                    set(),
                    seg["method"],
                )
        for t, cue in enumerate(cues):
            if cue["kind"] == "motion":
                continue
            span = cue["span"]
            k = cue["step"]
            rel = cue["relation"]
            approach = rel in {"to", "toward", "towards", "reach", "approach", "enter"}
            # Only include relation words for semantics verified by this target.
            # An approach position cannot teach the intrinsic front of a sofa.
            if approach or rel in (
                "into",
                "through",
                "between",
                "in between",
                "past",
                "passed",
                "pass",
                "passing",
                "near",
                "beside",
                "adjacent to",
                "close to",
                "next to",
                "by",
                "at",
                "alongside",
            ):
                span = [cue["relation_start"], span[1]]
            if rel in ("between", "in between"):
                if len(cue["positive"]) != 1 or t + 1 >= len(cues):
                    continue
                other = cues[t + 1]
                if (
                    other["kind"] == "motion"
                    or len(other["positive"]) != 1
                    or not re.fullmatch(
                        r"\s+and(?:\s+[a-z]+){0,4}\s+", text[span[1] : other["span"][0]], re.I
                    )
                ):
                    continue
                u, v = cue["positive"][0], other["positive"][0]
                if (
                    u == v
                    or u not in self.extents
                    or v not in self.extents
                    or abs(dist[k] - dist[other["step"]]) > 1.5
                ):
                    continue

                def test(n, u=u, v=v):
                    return (
                        u in self.on_path[n]
                        and v in self.on_path[n]
                        and between(self.xyz[n], self.extents[u], self.extents[v])
                    )

                if not test(route[k]):
                    continue
                columns = np.flatnonzero(self.cost[self.col[route[k]]] < 3.0)
                sites = {int(p) for p in self.point_ids[columns] if test(p)}
                avoid = {p for p, m in self.on_path.items() if u in m and v in m}
                add([span[0], other["span"][1]], "between", k, sites, avoid, "bounds", [u, v])
                continue
            if not rel or len(cue["positive"]) != 1:
                continue
            u = cue["positive"][0]
            end = route[k]
            if approach:
                # Require progress toward the mapped instance. Walking while
                # mentioning an object need not be an approach to that object.
                before = int(np.searchsorted(dist, dist[k] - 1.6))
                if before >= k or dist[k] - dist[before] < 0.75:
                    continue
                earlier = self.cost[self.col[route[before]], [self.col[n] for n in self.links[u]]].min()
                if earlier < self.on_path[end].get(u, math.inf) + 0.6:
                    continue
            # Presence at a room/object approach is weaker than orientation relative
            # to a cabinet's own front. No intrinsic orientation is inferred.
            if (approach or rel in ("into", "through")) and cue["kind"] == "room":
                if end not in self.links[u]:
                    continue
                add(span, "inside", k, {end}, self.links[u], cue["via"], [u])
            elif approach or rel in (
                "past",
                "pass",
                "passed",
                "passing",
                "through",
                "beside",
                "near",
                "next to",
                "close to",
                "adjacent to",
                "at",
                "by",
                "alongside",
                "in front of",
                "behind",
                "to the left of",
                "to the right of",
                "on the left of",
                "on the right of",
            ):
                if cue["kind"] == "room" or self.on_path[end].get(u, math.inf) > 1.15:
                    continue
                if (
                    rel in ("past", "passed", "pass", "passing")
                    and min(dist[k], dist[-1] - dist[k]) < 1.0
                ):
                    continue
                sites = {n for n in self.links[u] if self.cost[self.col[end], self.col[n]] < 1.5}
                sites.add(end)
                add(
                    span,
                    "approach",
                    k,
                    sites,
                    {n for n in self.on_path if u in self.on_path[n]},
                    cue["via"],
                    [u],
                )
        return result

    def contrast(self, row, cues, where, face):
        """Match a real departure to a location along its executed leg.

        Contrast only alternatives at the same decision. An incidental landmark
        doesn't force an extra move or turn every point on a walk into a goal.
        """
        route = row["route"]
        plans = []
        for cue in cues:
            if cue["kind"] not in ("motion", "place"):
                continue
            k = cue["step"]
            if not k:
                continue
            step = int(np.searchsorted(where, k)) - 1
            last = step == len(where) - 2
            # A goal head selects only final locations. Intermediate events must
            # never be treated as positive destinations on that head.
            if last and (k != len(route) - 1 or cue["name"] not in ("between", "approach", "inside")):
                continue
            if cue["kind"] == "motion" and cue["origin"] < where[step]:
                continue
            if cue["kind"] == "place" and cue["via"] == "order":
                continue
            at = route[where[step]]
            ref = route[where[step + 1]]
            legal = self.cost[self.col[at]]
            accepted = set(row["choices"][step])
            if last:
                positive = sorted({self.col[u] for u in row["stops"] if u in cue["positive"]})
                accepted |= {self.col[u] for u in row["stops"]}
            else:
                positive = [
                    v for v in sorted(accepted) if self.point_ids[v] in route[k : where[step + 1] + 1]
                ]
            if self.col[ref] not in positive:
                continue
            negative = []
            for u in cue["negative"]:
                c = self.col[u]
                if c in accepted or not math.isfinite(legal[c]) or u == at:
                    continue
                if not last:
                    # Same subsequent keypoint, comparable walking cost. The
                    # alternative must actually skip the referenced event.
                    after = route[where[step + 2]]
                    if (
                        u == after
                        or not math.isfinite(self.cost[c, self.col[after]])
                        or legal[c] + self.cost[c, self.col[after]]
                        > legal[self.col[ref]] + self.cost[self.col[ref], self.col[after]] + 4
                    ):
                        continue
                    first = self.index.path(at, u)
                    other = first + self.index.path(u, after)
                    if not set(other).isdisjoint(cue["positive"]):
                        continue
                    if cue["kind"] == "motion":
                        prefix = route[where[step] + 1 : cue["origin"] + 1]
                        if first[: len(prefix)] != prefix:
                            continue
                        # A parallel path may miss the exact labelled site yet make
                        # precisely the requested turn. Inspect the executed path.
                        start = cue["origin"]
                        if follows_motion(
                            self.xyz, route[start], other[len(prefix) :], cue["name"], face[start]
                        ):
                            continue
                negative.append(int(c))
            if negative:
                plans.append(
                    dict(
                        step=step,
                        kind="goal" if last else "leg",
                        span=cue["span"],
                        event=cue["name"],
                        via=cue["via"],
                        positive=list(map(int, positive)),
                        negative=negative,
                    )
                )
        return plans


def follows_motion(xyz, origin, suffix, name, face):
    """Protect alternatives that realize the same motion in the next 1–1.6 m."""
    path = xyz[[origin, *suffix]]
    lengths = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    if lengths[-1] < 1.0:
        return True  # Insufficient distance to label this alternative.
    look = np.array([np.interp([1.0, 1.4, 1.6], lengths, col) for col in path.T]).T
    return direction_mask(name, look - path[0], face).any()


def prepare_scene(item):
    sc, inputs, human, source, segments, out = item
    exit_if_paused(out)
    cfg = read(inputs / "data/config.json")
    meta = read(inputs / "graphs.json")["maps"][sc]
    if meta["split"] != "train" or not Path(cfg["run"]).samefile(inputs):
        raise ValueError("Outside training inventory")
    record = read(Path(meta["path"]))
    scene = Scene(cfg, sc, record)
    labels = read(human / "labels" / f"{sc}.json")
    views = read(source / f"{sc}.json")
    if views.keys() != labels.keys():
        raise ValueError("Missing alignment")
    rows, counts = {}, Counter()
    for src, task in jobs(sc):
        eid = task["id"]
        if eid not in labels:
            continue
        demo = labels[eid]
        if eid in rows or demo["source"] != src:
            raise ValueError("Invalid train roster")
        cues, rejected, where, plans = scene.annotate(
            demo, views[eid], task, counts, segments.get(eid, [])
        )
        rows[eid] = dict(cues=cues, rejected=rejected, offsets=where, plans=plans)
        counts["plan"] += bool(plans)
        for plan in plans:
            counts["plans/" + plan["kind"]] += 1
        kinds = {q["kind"] for q in cues}
        kinds |= {"bearing" for q in cues if "bearing" in q}
        for name in kinds | ({"any"} if kinds else set()) | {"total"}:
            counts[name] += 1
            counts[src + "/" + name] += 1
        for q in cues:
            counts["labels/" + q["kind"]] += 1
            counts["labels/" + q["via"]] += 1
            if "bearing" in q:
                counts["labels/bearing"] += 1
    if rows.keys() != labels.keys():
        raise ValueError("Missing instruction")
    dest = out / f"{sc}.json"
    dest.with_suffix(".tmp").write_text(json.dumps(rows, separators=(",", ":"), allow_nan=False))
    dest.with_suffix(".tmp").replace(dest)
    return sc, counts


def build(inputs, human, source, segments, out, workers=3, scenes=None):
    coverage = read(human / "coverage.json")
    split = read(inputs / "graphs.json")["splits"]
    if (
        set(coverage["labels"]) != set(split["train"])
        or set(split["train"]) & set(split["val_unseen"])
        or not Path(coverage["complete"]).samefile(inputs)
        or coverage["train_success_m"] != 0.75
    ):
        raise ValueError("Wrong annotation inventory")
    scs = sorted(coverage["labels"] if scenes is None else scenes)
    if not set(scs) <= set(split["train"]):
        raise ValueError("Only approve training buildings")
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    grouped = defaultdict(lambda: defaultdict(list))
    with segments.open() as file:
        for seg in map(json.loads, file):
            grouped[seg["scene"]][seg["ref_id"]].append(seg)
    jobs_ = [(sc, inputs, human, source, dict(grouped[sc]), out) for sc in scs]
    total, per = Counter(), {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sc, c in pool.map(prepare_scene, jobs_):
            total.update(c)
            per[sc] = c
            print(sc, c["total"], c["any"], c["object"], c["motion"], c["bearing"], flush=True)
    info = dict(
        counts=total,
        scenes=per,
        graphs={sc: coverage["graphs"][sc] for sc in scs},
        labels={sc: coverage["labels"][sc] for sc in scs},
        files={sc: fingerprint(out / f"{sc}.json") for sc in scs},
    )
    (out / "coverage.json").write_text(json.dumps(info, indent=2))
    print(total, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("inputs", "human", "source", "segments", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    build(**vars(parser.parse_args()))
