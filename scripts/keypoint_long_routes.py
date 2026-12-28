"""Prepare audited multi-decision examples from existing MP3D training maps."""

import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from keypoint_motion import geometry, instruction
from keypoint_paths import PointIndex, teaching_plan
from rxr_fit_pool import jobs


def first_entry_cost(nodes, ends, stops):
    """Minimum selections along this demonstration before any acceptable STOP."""
    if len(ends) + 1 != len(nodes) or nodes[-1] not in stops:
        raise ValueError("Invalid route or destination")
    cost = [0 if u in stops else len(nodes) for u in nodes]
    for i in reversed(range(len(ends))):
        cost[i] = min(cost[i], 1 + min(cost[i+1:ends[i]+1]))
    return cost[0]


def distant_variants(core, variants, maps, stops):
    """Extra English exposures only where the first legal arrival is distant.

    Measure graph distance to the nearest success node. A winding path near
    the goal and a final turn inside the success region do not qualify.
    """
    selected = set()
    for pool in core.values():
        for i, demo in pool.demos.items():
            if i not in variants or first_entry_cost(demo.route, demo.end, stops[i]) < 2:
                continue
            idx = maps.memories[demo.scene].index
            distance = idx.tree(demo.route[0])[0]
            closest = min(distance[idx.column[u]] for u in stops[i])
            if not math.isfinite(closest):
                raise ValueError("Demonstrated stop is unreachable")
            if closest >= 9:
                selected.add(i)
    return selected


def command_path(start, heading, legs):
    points = [np.asarray(start, dtype=float)[[0, 2]]]
    for turn, meters in legs:
        heading += turn
        angle = math.radians(heading)
        points.append(points[-1] + meters * np.array([math.sin(angle), -math.cos(angle)]))
    return np.stack(points)


def misses_bend(points, shortcut, tolerance=.8):
    """Certify a spoken turn lies outside the entire direct path corridor."""
    a, delta = shortcut[:-1], np.diff(shortcut, axis=0)
    offset = points[1:-1, None, :] - a
    frac = ((offset * delta).sum(-1) / np.maximum(1.e-12, (delta * delta).sum(-1))).clip(0, 1)
    error = np.linalg.norm(offset - frac[..., None] * delta, axis=-1)
    return bool((error.min(axis=1) > tolerance).any())


def motion_filter(row, graph, index, *, max_legs=6):
    """Use the existing independent replay tolerances for rounded commands."""
    nodes, legs = row["nodes"], row["legs"]
    if not math.isfinite(row["geodesic"]) or row["geodesic"] < 12:
        return "short"
    if row["minimum_to_entry"] < 2 or len(legs) < 2:
        return "single"
    start, goal = nodes[0], nodes[-1]
    if (row["node"] != start or geometry(graph, nodes, row["heading"], max_legs=max_legs) != legs
            or row["text"] not in (instruction(legs, False), instruction(legs, True))):
        raise ValueError("Motion command changed since verification")
    path = command_path(graph.xyz[start], row["heading"], legs)
    xyz = graph.xyz[index.rows]
    close = ((np.linalg.norm(xyz[:, [0, 2]] - path[-1], axis=1) <= .600001)
             & (np.abs(xyz[:, 1] - graph.xyz[start, 1]) <= .550001))
    if index.rows[close].tolist() != [goal]:
        return "ambiguous_endpoint"
    # A different tie-break on an almost straight path is poor evidence for
    # planning. Require a turn that even a continuous shortcut would miss.
    shortcut = [graph.xyz[start]]
    u = start
    for v in index.path(start, goal):
        shortcut.extend(graph.edge(u, v).path[1:])
        u = v
    if not misses_bend(path, np.asarray(shortcut)[:, [0, 2]]):
        return "direct_within_tolerance"
    return None


TERMINAL = re.compile(r"\b(?:stop|wait|finish|halt|end|done|stand|stay|stopping|pause|destination|"
                      r"goal|remain|stopper|waits|stops|endpoint|finished|complete|finally|final|"
                      r"reached|arrived)\b")


def compose_text(first, second):
    """Only remove a bare terminal suffix, preserving all landmark clauses."""
    first = " ".join(first.lower().split())
    second = " ".join(second.lower().split())
    if "don't" in first or "do not" in first:
        return None
    first = re.sub(r"(?:\s+and\s+|\.\s+|,\s*)(?:stop|wait)(?:\s+there)?[.! ]*$", "", first)
    if not first or not second or TERMINAL.search(first):
        return None
    return first.rstrip(" .!,") + ". From there, " + second


def prepare(base, motion, pairs, out):
    """Input pairs have passed Habitat replay, anchor checks and split exclusion."""
    from keypoint_augment import encode, normalized
    from keypoint_model import J2

    if any(read(motion / (name + ".exit")) != 0 for name in
           ("raw", "motion_replay", "motion_make", "motion_verify", "motion_final", "done")):
        raise ValueError("Incomplete motion verification")
    if read(motion / "candidate-summary.json")["split"] != "train":
        raise ValueError("Expected training trajectories")
    cfg = read(base / "config.json")
    roster = read(base / "english-pool/english.json")
    allowed = set(roster["train"]) - set(roster["unseen"])
    known = {normalized(r["text"]) for rows in read(base / "commands.json").values() for r in rows}
    labels = read(motion / "candidate-labels.json")
    groups = defaultdict(list)
    for x in read(motion / "candidate-inputs.json"):
        row = labels.pop(x["id"])
        if row["scene"] != x["scene"] or row["source"] != "envdrop_geometry":
            raise ValueError("Wrong motion source")
        groups[x["scene"]].append(dict(row, **x))
    if labels:
        raise ValueError("Unmatched labels")
    for x in read(pairs):
        if x["angle"] != 0 or min(x["geodesic"], x["geodesic_map"]) < 12 or x["cost"] < 4:
            continue
        groups[x["scene"]].append(dict(x, source="composed"))
    if not set(groups) <= allowed:
        raise ValueError("Unexpected building in long-route data")
    # The audited MP3D maps and the original English data use the same graphs.
    reference = read(base / "stops.json")
    commands, counts, rejected = defaultdict(list), Counter(), Counter()
    for scene, rows in sorted(groups.items()):
        graph = GeometryGraph.load({"run": str(J2)}, scene)
        index = PointIndex(graph)
        entries = {e["id"]: e for _, e in jobs(scene)}
        for row in rows:
            kind, nodes = row["source"], row["nodes"]
            if kind == "composed":
                a, b = row["a"], row["b"]
                first, second = entries[a], entries[b]
                text = compose_text(first["text"], second["text"])
                if not text:
                    rejected["terminal_conflict"] += 1
                    continue
                if (text != row["candidate"] or math.dist(first["goal"], second["start"]) > .001
                        or list(first["rotation"]) != row["start_rotation"]):
                    raise ValueError("Inconsistent composition")
                key = "rxr" if b.startswith("rxr/") else "r2r"
                building, valid = reference[key]["records"][b]
                if building != scene or set(valid).intersection(nodes[:row["join_index"]+1]):
                    raise ValueError("Incorrect intermediate destination")
                row = dict(source=kind, id=f"composed/{scene}/{a}/{b}", a=a, b=b, nodes=nodes,
                           stops=valid, text=text, rotation=first["rotation"], geodesic=row["geodesic_map"])
            else:
                reason = motion_filter(row, graph, index)
                if reason:
                    rejected[reason] += 1
                    continue
            q = row["rotation"]
            angle = math.degrees(-2 * math.atan2(q[1], q[3]))
            if (not math.isfinite(angle) or abs(math.remainder(angle-row.get("heading", angle), 360)) > 1.e-5
                    or max(abs(q[0]), abs(q[2])) > 1.e-6):
                raise ValueError("Heading and orientation disagree")
            word = normalized(row["text"])
            if word in known:
                rejected["duplicate_text"] += 1
                continue
            path, end, cost = teaching_plan(graph, tuple(nodes))
            if tuple(nodes) != path or not 3 <= len(path) <= 118:
                raise ValueError("Path cannot be replayed with the physical budget")
            needed = first_entry_cost(path, end, set(row["stops"]))
            if needed < 2:
                rejected["single_entry"] += 1
                continue
            known.add(word)
            commands[scene].append(dict(row, heading=angle, cost=cost[0], entry_cost=needed))
            counts[kind] += 1
    if not counts["composed"] or not counts["envdrop_geometry"]:
        raise ValueError("Missing multi-decision source")
    stats = dict(split="train", counts=dict(counts), rejected=dict(rejected), buildings=len(commands),
                 routes=len({(s, tuple(r["nodes"])) for s, rows in commands.items() for r in rows}),
                 entry_cost=dict(Counter(r["entry_cost"] for rows in commands.values() for r in rows)))
    print("Multi-decision coverage", stats, flush=True)
    out.mkdir()
    write(out / "config.json", dict(cfg, run=str(out.resolve())))
    write(out / "commands.json", dict(commands))
    write(out / "coverage.json", stats)
    encode(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "motion", "pairs", "out"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
