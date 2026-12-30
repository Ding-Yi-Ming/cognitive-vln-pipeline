"""Independent verifier data. Training routes only, never new text or map nodes.

Positive and negative always refer to STOP under the source instruction.
Different legal ways to reach the same success set are all positive. The
sampling tags and the demonstrated routes are never inputs to the critic.
"""
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import random

import numpy as np

from keypoint_paths import PointIndex
from keypoint_wait import exit_if_paused


def valid_walk(index, path, node, budget):
    return (bool(path) and path[0] == node and len(path) <= budget + 1
            and all(v in index.graph.links[u] for u, v in zip(path, path[1:])))


def overlap(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def route_sets(index, row, goal, peer, rng, budget):
    """Matched five-way sets. Same origin, labels, positive walks and order.

    The reference arm samples feasible wrong stops without looking at the
    route. The mixed arm asks about a shared prefix, a boundary, a lookalike
    destination and a different direction or a real competing instruction.
    """
    demo = tuple(row["route"])
    start = row["node"]
    accepted = set(row["stops"])
    if not valid_walk(index, demo, start, budget) or demo[-1] not in accepted:
        raise ValueError("Unverified demonstration")
    distance, first, _ = index.tree(start)
    rows = index.rows
    stops = np.isin(rows, list(accepted))
    other = (rows != start) & np.isfinite(distance)
    bad = np.flatnonzero(other & ~stops)
    if not len(bad):
        return None
    paths = {}

    def shortest(i):
        end = int(rows[i])
        if end not in paths:
            paths[end] = (start, *index.path(start, end))
        return paths[end]

    good = [("demonstrated", demo)]
    # Include alternative valid stops, independent of lexical similarity.
    extras = np.flatnonzero(other & stops & (rows != demo[-1]))
    if len(extras) and (len(bad) < 4 or rng.random() < .5):
        for i in rng.sample(list(extras), len(extras)):
            path = shortest(i)
            if len(path) <= budget + 1:
                good.append(("alternate_success", path))
                break

    needed = 5 - len(good)
    random_neg, hard, used = [], [], set()
    for i in rng.sample(list(bad), len(bad)):
        p = shortest(i)
        if len(p) <= budget + 1:
            random_neg.append(("random", p))
            if len(random_neg) == needed:
                break
    if len(random_neg) != needed:
        return None

    def add(tag, path):
        if not path or len(hard) == needed or len(path) > budget + 1:
            return False
        end = path[-1]
        if end in accepted or end in used or (end == start and tag != "other_instruction"):
            return False
        if not valid_walk(index, path, start, budget):
            raise ValueError("Route crossed an unverified edge")
        hard.append((tag, tuple(path)))
        used.add(end)
        return True

    if peer is not None:
        # The peer has exactly the same physical start and heading. Its
        # verified target is outside this command's complete success set.
        if not add("other_instruction", peer):
            raise ValueError("Invalid reciprocal pair")
    # Continue along a genuine common stem, take another directed exit.
    # Reject immediate reversals and cycles accidentally created by a splice.
    nodes = index.graph.links
    pivots = list(range(1, len(demo) - 1))
    rng.shuffle(pivots)
    for j in pivots:
        u = demo[j]
        blocked = set(demo[:j + 1])
        options = [v for v in nodes[u] if v != demo[j+1] and v not in blocked]
        rng.shuffle(options)
        found = False
        for v in options:
            branch = list(demo[:j+1]) + [v]
            # Prefer a continuation of comparable length, not an immediate STOP.
            for _ in range(min(len(demo)-j-2, budget-j-1)):
                onward = [x for x in nodes[branch[-1]] if x not in branch]
                if not onward:
                    break
                a, b = index.graph.xyz[branch[-2:]]
                diffs = index.graph.xyz[onward] - b
                cos = diffs @ (b - a) / np.maximum(np.linalg.norm(diffs, axis=1), 1e-6)
                branch.append(onward[int(cos.argmax())])
            if add("fork", branch):
                found = True
                break
        if found:
            break
    # The success set can have holes. Use membership, never the route index.
    if rng.random() < .5:
        for j in range(len(demo)-2, 0, -1):
            if add("early", demo[:j+1]):
                break
    else:
        # Find an executable extension beyond a valid stop.
        extra = index.tree(demo[-1])[0]
        for i in bad[np.argsort(extra[bad])[:18]]:
            end = int(rows[i])
            if not np.isfinite(extra[i]):
                break
            leg = index.path(demo[-1], end)
            if not set(leg).intersection(demo) and add("over", demo + tuple(leg)):
                break
    delta = np.linalg.norm(index.graph.xyz[rows[bad]] - np.asarray(goal), axis=1)
    # Geometry only nominates a near miss. Navmesh labels decide validity.
    for i in bad[np.argsort(delta, kind="stable")]:
        if len(hard) >= needed or add("near", shortest(i)):
            break
    if len(hard) < needed:
        different = first[bad] != index.column[demo[1]] if len(demo) > 1 else np.ones(len(bad), bool)
        length = sum(nodes[u][v].length for u, v in zip(demo, demo[1:]))
        order = np.argsort(abs(distance[bad] - length) + (~different) * 1e4)
        for i in bad[order]:
            if add("different_exit" if len(demo) > 1 and shortest(i)[1] != demo[1] else "other",
                   shortest(i)):
                break
    for _, path in random_neg:
        add("fallback", path)
    if len(hard) != needed:
        raise ValueError("Unbalanced matched set")
    order = list(range(5))
    rng.shuffle(order)
    result = {}
    for name, neg in (("random", random_neg), ("mixed", hard)):
        pairs = good + neg
        labels = [pairs[k][1][-1] in accepted for k in order]
        if (sum(labels) != len(good) or len({p[-1] for _, p in pairs}) != 5
                or not all(valid_walk(index, p, start, budget) for _, p in pairs)):
            raise ValueError("Invalid contrast set")
        result[name] = [pairs[k] for k in order]
        if "hits" in result and labels != result["hits"]:
            raise ValueError("The two arms disagree on labels")
        result["hits"] = labels
    return result


def select_batches(data):
    # Reproduce the previous scorer-only 48/6/6 building split before adding
    # any examples. Use every action-labelled row from the 48 fitting scenes.
    by = defaultdict(list)
    for b in sorted(data, key=lambda b: (b.scene, b.source, b.starts[0].eid)):
        if len(b.starts) >= 9:
            by[b.scene, b.source].append(b)
    rng = random.Random(4606)
    selected = defaultdict(list)
    for (sc, _), items in by.items():
        selected[sc].extend(rng.sample(items, min(len(items), 3)))
    dev = sorted(rng.sample(sorted(selected), len(selected)//5))
    return dict(train=sorted(set(selected)-set(dev)), calibration=dev[::2],
                select=dev[1::2]), selected


def prepare(base, prepared, labels, out):
    import train_route_world as w
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph
    from keypoint_verifier import matched_walks
    t = w.t
    info = t.read(base / "english.json")
    cfg = t.read(base / "data/config.json")
    budget = cfg["policy"]["edge_budget"]
    if budget != 117 or cfg["navigation"]["success_m"] != 3:
        raise ValueError("Unexpected navigation limits")
    if t.read(labels / "summary.json")["tasks"] != t.read(prepared / "prepared.json")["examples"]:
        raise ValueError("Incomplete independent STOP labels")
    raw, _, _ = t.get_data(prepared, base, info, out)
    batches, _ = w.j.regroup(raw)
    split, panel = select_batches(batches)
    fit = set(split["train"])
    if ([len(split[k]) for k in ("train", "calibration", "select")] != [48,6,6]
            or set(panel) & set(info["unseen"]) or not set(panel) <= set(info["train"])):
        raise ValueError("Changed training split")
    t.write(out/"split.json", split)
    rng, counts, kinds, seen = random.Random(4607), Counter(), Counter(), set()
    for sc in sorted(panel):
        exit_if_paused(out)
        graph = GeometryGraph.load(cfg, sc)
        index = PointIndex(graph)
        jobs = {r["id"]: r for _, r in t.k.rxr_fit_pool.jobs(sc)}
        selected = {s.eid for b in panel[sc] for s in b.starts}
        data = [b for b in batches if b.scene == sc]
        exact = t.read(labels / (sc + ".json"))
        for b in data:
            for row in b.rows:
                targets = exact[row["eid"]]
                old = set(row["stops"])
                counts["corrected"] += int(old != set(targets))
                counts["added_stops"] += len(set(targets) - old)
                counts["removed_stops"] += len(old - set(targets))
                if not targets or row["route"][-1] not in targets:
                    raise ValueError("Unsuccessful demonstration")
                row["stops"] = targets
        pairs = matched_walks(data, {sc:SimpleNamespace(index=index)}, budget) if sc in fit else {}
        keep = []
        for b in data:
            rows = []
            natural = b.starts[0].eid in selected
            for s, r in zip(b.starts, b.rows, strict=True):
                i = s.eid
                job = jobs[i]
                if (i in seen or job["scene"] != sc or natural != (i in selected)
                        or not np.allclose(job["rotation"], s.rotation, atol=1e-5)):
                    raise ValueError(f"Inconsistent task {sc}/{i}")
                seen.add(i)
                row = dict(eid=i, node=s.node, rotation=s.rotation, stops=r["stops"],
                           route=r["route"], length=len(s.words))
                if sc in fit:
                    peer = next((q.route for q in pairs.get(i, []) if q.route[-1] not in r["stops"]), None)
                    sets = route_sets(index, r, job["goal"], peer, rng, budget)
                    if sets is None:
                        counts["insufficient"] += 1
                        continue
                    row.update(sets)
                    kinds.update(tag for tag, _ in sets["mixed"])
                    counts["both_valid"] += int(sum(sets["hits"]) > 1)
                    counts[b.source] += 1
                rows.append(row)
            if rows:
                keep.append(dict(source=b.source, rows=rows, natural=natural))
                counts["natural" if natural and sc in fit else "expanded" if sc in fit else "held"] += len(rows)
        (out / (sc + ".json")).write_text(json.dumps(keep, separators=(",", ":")))
        print(sc, dict(counts), dict(kinds), flush=True)
    t.write(out/"summary.json", dict(counts=dict(counts), kinds=dict(kinds)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "prepared", "labels", "out"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
