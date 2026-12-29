"""Construct symmetric, navigable turns on the unchanged map without policy outputs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


# Travel is in the Habitat x,z plane. Rotating right sends -z toward +x.
def right(forward):
    x, z = forward
    return np.array([-z, x])


def rotation(forward):
    angle = math.atan2(-forward[0], -forward[1])
    return [0.0, math.sin(angle / 2), 0.0, math.cos(angle / 2)]


def leg(index, u, v, direction):
    """Bound the full shortest-path polyline, including intermediate edge samples."""
    graph = index.graph
    start = graph.xyz[u]
    if not math.isfinite(index.tree(u)[0][index.column[v]]):
        return None
    points = [start]
    length = 0.0
    prev = u
    path = index.path(u, v)
    for nxt in path:
        edge = graph.edge(prev, nxt)
        points.extend(edge.path[1:])
        length += edge.length
        prev = nxt
    offset = np.asarray(points) - start
    planar = offset[:, [0, 2]]
    progress = planar @ direction
    side = np.abs(planar @ right(direction)).max()
    if (
        not 3.5 <= length <= 4.75
        or len(path) > 50
        or np.abs(offset[:, 1]).max() > 0.28
        or side > 0.60
        or progress.min() < -0.15
        or progress.max() > 4.60
        or np.diff(progress).min() < -0.16
        or not 3.55 <= progress[-1] <= 4.45
    ):
        return None
    return [round(float(length), 4), round(float(side), 4), len(path)]


def sites(index, seed, limit=16):
    # The number of sites is a cap on diagnostics only, never on the model's map.
    xyz = np.asarray(index.graph.xyz)[index.rows].astype(float)
    tree = cKDTree(xyz)
    rng = np.random.default_rng(seed)
    angles = np.arange(24) * (math.pi / 12)
    heading = np.stack((np.sin(angles), -np.cos(angles)), axis=1)
    side = np.stack((-heading[:, 1], heading[:, 0]), axis=1)
    rays = np.stack((-heading, -side, side), axis=1)
    shift = np.zeros((24, 3, 3))
    shift[:, :, [0, 2]] = rays * 4
    accepted = []
    for j in rng.permutation(len(xyz)):
        if len(accepted) == limit:
            return
        if any(math.dist(xyz[j], p) < 2.0 for p in accepted):
            continue
        errors, cols = tree.query(xyz[j] + shift)
        pivot = int(index.rows[j])
        for k in np.argsort(errors.max(1)):
            if errors[k].max() > 0.45:
                break
            start, left, end = (int(index.rows[l]) for l in cols[k])
            u = heading[k]
            trace = [
                leg(index, start, pivot, u),
                leg(index, pivot, left, -side[k]),
                leg(index, pivot, end, side[k]),
            ]
            if None in trace:
                continue
            if abs(trace[1][0] - trace[2][0]) > 0.45:
                continue
            accepted.append(xyz[j])
            yield {
                "start": start,
                "pivot": pivot,
                "left": left,
                "right": end,
                "forward": u.tolist(),
                "audit": trace,
            }
            break


def probes(site, wording=False):
    f = np.array(site["forward"])
    a, b = site["left"], site["right"]
    # Every pair shares the entire input except one direction expression.
    for flip in (False, True):
        forward = -f if flip else f
        ends = (b, a) if flip else (a, b)
        if wording:
            # Direction-only controls. Distances are deliberately unspecified.
            for name, template in (
                ("direct_steps", "Turn {} and walk a few steps. Stop."),
                ("direct_side", "Walk a little way to your {} and wait there."),
                ("direct_turn", "Make a {} turn, go forward, and stop."),
            ):
                for first, word in enumerate(("left", "right")):
                    yield (
                        name,
                        int(flip),
                        first,
                        site["pivot"],
                        rotation(forward),
                        template.format(word),
                        ends[first],
                        None,
                    )
            for first, prefix in enumerate(
                ("Walk straight ahead", "Turn around and walk straight")
            ):
                yield (
                    "direct_fb_steps",
                    int(flip),
                    first,
                    site["pivot"],
                    rotation(-right(forward)),
                    f"{prefix} for a few steps and stop.",
                    ends[first],
                    None,
                )
            continue
        for first, word in enumerate(("left", "right")):
            yield (
                "direct_lr",
                int(flip),
                first,
                site["pivot"],
                rotation(forward),
                f"Turn {word}. Walk straight for about four meters and stop.",
                ends[first],
                None,
            )
        for first, prefix in enumerate(
            ("Walk straight ahead", "Turn around and walk straight")
        ):
            yield (
                "direct_fb",
                int(flip),
                first,
                site["pivot"],
                rotation(-right(forward)),
                f"{prefix} for about four meters and stop.",
                ends[first],
                None,
            )
    if wording:
        for first, word in enumerate(("left", "right")):
            yield (
                "after_steps",
                0,
                first,
                site["start"],
                rotation(f),
                f"Walk straight for several steps. Turn {word} and walk several more steps. Stop.",
                (a, b)[first],
                site["pivot"],
            )
        return
    for turn, prefix, initial in (
        ("after_walk", "Walk straight", f),
        ("from_left", "Turn left and walk straight", right(f)),
        ("from_right", "Turn right and walk straight", -right(f)),
    ):
        for first, word in enumerate(("left", "right")):
            yield (
                turn,
                0,
                first,
                site["start"],
                rotation(initial),
                f"{prefix} for about four meters. Turn {word}. Walk straight for about four meters and stop.",
                (a, b)[first],
                site["pivot"],
            )


def build(base, out):
    from keypoint_paths import PointIndex

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph

    c = json.loads((base / "data/config.json").read_text())
    scenes = sorted(json.loads((base / "english.json").read_text())["unseen"])
    data = {}
    for i, scene in enumerate(scenes):
        index = PointIndex(GeometryGraph.load(c, scene))
        rows = list(sites(index, 2301 + i))
        print(scene, len(rows), flush=True)
        if rows:
            data[scene] = rows
    if not data:
        raise ValueError("No symmetric sites found")
    print("Total", sum(map(len, data.values())), flush=True)
    out.write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    build(args.base, args.out)
