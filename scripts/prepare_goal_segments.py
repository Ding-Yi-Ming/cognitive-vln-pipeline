"""Intermediate location queries mined only from verified training demonstrations.

R2R uses the authors' FGR2R_train.json (github.com/YicongHong/Fine-Grained-R2R).
RxR uses rxr_train_guide.jsonl.gz and both clocks from collect_rxr_training_poses.
These are weak targets for the initial map distribution. No STOP, duration,
action or route label is inferred from a clause, a spoken word or a landmark.
"""
import argparse
import ast
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import gzip
import json
from pathlib import Path
import pickle
import re

import numpy as np

from keypoint_paths import PointIndex

TOKEN = re.compile(r"[a-z0-9]+", re.I)
MOVE = re.compile(r"\b(?:go|head|walk|come|exit|leave|enter|step|move|take|climb|pass|"
                  r"proceed|continue|follow|cross|descend|ascend|reach|travel)\b", re.I)
COMMAND = re.compile(r"^(?:(?:and|then|now|next|you|will|can|have|to|please|just|slightly|"
                     r"again|immediately|from|there|here)\s+){0,6}(?:go|head|walk|come|exit|"
                     r"leave|enter|step|move|take|climb|pass|proceed|continue|follow|cross|"
                     r"descend|ascend|turn|make|face|veer|bear|keep|travel)\b", re.I)
# Avoid assigning a specific location to "walk forward" or "turn right".
PLACE = re.compile(r"\b(?:the|a|an|your|second|third|first|through|into|onto|between|"
                   r"inside|outside|upstairs|downstairs|past)\b", re.I)


def words(s):
    return [t.group().lower() for t in TOKEN.finditer(s)]


def cut_command(text, cut):
    """Keep original characters. Reject unfinished clauses and open-ended motion."""
    head = text[:cut].rstrip(" \n\t,;")
    if not head or len(words(head)) < 4 or len(words(text[cut:])) < 4:
        return
    if not COMMAND.match(" ".join(words(text[cut:]))):
        return
    clause = re.split(r"[.!?;,]", head.rstrip(".?!"))[-1].strip()
    movement = list(MOVE.finditer(clause))
    if not movement:
        return
    verb = movement[-1]
    rest = clause[verb.end():].strip().lower()
    if (not PLACE.search(rest) or (verb[0].lower() == "head" and rest.startswith("of "))
            or (verb[0].lower() == "take" and not re.search(r"\b(?:steps?|stairs?|hallway|door)\b", rest))):
        return
    tail = words(clause)
    if not tail or tail[-1] in {"and", "then", "or", "the", "a", "an", "your", "when",
                                "until", "to", "from", "at", "into", "through", "of", "on"}:
        return
    return head


def fgr_cuts(text, line):
    """A subpath end must also be the next subpath start (one-based in FGR)."""
    # Four instructions but only three view assignments on 14 paths.
    if (len(line["instructions"]) != len(line["chunk_view"])
            or line["instructions"].count(text) != 1):
        return
    i = line["instructions"].index(text)
    spans = line["chunk_view"][i]
    all_parts = ast.literal_eval(line["new_instructions"])
    if len(all_parts) != len(line["chunk_view"]):
        return
    parts = [words(" ".join(p)) for p in all_parts[i]]
    if len(spans) != len(parts) or any(not p for p in parts):
        return
    tokens = list(TOKEN.finditer(text))
    flat = sum(parts, [])
    matcher = SequenceMatcher(None, flat, words(text), autojunk=False)
    align = {a + j: b + j for a, b, n in matcher.get_matching_blocks() for j in range(n)}
    k = 0
    for part, left, right in zip(parts[:-1], spans[:-1], spans[1:], strict=True):
        k += len(part)
        if (len(left) != 2 or len(right) != 2 or left[1] != right[0]
                or not 1 <= left[0] < left[1] < right[1] <= len(line["path"])
                or k not in align or align.get(k-1) != align[k]-1):
            continue
        head = cut_command(text, tokens[align[k]].start())
        if head:
            yield left[1]-1, head, {"method": "fgr2r", "spans": [left, right]}


def active_pano(intervals, at):
    hit = [j for j, (a, b) in enumerate(intervals) if a <= at <= b]
    return hit[0] if len(hit) == 1 else None


def shared_cuts(row, speaker, listener):
    """Only use a distinct common panorama at the start of the next command.

    A listener's playback clock can stall or rewind. Nonmonotone clocks were
    rejected at collection; an ambiguous interval here is also ineligible.
    """
    path = row["path"]
    if (len(speaker["poses"]) != len(path) or len(listener["poses"]) != len(listener["panos"])
            or speaker["guide"] != row["instruction_id"] or listener["guide"] != speaker["guide"]
            or speaker["scene"] != row["scan"] or speaker["scene"] != listener["scene"]
            or speaker["id"] != listener["id"]):
        raise ValueError("Speaker and listener annotations from different instructions")
    text, units = row["instruction"], row["timed_instruction"]
    chunks = [words(u["word"]) for u in units]
    tokens = list(TOKEN.finditer(text))
    if [w for part in chunks for w in part] != words(text):
        return
    k = 0
    for prev, cur, part in zip(units[:-1], units[1:], chunks[:-1], strict=True):
        k += len(part)
        if not part or k == len(tokens) or "start_time" not in cur or "end_time" not in prev:
            continue
        t = cur["start_time"]
        if t is None or prev["end_time"] is None or not 0 <= t-prev["end_time"] <= 6:
            continue
        pos = tokens[k].start()
        if not re.search(r"[.?!;,]", text[tokens[k-1].end():pos]):
            continue
        head = cut_command(text, pos)
        if not head:
            continue
        i, j = active_pano(speaker["poses"], t), active_pano(listener["poses"], t)
        if (i is None or j is None or not 0 < i < len(path)-1
                or not 0 < j < len(listener["panos"])-1 or path[i] != listener["panos"][j]
                or path.count(path[i]) != 1 or listener["panos"].count(path[i]) != 1):
            continue
        yield i, head, dict(method="rxr_shared", guide=speaker["guide"],
                            listener=listener["listener"], audio=t, listener_index=j)


def candidates(labels, train, fgr, rxr, speakers, listeners):
    """Join by origin ID, exact language, raw text, scene and physical path."""
    table = {str(r["path_id"]): r for r in json.loads(fgr.read_bytes())}
    seen, tasks, keys = set(), {}, {}
    for src, path in train.items():
        with gzip.open(path) as f:
            eps = json.load(f)["episodes"]
        for ep in eps:
            key = ("rxr/" if src == "rxr" else "") + str(ep["episode_id"])
            if key not in labels:
                continue
            sc, demo = labels[key]
            ins = ep["instruction"]
            if (key in seen or demo["source"] != src or demo["text"] != ins["instruction_text"]
                    or sc != Path(ep["scene_id"]).stem or demo["trajectory"] != str(ep["trajectory_id"])):
                raise ValueError("Inconsistent train labels")
            seen.add(key)
            if src == "r2r":
                r = table[demo["trajectory"]]
                if sc != r["scan"] or len(ep["reference_path"]) != len(r["path"]):
                    raise ValueError("Different R2R path")
                tasks[key] = ep["reference_path"], list(fgr_cuts(demo["text"], r))
            else:
                uid = int(ins["instruction_id"])
                if uid in keys or ins["language"] not in ("en-IN", "en-US") or ep["info"]["role"] != "guide":
                    raise ValueError("Expected one approved English RxR guide")
                keys[uid] = key, ep["reference_path"]
        del eps
    if seen != labels.keys():
        raise ValueError("Incomplete demonstration roster")
    def clocks(path):
        with path.open() as f:
            return {r["guide"]: r for r in map(json.loads, f) if "poses" in r}
    a, b = clocks(speakers), clocks(listeners)
    joint = a.keys() & b.keys()
    if not joint or not (a.keys() | b.keys()) <= keys.keys():
        raise ValueError("Clocks missing or outside approved train")
    with gzip.open(rxr) as f:
        for row in map(json.loads, f):
            i = row["instruction_id"]
            if i not in joint:
                continue
            key, ref = keys[i]
            sc, demo = labels[key]
            if (row["scan"] != sc or demo["text"] != row["instruction"] or key != a[i]["id"]
                    or demo["trajectory"] != str(row["path_id"]) or row["split"] != "train"
                    or len(row["path"]) != len(ref) or row["language"] not in ("en-IN", "en-US")):
                raise ValueError("Different RxR guide")
            tasks[key] = ref, list(shared_cuts(row, a[i], b[i]))
            joint.remove(i)
    if joint:
        raise ValueError("No guide record")
    return tasks


def locate(route, xyz, ref, i):
    """Return a demonstrated stop candidate, never a nearest point off the walk."""
    path = xyz[route]
    distance = np.linalg.norm(np.asarray(ref)[:, None] - path[None], axis=-1)
    indices = distance.argmin(axis=1)
    j = int(indices[i])
    if not (0 < j < len(route)-1 and (np.diff(indices) >= 0).all()
            and indices[i-1] < j < indices[i+1] and distance[i, j] <= .75
            and abs(ref[i][1] - path[j, 1]) <= .3 and route.count(route[j]) == 1):
        return
    # Even a correct encounter close to the start or the final success
    # neighbourhood would not distinguish the two commands.
    gaps = np.linalg.norm(path[[0, -1]] - path[j], axis=1)
    if gaps[0] < 3 or gaps[1] < 5:
        return
    return j, float(distance[i, j]), gaps.tolist()


def identity(sc, start, rotation, text):
    return sc, start, tuple(rotation), tuple(words(text))


def select(sc, graph, examples, tasks, counts):
    xyz, index = np.asarray(graph.xyz), PointIndex(graph)
    grouped = defaultdict(list)
    full = {identity(sc, e["route"][0], e["rotation"], e["text"]) for e in examples.values()}
    for key, demo in examples.items():
        if key not in tasks:
            continue
        ref, candidates_ = tasks[key]
        route = demo["route"]
        source = demo["source"]
        for i, text, proof in candidates_:
            counts[source + "/candidates"] += 1
            loc = locate(route, xyz, ref, i)
            if loc is None:
                continue
            offset, error, gaps = loc
            start, goal = route[0], route[offset]
            # Only a short, reachable walking neighbourhood. No through-wall
            # proximity. Do not reward the end of the full instruction here.
            sites = [int(u) for u in index.rows[index.tree(goal)[0] < 1.5]]
            if not sites or start in sites or set(sites).intersection(demo["stops"]):
                continue
            ident = identity(sc, start, demo["rotation"], text)
            if ident in full:
                continue
            counts[source + "/matched"] += 1
            grouped[ident].append(dict(id=f"{key}@{offset}", source=source, scene=sc, ref_id=key,
                                       text=text, start=start, rotation=demo["rotation"],
                                       trajectory=demo["trajectory"], target=goal, offset=offset,
                                       stops=sites, reference_index=i, error=error, gaps=gaps, **proof))
    multiplicity = Counter(r["id"] for rows in grouped.values() for r in rows)
    for rows in grouped.values():
        if len({r["target"] for r in rows}) > 1:
            counts["ambiguous"] += len(rows)
            continue
        r = rows[0]
        # Two different movement clauses recorded at a single pose may
        # describe earlier or future motion. Neither is a reliable boundary.
        if multiplicity[r["id"]] != 1:
            counts["ambiguous_clock"] += 1
            continue
        counts[r["source"] + "/used"] += 1
        yield r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("labels", "graphs", "fgr", "rxr", "speaker", "listener", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--r2r-train", type=Path, default="data/r2r/R2R_VLNCE_v1-3/train/train.json.gz")
    parser.add_argument("--rxr-train", type=Path, default="data/rxr/RxR_VLNCE_v0/train/train_guide.json.gz")
    args = parser.parse_args()
    by_scene, labels = {}, {}
    for p in sorted(args.labels.glob("*.json")):
        rows = by_scene[p.stem] = json.loads(p.read_bytes())
        if labels.keys() & rows.keys():
            raise ValueError("Duplicate training ID")
        labels.update({k: (p.stem, v) for k, v in rows.items()})
    train = {"r2r": args.r2r_train, "rxr": args.rxr_train}
    tasks = candidates(labels, train, args.fgr, args.rxr, args.speaker, args.listener)
    counts = Counter()
    picked = []
    for sc, examples in by_scene.items():
        with (args.graphs / (sc + ".graph")).open("rb") as f:
            graph = pickle.load(f)
        picked.extend(select(sc, graph, examples, tasks, counts))
    if (len(picked) != len({r["id"] for r in picked})
            or {r["source"] for r in picked} != {"r2r", "rxr"}):
        raise ValueError("Missing or duplicated segment supervision")
    counts["instructions"] = len({r["ref_id"] for r in picked})
    counts["buildings"] = len({r["scene"] for r in picked})
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "segments.jsonl").open("w") as f:
        for r in picked:
            print(json.dumps(r, separators=(",", ":")), file=f)
    (args.out / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print("Intermediate training locations", counts)


if __name__ == "__main__":
    main()
