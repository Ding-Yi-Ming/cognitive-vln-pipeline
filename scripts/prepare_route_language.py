"""Align train-only English guide text to official panorama and phrase evidence.

Usage: prepare_route_language.py HUMAN STEPS OUT. OUT contains no new instructions.
"""

import argparse
import ast
import gzip
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from prepare_goal_segments import TOKEN, words


def fgr_spans(text, entry):
    """Return only whole word ranges with an unambiguous map to the original sentence."""
    if entry["instructions"].count(text) != 1 or len(entry["instructions"]) != len(entry["chunk_view"]):
        return []
    i = entry["instructions"].index(text)
    phrases = ast.literal_eval(entry["new_instructions"])
    if len(phrases) != len(entry["instructions"]):
        return []
    parts = [words(" ".join(p)) for p in phrases[i]]
    boundaries = entry["chunk_view"][i]
    if len(parts) != len(boundaries):
        return []
    raw = list(TOKEN.finditer(text))
    matcher = SequenceMatcher(None, sum(parts, []), words(text), autojunk=False)
    align = {a + j: b + j for a, b, n in matcher.get_matching_blocks() for j in range(n)}
    k, regions = 0, []
    for part, pair in zip(parts, boundaries, strict=True):
        positions = [align.get(x, -1) for x in range(k, k + len(part))]
        k += len(part)
        if (
            not positions
            or -1 in positions
            or len(pair) != 2
            or positions[-1] - positions[0] != len(part) - 1
            or not 1 <= pair[0] < pair[1] <= len(entry["path"])
        ):
            continue
        regions.append([raw[positions[0]].start(), raw[positions[-1]].end(), pair[0] - 1, pair[1] - 1])
    return regions


def rxr_spans(text, path, entry, stats):
    """Text offsets belong to the original guide, never the generated caption."""
    spans = []
    fields = (
        "text_spans",
        "text_spans_chars_start_indices",
        "text_spans_chars_end_indices",
        "landmark_source_pano_indices",
        "landmark_source_panos",
        "landmark_angle_coords",
    )
    for noun, a, b, j, pano, angle in zip(*(entry[k] for k in fields), strict=True):
        if not 0 <= j < len(path) or path[j] != pano:
            raise ValueError("Guide viewpoint mismatch")
        if text[a:b] != noun:
            # Original offsets can differ after punctuation/spacing normalization.
            matches = list(re.finditer(re.escape(noun), text))
            if len(matches) != 1 or abs(matches[0].start() - a) > 3:
                stats["discarded_span"] += 1
                continue
            a, b = matches[0].span()
            stats["realigned_span"] += 1
        if not (0 <= a < b <= len(text)) or not noun.strip():
            continue
        spans.append([a, b, j, *angle])
    return spans


def build(human, source, out, rxr):
    labels = {}
    inventory = json.loads((human / "coverage.json").read_bytes())
    for scene in inventory["labels"]:
        for i, row in json.loads((human / "labels" / f"{scene}.json").read_bytes()).items():
            if i in labels:
                raise ValueError("Duplicate ID")
            labels[i] = (scene, row)
    if len(labels) != inventory["used"]:
        raise ValueError("Incomplete training inventory")
    fgr = {str(r["path_id"]): r for r in json.loads((source / "FGR2R_train.json").read_bytes())}
    view, guides, clock, stats = {}, {}, {}, Counter()
    for key, (sc, row) in labels.items():
        if row["source"] != "r2r":
            continue
        file = fgr[row["trajectory"]]
        if sc != file["scan"]:
            raise ValueError("R2R building mismatch")
        view[key] = dict(source="r2r", size=len(file["path"]), spans=fgr_spans(row["text"], file))
    # Episode number, path number and instruction identifier are different namespaces.
    with gzip.open(rxr) as f:
        for e in json.load(f)["episodes"]:
            i = "rxr/" + str(e["episode_id"])
            if i not in labels:
                continue
            sc, l = labels[i]
            u = e["instruction"]
            uid = int(u["instruction_id"])
            if (
                uid in guides
                or sc != Path(e["scene_id"]).stem
                or l["source"] != "rxr"
                or l["text"] != u["instruction_text"]
                or l["trajectory"] != str(e["trajectory_id"])
                or u["language"] not in ("en-US", "en-IN")
                or e["info"]["role"] != "guide"
            ):
                raise ValueError("Guide and train episode disagree")
            guides[uid] = i
    with gzip.open(source / "rxr_train_guide.jsonl.gz") as f:
        for guide in map(json.loads, f):
            uid = guide["instruction_id"]
            if uid not in guides:
                continue
            i = guides[uid]
            sc, l = labels[i]
            if (
                i in view
                or guide["scan"] != sc
                or guide["split"] != "train"
                or guide["instruction"] != l["text"]
                or str(guide["path_id"]) != l["trajectory"]
            ):
                raise ValueError("Wrong guide text, building, split or path")
            clock[i] = guide["path"]
            view[i] = dict(source="rxr", size=len(guide["path"]), uid=uid, spans=[])
    taken = set()
    with gzip.open(source / "rxr_landmarks_train_guide.jsonl.gz") as f:
        for e in map(json.loads, f):
            if e["instruction_id"] not in guides:
                continue
            i = guides[e["instruction_id"]]
            sc, l = labels[i]
            if (
                i in taken
                or e["scan"] != sc
                or e["split"] != "train"
                or e["language"] not in ("en-IN", "en-US")
            ):
                raise ValueError("Wrong language or duplicated landmark annotations")
            taken.add(i)
            view[i]["spans"] = rxr_spans(l["text"], clock[i], e, stats)
    if view.keys() != labels.keys():
        raise ValueError("Incomplete official joins")
    groups = defaultdict(dict)
    for i, r in view.items():
        groups[labels[i][0]][i] = r
        stats[r["source"]] += 1
        stats[r["source"] + "_spans"] += len(r["spans"])
        stats[r["source"] + "_with_span"] += bool(r["spans"])
    out.mkdir(parents=True)
    for sc, items in groups.items():
        (out / f"{sc}.json").write_text(json.dumps(items, separators=(",", ":")))
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("human", "source", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--rxr", type=Path, default="data/rxr/RxR_VLNCE_v0/train/train_guide.json.gz")
    build(**vars(parser.parse_args()))
