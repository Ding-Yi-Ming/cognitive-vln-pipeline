"""Compare old/new language coverage without changing detector prompts.

Run from the repository with the original training annotations only.
A file per split is accepted; no simulator or model weights are needed.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cognitive_vln.mapping.object_vocabulary import (
    BASE_OBJECTS, LEGACY_BASE_OBJECTS, KNOWN_OBJECTS, LEGACY_KNOWN_OBJECTS,
    mentioned_object_categories, COARSE_BASE_OBJECTS, object_prompt_audit,
    PREVIOUS_BASE_OBJECTS, detector_prompt_candidates, VOCABULARY_TIERS,
)


def instructions(path, dataset):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        if dataset == "rxr":
            for line in f:
                row = json.loads(line)
                if row.get("language", "").lower() in {"en-us", "en-in", "en"}:
                    yield row["instruction"]
            return
        data = json.load(f)
    rows = data["episodes"] if isinstance(data, dict) else data
    for row in rows:
        if dataset == "r2r":
            instruction = row["instruction"]
            yield instruction["instruction_text"] if isinstance(instruction, dict) else instruction
        elif dataset == "reverie":
            yield from row["instructions"]
        elif dataset == "cvdn":
            target = row.get("target", "")
            messages = row["dialog_history"]
            yield " ".join([str(target), *(m["message"] for m in messages)])


def compare(texts, vocabulary=BASE_OBJECTS):
    total = old_hits = new_hits = lost = gained = detector_hits = exact_hits = 0
    supported = {c for c in set(KNOWN_OBJECTS.values()) if detector_prompt_candidates(c, vocabulary)}
    exact = set(vocabulary)
    for instruction in texts:
        old = bool(list(mentioned_object_categories(instruction, legacy=True)))
        categories = set(mentioned_object_categories(instruction))
        new = bool(categories)
        detector_hits += bool(categories & supported)
        exact_hits += bool(categories & exact)
        total += 1
        old_hits += old
        new_hits += new
        lost += old and not new
        gained += new and not old
    return {"instructions": total, "old_hits": old_hits, "new_hits": new_hits,
            "lost": lost, "gained": gained,
            "detector_exact_hits": exact_hits, "detector_exact_or_family_hits": detector_hits,
            "detector_exact_pct": round(100*exact_hits/max(total, 1), 4),
            "detector_exact_or_family_pct": round(100*detector_hits/max(total, 1), 4),
            "old_pct": round(100*old_hits/max(total, 1), 4),
            "new_pct": round(100*new_hits/max(total, 1), 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for dataset in ("r2r", "rxr", "reverie", "cvdn"):
        parser.add_argument("--"+dataset, nargs="+", type=Path, default=[])
    parser.add_argument("--tier", choices=tuple(VOCABULARY_TIERS), default="full")
    args = parser.parse_args()
    vocabulary = VOCABULARY_TIERS[args.tier]
    assert LEGACY_KNOWN_OBJECTS.keys() <= KNOWN_OBJECTS.keys(), "legacy forms lost"
    report = {"old_prompts": len(LEGACY_BASE_OBJECTS), "coarse_prompts": len(COARSE_BASE_OBJECTS), "new_prompts": len(BASE_OBJECTS),
              "old_forms": len(LEGACY_KNOWN_OBJECTS), "new_forms": len(KNOWN_OBJECTS)}
    report["prompt_sources"] = {k:v for k,v in object_prompt_audit(vocabulary).items() if k != "label_sources"}
    assert report["prompt_sources"]["non_official_count"] == 0
    report["previous_prompts"] = len(PREVIOUS_BASE_OBJECTS)
    report["active_tier"] = args.tier
    report["active_prompts"] = len(vocabulary)
    report["removed_prompt_candidates"] = {c: detector_prompt_candidates(c) for c in PREVIOUS_BASE_OBJECTS if c not in BASE_OBJECTS}
    report["legacy_forms_with_detector_candidate"] = sum(bool(detector_prompt_candidates(form, vocabulary)) for form in LEGACY_KNOWN_OBJECTS)
    for dataset in ("r2r", "rxr", "reverie", "cvdn"):
        paths = getattr(args, dataset)
        if paths:
            report[dataset] = compare((t for p in paths for t in instructions(p, dataset)), vocabulary)
            assert report[dataset]["lost"] == 0, "instruction coverage decreased"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

