"""Rank historical indoor-landmark families from training-only aggregate counts.

The CSV records historical canonical language families (not detector precision
and not counts for each fine class). Every dataset is normalized by its number
of training instructions before ranking. CVDN is auxiliary and is not used
in the three-benchmark mean.
"""
import argparse
import csv
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cognitive_vln.mapping.landmark_tiers import CORE_LANDMARK_FAMILIES
from cognitive_vln.mapping.object_vocabulary import BASE_OBJECTS, CORE_OBJECTS, DETAIL_OBJECTS

COUNTS = {
    "r2r_ce_train": 10819,
    "rxr_en_train": 26464,
    "reverie_train": 10466,
    "cvdn_train_dialogs": 1299,
}
PRIMARY = tuple(COUNTS)[:3]


def rank(rows):
    selection = dict(CORE_LANDMARK_FAMILIES)
    result = []
    for row in rows:
        family = row["canonical_prompt"]
        counts = {key: int(row[key]) for key in COUNTS}
        rates = {key: 100 * count / COUNTS[key] for key, count in counts.items()}
        result.append({"family": family, "group": row["group"], "counts": counts,
                       "rates_pct": rates, "mean_pct": sum(rates[k] for k in PRIMARY) / len(PRIMARY),
                       "core_prompts": list(selection.get(family, ()))})
    result.sort(key=lambda r: (-r["mean_pct"], r["family"]))
    for i, row in enumerate(result, 1):
        row["rank"] = i
    assert selection.keys() <= {r["family"] for r in result}, "missing source family"
    return result


def report(rows):
    ranked = rank(rows)
    selected = [r for r in ranked if r["core_prompts"]]
    share = {}
    for key in COUNTS:
        total = sum(r["counts"][key] for r in ranked)
        covered = sum(r["counts"][key] for r in selected)
        share[key] = {"selected_family_hits": covered, "all_family_hits": total,
                      "share_pct": round(100 * covered / max(1, total), 4)}
    return {
        "training_sample_counts": COUNTS,
        "ranking_datasets": PRIMARY,
        "core_classes": list(CORE_OBJECTS),
        "detail_count": len(DETAIL_OBJECTS), "full_count": len(BASE_OBJECTS),
        "core_family_hit_share": share,
        "note": "Category-instruction incidences can overlap; these shares are NOT per-instruction coverage or detection recall.",
        "ranked_families": ranked,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, default=ROOT / "docs/object_vocabulary_stats.csv")
    parser.add_argument("--output", type=Path, help="Optional output JSON (otherwise stdout)")
    args = parser.parse_args()
    with args.stats.open(encoding="utf-8-sig", newline="") as f:
        result = report(list(csv.DictReader(f)))
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
