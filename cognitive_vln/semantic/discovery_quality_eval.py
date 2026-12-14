"""Evaluate selected visual-admission cases, not exhaustive image annotations."""
import argparse
import json

from ..io import read_json
from ..mapping.object_vocabulary import object_category_relation


def evaluate(audit, reference):
    """Count retention and definite errors separately; an invalid reply never passes."""
    inventories = audit["categories"]
    rows = {}
    totals = dict(views=0, invalid_views=0, required=0, required_retained=0,
                  forbidden=0, forbidden_found=0, forbidden_absent_valid=0, empty_expected=0,
                  empty_correct=0, cases_passed=0, valid_empty_views=0,
                  historical_required_retained=0, historical_required_lost=0)
    for ref, case in reference["cases"].items():
        categories = inventories.get(ref)
        valid = isinstance(categories, list) and all(isinstance(c, str) for c in categories)
        required, forbidden = case["required_categories"], case["forbidden_categories"]
        if valid:
            matched = lambda target: any(object_category_relation(target, c) == "exact" for c in categories)
            missing = [c for c in required if not matched(c)]
            wrong = [c for c in forbidden if matched(c)]
        else:
            missing, wrong = list(required), []
        # Historical values are assessment-only, never part of the model request.
        previous = case.get("historical_categories", [])
        previously_correct = [c for c in required
                              if any(object_category_relation(c, h) == "exact" for h in previous)]
        lost = [c for c in previously_correct if c in missing]
        empty_expected = case["must_be_empty"]
        empty_correct = valid and not categories
        passed = valid and not missing and not wrong and (not empty_expected or empty_correct)
        totals["views"] += 1
        totals["invalid_views"] += int(not valid)
        totals["required"] += len(required)
        totals["required_retained"] += len(required)-len(missing)
        totals["forbidden"] += len(forbidden)
        totals["forbidden_found"] += len(wrong)
        if valid:
            totals["forbidden_absent_valid"] += len(forbidden)-len(wrong)
        totals["historical_required_retained"] += len(previously_correct)-len(lost)
        totals["historical_required_lost"] += len(lost)
        totals["empty_expected"] += int(empty_expected)
        totals["empty_correct"] += int(empty_expected and empty_correct)
        totals["cases_passed"] += int(passed)
        totals["valid_empty_views"] += int(empty_correct)
        rows[ref] = dict(valid=valid, categories=categories, missing_required=missing,
                         forbidden_found=wrong, expected_empty=empty_expected,
                         historical_required_lost=lost, passed=passed)
    return dict(scope=reference["scope"], model=audit.get("model"), protocol=audit.get("discovery_protocol"),
                counts=totals, cases=rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True)
    p.add_argument("--audit", required=True, nargs="+")
    args = p.parse_args(argv)
    reference = read_json(args.reference)
    print(json.dumps({path: evaluate(read_json(path), reference) for path in args.audit}, indent=2))


if __name__ == "__main__":
    main()
