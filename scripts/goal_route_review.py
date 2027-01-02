"""Audit the actual training labels and compare paired evaluation rollouts, without running a policy."""

from collections import Counter
from math import isfinite
from statistics import median

from goal_route_changes import outcomes, read
from prepare_goal_precision import TRAIN_SUCCESS_M


def training_rollouts(decisions, demos, cache):
    """Check both map views against measured physical distances. Only training IDs are legal."""
    traces = read(decisions / "decisions.json")
    counts = read(decisions / "counts.json")
    summary = {s: Counter() for s in counts}
    for path in sorted((demos / "labels").glob("*.json")):
        labels = read(path)
        cases = read(cache / path.name)["cases"]
        if cases.keys() != labels.keys():
            raise ValueError("Mismatched training distances")
        for key, row in labels.items():
            trace = traces.pop(key)
            case = cases[key]
            d = dict(zip(case["stops"], case["distance"], strict=True))
            valid = {
                u
                for u, v, ok in zip(case["stops"], case["distance"], case["reachable"], strict=True)
                if ok and v < TRAIN_SUCCESS_M
            }
            if valid != set(row["stops"]) or set(d) != set(row["context_stops"]):
                raise ValueError(f"Incorrect stop set for {key}")
            for view in (trace, trace["without_inventory"]):
                if (
                    view["scene"] != path.stem
                    or view["start"] != row["route"][0]
                    or view["source"] != row["source"]
                    or view["success"] != (view["end"] in valid)
                ):
                    raise ValueError(f"Training decision does not match {key}")
            src = summary[row["source"]]
            src["n"] += 1
            src["hits"] += trace["success"]
            src["unrewarded_inside_3m"] += trace["end"] in d and not trace["success"]
            src["initial_hits"] += trace["departure_candidates"][0] in valid
    if traces or any(
        (s["n"], s["hits"], s["initial_hits"])
        != (counts[name]["all"], counts[name]["success"], counts[name]["initial_hit"])
        for name, s in summary.items()
    ):
        raise ValueError("Unexpected or incomplete rollout roster")
    return summary


def proof_checks(checks, demos, *, supervised_only=False):
    """Audit real teacher targets and any policy decisions separately."""
    summary = Counter()
    for batch in checks:
        if not all(isfinite(x) and x > 0 for x in batch["delta"].values()):
            raise ValueError("Inactive training group")
        labels = read(demos / "labels" / (batch["scene"] + ".json"))
        for b in batch["batches"]:
            if supervised_only and ("departure_grpo" in b or "actions" in b):
                raise ValueError("Unexpected policy update in supervised training")
            p = b["teacher"] if supervised_only else b["departure_grpo"]
            nodes = p["graph_rows"]
            rows = [labels[i] for i in b["ids"]]
            for i, row in enumerate(rows):
                if set(row["stops"]) != {nodes[j] for j in p["sites"][i] if j >= 0}:
                    raise ValueError("Training stop label mismatch")
                if "joint" in b:
                    joint = b["joint"]
                    ends = joint["ends"][i]
                    prefix = row["labels"][:joint["done"][i]]
                    actual = [j for j in ends if j >= 0]
                    positive = [j >= 0 and nodes[j] in row["stops"] for j in ends]
                    if (positive != joint["positive"][i] or len(set(actual)) != len(actual)
                            or not actual or ends[joint["selected"][i]] < 0
                            or (not any(positive) and joint["nll"][i] != 0)):
                        raise ValueError("Incorrect joint route credit")
                    for end, path in zip(ends, joint["paths"][i], strict=True):
                        walk = [j for j in path if j >= 0]
                        if end >= 0 and (walk[:len(prefix)] != prefix or walk[-1] != end
                                         or len(walk) <= len(prefix)):
                            raise ValueError("Mismatched history or destination")
                    summary["joint"] += 1
                    summary["joint_covered"] += any(positive)
                    summary["joint_picked"] += positive[joint["selected"][i]]
                if supervised_only:
                    continue
                for frame in (p["initial"], p["final"]):
                    if (nodes[frame["greedy"][i]] in row["stops"]) != frame["correct"][i]:
                        raise ValueError("Incorrect stop credit")
                    summary["policy"] += 1
            q = b["precise_choices"]
            for i, col, hit, value in zip(
                b["progress"]["row"], q["chosen"], q["hit"], q["loss"], strict=True
            ):
                node = nodes[col]
                if (node in rows[i]["stops"]) != hit or not isfinite(value) or (not hit and value <= 0):
                    raise ValueError("Incorrect supervised stop credit")
                summary["supervised"] += 1
                summary["supervised_hits"] += hit
                summary["supervised_rejected_inside_3m"] += node in rows[i]["context_stops"] and not hit
    if not summary["supervised"]:
        raise ValueError("No actual training step audited")
    return summary


def compare(old, new):
    if not old or old.keys() != new.keys():
        raise ValueError("Validation rosters differ")

    def distance(row):
        d = row["ne"]
        if d is None:
            d = float("inf")
        if d < 0 or (d < 3) != bool(row["ok"]):
            raise ValueError("Official scoring mismatch")
        return d

    before = [distance(r) for r in old.values()]
    after = [distance(new[k]) for k in old]
    result = dict(n=len(old), median_m=median(after), passed=sum(r["passed"] for r in new.values()))
    for label, threshold in (("precision", TRAIN_SUCCESS_M), ("official", 3.0)):
        pairs = Counter((a < threshold, b < threshold) for a, b in zip(before, after, strict=True))
        kept = pairs[True, True]
        result[label] = dict(
            hits=kept + pairs[False, True],
            kept=kept,
            gained=pairs[False, True],
            lost=pairs[True, False],
            both_missed=pairs[False, False],
        )
    return result


def review(previous, run, epoch, demos, training):
    report = read(run / f"epoch-{epoch:02}" / "training.json")
    supervised_only = training is None
    if supervised_only:
        expected = read(demos / "coverage.json")["coverage"]
        policy = {"departure_grpo", "extra_grpo", "grpo_sources", "practice", "directions"}
        if (
            not report["supervised_only"]
            or policy.intersection(report)
            or report["auxiliary_targets"]
            or (run / "interventions.json").exists()
        ):
            raise ValueError("Non-supervised training detected")
    else:
        expected = {s: v["n"] for s, v in training.items()}
    if (
        report["epoch"] != epoch
        or report["selection_m"] != TRAIN_SUCCESS_M
        or report["inference_selection_m"] != report["eval_success_m"]
        or report["train_success_m"] != TRAIN_SUCCESS_M
        or report["eval_success_m"] != 3
        or not isfinite(report["losses"]["stop_competition"])
        or report["seen"] != expected
    ):
        raise ValueError("Training checkpoint mismatch")
    for name, counts in report["auxiliary_targets"].items():
        if counts["retained"] != report["extra_grpo"][name]["groups"]:
            raise ValueError(f"Incorrect auxiliary supervision coverage for {name}")
    proofs = proof_checks(read(run / f"checks-{epoch:02}.json"), demos, supervised_only=supervised_only)
    if report.get("joint_routes") and not proofs["joint"]:
        raise ValueError("Missing audits for joint route training")
    scores = {s: compare(outcomes(previous, s), outcomes(run, s)) for s in ("r2r", "rxr", "seen")}
    if (
        scores["r2r"]["precision"]["hits"] != report["precision"]["hits"]
        or scores["r2r"]["official"]["hits"] != report["rank"][0]
    ):
        raise ValueError("R2R report mismatch")
    record = dict(
        epoch=epoch,
        rank=report["rank"],
        best=report["best"],
        evidence=proofs,
        validation=scores,
        supervised_only=supervised_only,
        inference_selection_m=report["inference_selection_m"],
    )
    if (run / "training-sample.json").exists():
        record["training_sample"] = read(run / "training-sample.json")["counts"]
    return record
