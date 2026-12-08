#!/usr/bin/env python3
"""Compare Blink and Qwen3-Reranker-4B on identical recorded candidate pools.

Uses the nine-episode audit ZIP/directory (episode-analysis.json and
current/*/blink-all-scores/*.json). No simulator, Qwen-9B, or ground truth
enters the retrieval calls. Historical actions are used only for diagnostics.
"""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cognitive_vln.io import write_json
from cognitive_vln.worker import ModelWorker
from cognitive_vln.v3.candidate_supplement import (
    ACTION_LABELS, DEFAULT_GAP, RerankerSupplement, rank_clauses, supplement_ids,
)


def read_archive(path, member):
    path = Path(path)
    if path.is_dir():
        return json.loads((path / member).read_text())
    with ZipFile(path) as z:
        found = [n for n in z.namelist() if n == member or n.endswith("/" + member)]
        if len(found) != 1:
            raise ValueError(f"expected exactly one {member} in {path}")
        return json.loads(z.read(found[0]))


class RecordedBlink:
    def __init__(self, calls):
        self.calls = calls
        self.index = 0
        self.scores = []

    def score(self, query, passages):
        if self.index >= len(self.calls):
            raise ValueError("unexpected extra Blink query")
        row = self.calls[self.index]
        if query != row["query"] or list(passages) != row["passages"]:
            raise ValueError("replay query or passage differs from the recorded input")
        self.index += 1
        self.scores.append(row["scores"])
        return row["scores"]


class AuditedScorer:
    def __init__(self, model):
        self.model = model
        self.scores = []

    def score(self, query, passages):
        scores = self.model.score(query, passages)
        self.scores.append(scores.tolist())
        return scores


def best_rank(score_rows, nodes, target):
    if target not in nodes or not score_rows:
        return None
    i = nodes.index(target)
    return min(1 + sum(x > row[i] for x in row) for row in score_rows)



def matched_budget_ids(score_rows, nodes, base, previous, slots):
    """Diagnostic only: rank without a gap, constrain additions to Blink's count."""
    clauses = [{"eligible": [{"goal": nodes[i]} for i in
                sorted(range(len(nodes)), key=lambda i: (-scores[i], nodes[i]))]}
               for scores in score_rows]
    return supplement_ids(clauses, base, slots, previous)


def replay_decision(instruction, trace, chosen, reference, model=None, gap=DEFAULT_GAP):
    nodes = [row["goal"] for row in trace["pool"]]
    base = trace["base_goals"]
    previous = trace["previous_blink_goals"]
    capacity = max(0, len(ACTION_LABELS) - len(base))
    calls = trace["blink_calls"]
    expected = trace["added_goals"]
    if calls:
        recorded = RecordedBlink(calls)
        passages = calls[0]["passages"]
        _, sep, context = calls[0]["query"].partition(" Current region: ")
        if not sep or len(nodes) != len(passages):
            raise ValueError("missing frozen query context or inconsistent candidate pool")
        query = "Navigation instruction: " + instruction.strip() + sep + context
        args = (instruction, query, nodes, passages)
        baseline_clauses = rank_clauses(recorded, *args, gap=gap)
        baseline = supplement_ids(baseline_clauses, base, capacity, previous)
        if recorded.index != len(calls) or baseline != expected:
            raise ValueError("Blink replay disagrees with the actual logged additions")
        if model is not None:
            reranker = AuditedScorer(model)
            reranker_clauses = rank_clauses(reranker, *args, gap=gap)
            added = supplement_ids(reranker_clauses, base, capacity, previous)
    else:
        recorded = RecordedBlink([])
        baseline, added = [], []
        if expected:
            raise ValueError("logged additions without a model call")
        reranker = AuditedScorer(model)
    baseline_options = base + baseline
    row = {"current_node": trace["current_node"], "pool_size": len(nodes),
           "base_count": len(base), "blink_added": baseline,
           "blink_options": len(baseline_options),
           "prior_qwen9b_action": chosen,
           "prior_action_in_blink": chosen in baseline_options,
           "historical_first_action": reference,
           "historical_in_pool": reference in nodes if reference else None,
           "historical_in_blink": reference in baseline_options if reference else None,
           "historical_blink_best_rank": best_rank(recorded.scores, nodes, reference)}
    if model is not None:
        reranker_options = base + added
        equal_budget = matched_budget_ids(reranker.scores, nodes, base, previous, len(baseline))
        row.update(reranker_same_budget_added=equal_budget,
                   historical_in_reranker_same_budget=reference in (base+equal_budget) if reference else None,
                   reranker_added=added, reranker_options=len(reranker_options),
                   prior_action_in_reranker=chosen in reranker_options,
                   historical_in_reranker=reference in reranker_options if reference else None,
                   historical_reranker_best_rank=best_rank(reranker.scores, nodes, reference),
                   reranker_clauses=reranker_clauses if calls else [],
                   reranker_pair_scores=reranker.scores)
    return row


def replay(archive, episode_ids, scorer=None, gap=DEFAULT_GAP):
    analysis = read_archive(archive, "episode-analysis.json")
    ids = list(episode_ids) if episode_ids else sorted(analysis)
    if len(ids) != len(set(ids)) or any(eid not in analysis for eid in ids):
        raise ValueError("episode IDs must be unique and present in the archive")
    rows = []
    for eid in ids:
        episode = analysis[eid]
        decisions = episode["runs"]["current_rerun"]["decisions"]
        traces = read_archive(archive, f"current/{episode['split']}/blink-all-scores/{eid}.json")
        if len(decisions) != len(traces):
            raise ValueError(f"{eid}: mismatched decision and candidate traces")
        historical = episode["runs"]["historical_rerun"]["decisions"][0]["chosen"]["goal"]
        for i, (decision, trace) in enumerate(zip(decisions, traces)):
            row = replay_decision(episode["instruction"], trace, decision["chosen"]["goal"],
                                  historical if i == 0 else None, scorer, gap)
            actual_goals = [option["goal"] for option in decision["options"]]
            # The dynamic coarse-anchor fallback runs after supplementation.
            # Its counterfactual result cannot be inferred from the score trace.
            offered = set(trace["base_goals"]) | set(row["blink_added"])
            if not offered <= set(actual_goals):
                raise ValueError(f"{eid}: logged supplementation differs from actual options")
            rows.append({"episode_id": eid, "step": i+1, **row,
                         "blink_actual_options": len(actual_goals),
                         "blink_post_supplement_goals": [g for g in actual_goals if g not in offered],
                         "historical_in_actual_blink": historical in actual_goals if i == 0 else None})
    return rows


def summarize(rows, include_reranker):
    first = [r for r in rows if r["historical_first_action"] is not None]
    summary = {"scope": "supplement_stage_only; final coarse-anchor fallback not replayed",
               "decisions": len(rows), "episodes": len(first),
               "historical_first_in_pool": sum(r["historical_in_pool"] for r in first),
               "blink_historical_first_covered": sum(r["historical_in_blink"] for r in first),
               "blink_mean_options": sum(r["blink_options"] for r in rows)/len(rows)}
    if all("blink_actual_options" in r for r in rows):
        summary.update(blink_actual_mean_options=sum(r["blink_actual_options"] for r in rows)/len(rows),
                       blink_actual_historical_first_covered=sum(r["historical_in_actual_blink"] for r in first))
    if include_reranker:
        summary.update(reranker_historical_first_covered=sum(r["historical_in_reranker"] for r in first),
                       reranker_same_budget_historical_first_covered=sum(r["historical_in_reranker_same_budget"] for r in first),
                       reranker_mean_options=sum(r["reranker_options"] for r in rows)/len(rows),
                       prior_qwen9b_stage_action_preserved=sum(r["prior_action_in_reranker"] and r["prior_action_in_blink"] for r in rows),
                       prior_qwen9b_stage_action_total=sum(r["prior_action_in_blink"] for r in rows))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model-python", default=sys.executable)
    p.add_argument("--model-dir", default="models/comparison/qwen3-reranker-4b")
    p.add_argument("--episode-ids", nargs="+")
    p.add_argument("--dry-run", action="store_true", help="Verify original Blink replay without loading any model")
    a = p.parse_args()
    output = Path(a.output)
    # Check all frozen input identities before starting the expensive model.
    old = replay(a.archive, a.episode_ids)
    print("Verified Blink replay:", json.dumps(summarize(old, False)), flush=True)
    if a.dry_run:
        write_json(output, {"mode": "blink_replay_only", "summary": summarize(old, False), "decisions": old})
        return
    with ModelWorker(a.model_python, "qwen3-reranker-score", a.model_dir,
                     output.with_suffix(".worker.log"), timeout=900) as worker:
        model = RerankerSupplement(worker)
        rows = replay(a.archive, a.episode_ids, model)
        result = {"mode": "frozen_pool_comparison_not_closed_loop", "model": model.meta,
                  "summary": {**summarize(rows, True), "reranker_seconds": model.seconds,
                              "reranker_input_tokens": model.input_tokens, "reranker_calls": model.calls},
                  "decisions": rows}
        write_json(output, result)
        print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
