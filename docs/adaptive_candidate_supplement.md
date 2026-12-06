# Additive variable-length candidate experiment

The old rule options, including STOP and REPLAN, are an immutable prefix in
each decision. The optional Blink model proposes additional checked
routes and retrieves relevant, existing semantic evidence for the final options. No fixed eight-point target or one-point-per-clause quota. The
existing model worker permits A–P, so additional options may consume only
remaining action labels. No map edits, fine-tuning or new GPT call. Original
rule mode remains default.

Each clause sees the previous clause as linguistic context, current region
and actually executed history. A relative peak-to-median cutoff selects all
scores within gap * (peak - median) of the best score; flat/indistinct scores
are suppressed. Scores are not probabilities. Round-robin clause merging
prioritizes first/final then other clauses, deduplicates IDs and never fills
with below-threshold selections. REPLAN's rule history remains independent
of supplementary proposal history.

## Blink semantic evidence (current)

For Blink-8M INT8 only, after all candidates have been generated, the same
encoder compares each original instruction clause against deduplicated map
labels from the offered options. Region, landmark, region feature and portal
channels are ranked separately, so a related room does not have to compete
directly against an exact object name. The existing relative gap is reused;
flat channels do not produce hints. Compact mode emits at most two hints per
option (full mode four), independently of the number of movement candidates.

Each hint exposes the original label, the clause index, and the actual scope
(destination region/landmark/feature, route event, onward region or coarse
travel hint); available region IDs, event distances and semantic-confidence
fields are preserved. No synonym, inferred object, path validity, progress or
STOP assertion is generated. The scores are logged only, not used as Qwen
decision weights. The complete original evidence and candidate IDs remain
unchanged, including STOP and REPLAN. Qwen receives the original instruction,
history, current RGB and these related facts and retains final authority.

Native Blink batches unique labels and clauses in one encoder call; failures
keep the original prompt. Existing alternative rankers and rules-only mode
are unchanged. Decision logs record semantic_evidence matches, scores, error
and elapsed time; summary/comparison reports expose hint and timing counts.

## Frozen archive: initial-pose offline results

81 tasks, 279 clauses, mean 5.617 historical rule move candidates. All variants
retain the exact historical first movement on 56/56 prior SR@3m successes.
22 of 25 failed tasks share trajectory IDs with successful siblings; their
historical first movements provide diagnostic references, not ground truth.

| Relative gap | Mean moves | Sibling exact / 22 | Sibling within 1 m / 22 | Sink cases / 3 |
|---|---:|---:|---:|---:|
| Rules only | 5.62 | 8 | 9 | 0 |
| 0 (top 1 for all 279 clauses) | 7.57 | 10 | 17 | 3 |
| .025 | 8.27 | 10 | 17 | 3 |
| .10 (original trial) | 10.40 | 12 | 17 | 3 |
| .15 (selected pilot) | 11.37 | 12 | 18 | 3 |
| .20 | 12.05 | 12 | 18 | 3 |

At .10, clause proposal counts are 1:113, 2:66, 3:32, 4:23, 5:17, 6:12,
7:9, 8:3, 9:2, 10:2. Final unique additional move counts in 81 tasks are
0:3, 1:5, 2:7, 3:14, 4:7, 5:10, 6:18, 7:7, 8:4, 9:3, 10:1, 11:2.
Movement candidate count ranges from 3 to 14. The .10 gap is a local empirical
tradeoff and needs closed-loop and held-out-scene validation.

```bash
python scripts/compare_adaptive_candidates.py \
  --pool artifacts/ettin_initial_pose/full_pool.json \
  --model-dir models/comparison/blink-8m-int8 \
  --output artifacts/ettin_initial_pose/adaptive_comparison.json
```

The existing route-pool cache can be recreated via the instructions in
[candidate_ranker_comparison.md](candidate_ranker_comparison.md). This is
selection-only, not a navigation SR result. Online path evidence generation
adds work beyond the model's embedding scores; benchmark complete latency
and main-model input tokens in the same closed-loop experiment.

Acceptance gate: match all 81 original tasks and verify the map hash. No
regressions at SR@3m (56 original successes) or SR@0.75m (22 successes),
even if aggregate SR improves. Candidate preservation is necessary but
not sufficient. Current RGB, main ranker and execution remain unchanged;
candidate-relative cues can naturally change when the context expands.

For a real Planner initial-pose replay (no Habitat/current depth), run:

```bash
python scripts/replay_candidate_ranker.py --archive "$EVAL_ZIP" \
  --model-dir models/comparison/blink-8m-int8 --supplement \
  --episodes 10154 10155 10156 4538 --output artifacts/blink_initial_replay.json
```

The direct runtime test on these four episodes kept all original action
objects (paths, STOP/REPLAN, and letters), and added g00130 on 10154–10156.
The successful first movement g00126 (10156) and g00058 (4538) remained C
and H respectively. Supplementary route materialization and ranking took
2.09–2.56 s per decision on this CPU; this includes more than model inference.

Latest single frozen-map pilot selects .15 and keeps the existing clause merge order; see [frozen-map pilot](frozen_candidate_ablation.md#selected-single-closed-loop-pilot-latest).
