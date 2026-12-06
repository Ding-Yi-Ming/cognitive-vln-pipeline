# Additive variable-length candidate experiment

**Current protocol:** restored original route-only `tiny_adaptive_clause_supplement_v2`. The atomic/combined protocols below are historical experiments only and are no longer selectable.

The old rule options, including STOP and REPLAN, are an immutable prefix in
each decision. The optional Blink model proposes additional checked
routes using both path and atomic map-label retrieval. No fixed eight-point target or one-point-per-clause quota. The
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

## Blink atomic candidate recall (historical)

Blink compares each original instruction clause directly against deduplicated
region names, mapped object names and region features in the expanded checked
candidate pool, **before** truncation. Separate semantic channels reuse the
relative .15 cutoff with channel/global median background, not a fixed count or a calibrated probability. Distinct
physical instances are prioritized before alternative approach nodes; property
labels never constitute proof of object identity or synonymy.

Atomic recall and the existing contextual path ranking contribute additional
goals in alternating order with the existing first/final/middle clause
allocation. All original rule moves, STOP and REPLAN retain their IDs and
paths. The total A–P action budget remains unchanged (at most 14 moves plus
STOP/REPLAN), without filling weak scores. Deduplicate IDs and coincident
poses. For supplemental goals close to the robot, suppress same-evidence
duplicates within 0.31 m. Distant goals beyond local activation (2.3 m by
default) may use a single representative if they share the same region,
floor and structural route, the representative covers their landmark
evidence, and their checked graph distance is at most half the local
activation range (1.15 m by default). Never cluster across a blocked link,
different mapped room, or unique target evidence. Base moves remain intact;
skipped goals free slots for other eligible choices. Only already checked routes may
be offered; no new map points, routes, or inferred objects are generated.

If lexically filtered object labels are semantically retrieved, only the new
candidate receives its existing map record in the normal at_destination or
coarse_target_hints field, with the original trust and local/coarse scope.
Rejected objects are excluded, unconfirmed objects remain possible, and a
far low-level object's existing coarse anchor is not an object approach.
No match annotation, clause association, similarity score, or additional
system prompt is sent to Qwen. Qwen decides the action using the unchanged
evidence schema and current RGB, including STOP. The stop evidence and
original rule options are untouched.

Native Blink batches route passages and deduplicated labels. On atomic recall
failure, the previous route-only supplemental selection remains available.
Decision logs record atomic_recall, selected goals, source, matches, timings
and errors. Summary/comparison reports count atomic additions and final
selections. Older adaptive archive results below measure route-only retrieval,
not the new combined strategy.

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

## Execution-progress and latency follow-up

The subsequent navigation protocol records structural doorway crossings from
the **executed** polyline, requiring observed transitions between the portal's
connected regions and distance/height support. Planned crossings are not
copied into history. For map-only Qwen decisions, an initial STOP without
actual movement is independently verified once per episode if a movement
option exists. The second raw-logit argmax may still choose STOP or REPLAN;
no option is masked and Blink never decides when to stop. This is a new
decision protocol, not an exact historical E4 repeat.

Route evidence uses vectorized long-polyline projection screening with exact
scalar ranking of near-ties. The frozen map, original candidate rule selection,
Blink threshold, and semantic recall/cluster settings are unchanged. On the
81 archived initial poses with controlled synthetic retrieval scores, the
candidate objects and pre-model payloads were identical before/after this
projection change (39.4 s to 30.7 s on the test CPU). This is a CPU replay,
not an A100 end-to-end speed or success-rate measurement. Replay of 141
archived executed movements reconstructed all 48 planned structural portal
events and five additional geometry-supported crossings; the original
receipts had none.

New summary diagnostics: executed_structural_portals, unmoved_stop_reviews,
unmoved_stop_review_changes, unmoved_stop_review_errors, total_episode_seconds,
and candidate_supplement's pool_prepare_seconds_total, retrieval_seconds_total,
selected_prepare_seconds_total and seconds_total. model_calls includes review
attempts in old logs; rank_calls counts navigation decisions. The current protocol disables the STOP recheck, so every decision uses one call. Per-episode JSON and live
summary/CSV remain checkpoints; the combined student_trajectories.jsonl is
rebuilt at mode completion or graceful interruption rather than rewritten for
every episode. Use a **new output directory** for this protocol and run the
same 81 tasks on the frozen map before claiming any change in SR@3m.

## Restored route-only Blink selection (current)

Restore the route-only retrieval implementation from `0ce4a20`, with
Blink-8M INT8, adaptive gap 0.15, first/final/middle clause interleaving,
and the original A–P capacity. All rule actions, their letters, and
STOP/REPLAN are an immutable prefix. Added moves are deduplicated by node
ID and appended. There is no separately scored atomic semantic channel,
progress-based region suppression, spatial clustering, fixed 12-action
target, four-addition limit, or global option reranking.

The original best available Qwen3.5-9B E4 archive recorded server commit
`8be3b48e5764ea58f21a311519fb9fb76315d978` (not available on remote
GitHub) and the v2 route-only protocol. Its 81 frozen-map tasks achieved
SR@3m 61/81 (75.31%), SPL@3m 67.81%, and SR@0.75m 26/81 (32.10%).
Applying the retrieved route-only merge implementation to its logged score
bands and actual REPLAN history reproduced all 222 supplementary goal
lists exactly. This is score-log replay, not inference or a new SR result.

Keep independent geometry/path-check speed improvements, actual executed
doorway history, evaluation timing/official goal coverage diagnostics, and
single navigation binding per entity. The existing Qwen decision prompt
and STOP review remain unchanged by this rollback. Hence this is a
controlled rollback of Blink candidate selection, not a byte-identical
checkout of the inaccessible old server commit. Evaluate a fresh output
directory to measure actual closed-loop performance with the current map
semantics. No scene name, benchmark ID, official goal or historical choice
is used to select candidates.

## Binding-only historical map-only protocol (current)

Keep the restored route-only Blink implementation. Restore the historical
map-only prompt and executed-route evidence history; do not add independent
portal inference or STOP rechecks to map-only decisions. Retain the original
instruction-scoped unconfirmed clues instead of globally filtering them.
The sole intended navigation-semantic change relative to the historical
baseline is a closer primary on an already observation-supported trusted
object approach; no new physical nodes, edges, or observation links.
Extended perception and newer mapping/verification code remain intact.
