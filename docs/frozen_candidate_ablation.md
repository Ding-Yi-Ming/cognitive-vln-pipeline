# Frozen map candidate ablation, 81 tasks / 214 decisions

Do NOT rebuild the map. Reuse the archived 3f1d59e map, exact 75 train and
6 val_seen tasks, the original sensor/decision settings and Qwen3.5-9B
weights. Baseline SR@3m=56/81, SR@0.75m=22/81, SPL@3m=63.45%, mean NE=2.609m.
No 200M+ candidate model is needed.

## Local offline results

Fixed archived poses and actual executed history, without live depth or
Qwen re-scoring. The route generator reproduced the original ordered
candidate list in 211/214 states (three first decisions of 3773,3774,3775
differed). **All 151 historical chosen actions in successful episodes
(including 95 moves and 56 STOPs) were present in the regenerated rule
options.** All offline variants retain the original archive action prefix
by construction; that is not a closed-loop guarantee.

| Strategy | Mean moves across 214 states | Precise sibling endpoint at initial state /9 | At wrong STOP /9 |
|---|---:|---:|---:|
| E0 rules only | 6.37 | 1 | 2 |
| E1 full / .10 | 8.66 | 3 | 5 |
| E2 clauses / 0 (one if distinct) | 7.92 | 3 | 4 |
| E3 clauses / .10 | 10.42 | 5 | 6 |
| E4 clauses / .15 | 11.18 | 7 | 7 |

The nine cases are failed SR@3m episodes with an independent same-trajectory
SR@0.75m sibling. Coverage means an offered move ends within 1m of a sibling's
actual accurate terminal position, not an official reference endpoint.
No new SR is computed. E5 clauses/.025 is a stricter dynamic option
(8.27 mean initial moves; 17/22 successful sibling-first-node vicinity).

Initial poses, same clause strategy/.10 and same 81 task pool:
| Model | Params M | Mean moves | Sibling first exact /22 | Sibling first within 1m /22 | Sink /3 |
|---|---:|---:|---:|---:|---:|
| POTION-2M | 1.89 | 10.56 | 10 | 17 | 0 |
| POTION-4M | 3.78 | 9.56 | 10 | 15 | 3 |
| Blink-8M INT8 | 7.68 | 10.40 | 12 | 17 | 3 |

The three static models actually ran on CPU. Ettin-17M quantized ONNX is
supported as an optional same-policy control; its adaptive comparison has
not yet run. Do not silently use the old replacement `--candidate-ranker`
ablation for this comparison.

## Run on A100

Use the server's existing `.sim` and `.model` environments. No Qwen,
Habitat, or map rebuild required to prepare the commands. The script
extracts original config from the archive, validates frozen-map SHA256,
runs the original splits and checks exact task and Qwen weight hashes.
Reports paired regressions, metrics, candidate counts, Qwen input tokens,
episode latency and supplement latency. Inference failure invalidates
the experiment rather than silently claiming a successful ablation.

```bash
SIM=.sim/bin/python
EVAL_ZIP=/path/to/cognitive-vln-17DRP5sb8fy-3f1d59e-map-qwen9b-map-only.zip
MAP=artifacts/scene1-latest-3f1d59e/map/map.json
$SIM -m pip install -r requirements-candidate-benchmark.txt
$SIM scripts/download_candidate_ranker.py --model blink
$SIM scripts/download_candidate_ranker.py --model potion-4m
$SIM scripts/download_candidate_ranker.py --model potion-2m

# First run the fixed-map baseline, the two dynamic settings, and the
# per-clause top-one control. E1 and E5 are optional extra settings.
$SIM scripts/run_candidate_ablation.py --archive "$EVAL_ZIP" --map "$MAP"   --output artifacts/ablation_blink --variants E0 E2 E3 E4
# Smaller encoder comparison (identical adaptive setting)
$SIM scripts/run_candidate_ablation.py --archive "$EVAL_ZIP" --map "$MAP"   --output artifacts/ablation_potion4 --model potion-4m --variants E3
$SIM scripts/run_candidate_ablation.py --archive "$EVAL_ZIP" --map "$MAP"   --output artifacts/ablation_potion2 --model potion-2m --variants E3
# Optional 17M cross-encoder control:
$SIM scripts/download_candidate_ranker.py --model ettin
$SIM scripts/run_candidate_ablation.py --archive "$EVAL_ZIP" --map "$MAP"   --output artifacts/ablation_ettin17 --model ettin-17m --variants E3
```

Add `--dry-run` to prepare/verify the commands without launching a GPU job.
Do not reuse an output directory for a different encoder or setting.
The existing evaluation defaults are untouched.

## Reproduce offline

```bash
python scripts/replay_frozen_decisions.py --archive "$EVAL_ZIP"   --model-dir models/comparison/blink-8m-int8   --output artifacts/frozen_replay/all_decisions.json --workers 4
python scripts/compare_tiny_supplements.py   --pool artifacts/ettin_initial_pose/full_pool.json   --output artifacts/frozen_replay/tiny_model_ablation.json
```

The default CPU comparison excludes the slower Ettin cross-encoder; use
`--models ettin-17m --gaps .1` to evaluate it with the same pool.

## Selected single closed-loop pilot (latest)

The final initial-pose sweep tested gaps .075, .10, .12, .125, .15, .175 and
.20 with balanced, last-first and terminal-heavy proposal orders. Gap .15
was the smallest tested gap reaching 7/9 precise sibling endpoints and
18/22 sibling first-point neighborhoods. Raising the gap further increased
candidate count without improving these diagnostics; changing terminal
priority gave no additional coverage at .15. Full 214-state replay for E4
offered 11.18 movement choices per decision on average and covered 7/9 precise
sibling endpoint neighborhoods at the historical wrong STOP states.

Freeze Blink-8M INT8, clauses, gap .15 (E4), original route-only additive allocation and
the original Qwen3.5-9B. Run only E4, no new rule-only/model/threshold
ablations. The optional supplement's default gap is now .15, but the
main planner still defaults to no supplement.

On the original server the baseline directory can be passed directly
instead of exporting a ZIP. From the project root:

```bash
SIM=.sim/bin/python
BASE=artifacts/scene1-latest-3f1d59e
$SIM -m pip install -r requirements-candidate-benchmark.txt
$SIM scripts/download_candidate_ranker.py --model blink
$SIM -u scripts/run_candidate_ablation.py \
  --archive "$BASE/eval/9B-map-only" --map "$BASE/map/map.json" \
  --output artifacts/blink8m-frozen-pilot --model blink-8m-int8 --variants E4
```

The runner accepts either a baseline directory or the original ZIP,
defaults to E4 only, and records the paired 3m and 0.75m regression checks
in `artifacts/blink8m-frozen-pilot/comparison.json`. Existing prior ablations
remain explicitly callable via `--variants`. For a preflight command check
only, append `--dry-run`. Candidate coverage is not a claim about success
rate; the A100 run is needed to establish that.


## Historical experiment: unified Blink progress-aware candidate allocation

The previous two interleaved evidence streams now use one encoder and one
joint score matrix. Original rule and route-recall candidates keep their
order; map-label matches fill missing physical instances or primary approaches.
Progress uses executed node traces and ordered region occurrences, never
proposed paths. Leaving a region does not mark a whole instruction complete:
distinct later semantic evidence and explicit returns remain eligible.
Only added semantic candidates are deprioritized; Qwen retains STOP/REPLAN.

The A–P budget is unchanged. `overflow_goals` explicitly reports strongly
matched but unoffered semantic alternatives; REPLAN refreshes the checked
pool. This is not a guarantee of full recall under finite capacity. The
`goal_candidate_coverage_3m` post-run diagnostic checks geodesic distances to
official goals only after navigation; it reports direct endpoint availability
when still outside 3m, not reference waypoint recall or success rate.

The unified/compact allocation described above has been retired in favor of the original route-only protocol. See [restored Blink](adaptive_candidate_supplement.md#restored-route-only-blink-selection-current).
