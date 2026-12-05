# Candidate model, rule fusion and instruction segmentation ablation

## Scope and reproduction

Frozen `3f1d59e` archive, 81 episodes / 27 reference trajectory IDs / 17 initial
poses. All six CPU pretrained models rank the same checked route descriptions
(average pool 127.85), full original English instruction + current region;
no GPT, Qwen, reference coordinates or live depth in the ranking experiment.
This is first-decision replay, not closed-loop SR/SPL. No runtime policy change.
The historical rule list is the actual archived list, not a regenerated rule
list from today's code. Repeated initial poses share the same descriptions;
existing replay descriptions were verified equal across repeated-pose examples.

```bash
python -m pip install -r requirements-candidate-benchmark.txt
python scripts/compare_candidate_rankers.py --archive "$EVAL_ZIP" \
  --pool-cache artifacts/candidate_compare/pool.json \
  --output artifacts/candidate_compare/models.json --download
python scripts/compare_hybrid_candidates.py \
  --pool-cache artifacts/candidate_compare/pool.json \
  --full-results artifacts/candidate_compare/models.json \
  --output artifacts/candidate_compare/hybrid.json \
  --context-models blink-8m-int8 tinybert-4m
```

Actual run used `artifacts/ettin_initial_pose/` with `full_pool.json`,
`model_comparison.json`, `hybrid_comparison.json`, `context_comparison.json`.
Models and revisions pinned in the comparison script; stored scores and hashes
allow auditing. Static models use official Model2Vec encoding + cosine;
TinyBERT/MiniLM/Ettin use official quantized ONNX, 2 CPU threads, batch 16,
384 total tokens. Timings exclude map/path-description generation.

## Full instruction only, top 8

| Model | Parameters M | Exact historical successful first node / 56 | Within 1 m of that endpoint / 56 | Failed episodes: within 1 m of successful sibling endpoint / 22 | g00130 sink / 3 | Mean score time ms |
|---|---:|---:|---:|---:|---:|---:|
| Historical rules | 0 | 56 | 56 | 9 | 0 | — |
| POTION-2M | 1.89 | 14 | 24 | 10 | 0 | 0.232 |
| POTION-4M | 3.78 | 14 | 25 | 8 | 0 | 0.264 |
| TinyBERT-L2-v2 | 4.39 | 6 | 13 | 5 | 3 | 120.55 |
| Blink INT8 | 7.68 | 18 | 30 | 12 | 3 | 0.269 |
| MiniLM-L2-v2 | 15.6 | 12 | 21 | 8 | 3 | 609.78 |
| Ettin-17M | 17.6 | 13 | 22 | 12 | 2 | 820.04 |

These are proxy measurements, not ground-truth recall or navigation success.
The successful exact-node baseline is 56/56 by definition; all historical
successful nodes existed in the learned full pool. Euclidean proximity does
not prove same-room or same-path equivalence. Sibling: another instruction
for the same trajectory ID with a historically successful run. 22 of the 25
failed episodes have at least one successful sibling. Quantized batch ordering can
change close scores, so compare only within this common replay.

## Blink hybrid and segmentation, top 8

Rules kept in their existing order; add independently ranked unique learned
IDs without a heading cap for the added model proposals. With fewer than 6
rule options, model fills the remaining positions. Natural clause splitting
uses punctuation and sequence conjunctions, not object/room vocabularies;
keeps `next to` intact and ignores a purely deictic stop clause for retrieval
only. Context adds one preceding clause per sub-query; it is instruction
context, NOT evidence that the preceding step has been executed.

| Variant | Exact historical success / 56 | Near endpoint / 56 | Failed sibling exact / 22 | Failed sibling near / 22 | Sink / 3 |
|---|---:|---:|---:|---:|---:|
| Historical rules | 56 | 56 | 8 | 9 | 0 |
| Full model alone | 18 | 30 | 5 | 12 | 3 |
| Rules + fill remaining up to 8 | 56 | 56 | 9 | 13 | 0 |
| 6 rules + 2 full model | 55 | 56 | 9 | 13 | 1 |
| 4 rules + 4 full model | 51 | 54 | 8 | 13 | 2 |
| Split clauses alone | 20 | 32 | 8 | 14 | 0 |
| Split + preceding context, first/last priority | 22 | 35 | 8 | 15 | 3 |
| **6 rules + 2 contextual first/last model proposals** | **55** | **56** | **10** | **17** | **3** |
| 4 rules + 4 contextual first/last model proposals | 52 | 54 | 10 | 17 | 3 |

The final variant promotes first and last clauses when the learned quota is
limited, then covers intermediate clauses round-robin. It ranks all steps
independently and does not compare absolute scores across different queries.
Blink average 3.44 clauses per task; context scoring + selection preparation
~1.19 ms per episode measured with existing text. The expensive geometric
path-description generation is excluded; real online speed remains untested.

For the previously failed 10154/10155 and successful 10156, the 6+2 variant
adds real mapped sink approach `g00130` in all three. 10156 also retains
historically successful `g00126`. Eight failed episodes newly receive a point
within 1 m of a successful sibling's first endpoint: 10154, 10155, 2944, 3899,
575, 5795, 6783, 6784; none of the original nine lose that proxy. Episode 4538
loses the exact historical successful node but retains a different node within
1 m. None of this establishes a new SR.

## Decision

Prefer Blink INT8 as zero-shot candidate proposal model; original rules and
context-aware clause proposals are complementary. The capped-8 6+2
first/last hybrid is superseded by the additive adaptive experiment in
[adaptive_candidate_supplement.md](adaptive_candidate_supplement.md), because
6+2 loses a historical successful node. Candidate-level
progress based on actual executed history (instead of presumed instruction
completion) remains an open runtime design/test. Do not enable as default
until closed-loop tests, latency and held-out scene evaluation are available.
