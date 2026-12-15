# Native observation goal selection and model context v11

Baseline: c28e0bd3bc5693218331601c7f060d37dcbc8571 (1143 passed, 3 skipped).
The raw detector, coordinates, original classifications, and native safety
validators are unchanged. PRIMARY, ALTERNATE and DIAGNOSTIC are scheduling
roles, not proof of resolution. Direct interface evidence requires a predicted
ray to an adjacent unknown cell. A pure conflict requires a native two-sided
seam and predicted view. Predictions are not actual RGB-D receipts.
Overlap uses predicted cells and compatible safe poses. Alternates retain
independent predicted cells and can reactivate when evidence changes.
No scene coordinate or label constants enter the runtime.

Native global selection is authoritative. Semantic events, recovery and
unavailable native goals can invoke bounded cognition. Task scope uses native
path budgets. Model-facing full frontier and route tables are removed.
At most three relevant observation candidates can be shown for semantic
ambiguity. Their use requires a valid knowledge gap, offered alias and native
binding. Raw frontier IDs and defer directives are not response fields.
Complete native requests, registry revisions and receipts remain on disk.
The guided/automatic strategy switches are removed.

## Verification limits

Scene 17 JSON contains labels, boundary coordinates and aggregate proxy counts,
not the full raster, depth or predicted per-view sets. N9 has two exported
boundary cells (18 is the nearby unknown proxy). The updated annotation remains
algorithm_selection_tested=false until the actual raster is supplied. Synthetic
tests verify mixed openings, nearby noise, occlusion and alternate promotion;
they do not establish measured Scene 17 precision/recall or real navigation SR.

## Frozen input projection

Run python scripts/replay_model_projection.py scene1-GPT-Kimi-token-report-20261215.zip --output projection_report.json.
Optional --tokenizer-dir uses the pinned official Kimi BPE files and pattern
specified by the archive README. Same frozen system text and images isolate
context savings. Without the official tokenizer UTF-8 bytes/4 is a rough
heuristic, not tokenization. No model calls or log uploads. Provider usage,
projection counters, field estimates and missing image tokens are logged
separately. Actual end-to-end savings require a new run.
