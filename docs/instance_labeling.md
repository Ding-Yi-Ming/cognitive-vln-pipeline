# Hybrid SAM 3.1 + verified offline VLM annotation

The current default is [fixed-vocabulary metric landmark mapping](landmark_mapping.md). This document describes the retained SAM-first verified/single-pass ablations.

## Contract

- SAM 3.1 hybrid mode combines text-prompt whole-object masks with point-grid
  automatic proposals. Text wins cross-mode mask IoU >= 0.75; containment alone
  cannot suppress a nested object. Overflow proposals still pass the metric
  range filter. Raw text/automatic inference caches remain compatible.
- Hybrid candidates are unnamed for RGB-D association. Preserve the original
  SAM text prompt and alternatives in `proposal_hint` / `proposal_alternatives`,
  separately from the semantic label used by geometry. A reflector covering
  at least 80% of a target mask excludes that observation before localization
  or visual review. Surviving unnamed masks still require measured surface
  overlap and the co-visible distinct-object veto.
- Freeze immutable 3D instances and up to five quality/diversity-ranked views.
  Save three separate images per view: full scene with mask boundary (648 px
  default), local outlined crop and dimmed-background crop (768 px default).
  Native crop dimensions and evidence file SHA256s are recorded; enlarging a
  crop does not create native detail. The original per-candidate sheet remains
  available for legacy comparisons. No ground-truth annotations or evaluation
  instructions enter the evidence.

## Legacy ablation: verified annotation

The `instance_labeling.strategy=verified` setting replaces one-shot semantic
admission with a multi-pass policy:

1. **Primary:** Qwen3.8-27B independently recognizes one candidate at a time
   using up to three separate RGB views (three images each). SAM hypotheses
   are hidden. It categorizes physical independence, parts, structure,
   reflection and mixed/unclear masks, and returns a short label, alternatives,
   visual cues and exact observed refs. The schema disallows coordinate edits.
2. **Review:** a fresh request examines the pixels and checks the primary
   verdict together with SAM hints. It uses additional selected viewpoints
   when present and can propose a new category or reject/abstain. SAM scores are
   not calibrated classification probabilities and do not decide the label.
3. **Arbitration:** any non-conclusive or disagreeing passes, conflicting SAM
   hint, suspicious reflection, weak cited multi-view support, or conflicting
   rejection triggers a detailed third pass. It sees up to five selected views.
   Thinking is enabled for this stage by default, with a separate token cap;
   only the final structured answer is validated. All confirmed or definitive
   rejected decisions need two matching valid verdicts including the final
   required pass. A new uncorroborated category, invalid response or unresolved
   disagreement stays uncertain, never promoted by majority of raw SAM masks.
4. **Publication:** only corroborated physical categories enter the semantic
   graph. Uncertain, rejected and missing-evidence candidates retain immutable
   geometry in the frozen manifest, plus hypotheses in the annotation audit.
   Candidate categories can schedule existing GPT large-instance group review
   across conflicting labels, but only measured spatial evidence and validated
   visual partition decisions permit merging. No VLM changes metric geometry.
   Default `require_gpt_core_review=true` also requires the existing external
   GPT category/instance verification before a locally labeled *core* object
   is admitted as a trusted high-level navigation landmark. The mandatory
   queue covers the required entities, not just a fixed ordinary budget.
   If external review is skipped or inconclusive, they remain possible
   evidence, not verified high-level anchors.

By default both local passes use the selected model (fresh requests, **not**
statistically independent models). Set `review_model` to an alternative local
model to compare; the two workers are loaded sequentially, never together.
Local model agreement, model self-reported cues and SAM scores are not
ground truth or calibrated probabilities. No 99% accuracy claim until an
independent held-out physical-instance evaluation reports precision, recall,
abstention/coverage and duplicates. See `annotation_audit.json` for per-stage
decisions, hypotheses, errors, required-review flags, actual tokens, timing and
cache counts. Per-request caches enable resumption; the growing summary is
checkpointed periodically rather than rewritten each call.

## Interface / A100 experiment

- `mapping.sam31_mode` is hybrid (default), automatic or text (SAM labels only).
- `map` and `rebuild-map` accept `--sam31-mode`, `--label-model`.
- `replay-objects --freeze-only` exports a model-independent input. To obtain
  new separate images and SAM hints for old captures, run a fresh freeze with
  the existing `--sam31-cache-dir`; matching raw SAM responses are reused.
  Old frozen artifacts remain readable, but use their stored legacy sheet and
  only the hints they actually contain — no fabricated additional views.
- `replay-objects --frozen-instances PATH --label-model MODEL` skips segmentation
  and geometry fusion, checks capture identity and evidence hashes, and creates
  a fresh object layer. Existing region/topology geometry is retained.
- `label-instances --input PATH --output DIR --model MODEL` runs local
  annotation only, without GPT final-map review. Use `--strategy single_pass`
  for the original single-call sheet prompt baseline on the same input;
  use `--review-model Qwen3.5-9B` for an optional mixed-model experiment.
- GPT landmark review runs independent batches concurrently. Both production
  profiles set `review.landmark_workers` to 4. For a Codex inbox, set
  `cognitive_vln.codex_reviewer --workers` to the same limit to match dispatch.

Example from the repository root (replace paths with actual artifacts):

```bash
python -m cognitive_vln.cli replay-objects --map BASELINE/map.json \
  --capture CAPTURE --output NEW_FROZEN --sam31-mode hybrid \
  --sam31-cache-dir EXISTING_SAM_CACHE --freeze-only
python -m cognitive_vln.cli label-instances --input NEW_FROZEN/frozen_instances.json \
  --output LABELS_27B --model Qwen3.8-27B
python -m cognitive_vln.cli label-instances --input NEW_FROZEN/frozen_instances.json \
  --output LABELS_27B_SINGLE --model Qwen3.8-27B --strategy single_pass
```

Then run a full `replay-objects --frozen-instances ...` with targeted review
enabled to obtain the final map. Use a fresh output directory; old completed
map outputs are not overwritten. The production default uses the new labeling
configuration digest to avoid accidentally reusing a previous one-shot map.

The real A100 smoke test still needs to validate Qwen's multi-image processing,
thinking output format, memory use and runtime with local weights. For an
initial constrained-memory run, reduce primary/review/arbitration view caps
or disable arbitration thinking in a separate config, not by silently
dropping the evidence during the run. Actual recognition improvement must be
measured; these changes alone do not establish it.
