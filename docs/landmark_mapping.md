# Discovery-first metric landmark mapping

The default offline mapper (`configs/main.json`) now uses
`instance_labeling.strategy=landmark` with hybrid SAM 3.1. The target is a
navigation landmark inventory, **not** a high-resolution segmentation dataset.
Each published landmark needs an identity, its measured 3D position, coarse
observed footprint, and physically feasible viewpoints/approach anchors.

## Required accelerated Qwen inference (offline mapping)

Qwen discovery and instance validation use the same local BF16 checkpoint and
the existing Transformers worker, with explicit FlashAttention-2 for text and
vision attention, Flash Linear Attention (Gated DeltaNet), causal-conv1d and
generation KV cache. Once the worker loads, it checks the actual per-layer
kernel bindings and attention configuration. Missing or incompatible kernels
are fatal rather than silently falling back.

Existing A100 environments: run `bash scripts/setup_env.sh qwen-accel` to
install the pinned acceleration stack without changing the model weights.
A fresh `bash scripts/setup_env.sh model` also installs it. CUDA extensions
need a matching PyTorch/CUDA ABI and, if a compatible released wheel is not
available, a CUDA toolkit with nvcc and a compiler. Run the kernel smoke test
on the allocated GPU before a long experiment:

```bash
.model/bin/python -m cognitive_vln.qwen_acceleration
```

Discovery and validation audits record actual model acceleration metadata;
per-request cache records contain preprocessing and generation times. Existing
unaccelerated model caches are distinguished by the changed worker metadata.
A replay of frozen inference is not a throughput measurement. Compare fresh
accelerated calls with prior runs on the same GPU, weights, prompts and images.
This does not change SAM, MaskClustering, review routing or online navigation.

## Pipeline

1. Select acquired RGB-D keyframes using the existing sampling and range
   policy. Render only acquired camera poses, not new evaluation frames.
2. Qwen (default local checkpoint `Qwen3.8-27B`; comparison
   `Qwen3.5-9B`) returns only a compact list of distinct visible object categories,
   e.g. `["bed","chair","television"]`. No instance counts, boxes, coordinates,
   or descriptions. Open categories are normalized and deduplicated with the
   existing object vocabulary. The default discovery budget is 128 tokens,
   with one bounded retry for malformed output (up to 256 tokens on truncation). Cache by model identity,
   image content and prompt. The discovery prompt performs conservative visual
   admission **per recognizable object**, prioritizing precision over recall.
   It omits items whose identity is unreliable due to warped geometry, smeared
   textures, holes, severe blur or other rendering/reconstruction artifacts;
   a distorted object part is not evidence for a different object category.
   An unusable image with no reliable object evidence returns `[]`.
   Bare walls and texture-only furniture close-ups do not justify a guessed
   category. Only clearly identifiable categories are admitted. A supported
   ordinary category such as table is valid when the precise subtype is unclear;
   omit items whose category itself is unclear rather than guessing or using
   generic placeholders. Recognizable
   partial contours, occluded or distant objects with clear categories, and small
   wall fixtures are retained. A poor region cannot veto unrelated recognizable
   items in the same image. No extra inference, confidence cutoff, fixed
   size/distance cutoff or new output fields. A valid empty list skips semantic
   segmentation only, never deletes acquired RGB-D or navigation geometry;
   failed inventories remain separate in the audit. See the 16-view visual
   admission regression in [object_e2e_experiment.md](object_e2e_experiment.md).
3. Keep Qwen resident on CUDA; release only its unused CUDA allocator cache.
   SAM 3.1 runs text segmentation **only for the categories
   Qwen discovered in that view**. An empty inventory skips SAM. A failed
   discovery is logged, not replaced with fixed-category or automatic proposals.
   SAM supplies distinct instances, including multiple chairs; category is a
   hint, not spatial evidence. Record unmatched discovered categories.
4. RGB-D back-projection and observation quality checks supply measured
   centers, surface evidence and bounds. The selected MaskClustering pipeline
   uses measured multi-view geometry; a matching category alone is not a
   license to merge. Distinct co-visible image/3D support also constrains later
   GPT group review. No uniform 3m or 6m observation cutoff is introduced here.
5. Freeze instances and real RGB evidence; release SAM and reuse the original
   resident Qwen process for review, without reloading weights. The full build,
   replay and end-to-end experiment own the worker until review completes,
   then close it even on early return or failure. An explicitly different
   review checkpoint requires a model switch. `qwen-residency.jsonl` records
   loads, reuse, CUDA memory before SAM, and unloads (with process IDs).
   This requires sufficient CUDA memory for Qwen and SAM to coexist; no
   silent CPU offloading or quantization is performed. Derive the proposed category deterministically from normalized
   discovery/SAM hints (one vote per view). **Qwen validates that fixed
   category, not a new name**: `category_correct`, `mask_correct`, and
   `instance_consistent` each return true, false, or null (uncertain).
   Each record starts with one short concrete English visual reason (1–96
   characters), followed by the same three checks and suspect refs. Reason is
   retained in the internal audit and is not sent to the independent GPT review.
   XGrammar 0.2.9 constrains the Transformers decode to the exact JSON schema,
   including required IDs, booleans/null and the per-ID enum of visible mask
   refs. This prevents prose before JSON, not semantic errors; a generation
   cap can still truncate output, so retry unresolved IDs only. On existing
   model environments install once with
   `.model/bin/python -m pip install xgrammar==0.2.9` (fresh setup installs it
   via requirements-qwen-accel). Check the real grammar with
   `PYTHONPATH=.:tests .model/bin/python -m unittest test_qwen_structured_output`.
   There is no unconstrained fallback on failure.
   The original accelerated model, evidence images and KV cache are unchanged.
   Log schema preparation time, structured calls and cap hits separately.
   Every candidate ID is validated independently, even when several masks
   originate from the same RGB photo. The `suspect_refs` array identifies
   problematic real observations for that specific candidate and is empty if none. See every marked outline;
   one definite wrong observation makes the corresponding check false. Partial
   contours and occlusion are permitted when the coverage is correct for the
   visible portion. All three checks must be true for a positive local verdict.
   Use representative images and a survey of the other observations; retry
   only missing/malformed instance responses once. The local prompt includes
   the proposed category, rounded measured XYZ, the observed coarse 3D box
   (min/max XYZ and side lengths rounded to 0.01 m, Y vertical, and box
   volume rounded to two significant digits), compact per-ref image indices,
   survey-page refs and dominant-surface warning refs. Box volume is not the
   physical solid volume; zero volume for thin surfaces is valid and missing
   extent is null. Qwen uses these measurements as visual plausibility
   evidence, not hard size thresholds. The detailed per-mask geometry, repeated
   lists and surface statistics remain internal or available to GPT repair.
   No images or observations are removed by this textual compression.
6. Cross-category identity check uses measured 2.5 cm surface cells across
   fused candidates, irrespective of their proposed labels. The existing
   strong-surface gate requires at least 12 common cells, 65% smaller-surface
   and 25% larger-surface containment; exact smaller-surface containment
   in a common acquired view is also considered (e.g. a small fragment of a TV).
   Neither overlap nor bounding-box proximity proves identity. For an otherwise
   confirmed smaller candidate, Qwen compares all of its normal marked views
   and the reference's marked context/crop, preferring the identical acquired
   frame. It judges component / same object / distinct / uncertain and the two
   category checks. A definite non-independent component is excluded from the
   semantic map only when the target category fails, the reference is a
   confirmed physical carrier, every target observation is accounted for and
   a common high-resolution view is shown. Distinct items are retained;
   missing, ambiguous or same-object decisions remain pending, never merge
   geometry. A rejected carrier cannot authorize suppression. Primary verdicts,
   geometry pairs, visual decisions, evidence completeness and extra Qwen
   inference costs are logged. No additional Qwen model load is needed.
   The existing external review path may handle unresolved candidates if
   enabled; verified components do not require external review.
7. External GPT reviews a candidate when Qwen returns false/null, flags a
   suspect observation, is missing/invalid, or there is no proposed category;
   also when geometry remains pending, there is a reflection hint, a dominant
   unsupported surface (over 50% unique surface in one observation), or unresolved
   label disagreement. An instance observed from a single independent camera
   position does not by itself require GPT. A positive Qwen validation can
   accept it; keep all independent label, geometry and core-object risk gates.
   Core objects no longer automatically require GPT when
   local checks pass and both reviewed/global hints have at least 80%
   agreement, with at least three independent supporting camera positions
   spanning 0.3m in the reviewed evidence. These are conservative review-routing
   criteria, not distance cutoffs or calibrated confidence estimates.
   The configured model ID is `gpt-6.2-astra` (override
   `instance_labeling.landmark_gpt_model` for a deployed API checkpoint).
   GPT receives actual images and additional high-resolution risky
   observations, not Qwen labels, checks, reasons or routing flags; it can correct semantic labels
   and request removal of verified bad observations with measured re-fusion.
   It cannot invent 3D coordinates. Retry only unresolved results. The separate
   targeted/group review still checks measured spatial conflict or duplicates;
   distinct co-visible measured SAM instances cannot be consolidated by that reviewer.
8. Locally validated candidates with no escalation are eligible for the trusted
   graph. Missing required external review leaves candidates pending; unresolved
   mixed/unknown instances do not enter the trusted graph. Preserve raw geometry,
   local verdicts, escalation reasons and hypotheses in audit and pending ledger.
9. Publish `landmark_extent`: robust observed RGB-D AABB, XYZ dimensions,
   horizontal XZ bounds, and provenance. It is approximate and may omit
   occluded surfaces. Approach and visibility candidates still come from
   geometric traversability, not model guesses. Occupancy/floor geometry,
   collision checks, and navigation decision logic are unchanged.

## Outputs and failure handling

| File | Content |
| --- | --- |
| `vlm_discovery.json` | Category list per source view, invalid/fallback views and cache statistics |
| `vlm_localization_audit.jsonl` | Discovered categories without a matching SAM text proposal |
| `sam31_range_audit.json` / `spatial-merge-audit.json` | Existing range and association evidence |
| Frozen manifest | Unchanged measured instances, observations, image digests |
| `instance_labels/annotation_audit.json` | Proposed categories, primary boolean checks, cross-category pair judgments, suppressed components, escalation reasons/counts, Qwen/GPT verdicts, observation repairs, actual reviews/errors, model and resource counters |
| `instance_labels/pending_landmarks.json` | Original rows and verdicts for unresolved/rejected/missing or externally unverified items |

Unmatched discovery categories and possible misses are auditable, not yet a
second automated detection pass. Genuine mixed-instance cases must be repaired
from the original RGB-D observations; simply assigning a label does not repair
a wrong merge. No external API/model availability is assumed, and missing
responses cannot act as positive evidence.

## Experiments

Replay from the same capture and baseline geometry:

```bash
python -m cognitive_vln.cli replay-objects --config configs/main.json \
  --map BASELINE/map.json --capture CAPTURE --output runs/landmark_27b \
  --sam31-mode hybrid --label-model Qwen3.8-27B

python -m cognitive_vln.cli replay-objects --config configs/main.json \
  --map BASELINE/map.json --capture CAPTURE --output runs/landmark_9b \
  --sam31-mode hybrid --label-model Qwen3.5-9B
```

For final-label-only comparisons, use `--freeze-only` once (discovery still
runs in landmark mode), then pass the printed manifest using
`--frozen-instances` to both runs. This controls geometry and view evidence,
but does not compare discovery recall. Use `--skip-targeted-object-review` to
disable external GPT for the local-only ablation. A legacy frozen manifest without discovery-first association evidence may
require extra external review.

Compare the same ground-truth real physical instances, including a
one-to-one instance match, category accuracy, object recall and duplicates,
wrong merges/splits, metric position error, rough footprint overlap, usable
approach coverage, abstentions, external review rate and runtime. Report
precision and recall separately: a higher precision on fewer objects is
not necessarily a better map. A claimed 99% must be supported by held-out
independent measurement, not Qwen/GPT agreement or self-reported confidence.

### Closest verified primary navigation binding (frozen-map compatible)

Keep the historical semantic trust and instruction-scoped retrieval policy.
All original approach records retain their evidence. Only GPT-confirmed,
corrected/observed objects or reliable multi-view detections may change their
primary binding. Unconfirmed objects retain their original low-confidence
clues when instruction-relevant, without gaining trust or new bindings.
Rejected labels are still excluded by normal retrieval.

Prefer a closer horizontal-center-distance primary anchor only among existing
verified near approaches with observation evidence, a same-floor/same-room
reachable and stoppable station, and verified footprint distance at most 1.1 m.
Never add a proximity-only link or promote a remote observation. Other genuine
approach records remain as alternatives. Multiple objects may share a station.
A non-high-level primary uses an existing graph travel proxy rather than adding
a high-level node.

The map-only planner applies this binding-only refinement copy-on-write on the frozen
map: no changes to physical geometry, edges, or the high-level graph. The
mapping and episode audit `entity_proximity` records the
`nearest_verified_primary_only_v3` protocol, trust counts, retained approach
records, restored deferred evidence, zero added bindings and old/new primary distances. Legacy
proximity-only bindings are retired, and observations remain available for
future map rebuilding. Blink remains the original additive route supplement.

实例级完整视角选择和表面加权审核见 [RGB-D 实例视角与身份审核](instance_view_selection.md)。
