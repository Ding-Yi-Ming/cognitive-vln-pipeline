# Fixed-vocabulary metric landmark mapping

The default offline mapper (`configs/main.json`) now uses
`instance_labeling.strategy=landmark` with hybrid SAM 3.1. The target is a
navigation landmark inventory, **not** a high-resolution segmentation dataset.
Each published landmark needs an identity, its measured 3D position, coarse
observed footprint, and physically feasible viewpoints/approach anchors.

## Required accelerated Qwen inference (offline mapping)

Qwen instance validation uses the local BF16 checkpoint and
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

Validation audits record actual model acceleration metadata;
per-request cache records contain preprocessing and generation times. Existing
unaccelerated model caches are distinguished by the changed worker metadata.
A replay of frozen inference is not a throughput measurement. Compare fresh
accelerated calls with prior runs on the same GPU, weights, prompts and images.
This does not change SAM, MaskClustering, review routing or online navigation.

## Pipeline

1. Select acquired RGB-D keyframes using the existing sampling and range
   policy. Render only acquired camera poses, not new evaluation frames.
2. Read the archived calibrated RGB-D views; default mapping does not re-render Habitat. Do not
   start Qwen for category discovery. The historical explicit discovery-only
   experiment remains available, separate from production.
3. SAM 3.1 text segmentation tests **all 240 curated classes (45 core + 195
   detail)** plus established material aliases, on valid photos not completed online. Completed online photos replay raw masks without SAM or category backfill. Partial online requests recover only missing tasks. The landmark strategy always
   uses the full fixed vocabulary, overriding old core-only tier settings.
   The actual prompt count includes material aliases and is audited per view.
   No automatic-mask proposal pass is added. SAM text names are hypotheses;
   no independent Qwen inventory corroboration is synthesized. An old inventory
   or SAM archive restricted to fewer prompts cannot substitute for this run.
   Original RGB-D, rendered views, geometric topology and exact-request SAM
   cache entries can be reused. Preserve per-view mask overflow and alternatives.
4. RGB-D back-projection and observation quality checks supply measured
   centers, surface evidence and bounds. The selected MaskClustering pipeline
   uses measured multi-view geometry; a matching category alone is not a
   license to merge. Keep the ordinary 0.3% RGB mask area threshold. Only
   sub-threshold landmark proposals whose category is core or an explicit core
   subtype bypass the area cutoff when the mask is nonempty, including a
   retained SAM alternative-category hypothesis for that same mask. This
   does not change the primary SAM hint or confirm an object's category.
   Drop a target observation when another reflective mask in the same view
   covers at least 80% of its pixels. Keep independent views of that object.
   Surviving masks run through the same depth/surface-quality checks,
   normal MaskClustering graph, conflict checks, Qwen validation and GPT
   routing. The small-mask flag and count are audit metadata only. The raw
   observations remain available for replay. No separate small-mask pool or
   mandatory GPT rule based only on mask area is applied.
   Distinct co-visible image/3D support also constrains later GPT group review. No uniform 3m or 6m observation cutoff is introduced here.
   Before freezing, refine each fused mask cluster with the geometry-only
   post-processing adapted from MaskClustering (CVPR 2024), upstream
   `utils/post_process.py` and `utils/geometry.py` at `eb2d41c`:
   - Sparse point detection ratio: remove a measured cell below 50% cluster
     agreement only when at least three unambiguous competing views from
     spatially separated acquisition positions support a different mask.
     Missing/occluded/ambiguous views are not negative votes; retain a
     candidate and flag review if more than 40% would be erased.
   - 10 cm DBSCAN (four points) splits disconnected measured surfaces.
     Assign masks to the strongest observed component; preserve multiple
     independently supported components and even a pure single-view child
     for review. Repeated substantial whole-object masks can preserve an
     occluded multi-piece object unless separate dominant views contradict
     them. Disconnected unsupported fragments must each be below 20% and
     collectively below 40% before removal.
   - 20-neighbor / two-standard-deviation statistical outlier filtering
     removes only isolated (>10 cm mean neighbor distance), single-view
     cells, at most 5% of a retained component and never an entire mask.
   - Update both 25 mm and 5 cm occupied-cell fields, centers, bounds,
     mask membership and evidence refs; retain original polygons and the
     complete modified/removed observation records in the offline fusion
     audit. Prefer less contaminated original masks for visual review.
     Unresolved fusion geometry is a GPT routing reason, not a permanent
     rejection of a candidate GPT subsequently verifies.
   - Unlike the benchmark, never require an official scene mesh, globally
     erase points that overlap another SAM prompt, discard masks below
     25 points or instances below two observations, or suppress all
     one-sided 80%-contained objects before semantics. Existing native
     depth quality handles discontinuities and the existing post-label
     identity/attachment checks handle duplicate surfaces with verified
     semantic evidence. These differences protect small
     landmarks and avoid mixing adjacent or attached real objects.
     Known non-core subordinate details (e.g. pillows on a bed) may be
     absorbed as searchable attributes at 80% one-way measured containment
     after both labels pass review and a trusted eligible carrier is found.
     Compatible cross-label body fragments now use 80% one-way containment,
     without an upper reverse-containment limit or independent-residual veto.
     Any eligible trusted carrier suffices, even when several exist. Record
     one deterministic backlink; nested duplicate suppression never combines
     their geometry. Reuse existing review and distinct-object checks; do not make additional model calls merely
     because duplicate identity is ambiguous. The other core-pair threshold
     stays at 95%; independent landmark classes such as sink/counter or wall
     lamp/sofa are never suppressed by this rule.
     Vetted broad/fine names (including chair/dining chair and rug/bath mat)
     do not trigger a new category conflict. Keep both confirmed core IDs
     if they cannot be consolidated without losing the fine category.
     The original measured geometry and subordinate evidence stay auditable.
   - Fusion protocol `maskclustering_sparse_rgbd_v4_surface_refinement`;
     rebuild from the original SAM masks/depth/camera poses, not old frozen
     fused instances. No extra SAM or Qwen pass is introduced.
5. Freeze instances and real RGB evidence; release SAM, then load Qwen for
   instance validation (default Qwen3.8-27B; comparison Qwen3.5-9B). Only one
   model needs to occupy the GPU at a time. The full build, replay and end-to-end
   experiment close the Qwen worker even on failure. Derive the proposed category
   from normalized SAM hints (one vote per view); historical frozen inputs retain
   their actual old discovery evidence. Keep this hypothesis internal. **Qwen
   independently names the marked physical object from the same full 240-class
   vocabulary (alphabetical, identical for every candidate)** or returns null.
   It also returns `mask_correct` and `instance_consistent` as true, false or null.
   The program derives `category_correct` after inference: canonical aliases and
   explicitly vetted same-carrier broad/fine names can agree; unrelated labels,
   siblings and part/whole labels cannot. It retains the independent Qwen name
   for an agreed candidate, and sends disagreements/null to GPT rather than
   automatically replacing SAM with a conflicting label.
   Each record starts with one short concrete English visual reason (1–96
   characters), followed by the category, two checks and suspect refs. Reason is
   retained in the internal audit and is not sent to the independent GPT review.
   XGrammar 0.2.9 constrains the Transformers decode to the exact JSON schema,
   including required IDs, the closed category enum, booleans/null and the per-ID enum of visible mask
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
   no candidate-specific category/score/vote; only rounded measured XYZ, the observed coarse 3D box
   (min/max XYZ and side lengths rounded to 0.01 m, Y vertical, and box
   volume rounded to two significant digits), compact per-ref image indices,
   survey-page refs and dominant-surface warning refs. Box volume is not the
   physical solid volume; zero volume for thin surfaces is valid and missing
   extent is null. Qwen uses these measurements as visual plausibility
   evidence, not hard size thresholds. The detailed per-mask geometry, repeated
   lists and surface statistics remain internal or available to GPT repair.
   No images or observations are removed by this textual compression.
   Qwen validation stays at four IDs per call and two primary views per ID by
   default. An ID also has survey pages (12 observations/page) and possibly one
   reprojected context, so image count is not capped at 16. The audit now records
   planned validation requests, total/max images, max IDs and max observation
   refs per request (including cache lookups and retries). The change from
   boolean approval to blind classification invalidates old Qwen verdict caches,
   but existing SAM detection and frozen geometry are reusable. To compare
   smaller local batches of 1 or 2 IDs on identical frozen evidence, set
   `instance_labeling.landmark_local_batch_size` (default 4). It controls local
   primary/pair validation only; GPT retains `batch_size` and its existing routing.
   Do not reduce evidence, resolution or checks when comparing batch size.
6. Cross-category identity check uses measured 2.5 cm surface cells across
   fused candidates, irrespective of their proposed labels. The existing
   strong-surface gate requires at least 12 common cells, 65% smaller-surface
   and 25% larger-surface containment; exact smaller-surface containment
   in a common acquired view is also considered (e.g. a small fragment of a TV).
   Neither overlap nor bounding-box proximity proves identity. For an otherwise
   confirmed smaller candidate, Qwen compares all of its normal marked views
   and the reference's marked context/crop, preferring the identical acquired
   frame. It judges component / same object / distinct / uncertain and independently
   names each item from the same vocabulary without SAM labels; the program derives
   the two category checks. Clear same-category duplicate pairs may be
   consolidated without GPT only when both local checks pass, the measured
   containment and complete paired visual evidence support the same identity,
   and there is no other unresolved review reason. A component verdict that
   contradicts a proposed independent item, a wrong/unknown category, missing
   or ambiguous pair verdict, or conflicting observation/identity evidence
   instead goes to GPT with the measured pair evidence. Distinct items are
   retained. An invalid carrier cannot authorize suppression. Primary verdicts,
   geometry pairs, visual decisions, evidence completeness and extra Qwen
   inference costs are logged. No additional Qwen model load is needed.
7. External GPT reviews a candidate when independent categories disagree or
   Qwen returns null/false on the visual checks, flags a
   suspect observation, is missing/invalid, or there is no proposed category;
   also when geometry remains pending, there is a dominant
   unsupported surface (over 50% unique surface in one observation), or unresolved
   label disagreement. An instance observed from a single independent camera
   position does not by itself require GPT. A positive Qwen validation can
   accept it; keep all independent label, geometry and core-object risk gates.
   Mandatory high-risk categories (curtain/shower curtain, mirrors, blinds,
   glass fixtures, table and cabinet families, and TV stands) require GPT
   irrespective of local agreement. Glass material is often normalized away
   in the class name, so the table and cabinet families are conservatively
   included. Sofa has no mandatory category rule. The mandatory rule is stamped
   on new instance annotations; old exported maps are not retroactively demoted
   without another annotation run. Already-established
   deterministic duplicates and subordinate attributes with no unresolved
   review reason are not independently reviewed just to count another instance.
   Pre-GPT containment cannot waive a failed local category, mask or instance
   check, even at 100% overlap. After GPT correction, measured duplicate
   consolidation can run without a second semantic request. Mask area does not add a separate mandatory review rule.
   Other core objects do not automatically require GPT when
   local checks pass and both reviewed/global hints have at least 80%
   agreement, with at least three independent supporting camera positions
   spanning 0.3m in the reviewed evidence. These are conservative review-routing
   criteria, not distance cutoffs or calibrated confidence estimates.
   The default model ID is `gpt-6.1-terra` (override
   `instance_labeling.landmark_gpt_model` for a deployed API checkpoint).
   GPT receives actual images and additional high-resolution risky
   observations, not Qwen labels, checks, reasons or routing flags; it can correct semantic labels
   and request removal of verified bad observations with measured re-fusion.
   It cannot invent 3D coordinates. Retry only unresolved results. The separate
   targeted/group review still checks measured spatial conflict or duplicates;
   distinct co-visible measured SAM instances cannot be consolidated by that reviewer.
8. Locally validated candidates with no escalation are eligible for the trusted
   graph. Missing required external review leaves candidates pending; unresolved
   mixed/unknown instances do not enter the trusted graph. A GPT mixed verdict
   on an important type may produce several independent measured cluster
   proposals; no largest-cluster preference. Each candidate must satisfy the
   existing independent-pose, stable-surface and depth-consistent projection
   gates, and receives an independent verdict in shared GPT batches. A mixture
   never becomes an active instance if multiple children were produced.
   Preserve the source row, removed observation keys, candidate IDs/lineage and
   raw masks; only confirmed independently localized children are exported.
   Existing accepted objects cannot be replaced by recovered candidates.
   Preserve raw geometry, local verdicts, escalation reasons and hypotheses
   in audit and pending ledger.
9. Publish `landmark_extent`: robust observed RGB-D AABB, XYZ dimensions,
   horizontal XZ bounds, and provenance. It is approximate and may omit
   occluded surfaces. Approach and visibility candidates still come from
   geometric traversability, not model guesses. Occupancy/floor geometry,
   collision checks, and navigation decision logic are unchanged, except that
   the high-level anchor eligibility, regional priority and instance review use
   the same explicit semantic importance policy. The 45 core/195 detail SAM
   detector profiles remain unchanged. A real independent subtype (e.g.
   painting -> picture, dining chair -> chair) inherits core importance without
   relabeling its specific category. Retrieval-family links alone cannot promote
   a part (e.g. picture frame or pillow) or prove physical identity. A TV stand
   is not automatically a cabinet; actual attached TV feet are components.

## Outputs and failure handling

| File | Content |
| --- | --- |
| `vlm_discovery.json` | Explicitly disabled discovery, full prompt list and zero discovery calls |
| `vlm_localization_audit.jsonl` | Fixed detection protocol and prompt count per view |
| `sam31_range_audit.json` / `spatial-merge-audit.json` | Area admission counts (including accepted core small masks), unified spatial fusion and association evidence |
| Frozen manifest | Refined measured instances, observations, image digests and fusion lineage |
| `surface_refinement_edits` in spatial fusion audit | Full original observations for clipped or excluded masks; separate split, ratio, fragment, outlier and timing statistics |
| `instance_labels/annotation_audit.json` | Proposed categories, primary boolean checks, cross-category pair judgments, suppressed components, escalation reasons/counts, Qwen/GPT verdicts, observation repairs, actual reviews/errors, model and resource counters |
| `instance_labels/pending_landmarks.json` | Original rows and verdicts for unresolved/rejected/missing or externally unverified items |

Possible misses remain auditable; there is no separate discovery or second automatic detection pass. Genuine mixed-instance cases must be repaired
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

For final-label-only comparisons, use `--freeze-only` once (no Qwen is loaded), then pass the printed manifest using
`--frozen-instances` to both runs. This controls geometry and view evidence,
but does not compare SAM detection recall. Old explicitly reused frozen instances
remain label-only comparisons, not evidence of full-vocabulary detection. Use `--skip-targeted-object-review` to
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
