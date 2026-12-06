# Discovery-first metric landmark mapping

The default offline mapper (`configs/main.json`) now uses
`instance_labeling.strategy=landmark` with hybrid SAM 3.1. The target is a
navigation landmark inventory, **not** a high-resolution segmentation dataset.
Each published landmark needs an identity, its measured 3D position, coarse
observed footprint, and physically feasible viewpoints/approach anchors.

## Pipeline

1. Select acquired RGB-D keyframes using the existing sampling and range
   policy. Render only acquired camera poses, not new evaluation frames.
2. Qwen (default local checkpoint `Qwen3.8-27B`; comparison
   `Qwen3.5-9B`) returns only a compact list of distinct visible object categories,
   e.g. `["bed","chair","television"]`. No instance counts, boxes, coordinates,
   or descriptions. Open categories are normalized and deduplicated with the
   existing object vocabulary. The default discovery budget is 128 tokens,
   with one bounded retry for malformed output (hard ceiling 256 tokens, even
   for stale configs). Cache by model identity,
   image content and prompt.
3. Release Qwen. SAM 3.1 hybrid runs the union of the view's discovered
   categories and existing fixed prompts, plus its automatic proposals for
   recall. The fixed prompt order is unchanged and novel categories are added
   deterministically so existing fixed-prompt caches remain reusable where
   applicable. SAM supplies distinct instances, including multiple chairs;
   a matching category is only a hint, not spatial evidence. Preserve all
   valid metric proposals. If discovery fails, use fixed prompts + automatic
   recall and log the failure. Record unmatched discovered categories.
4. RGB-D back-projection and existing range checks supply measured
   centers, surface evidence and bounds. Multi-view association must satisfy
   existing geometry rules; conflicting discovery/SAM hints veto proposed
   associations. Disjoint co-visible SAM image support and distinct measured
   3D support veto mistaken fusion, including later GPT group review.
   Legacy frozen discovery IDs retain their existing veto. A matching name alone
   does not authorize association. Complete-link spatial safeguards remain.
5. Freeze instances and diverse real RGB evidence; release SAM before
   loading Qwen again. **Review all renderable fused instances**, in spatial
   batches of four using up to two representative views per instance.
   Review independently names the physical entity and flags wrong category,
   mixed/duplicate identities, reflections, fragments, wrong position,
   implausible extent, weak evidence or possible misses. Partial contours
   are acceptable where the observed object is identifiable.
6. External GPT reviews uncertain, inconsistent, weakly evidenced or
   high-risk/core objects using up to five real views. The configured
   model ID is `gpt-6.2-astra` (override
   `instance_labeling.landmark_gpt_model` for a deployed API checkpoint).
   The queue is sized by required instances, not a fixed small call quota;
   invalid responses receive one retry. The existing mapping teacher
   supports configured API credentials or Codex interactive response
   directories. The model cannot alter XYZ or perform a merge/split in
   this stage. Geometry doubts stay pending for later measured repair.
   The existing targeted/group review further validates spatial ownership;
   distinct co-visible measured SAM instances cannot be consolidated by that reviewer.
7. Keep confirmed categories in the semantic graph. Missing external review
   leaves locally named candidates **possible**, not verified; unresolved
   mixed/unknown instances do not enter the trusted graph. Preserve raw
   geometry, errors, and hypotheses in the frozen manifest and pending ledger.
8. Publish `landmark_extent`: robust observed RGB-D AABB, XYZ dimensions,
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
| `instance_labels/annotation_audit.json` | All Qwen/GPT verdicts, required queue, actual reviews/errors, model and resource counters |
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
disable external GPT for the local-only ablation. Keep legacy SAM-first
`verified` and `single_pass` strategies available in a separate copied
config. A legacy frozen manifest lacks discovery-first association evidence.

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
