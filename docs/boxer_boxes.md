# SAM 3.1 + official Boxer: 3D bounding-box-only object layer

Meta's **Boxer: Robust Lifting of Open-World 2D Bounding Boxes to 3D**
(ECCV 2026, https://arxiv.org/abs/2604.05212) is now the object geometry backend for map, rebuild-map and replay-objects. The official authors' pretrained BoxerNet and
`BoundingBox3DFuser` are called directly. We do not vendor or rewrite the model
or fuse SAM surfaces. Upstream code is pinned at
`3fd6a70594a923dbf72d6b7585a0c05ac34b7019`.

The paper reports CA-1M dense-depth box-lifting mAP 0.412 versus CuTR 0.250;
this is a benchmark result, not our scene accuracy.

## Native RGB-D replay on the experiment machine

Install independently of the existing SAM and Qwen environments. The official
Boxer license (including publication acknowledgement) and third-party notices
are in the upstream repository; consult them before use or redistribution.

```bash
git clone https://github.com/facebookresearch/boxer.git ../boxer
git -C ../boxer checkout 3fd6a70594a923dbf72d6b7585a0c05ac34b7019
python3.12 -m venv .boxer
.boxer/bin/python -m pip install torch numpy scipy pillow opencv-python-headless tqdm dill
mkdir -p ../boxer/ckpts
for file in boxernet_hw960in2x6d768-c88128f8.ckpt dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth; do
    curl -fL --retry 2 -o "../boxer/ckpts/$file.part" "https://huggingface.co/facebook/boxer/resolve/main/$file"
    mv "../boxer/ckpts/$file.part" "../boxer/ckpts/$file"
done
```

## Current default and object-only replay

SAM 3.1 directly predicts normalized 2D boxes using fixed text prompts and
native RGB. The default `mapping.boxer.sam_proposals="boxes"` constructs
the pinned SAM image model with `enable_segmentation=False` and never
produces masks. It uses confidence .40, same-class box NMS at IoU .90,
no cross-category suppression and no extra per-image top-45 cap.
The legacy mask path remains available with `--sam-proposals masks`.
Boxer consumes the 2D rectangle,
metric RGB-D and calibrated camera pose; the unmodified official
`run_boxer.py --cache2d --fuse` owns inference, confidence processing,
3D CSV serialization and instance association. **No OWLv2 weights are
required.** The cache filename `owl_2dbbs.csv` is the upstream convention,
but it contains SAM predictions exclusively. A Habitat BaseLoader adapter
provides the official camera and per-frame SDP interface, with ScanNet-like
world recentering undone on map export. A non-mutating observation hook
records every query and validates official CSV order before indexing the
returned fusion membership. No model or fuser source is modified.
Offline fusion and online tracking are alternate, mutually exclusive
upstream modes; the frozen-map protocol uses offline fusion.

```bash
bash scripts/setup_env.sh boxer
bash scripts/download_models.sh --boxer-only
.sim/bin/python -m cognitive_vln.cli replay-objects \
  --map RUN/map/map.json --capture RUN/capture \
  --output artifacts/sam31-boxer
```

`map` and `rebuild-map` use this object layer after region review.
The original physical geometry, room review, portal review and navigation
code stay in place. Old object instances are not carried into the new
map. The map stores the oriented corners, quaternion, center, extents,
SAM label and exact source-query IDs; no surface/mesh is fabricated.
Production defaults now favor recall: 3D confidence .25, combined
confidence .40, fusion IoU .30, minimum 1 detection. The standalone official
diagnostic reads the same mapping configuration; explicit CLI flags can
reproduce the upstream .50 / .55 / .30 / 4 baseline.
A single detection is a candidate, not a confirmed object.

After official fusion, the offline Qwen3.5-9B worker independently reviews
every candidate using original RGB with the original yellow 2D rectangle
and cyan projected fused 3D box, detector votes and measured depth support.
It runs through the existing strict CUDA BF16/FA2/FLA/causal-conv1d/KV-cache
checks. GPT independently examines the same evidence without seeing Qwen's
verdict for every core/mandatory/risky category, single-view candidate,
category disagreement, uncertain geometry, Qwen rejection or missing
valid Qwen verdict. Set `mapping.boxer.review.gpt_scope="all"` for a full
second review. GPT uses the existing MAP_LLM_MODEL/API credentials or
interactive bridge; missing required GPT results fail explicitly. Models
may correct categories but cannot invent XYZ or edit the physical graph.
Only confirmed and measured-depth-supported objects become navigation
entities; conflicts, unsupported geometry and rejected candidates retain
their source boxes in `semantic.boxer_nonadmitted_candidates`.

`object_review/review.json` records the complete candidate list, image
paths, observed depth support, both independent decisions, pending/rejected
reasons, models, settings and timings. `reviewed_boxes.json` is the
confirmed subset; original `boxes/fused_boxes.json` and
`boxes/per_view_boxes.json` remain unchanged. `qwen_responses.jsonl`,
`qwen.log`, `gpt/teacher_calls.jsonl` and `evidence/*.jpg` retain
review provenance. Confirmation does not imply benchmark accuracy.
The review cannot recover objects never proposed by SAM or automatically
split incorrectly fused boxes; uncertain geometry remains auditable.

### Independent raw-proposal diagnostic

On the original GPU machine, use the existing capture and **pre-geometry**
SAM experiment cache (`recognition/shared/inference.json`), whose `rows`
contain the original SAM response and whose `images` point to the exact
detector RGB files. This bypasses surface admission, MaskClustering, and
detailed shape refinement. There is no need to run Qwen or GPT to test the
boxes. If that cache is unavailable, `--raw-detections` accepts the original
`replay-objects/detections.jsonl` logs (uses capture RGB), or omit both to
test only the old map's surviving SAM proposals. The latter is a selected
subset and cannot measure detection recall.

```bash
.boxer/bin/python -m cognitive_vln.v3.boxer_boxes \
  --map /path/to/latest/map.json --capture /path/to/original/capture \
  --sam-inference /path/to/recognition/shared/inference.json \
  --boxer-root ../boxer --output artifacts/boxer-rgbd-test \
  --device cuda --max-views 100
```

Remove the explicitly limited `--max-views 100` for the whole acquired
sequence. The native capture manifest and mapping split must match the map.
Use a separate output directory. The standalone reader now uses the same
defaults as production (`configs/main.json`): 3D confidence .25, combined
confidence .40, IoU .30, minimum 1 detection. It prints the effective
settings before inference and records them in `summary.json`.
Use `--config /path/config.json` to select a custom configuration, or
`--thresh3d .5 --fusion-conf .55 --fusion-iou .3 --min-detections 4`
for an explicit historical upstream baseline. Both confidence values and all
input provenance are written out. Model size is taken from its checkpoint (960). We use the
official loader's transient per-image depth samples as network input; they
are not a persistent point cloud or map. World coordinates are converted
from Habitat y-up to Boxer's z-up and back.

Outputs:
- `per_view_boxes.jsonl` and `per_view_boxes.json`: official predictions,
  original SAM 2D queries, confidence, source frame, 8 corners, and enclosing
  AABB in Habitat meters, including below-threshold predictions.
- `fused_boxes.json` and `fused_boxes.obj`: official fused OBBs with contributing
  detections, distinct view references and label votes; OBJ wireframe only.
- `overlays/*.png`: actual projection of each predicted 3D box (cyan) and SAM
  query rectangle (yellow) onto its input RGB.
- `summary.json`: parameters, file metadata, counts and stage timings.
- `official_runner.json`, `frame_index.json`, and `habitat_capture/*_3dbbs*.csv`: exact upstream runner arguments, view IDs, world origin, official raw/fused CSV (fused CSV exists only when instances are produced).

The standalone diagnostic does not overwrite the existing map or change navigation. The SAM prompt
name is a hypothesis, not final semantic review. No GT is used at inference.
Box counts and confidence are not recall/precision. The official offline
fuser is class-agnostic and its minimum count is a count of detections rather
than independent views; inspect `evidence_refs` for the latter.

## First real model diagnostic (2026-12-08)

The latest archived scene 17DRP5sb8fy map (fdebd41) contains 183 reviewed
entities, but not the original capture or full metric depth. Twelve compressed,
outlined, full-frame review images were matched by actual mapping frame
reference with stored SAM proposals for three prior-reviewed physical object
IDs. The explicit `--evidence-manifest` RGB-only mode was used, no reconstructed
or synthetic depth. This is a real pretrained-model test, not an end-to-end
RGB-D evaluation, and the source IDs are diagnostic only.

On CPU with original 960 model input, 12 queries produced 12 predictions,
8 passed combined and 3D confidence thresholds, and 3 fused boxes using
`--min-detections 2` (small smoke test only). Official weights loaded all
320 tensors. The sofa split into two boxes (full object vs visible partial
region), the coffee table produced one fused box, and the chair gave no
fused box. The prior object inventory is not ground truth. The observed
failure modes make native RGB-D evaluation necessary before replacing the
existing pipeline. Compare the same selected views and then the full raw
SAM cache to annotated 3D boxes using IoU@0.25 / 0.50, recall,
precision, duplicate count, and center error.

The production commands now call the same adapter. Full native RGB-D validation remains outstanding.

## Per-image SAM / Boxer pipeline

`mapping.boxer.streaming=true` is the default for `map`, `rebuild-map`,
and `replay-objects`. After selecting/rendering the original mapping views,
start one persistent Boxer subprocess while the SAM worker starts. SAM
publishes each image's complete pre-geometry proposal list (including zero
detections) immediately, then moves to the next image. The official loader
prefetch consumes one ordered message at a time. It fills the exact timestamp
entry through the upstream CSV codec, and the unmodified official runner
predicts that image while SAM processes subsequent images. No nearest-frame
lookup, per-frame model loading, per-frame fusion or additional filtering is
introduced. The pipe provides backpressure, and either worker's failure
fails the experiment rather than installing an incomplete map. After all
views have been consumed the original official global `--fuse` runs once.

Both workers inherit the user-selected GPU(s). Optionally set
`mapping.boxer.cuda_visible_devices` to a CUDA device index/UUID visible on
the host to put Boxer on a separate GPU. On a shared CUDA device, memory use
is higher and concurrent kernels may compete; no speedup is guaranteed.
`mapping.boxer.streaming=false` or `replay-objects --serial-boxer` restores
the serial schedule with the same detection and fusion settings.

To test the prior 11 mapping views without modifying the frozen map (uses a
fresh SAM cache by default):

```bash
cat > /tmp/boxer-11-refs.json <<'JSON'
["f00402:left","f00387:left","f00417:right","f00396:left","f00419:front","f00432:left","f00421:front","f00433:left","f00397:left","f00404:left","f00370:front"]
JSON
.sim/bin/python -m cognitive_vln.cli replay-objects \
  --map "$MAP" --capture "$CAPTURE" --test-refs /tmp/boxer-11-refs.json \
  --output artifacts/boxer-live-11
# Optional same-view serial timing baseline, separate fresh output/cache:
.sim/bin/python -m cognitive_vln.cli replay-objects \
  --map "$MAP" --capture "$CAPTURE" --test-refs /tmp/boxer-11-refs.json \
  --serial-boxer --output artifacts/boxer-serial-11
```

The test-refs path writes diagnostic outputs and runs both configured
review stages, not a navigable partial map. Add `--skip-boxer-review`
to compare pure SAM/Boxer latency; use separate outputs and fresh caches.
To compare segmentation and pure boxes on exactly the same views, run
once with `--sam-proposals masks --skip-boxer-review` and once with
`--sam-proposals boxes --skip-boxer-review`. Thresholds and fusion
configuration are held constant in this comparison. It reruns SAM with the current configured vocabulary; the 145 historical
queries from an older vocabulary are not necessarily identical. For a
pure Boxer quality comparison with historical identical proposals, continue
using the separate `--sam-inference` cached diagnostic.

Inspect `pipeline_timing.json` for total two-stage wall time, including
the SAM stage's possible pipe backpressure; inspect `boxes/stream_timing.jsonl`
and `boxes/summary.json` for per-view ready/start/finish timestamps and the
number of completed Boxer predictions before the final SAM result was ready.
Real CUDA concurrency and speed depend on available hardware; compare fresh
uncached runs on the same GPU and same views.

### Raw SAM archive diagnostic (unmarked RGB)

The SAM fusion light ZIP additionally contains all 2,056 full-frame compressed
unmarked RGB previews, camera calibration, and 17,945 original SAM masks.
It does **not** contain the metric depth images. The helper imports only these
pre-geometry inputs (not the included fused geometry), verifies each camera
against the latest map, and preserves the stable mask IDs:

```bash
.boxer/bin/python scripts/prepare_boxer_archive.py \
  --archive /path/to/17DRP5sb8fy-SAM-fusion-9a31be2-light.zip \
  --map /path/to/map.json --output artifacts/boxer-archive-input --max-views 100
.boxer/bin/python -m cognitive_vln.v3.boxer_boxes \
  --map /path/to/map.json --boxer-root ../boxer \
  --evidence-manifest artifacts/boxer-archive-input/manifest.json \
  --output artifacts/boxer-archive-test --device cuda
```

The second real CPU diagnostic uses the 11 unique mapping views from the
first group of 12 review images, but now supplies **all 145 original SAM
queries** for those views on their unmarked RGB previews. It produced 145
predictions; 69 passed the confidence filters and 11 fused boxes had at
least two distinct source views (minimum detections lowered to 2 for the
small pilot). Some labels remain ambiguous, e.g. table/desk. The geometry
can split a partially visible sofa into two boxes in RGB-only mode.
Neither diagnostic estimates scene-level recall or accuracy.

Local regression: 7 adapter unit tests passed. Full unittest discovery was
also compared with the unmodified repository under the same environment:
both had the same 3 failures, 17 errors, and 1 skip (512 vs 505 collected).

Before switching to the literal upstream runner, the same 11 raw RGB previews and
145 archived SAM queries were rerun with minimum support 1: 69 predictions
passed confidence filtering, producing 55 fused instances (11 with at least
two distinct frame references, 44 with one). The lower support threshold
retains single-view recall candidates, not verified instances. This is
still RGB-only, not measured 3D accuracy or full RGB-D navigation validation.

The literal official runner was then tested on the same 11 unmarked archive
images (145 original SAM queries). It loaded 320/320 tensors, wrote the
official 2D cache and 3D CSV, and passed the exact query-to-CSV alignment
check. Of 145 predictions, 75 passed the official 3D threshold and 67
passed the fusion confidence threshold. Official fusion on that same CSV
produced 2, 11, and 52 output boxes for min support 4, 2, and 1 respectively.
The latter two are diagnostic parameter ablations, not accuracy estimates.
These historical experiments used the literal upstream parameter set; full metric RGB-D
and labeled scene evaluation are still required to tune the new production settings.
