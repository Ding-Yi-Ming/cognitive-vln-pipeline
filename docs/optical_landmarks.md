# Independent optical landmark branch

Experimental, opt-in. Keep the usual SAM 3.1 directed vocabulary, raw-depth
admission, MaskClustering, Qwen and GPT pipeline intact. The optional branch
uses only acquired mapping RGB-D images and camera poses (no reference mesh,
held-out images, or test answers).

## Models and provisioning

- [3DRef (3DV 2024)](https://3dref.github.io/): the authors publish trained
  EBLNet weights in the RGB/Network/Scripts archive. Use the **all reflective**
  binary checkpoint, not the glass-only original GDD weights. It covers glass,
  mirrors, and other annotated reflective surfaces.
- [Official EBLNet (ICCV 2021)](https://github.com/hehao13/EBLNet): follow the
  upstream environment and backbone setup instructions, including its required
  `pretrained_models` files. The default architecture/input configuration is
  taken from the official single-scale GDD evaluation script (ResNeXt101,
  416, 3 cascades, 96 points, contour threshold 0.9). Check the 3DRef archive's
  training/eval configuration and set these fields to match its checkpoint.
  The adapter strictly loads every parameter, so a mismatched checkpoint fails.
- [Official D3RoMa (CoRL 2024)](https://github.com/songlin/d3roma): use the
  released February 2025 RGB+raw variant and its local diffusion checkpoint
  directory, not the stereo-only variant. Follow upstream environment and weight
  instructions; check model licensing (research/non-commercial as applicable).
  The adapter calls `D3RoMa.infer_with_rgb_raw` with aligned RGB + metric raw
  depth at official 360x640 inference settings, using actual resized camera
  intrinsics and the official simulated-camera virtual disparity baseline.
  This resizes the square capture to the model's default aspect ratio; its
  generalization, including mirror depth, needs actual validation.

Set the two Python environment paths, official checkout paths and local
checkpoint paths in `mapping.optical_branch` in a **copy** of
`configs/main.json`, then set `enabled: true`. Paths are resolved relative to
the launching working directory. Separate environments avoid conflicts between
the older EBLNet dependencies and newer diffusion stack. Both optical models
are resident on CUDA during the SAM producer; no automatic CPU fallback.
Missing or incompatible checkpoints fail explicitly. Verify device memory
headroom (A100), and smoke-test one RGB-D view before a full run.

## Integration

All three existing entry points accept the opt-in config:
- Full mapping: `python -m cognitive_vln.v2.build ... --config <optical-config.json>`
- Object-only replay: `python -m cognitive_vln.v3.replay_objects ... --config <optical-config.json>`
- Exact subset experiment: `python -m cognitive_vln.v3.object_experiment ... --config <optical-config.json>`
  (use existing `--refs` and optional `--reuse-inference` for compatible SAM rows).

The regular SAM producer and an optical single-pending-view worker overlap
when running fresh detection. Immediately after SAM finishes each view,
its valid 2D proposals (including same-mask category alternatives and
display-cap overflow) are checked with the existing core landmark policy.
This precedes measured-depth admission and any Qwen/GPT review. A view with
at least one core hypothesis is submitted to the optical worker; otherwise
it is skipped. The material segmentation runs on the **whole** qualifying
RGB frame rather than just the SAM masks, so a missed glass table can still
be recovered when another core item (e.g. a chair) triggers the frame.
SAM continues to the next view while the optical worker runs, with bounded
backpressure if the optical worker is slower. Cached SAM replay uses the
same gate on its retained proposals. Optical processing requires hybrid SAM
with category hints; class-agnostic automatic-only mode is not supported.
A view where SAM misses every core item will not trigger optical recovery;
this is the efficiency/recall tradeoff of the new policy.
Connected components in the learned binary material mask provide observations.
Depth restoration runs only on views containing nonempty mask proposals;
D3RoMa sees the whole RGB-D frame for context, but only predicted pixels within
the exact material component enter the separate World. The original depth,
SAM detections, occupancy, and route geometry are not changed. No stereo data
are fabricated. Component masks can join touching objects or split one object;
they are candidates, not verified physical instances.

The optical branch uses the same 3D admission and MaskClustering code on its own
rows/IDs, and independently freezes its view sheets. Predicted surfaces are
not claimed as sensor-measured depth. It runs Qwen and compulsory GPT
verification; only confirmed categories in the existing tier-1 policy can
publish. This uses the existing vocabulary, not a new glass-table whitelist.
The class-agnostic optical model itself cannot filter to object classes ahead
of inference. Explicit GPT evidence is required even in a normal local-only
labeling replay. No Qwen acceleration settings are changed.

At publication, existing trusted, same-category normal instances with strong
surface containment suppress redundant optical proposals using the existing
`covered_recovery` gate. Otherwise an independently confirmed core candidate
may enter as a separate row. Neither raw masks nor points are merged across
branches, including during subsequent grouped instance review. This conservative
identity gate is not proof against displaced duplicates; inspect the published
rows when depth restoration or ordinary depth is wrong.

## Artifacts and evaluation

`optical_branch/` contains:
- `models.json`, model stderr logs and per-model config;
- `triggers.jsonl` with every evaluated SAM view, core hints and submit/skip decision;
- `views.jsonl` with submitted-view risk/restore/admission counts and timings;
- `risk_views/*.npz` with exact component labels and predicted depth only within
  risk pixels, on the recorded depth grid;
- `spatial-merge-audit.json`, `frozen_instances.json`, independent visual sheets,
  `instance_labels/` with Qwen/GPT verdicts;
- `summary.json` with evaluated/triggered/skipped counts, geometry, review status, core-only additions, covered
  optical candidates, filtering and unresolved counts.

The normal frozen manifest references the separate optical frozen artifact.
Enabling optical frozen replay from an old SAM-only or pre-trigger optical
freeze fails explicitly; use original views/SAM cache to produce the new geometry. For comparison, an
optical-off config intentionally ignores the optional side artifact. In the
subset experiment the artifacts are under `quality/optical_branch/`.

First compare optical-off/on on exactly the same hard + normal captured
views, using the existing hand-reviewed object truth and name/position/size
metrics. Inspect glass tables, transparent fixtures, mirrors, TV screens,
reflection-induced false positives, duplicates and normal objects. The
model-restored extent is the visible material surface, **not automatically
the whole physical object's extent** (e.g. table legs). Do not infer a solid
table from the glass surface or treat this audit as collision geometry.
Actual precision/recall/extent and navigation improvement are not established
by the CPU tests. Leave the default disabled until the real GPU/model benchmark.

## RGB quality audit before running models

The optical worker receives the exact same selected RGB path as SAM (native
same-pose render, frozen detector RGB, or explicitly selected archived RGB).
It no longer silently switches to the low-resolution capture image. Each
submitted row in `views.jsonl` reports the RGB path and actual pixel dimensions.
The captured depth and calibrated camera must have the same aspect ratio;
the model adapters still resample to their own inference dimensions.

For a fast same-view image-quality comparison, use the existing subset index
and original capture/map with the image-only mode:

```bash
python -m cognitive_vln.v3.object_experiment \
  --capture artifacts/scene1-continuation-20261205/capture \
  --map artifacts/scene1-latest-3f1d59e/map/map.json \
  --refs configs/experiments/17DRP5sb8fy_objects_120views.json \
  --detector-rgb-resolution 1440 --render-only \
  --output artifacts/quality-rgb-1440
```

Change 1440 to 648 or 1008 and choose a separate output directory to compare
identical poses. Native RGB files are under `shared/detector_rgb/`, with sizes
in `rendered-rgb.json`; contact sheets are thumbnails only. This mode loads
Habitat but no SAM, Qwen, GPT, material segmentation, or depth restoration.
The regular build's offline 648px default, navigation cameras and archived
depth remain unchanged. To actually evaluate high-resolution SAM mapping,
omit `--render-only` and use fresh inference, not lower-resolution SAM rows.
EBLNet still runs at its configured 416px input and D3RoMa at its own dimensions.

Higher rendering resolution cannot restore missing geometry in the textured
Matterport3D GLB. The official dataset also supplies real calibrated RGB images,
depth, and panoramic skyboxes. Those can be inspected separately to distinguish
mesh reconstruction artifacts from recognition errors. Do not feed RGB from
an official different camera pose into the captured depth/grid via
`--frozen-rgb`: official observations require their own camera calibration,
depth and coordinate system alignment. The audit uses no official annotations.
