# Boxer: experimental 3D bounding-box-only geometry

Meta's **Boxer: Robust Lifting of Open-World 2D Bounding Boxes to 3D**
(ECCV 2026, https://arxiv.org/abs/2604.05212) is used as an independent
geometry ablation. The official authors' pretrained BoxerNet and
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
Use a separate output directory. Default thresholds match the upstream
headless pipeline/fusion: 3D confidence .5, combined confidence .55, IoU .3,
minimum 4 detections. Both confidence values and all input provenance are
written out. Model size is taken from its checkpoint (960). We use the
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

We do not overwrite the existing map or change navigation. The SAM prompt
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

The new command is deliberately independent of the existing map/rebuild
commands until this native RGB-D accuracy experiment has been completed.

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
