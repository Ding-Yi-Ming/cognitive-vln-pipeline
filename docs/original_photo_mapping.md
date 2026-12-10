# Original Matterport3D photos: mapping-only acquisition

Use the official dataset, not reconstructed Habitat renders or ground-truth object annotations.
Download the three scene-specific packages via the licensed Matterport3D distribution:
`undistorted_color_images`, `undistorted_depth_images`, `undistorted_camera_parameters`.
Extract the matching scene separately from the GLB, for example:

```
data/mp3d_photographs/17DRP5sb8fy/
  undistorted_color_images/
  undistorted_depth_images/
  undistorted_camera_parameters/17DRP5sb8fy.conf
```

Official format: https://github.com/niessner/Matterport/blob/master/data_organization.md
MaskClustering loader: https://github.com/PKU-EPIC/MaskClustering/blob/main/dataset/matterport.py

The capture process only retrieves original photos near an actually acquired simulated viewpoint.
It validates camera position, orientation and bidirectional metric depth agreement in the shared field of view.
The original photo keeps its own calibration and depth (1/4000 metre per stored depth unit).
A broader simulator view cannot be replaced just because a narrower original view aligns.
A native photograph can contribute at most one independent SAM observation and replace at most one
simulated observation, only if broad bidirectional coverage and accepted core detections are present;
otherwise use the original as additional evidence and keep the simulator keyframe policy.
If that proposed replacement has no accepted core detection or a recoverable inference/admission error,
the archived paired simulator image is processed as fallback. All motion, occupancy and hazards
continue using simulator observations. The original photo is not an exact current view.

`capture.json` and `original_photo_audit.json` distinguish absent assets, matched photos and claimed
replacements. The semantic sampling audit records actual original views, simulator views, replacements and
fallbacks. The default missing-dataset fallback retains the simulator workflow. Set
`mapping.original_photos.require_dataset=true` for experiments requiring real photographs.
No original image is fetched from evaluation-only poses or used by the subsequent navigation agent.

## Validate before making sampling more aggressive

GLEAM (ICCV 2025) Figure 1 reports 36.99%, 50.15%, 83.67% geometric coverage after 10, 20,
40 keyframe positions in one Matterport3D scene; four 90-degree views per position, a 50-position
budget. https://openaccess.thecvf.com/content/ICCV2025/papers/Chen_GLEAM_Learning_Generalizable_Exploration_Policy_for_Active_Mapping_in_Complex_ICCV_2025_paper.pdf

That is not core-instance recall, nor a count guarantee for 17DRP5sb8fy. Start with a
200–400-view semantic mapping pilot and expand using uncovered regions, independent core-object
observations, and uncertain identity/size/location. Compare 200/400/600/800/1200 selected-view
budgets with the original full run. Keep the geometry, tasks, detector, review and held-out
evaluation fixed. Evaluate core-instance precision and recall against a manually verified inventory,
position and size errors, and held-out navigation success; audit every lost core instance.
Do not hard-cap production frames before the ablation passes.

## Acquisition before photograph substitution (online)

The default capture protocol is now `h3_weighted_multiview_acquisition_v1`.
Legacy captures/configs still use `online_surface_coverage_acquisition_v1`.
A fresh capture is required to change acquisition strategies.

### Reviewed upstream implementations and scope of the port

* **H3-Mapping**, IEEE RA-L 2024, commit
  [738424c](https://github.com/Robotics-STAR-Lab/H3-Mapping/tree/738424c99ae22536b2c79985f8450f5575294e1c):
  reviewed `mapping/src/mapping.py` (frame ingestion, insertion, voxel
  weights), `mapping/src/utils/keyframe_util.py` (greedy weighted coverage,
  coverage rounds and adaptive pruning), `filter_utils.py`, `sample_util.py`,
  `frame.py`, voxel helpers, ScanNet/Replica configs, entry point and license.
  The port uses its gradient-aided per-voxel weighting formula (8-neighbour
  Laplacian, depth edge mask, divide by 24, sum over pixels times support,
  minimum weight one), and greedy maximum marginal coverage of a candidate
  pool. Reject/prune unselected candidates before semantic RGB is written.
* **H2-Mapping**, IEEE RA-L 2023 Best Paper Award, commit
  [741ab4e](https://github.com/Robotics-STAR-Lab/H2-Mapping/tree/741ab4e2f16cca65b61073e0011aa3b41ed3a7b7):
  reviewed the original intersection insertion, coverage selection, configs
  and entry point. Scene-specific insertion settings differ (ScanNet 0.55).
* **GLEAM**, ICCV 2025, commit
  [adc75f0](https://github.com/zjwzcx/GLEAM/tree/adc75f095906a85140ec0cc3559403dea4137c3f):
  reviewed base/evaluation environment and configs. Its macro exploration
  action addresses an informative destination rather than each native step.
  We do not import the learned policy or simulator destination reset; GPT
  continues using measured sensor frontiers and executed native motion.
* **OVI-MAP**, CVPR 2026, commit
  [f8f7bcd](https://github.com/OVI-MAP/OVI-MAP/tree/f8f7bcd0ca8228f6b8b4064f2e29dcee3a502424):
  reviewed `scripts/view_selection.py`. Object-centric coverage selection
  already operates downstream on mapped instances. Its instance input is
  not available during pre-SAM acquisition; do not run SAM merely to select
  RGB or replace the upstream instance-view selector.

H2/H3 are GPL-3.0 and require their CUDA/NeRF/SDF backend for exact execution.
The CPU implementation in `cognitive_vln/reasoning/adaptive_keyframes.py` is a
reimplementation of the published selection equations, not a vendored GPL
file or an exact reproduction of H3's optimisation loop. Differences:

1. H3 compares current and last-frame voxel sets by IoU and periodically
   inserts frames to update its neural optimiser. Here the *global* ledger
   of actually accepted views is used to suppress revisits and panorama
   duplicates, rather than forcing insertion after ten frames.
2. The candidate window buffers at most ten acquired poses (H3 uses a
   ten-keyframe optimisation window). Greedy coverage is recalculated after
   each accept; a window may retain zero or many views. Flush also before
   GPT decisions, at task ends and before checkpointing. No 300-frame cap,
   fixed spatial station count or periodic redundant probe.
3. Instead of a fixed optimiser window size as the number of selected
   images, stop as soon as no candidate has sufficient independent weighted
   marginal gain and the first-observation surface-coverage target is met.
   Maintain two geometrically independent observations where possible
   (15-degree per-surface ray separation, based on the existing instance
   evidence policy). The 0.85 initial gain operating point comes from H3's
   ScanNet configuration, but applies to *global weighted missing coverage*,
   not the original pairwise IoU. 64x64 samples, 0.15 m voxels and 98% window
   surface coverage are **project adaptations**, not paper-validated
   Matterport3D defaults. Low-valid-depth appearance fallback uses observed
   image pixels only, with no fabricated 3D points. Do not interpret surface
   coverage as semantic/instance recall.
4. Every native action still retains its calibrated depth and range
   evidence for collision guards, map replay, and geometric repair. RGB
   candidates are buffered in RAM, and only selected semantic RGB is
   archived. A separate RGB role records actual GPT decision/survey or
   boundary-mark evidence; later exact pose reuse promotes only required
   evidence, without turning it into a SAM keyframe. Boundary detection may
   use a temporary RGB file, removed unless it supports a retained mark.
   Geometry-only frames cannot be sent to SAM or a visual review.
5. Match original Matterport3D photographs only after a candidate is selected.
   Preserve paired simulator RGB as a fallback. Each original image has its
   own intrinsics, extrinsics and depth. Real photos never define a route or
   alter safety geometry. GPT receives pixels and indices, not official pose
   metadata.

`semantic_acquisition.json` reports candidate/selected counts, surface
coverage, independent support, and actual unique JPEG roles. `capture.json`
also reports `rgb_acquisition`; `views` remains the number of sensor
references, **not** the number of written JPGs. `mapping_timings.json` now
distinguishes RGB write, depth write and semantic selection. Original photo
matching and effective SAM selections retain their existing audits.

Historical dense archives remain usable. `--sam31-all-views` on a sparse
capture means all **archived** RGB views only; depth-only observations are
explicitly skipped. It cannot reproduce a dense capture without those RGB
observations.

### Offline verification before A100 full-scene run

From the repository root, using the existing capture with all RGB-D:
```bash
python -m scripts.audit_adaptive_acquisition \
  --capture /path/to/old/mapping/capture \
  --config configs/main.json --out /tmp/acquisition-audit.json
```
The script runs both acquisition policies, counts selected views, reports
observed-surface coverage and logs every decision, with no SAM or GPT calls.
It does not modify historical capture files or use official labels.
For the existing exact-11 RGB-D archive:
```bash
python -m scripts.audit_adaptive_acquisition \
  --historical-zip /path/to/17DRP5sb8fy-boxer-test-11-production-thresholds-20261208-095110.zip \
  --repeat 3 --out /tmp/exact11-acquisition.json
```

Local pilot: at 95% window surface coverage one of eleven distinct views
was rejected, and one of its six cached SAM masks had only ~4.3% 10-cm
geometric support from any single retained mask. This is a risk proxy,
not a labelled-object failure. Raise the conservative pilot minimum
to 98%; the resulting collector retains all 11 distinct historical RGB-D
views and 145 cached mask observations, with 5115/5115 sampled surface
voxels covered. A synthetic repeat of the same eleven views twice adds
zero images; the old collector adds one periodic probe (12 of 33 vs 11
of 33). These are limited replay results, not a full-scene speedup or
a validated 200–300-frame result. Do not use the test views as a reason
to hard-code a scene or landmark exception.

Full validation requires the same task/scene and A100: check actual
selected/written RGB counts, true core-object recall and precision, name,
world position, size, mapping wall time and held-out navigation SR.
Long elevation/passage exploration is a separate runtime bottleneck;
this change does not claim to resolve it.
