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

The default configuration now uses the source-independent
`online_surface_coverage_acquisition_v1` keyframe collector. It runs on the
actually acquired simulator (or on a real platform, robot) RGB-D before any
official photo lookup. Selecting a frame neither depends on the presence of an
original photo nor uses official camera stations to choose a route.

* GLEAM (ICCV 2025): use the existing reachable frontiers and panoramic
  observations while GPT executes mapping tasks, rather than importing
  GLEAM's trained exploration policy or official camera positions.
* H2-Mapping (IEEE RA-L 2023, Best Paper Award):
  https://github.com/Robotics-STAR-Lab/H2-Mapping . Adapt coverage-maximizing
  keyframe selection to observed surface voxels; retain newly observed
  locations/directions and localized novelty.
* OVI-MAP (CVPR 2026): https://ovi-map.github.io/ . Preserve different
  directional surface coverage. The repository's existing instance-centric
  coverage selection remains in the downstream VLM review stage.
* Protect RGB changes and missing-depth appearance; periodically select a
  simulator-only probe even among redundant candidate views. These are
  engineering adaptations, not thresholds claimed to have been validated
  by the papers on this particular task.

For each selected keyframe, try the locally verified original photo.
Substitution additionally requires position difference <= 0.45 m,
orientation difference <= 20 degrees and bidirectional full-view coverage
>= 0.70 at the existing depth-consistency test. If only a partial FoV
matches, retain the simulator keyframe and optional real evidence.
These are conservative pilot configuration values, not guaranteed optima.
An original photo is counted once, never used to replace multiple independent
keyframes. There is no budget cap. The full low-resolution sensor archive
remains required for occupancy, navigation, fallback, and controlled ablations.
Only the high-resolution semantic rendering/segmentation path is reduced.

GPT receives only image pixels and image indices for original photos; no
official photo ID, camera XYZ, rotation or offset, including no EXIF metadata.
Official camera poses remain internal to matching and independent 3D
projection. Physical boundary review uses simulator cameras only, and
object review omits original camera coordinates. Derived object positions
and sizes remain available as world-model evidence.

See `semantic_acquisition.json` for source-independent coverage decisions /
counts, `original_photo_audit.json` for photo matching, and
`semantic_sampling.jsonl` for effective detector observations. Older capture
manifests without the acquisition plan use the old keyframe policy;
`--sam31-all-views` bypasses both keyframe rejection and photo substitution
for an acquired-view comparison. Release gates are still core object recall,
precision, name, position and size, and held-out navigation SR. There is
no automatic instance-driven physical revisit in this change: measure
probe discoveries and validate the pilot before adding that feedback loop.
