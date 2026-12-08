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
