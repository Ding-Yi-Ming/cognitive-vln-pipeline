# Incremental elevation exploration: false-stair loops

## Historical evidence

The preserved `17DRP5sb8fy-all-mapping-navigation-decisions-20261209.zip` has 174 mapping navigation decisions. In 60 POST_TASK decisions the GPT response explicitly mentions a **0.097 m** height candidate, across 44 distinct frontier IDs and 388 native forward actions during those decisions. The real pose Y range is **0.072447 to 0.113080 m**. These are correlations, not proof that every second or motion was directly caused by the stair search.

Before this change `assess()` ran `elevation_passages()` at every GPT decision and after geometry repair. Its full search ran over all connected navigation origins, two signs, 12 headings, and swept-footprint support tests. The lower candidate threshold was **7.5 cm**, even though `Fusion.observe_points()` already considered returns within **10.5 cm** of actual foot height ground. Tiny changes to all raw nearby XYZ evidence also restarted failed approach attempts through the `local_evidence_signature`.

## Primary, inspected source implementations

1. **FUEL**, Zhou et al., IEEE RA-L/ICRA 2021 ([paper](https://arxiv.org/abs/2010.11561), [code](https://github.com/HKUST-Aerial-Robotics/FUEL/tree/662dd23c7b52b258d3c4a0155ff6632118e8984f)). Downloaded and inspected `fuel_planner/active_perception/src/frontier_finder.cpp`, corresponding header, `plan_env/src/sdf_map.cpp`, headers, `fast_exploration_fsm.cpp`, launch config, license. Its incremental frontier information structure (FIS) gets an active updated map bounding box, invalidates overlapping changed frontier clusters, searches the expanded updated region, and retains unchanged clusters. We implement that **entire relevant dependency-invalidating, regional recomputation, unchanged-region retention mechanism** in Python for the project's fixed global-height tile index, with a halo encompassing swept width, second tread, nearby walked treads and adjacent support queries. We do not copy GPL code or claim to port the unrelated ROS/ESDF/UAV optimizer.

2. **Fast Staircase Detection and Estimation Using 3D Point Clouds with Multi-detection Merging**, ICRA 2023 and **Bayesian Modeling and Inference for Cluttered Staircases**, RA-L 2025 ([BSD-3 code](https://github.com/Prassi07/staircase_autonomy/tree/e403fbc6dc31a83c153a66d0c80457c5f5b25e1d)). Inspected `stair_detector.cpp/.hpp`, `staircase_model.cpp/.hpp`, standalone configuration and docs. Its full method extracts line segments, matches spatially consistent treads/risers and ramp hypotheses, and requires several repeated steps (standalone config `min_stair_count: 3`). We adopt its core **single local step versus coherent multi-tread stairway evidence** distinction without pretending the LiDAR-line/EKF/multi-robot pipeline can be transplanted into Habitat's already established RGB-D grid. True multi-tread candidate detection and safety remain active.

3. **ETH Zurich traversability estimation**, [source](https://github.com/leggedrobotics/traversability_estimation): separate slope, step and roughness interpretations from architectural level changes. Its robot-centric elevation map is a different data model; we use the equivalent supported-ground distinction rather than copying unrelated ROS filters.

## Implemented behavior

- `ElevationPassageIndex` reuses the original 3-D evidence/connected-floor/hazard logic and caches by spatial origin tiles, recomputing only when positive returns, free/connected/walk mask, positive collision/hazard veto, or support-boundary state changes locally. Unchanged/empty tile hypotheses remain cached. A fresh/loaded Fusion rebuilds this derived cache from sensor evidence, not from a stale serialized result.
- Cache the endpoint's locally supported height candidates instead of repeatedly querying a destination for every nearby approach.
- When there is **no supported second monotone tread**, and all locally supported candidate endpoint heights are small rises/drops on the **same already-measured continuous connected navigable floor**, avoid even calling the expensive swept-footprint step function. An isolated riser into unknown space, a larger discontinuity, or a coherent staircase still gets full evaluation.
- Distinguish `elevation_evidence_kind=isolated_local_step` from `multi_tread`, and put isolated steps behind ordinary unresolved frontiers in the route ordering. The remote candidate gate now requires two monotone supported transitions (the existing cumulative 0.25 m flight check) or, for an isolated local step, a measured same-height continuation of at least 0.50 m or one robot diameter, whichever is larger. Check the center, both sides and final footprint with the existing positive support and safety-veto functions. This rejects small furniture tops without declaring missing evidence an obstacle. Local guarded motion, planar frontiers, and previously recorded unresolved passages remain intact. The cache dependency halo includes the additional landing run. An occluded short staircase may not enter the remote catalogue until a closer view supplies more evidence; this is not a claim of complete stair recall.
- Compute `local_evidence_signature` from the supported tread path and its *local connected/free/walk/support-boundary* evidence instead of all nearby noisy depth returns. New real local evidence can still reopen suspended hypotheses.
- Geometry-repair immediate **connected-cell delta preview** bypasses unnecessary elevation scan; the **next normal decision** rescans invalidated tiles. A deferred search audit cannot claim global exploration completion.
- Expose changed/reused tile/origin counters in the regular audit and cumulative `mapping_timings.json`.

No new fixed photo limit or action limit, no GT/NavMesh direction hints, no relaxation of native step/obstacle/width safety checks.

## Testing and limits

A constructed 704-origin connected flat floor with **9.7 cm false lower returns** produced 153 false isolated passages and 7,546 swept step calls with the historical code. The new detector reports **0** such passages and performs **0** sweeps on that same flat configuration. Local CPU times were ~7.45 s versus ~0.69 s on the first scan, and ~7.3 s versus ~0.007 s on unchanged subsequent scans. These are **synthetic** regression measurements, **not** production-end-to-end times.

The 11-view real historical RGB-D replay checks incremental results for **exact equality** with a cold full search at every step; it does not contain a complete connected building or reproduce all recorded forward trajectory edges, GPT repairs or hazard annotations. Native real-stair simulated ascent, cross-layer links and hazards are checked separately by the regression tests.

Read-only replay on the actual full capture, from repository root:

```bash
python -m scripts.audit_elevation_search \
  --capture artifacts/scene1-gpt-review-9b-20261208T154715Z-4jJuEc/mapping/capture \
  --config configs/main.json \
  --baseline-revision HEAD~1 \
  --audit-every 10 --unchanged-repeats 1 \
  --out artifacts/elevation-incremental-audit.json
```

`--baseline-revision` references the previous implementation from Git for the comparison; change to its exact SHA after subsequent commits. Full A100 online execution with the scene's navigation/semantic benchmark is **still needed** to verify the 30-minute target and effects on core-object accuracy. This does **not** validate the earlier 6,376 -> 200–300 image objective; that separately requires the full historical dense RGB-D capture with `scripts/audit_adaptive_acquisition.py`.
