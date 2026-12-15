# Spatially incremental native mapping

Reference: B. Zhou et al., **FUEL: Fast UAV Exploration Using Incremental Frontier
Structure and Hierarchical Planning**, IEEE RA-L 2021, DOI 10.1109/LRA.2021.3051563.
Official source: HKUST-Aerial-Robotics/FUEL, commit
662dd23c7b52b258d3c4a0155ff6632118e8984f, GPL-3.0,
fuel_planner/active_perception/src/frontier_finder.cpp. Examined searchFrontiers,
expandFrontier, isFrontierChanged, computeFrontierInfo, computeFrontiersToVisit,
sampleViewpoints, countVisibleCells and updateFrontierCostMatrix.
We independently adapt the algorithmic ideas; no GPL implementation is copied.
The native ground-robot safe motion, clearance threshold, measured support,
frontier selection, unknown/conflict semantics and evidence history are retained.

## Runtime

* Fixed world-coordinate 32x32-cell tiles (3.2 m per side at 0.10 m); negative
  coordinates and expanding raster origins do not reindex interior tiles.
* Fusion accumulates sensor votes as before. Safety clearance uses an exact
  cached Euclidean distance transform with adaptively expanded dependency
  windows. Reuse requires an unchanged certified window; removed obstacles can
  expand the dependency. Distances are not capped. Full EDT is the offline oracle.
* The existing Fusion coverage cache owns all tile entries. Dirty finalized
  masks invalidate only edge tiles, local component labels, frontier masks,
  bounded approach BFS, frontier cluster rows and predicted visibility whose
  exact dependency windows change. Route replanning shares the edge cache.
* Connected-component labels are reconciled across tile boundaries; merges,
  splits, cross-layer links and changes in start-connected components propagate
  globally, even when remote sensor votes are unchanged.
* Frontier group rows use bounded dilation and evidence windows instead of
  full-raster per-frontier allocations. Visibility caches include the entire
  ray dependency bounding box and exact clearance at candidate positions.
  Goal dedup checks only spatially nearby primary views in the original
  deterministic ranking order.
* Elevation retains its existing world-tile PassageChanges index; an
  independent non-incremental pass uses its cold reference.
* Same-revision resume rebuilds caches from restored sensor evidence; caches
  are derived, not extra persisted map truth. There is no compatibility mode.
* Global native vectorized support/hazard reconciliation, unknown-hole
  connectivity, evidence digest, final graph assembly and global scheduling
  are not eliminated. Distant topological changes must not be ignored.
  Scene-graph incrementality is a separate remaining task.

## Verification

Run \`python -m pytest -q -s tests/test_spatial_dirty_tiles.py\` for synthetic
single-layer local-edit timings and work counts, and full consistency tests
for obstacle insertion/removal, map expansion, cross-tile diagonal links,
component split/merge, and actual Fusion clearance. Compare with
\`assess(..., incremental=False)\` and \`Fusion.finalize(incremental=False)\`
only in independent tests. No parallel full recomputation during live mapping.

Real Habitat/GPU wall-clock improvement and map/navigation quality are not
established by these tests; use a fresh capture on each Git revision with
the same scene, seed, task manifest and sensor/model settings. Record
mapping_timings.json (map_finalize, global_coverage_audit,
coverage_candidate_tiles, coverage_frontier_tiles, observation_goal_audit,
elevation_passage_search) and coverage_cache_stats. The latter records
hit/rebuild counts and changed world tile keys. Clearance counters marked
last_finalize describe the latest finalized layer, not another EDT execution.
