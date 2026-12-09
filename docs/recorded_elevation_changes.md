# Recorded local elevation changes

Builds on the prior FUEL-inspired active-area search. FUEL's official
`FrontierFinder::searchFrontiers` consumes the updated map bounding box from
`sdf_map_->getUpdatedBox(..., true)`, retains unchanged frontiers and searches
an expanded changed region:
https://github.com/HKUST-Aerial-Robotics/FUEL/blob/662dd23c7b52b258d3c4a0155ff6632118e8984f/fuel_planner/active_perception/src/frontier_finder.cpp

Adaptation: the RGB-D elevation accumulator records changed height columns at
insertion or direct edits. The index updates only those columns and consumes
the journal after indexing. On checkpoint restoration the source identity
changes and one complete index is rebuilt. Checkpoints continue to serialize
ordinary sets, not callback-bearing cache objects.

Connected free/nav/walk/support-boundary and measured pose changes can propagate
beyond a newly observed region; therefore the finalized connected raster is
compared in fixed world-aligned NumPy tiles. Only changed tiles rebuild origin
lists. Collision/hazard veto set changes are also recorded. A changed tile
invalidates the prior dependency halo; unchanged candidates remain cached.
This preserves the existing geometry, stair rules and motion guards.
It is not a full incremental connectivity solver: connected-map raster generation
and compact tile comparison still run, and the veto sets are compared globally.

`incremental=False` retains the independent original cold per-cell search,
without consuming the production height journal. Audit statistics now include
height columns examined, changed height/veto/connected tiles, connected tiles
compared; the offline audit additionally records world-tile coordinates
separately from numeric counters. The full historical checkpoint and
online closed loop still require server-side validation. No photo budget,
height threshold or collision permission has changed.

## Local focused tests

Four standalone change-record tests pass: exact world-aligned tile differences,
raw column additions/removals/replacement, safety-veto changes and independent
journal consumption. On a constructed map with 4,248 origins and 40,000 height
columns (three height returns each), median Python delta/index preparation
over seven repetitions was 67.70 ms old vs 1.75 ms new with no change, and
72.13 ms old vs 2.46 ms new with one changed column/cell. The dirty tile sets
matched the original per-cell dictionary on every repetition. These timings
exclude stair sweeps, complete connectivity, and simulation. They are synthetic
microbenchmarks, not full scene speedups. The repository-wide integration
tests and full historical archive still need to run on the server.
