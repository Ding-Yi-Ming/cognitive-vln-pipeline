# Landing support and stair traversal during mapping

## Observations and coordinates

A Habitat agent pose can be above the reconstructed tread. In the second MP3D
scene X7HyMhZNoso, the last pose of mapping task 685 was at Y = 0.540 m while
the measured surface directly below was at 0.300 m. A flat-floor drop vote
at 0.20 m previously blocked all 24 sampled headings. A view from a lower
tread could also classify part of the very same landing as ordinary ground
and split the navigation graph.

The 0.48 m height bands index geometry. Count connected architectural levels
using the plateau estimates. Only continuous forward actions can contribute
cross-band links. Independent task resets, overlapping XZ positions and
remote stair candidates cannot create these links.

## Upstream modules and local integration

* [ETH ASL StepFilter.cpp](https://github.com/leggedrobotics/traversability_estimation/blob/14d24c059e1c43466aadf328280adf6394d78039/traversability_estimation_filters/src/StepFilter.cpp)
  supplies both circular passes, the local range, the critical-cell count
  and the normalized step score. The NumPy/SciPy port uses the reference
  0.12 m critical height and four critical cells. The 0.04 m windows are
  enlarged to one sample interval on the 0.10 m raster. Unknown cells cannot
  become support through a neighbor's score.
* [Recast compact span connections](https://github.com/recastnavigation/recastnavigation/blob/9f4ce64458dfae86e1239c525ddc219c4e9e06f1/Recast/Source/Recast.cpp#L482-L531)
  supply the four-neighbor height, shared headroom and climb checks. The
  local port builds spans from depth columns within a single motion sweep.
  It uses 2.5 cm voxels, at most eight voxels of climb between adjacent
  treads, and the configured body height. The surrounding code checks
  measured horizontal support, vetoes, lateral coverage and slope.
* [ASCENT](https://arxiv.org/abs/2505.23019) was reviewed for the separation
  of approach, stair traversal and subsequent exploration. Its learned
  navigation policy is outside this change. The collector retains its
  normal route planner and Habitat motion interface.

The landing calibration is local integration code. At least three linked
walked cells must support a common measured patch. The height offset is
estimated from those poses and applied only to connected positive returns.
The raw sensor evidence remains intact. A newly observed body obstruction,
collision or explicit hazard cannot be used to propagate the correction.
A surface calibration can include points later classified as ground, which
keeps a single height datum on both sides of a new observation.

The mapping raster keeps navigation Y and measured support Y separate.
Search origins and rise estimates use measured Y. Approach routing uses
navigation Y. An angled crossing can put the two sides of the body on
different treads. The fallback checks adjacent spans over a single step
from a walked cell, including the end footprint. A level approach in this
fallback requires a calibrated origin. The origin offset allowance is
distinct from the 0.20 m adjacent climb bound. Every action still goes
through the simulator and subsequent observation.

## Validation

Run the local checks from the project root.

```sh
.sim/bin/python -m pytest -q tests/test_ground_support.py tests/test_passage_changes.py \
  tests/test_incremental_passages.py tests/test_stair_navigation.py \
  tests/test_multilevel_exploration.py tests/test_elevation_connectors.py
```

The reference comparison used revision 6244d8e and the same historical
checkpoint. Five endpoints were probed in 15-degree increments. The old
guard admitted 45 of 120 headings and the new guard admitted 104. In the
simulator the 59 additional directions had no collisions. One previously
admitted heading at task 1179 still registered a sliding collision.

The independent bidirectional diagnostic used a 21-step segment in each
direction. The harness executed all reference moves regardless of the
guard decision to keep its subsequent observations comparable. The old
guard admitted 19 of 42 and the revised one admitted 40. Both remaining
vetoes occur at the turn near an obstruction. This measures per-step
decisions only.

A separate live probe uses the last recorded task pose, discovered
approaches, native turns and guarded forward steps. The harness specifies
the number of steps to try along each detected flight. It integrates depth
and range observations, omits semantic requests and checks the resulting
graph in both directions. This is a test of geometric traversal. Coverage
completion and instruction-following success require separate runs.
