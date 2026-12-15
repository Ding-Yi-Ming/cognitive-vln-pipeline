# Unified exploration: single formal strategy

Baseline for this refactor: `01e4f22a16b3f6ca184e693f82c916236d211778`. GitHub CPU regression: 1110 passed, 3 skipped. The previous strategy remains available only by checking out its Git commit, not through a runtime flag. The new production config contains three numerical goal parameters and no mode/enable switches. Existing old-config runs are not silently resumed: their capture metadata must match the current policy version. Old evidence and labels are retained and can be evaluated against historical commits. No runtime profile, extra navigation agent, or new dependency is introduced.

The raw geometry boundary table is diagnostic only. Dispatch uses the goal registry. Merged goals preserve both unknown and conflict evidence, alternate viewpoints and candidate IDs. Predicted visibility is not a sensor return. A suspended/unresolved boundary is not complete coverage.

Real Habitat A/B measurements and the exact scene17 raster remain necessary; synthetic tests do not establish scene accuracy, safety non-regression or speedup.
