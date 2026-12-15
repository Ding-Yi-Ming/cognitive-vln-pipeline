# Unified exploration V2 (shadow rollout)

Baseline: 064ab8e9d5d8b93052db8fa67343517500bbc1dd. The supplied scene17 label and diagnostic JSON are retained under tests/fixtures. The source snapshot SHA-256 is f349e2620463aadaa3c88b929fb88099127d4a337a491627e1fdb39833bb2a77. The raster and full raw RGB-D/Fusion checkpoint were not supplied in this conversation. These annotations are not algorithm output and are not imported by production code.

## Contracts and rollout

- `actionable_frontiers` remains the legacy raw geometry contract. `raw_frontier_candidates`, `observation_goals`, `alternate_viewpoints`, `suppression_audit`, and `dispatch_frontiers` are separate audit products.
- `mapping.exploration_goals.mode=shadow` and `enabled=false` compute both results but preserve legacy dispatch. To evaluate active dispatch use mode=active and enabled=true; use mode=off to stop the additional audit. Prompt projection has a separate switch.
- Active choices are bound to native offered frontier ID, goal ID/revision and selected viewpoint. Ordinary task navigation is retained. Local geometry goals beyond the existing observation detour budget are deferred, not erased.
- Planar visibility is conservative and predicted, not a 3-D sensor observation. The registry does not write occupancy, support, hazard or graph links. Elevation uses native evidence and safety guards.
- Legacy history preserves attempts; schema 2 adds cumulative fused-cell changes and separate native RGB-D return receipts. Native receipt attribution requires measured valid depth endpoints in target cells; ray-only returns and cumulative fusion changes do not prove support, and neither receipt alone marks a goal satisfied.
- Goal disappearance, suspension and absence of schedulable observations do not by themselves establish complete coverage.
- Offline build uses the same goal constructor and history audit. Full frozen map schema remains unchanged; audit output carries new fields.
- Existing exclusive time counters distinguish nested elapsed time from self time. Token ledger records context characters separately from provider usage.

## Incomplete acceptance

No claim of matching the three primary labels is made without running the missing raster fixture. Final camera-to-resolved-geometry attribution and full closed-loop validation, full split/merge migration, depth/height visibility refinement, incrementally invalidated visibility cache, HTML export from the external experiment package, and real closed-loop/global/resume tests remain separate acceptance work. The current tests are synthetic regressions plus the existing CPU suite; use them to protect the legacy path, not to claim measured accuracy or speedup.
