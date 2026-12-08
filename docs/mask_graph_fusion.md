# RGB-D mask graph fusion (offline)

MaskClustering is the only offline SAM instance fusion algorithm; no configuration
selector is required.
No changes to Qwen discovery, SAM 3.1 prompts, the navigation controller, or
the trusted depth-range filtering policy.

## Upstream source references

The source repositories were checked out and inspected at the following
revisions during implementation:

- [MaskClustering, CVPR 2024](https://github.com/PKU-EPIC/MaskClustering/tree/eb2d41c2267cde21966f4340c37b8cf94b05c23c):
  `graph/construction.py` (point-in-mask matrix, process_one_mask,
  under-segment removal), `graph/iterative_clustering.py` (two incidence
  matrix products, observer-count schedule), `graph/node.py` (union
  visibility/containment/point sets), `utils/mask_backprojection.py`
  (3 cm scene-point ball query), `configs/matterport3d.json`.
  Upstream has no license file at that revision; the new sparse module is an
  independent implementation of the documented algorithm, not a vendored copy.

## Implementation and intentional differences

1. Admit each measured SAM landmark observation separately; do not first
   merge by centroid or assign predicted category as identity.
2. Save measured 2.5 cm surface cells in addition to existing 5 cm evidence.
   Build one shared scene-point index from the union of measured mask surfaces.
   Match to scene points using a 3 cm ball query. Archive maps containing
   only 5 cm cells use exact shared cells rather than inventing finer data.
3. Build sparse point/mask incidence and count per-frame containment using the
   upstream 0.3 visibility, 0.8 containment, 0.3 under-segmentation thresholds.
   Ambiguous boundary cells are excluded in that particular frame; split
   evidence must recur in at least two observer frames before a mask is
   removed. Rejected proposal IDs and reasons are logged.
4. Score pairs with shared containing masks divided by common observer
   frames, use threshold 0.9, iterate from high to low observer counts.
   Recompute cluster evidence via set unions; never accept a centroid-only
   match. Explicit discovery conflicts and repeated co-visible disagreement
   veto a merge, including transitive merges. Count each frame only once.
   A single shared observer requires strong direct bilateral surface support.
5. Use the robust measured surface union for position and coarse footprint;
   rank view evidence by surface coverage and novelty. Keep singletons for
   Qwen/GPT verification rather than discard all single-view small objects.
   Unlike the upstream dense segmentation benchmark, we do not split a
   disconnected surface solely via DBSCAN or discard a nested mask solely by
   IoU: a physical object may have disconnected visible surfaces, and an
   independent object may be nested on a larger object.
6. Keep existing Qwen and targeted GPT review. Fusion does not generate or
   certify semantic labels. The original depth cutoff may still fragment
   partial large-object observations and must be studied separately.

## Exact performance acceleration (OnlineAnySeg-inspired)

The offline MaskClustering decision rules and protocol remain unchanged.
This is an independent optimization of the existing implementation, inspired
by OnlineAnySeg (CVPR 2025, https://arxiv.org/abs/2503.01309).

- On the fixed 2.5 cm lattice a 3 cm radius contains exactly the center and
  six face neighbors. A packed-voxel hash lookup replaces the full-scene
  KD-tree for this stage. Existing 5 cm archives still use exact cells.
- Identical visibility/containment signatures share consensus computation.
  Edges are enumerated from shared containing masks, **not** only directly
  overlapping surfaces, so third-view bridges remain eligible.
- Unchanged edges are retained across observer-threshold rounds. Only
  relationships touching merged roots are recalculated; original voxel
  ownership and raw witness IDs are immutable. Union-find paths are compressed.
- Observer thresholds use an exact multiplicity-weighted histogram of the
  same positive co-visibility counts, in bounded sparse blocks. This avoids
  allocating a full dense-overlap matrix while preserving the original
  percentile schedule (including diagonal and both directions).
- The fusion audit adds `phase_seconds` (index, overlap counts, membership,
  observer schedule, graph clustering, surface refinement).
  No SAM prompt, view sampling, resolution, confidence, consensus, veto,
  admission, or Qwen/GPT review thresholds are changed.

CPU regressions compare hash neighborhoods against the metric KD-tree,
observer schedules against the original NumPy percentile calculation, and
incremental graph edges against exhaustive pairwise consensus. The original
mask-graph, surface refinement, and RGB-D instance tests also remain relevant.
End-to-end speed and core-landmark recall must still be assessed on the same
real capture and SAM cache. OnlineAnySeg's published frame rate is not an
end-to-end estimate for this pipeline.

## Replay

Use the original capture and same raw SAM cache in new directories:

```bash
.sim/bin/python -m cognitive_vln.cli replay-objects \
  --map BASE_MAP/map.json --capture CAPTURE --config configs/main.json \
  --sam31-cache-dir EXISTING_SAM_CACHE \
  --output REPLAY_MASK_GRAPH
```

The fusion method is recorded as `maskclustering` in map and audit metadata.
Already frozen MaskClustering instances can be relabeled with
`--frozen-instances`. Frozen instances produced by older algorithms must be
rebuilt from the raw SAM cache; they are not silently treated as MaskClustering.

For archived exported observations only (no SAM/VLM invocation):

```bash
python scripts/benchmark_mask_fusion.py --map EXPORTED_MAP/map.json \
  --output fusion_replay.json
```

The selected archived observations are not all raw proposals, labels are
noisy prior predictions, and no ground truth is supplied. Instance count,
multi-view coverage and mixed prior labels are diagnostics, **not accuracy**.
Inspect `spatial-merge-audit.json` for supporters, observers, vetoes, and
removed under-segmented mask IDs before trusting the map.

## Historical archived comparison (17DRP5sb8fy; before removing other backends)

7,873 measured mask observations taken from 1,711 prior exported entities.
No detector or labeling ran. These observations were replayed from
individual masks with the same evidence.

| Method | Candidates | Multiview | Observations retained |
| --- | ---: | ---: | ---: |
| Legacy | 1518 | 418 | 7873 |
| ConceptGraphs geometry only | 1139 | 366 | 7873 |
| MaskClustering sparse | 478 | 333 | 7368 |

505 masks were filtered as repeatedly undersegmented. The historical label
export contains 1,338 generic labels, so label mixing is not ground truth.
Manual spot-checks of the original RGB/mask contours show consistent sofa,
bed, and table groups; some sofa/headboard fragments and contaminated small
automatic masks remain. The full raw RGB-D capture and new SAM mask cache
are required to assess the finer-grid mode and end-to-end semantic accuracy.
