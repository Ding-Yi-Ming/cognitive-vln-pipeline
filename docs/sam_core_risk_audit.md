# SAM 3.1 mandatory navigation-landmark verification

Scope: only fixed-SAM detector entities and the existing core vocabulary.
Region, geometry, threshold/portal and instance identity policies remain separate.

## Manual audit evidence

Two saved maps of scene `17DRP5sb8fy`, 7dd6c66 and a5e1d01. Each random
sample contains 120 entities. The high-layer census is separate (19 and 102
entities respectively); census and random sample may overlap. T/W/U are correct
category, definite wrong category, and visually indeterminate. They are not
combined as independent samples, and they cannot estimate recall or benchmark AP.

Definite category errors (W); random samples and latest high-layer census:

| Exact label | 7dd6c66 random W | a5e1d01 random W | a5e1d01 high-layer W |
|---|---:|---:|---:|
| curtain | 3 | 5 | 6 |
| desk | 4 | 3 | 1 |
| sofa | 0 | 3 | 0 |
| shelf | 2 | 1 | 0 |
| bed | 0 | 2 | 0 |
| cabinet | 1 | 1 | 0 |
| sink | 0 | 1 | 1 |
| bathtub | 1 | 0 | 0 |
| bench | 1 | 0 | 0 |
| fireplace | 1 | 0 | 0 |
| lamp | 1 | 0 | 0 |
| television | 1 | 0 | 0 |
| chair | 0 | 1 | 0 |
| table | 0 | 1 | 0 |
| sculpture | 0 | 0 | 1 |
| mirror | 0 | 0 | 0 |

Mirror is included based on documented duplicate/fragment instances (same
bathroom mirror e00033/e00060). Other repeat-instance examples: sofa,
lamp (multi-bulb chandelier), television. Rare categories with only one
definite error are included conservatively, not claimed to have a statistically
established high false-positive rate.

The latest map had 81 high-layer objects from these 16 exact labels, of which
19 had a valid prior GPT visual confirmation and 62 did not. Screening all
positioned reliable proposals, including those not yet promoted, gave 69
mandatory candidates. After the earlier manual-instance-verdict replay,
53 still required category review; all 53 were rendered from the archived
images and returned valid **mock** verdicts in five batches (including nine
rejections and 22 uncertain). No live GPT accuracy claim.

## Enforcement

- Stable reliable or claimed-confirmed positioned core-risk candidate, with
  spatial ownership support and no valid previous category/instance verdict:
  mandatory visual-mask review. No confidence threshold or ordinary-call cap
  can waive this review.
- Weak candidates and all other detector labels: original review selection
  and budget. They can enter the high layer only under the existing trust and
  approach policy.
- The mandatory queue completes one pass; unreturned/invalid verdicts with
  actual evidence get one retry. It reserves two times ceil(N/batch_size)
  attempts as a worst-case ceiling, not a required expenditure. The normal
  stage retains its existing limits; the mandatory allowance is additional
  and explicitly audited.
- A validated category confirmation or validated instance keep/merge with
  actual evidence references is sufficient; do not double-charge. Missing
  images, uncertain verdicts, rejected detections or unverified instance
  identity cannot create high-level landmarks. Failed review never becomes
  verified by a high detector score.
- The high-layer gate is checked again during graph construction even if
  optional review execution was disabled. Only SAM is affected, not YOLOE.
