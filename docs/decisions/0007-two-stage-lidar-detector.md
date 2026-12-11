# 0007. Two-stage LiDAR detector: flat-pad candidates plus a verifier

- Status: accepted; the Dec 9 update below makes the trained U-Net heatmap the detector, and the two-stage verifiers stay as a baseline
- Date: 2026-12-08 (updated 2026-12-09)
- Deciders: Rishi

## Context
On the validation block, the LiDAR U-Net (1 epoch, bias prior) ranked its top 100 peaks
no better than chance: 11% within 30 m of a DEP well against 6% for random points. The
logistic baseline was the same. Three things showed up when we looked at the data.

- **Labels.** 1,505 drilled DEP wells in Warren share a coordinate with another record,
  up to 60 on one point (lease placeholders), and about 25% have spud date 1800-01-01.
- **Signal.** Averaged over 4,286 val-block DEP wells, the slope channel dips in a disc
  about 5 m across, centred on the well: a levelled pad. Relief shows nothing on average,
  and the dip is centred, so most coordinates are good to a few metres.
- **Scoring.** Val chips overlap, so the old per-chip AP counted the same place many
  times, and it had no chance reference.

Published evidence pointed the same way. Ramachandran et al. 2024 (Nat. Commun. 15,
7036) found well pads with a recall-tuned detector plus a precision-tuned verifier. At
Oil Creek, PA, field crews judged 245 of 278 visited candidate sites (88%), found mainly
from LiDAR with magnetic surveys and old maps as cross-checks, to be well sites, and only
2 of 141 LiDAR sites were within 10 m of a magnetic anomaly (Saint-Vincent et al. 2020,
OSTI 1843183). Boutot et al. 2026 found visible infrastructure at only 30% of documented
wells, with DEP coordinates off by a mean of 12 m and up to 75 m.

## Decision
1. **Stage one: `lidar/pad.py`.** No training. Mean slope in an 8-14 m ring minus mean
   slope in a 4 m disc; local maxima 15 m apart with score >= 0.03.
2. **Stage two: `lidar/verify.py`.** Two verifiers score each candidate and their
   probabilities are averaged. Each is the U-Net's ResNet-34 encoder plus a linear head.
   One sees 64 m around the spot at 1 m (the pad's shape); the other sees 128 m at 2 m
   (the track leading in). It is trained on train-block chips only:
   - positives: candidates within 15 m of a DEP well, and the wells themselves;
   - negatives: candidates and random points more than 40 m from any DEP record;
   - ignored: anything in between, and wells on shared placeholder coordinates.

   Since Dec 9 the chosen set (`verify.CHOSEN`) averages six verifiers: the first-round
   pair above, plus pairs trained with the v2 recipe from the U-Net encoder and from
   ImageNet (see the update below).
3. **Buildings.** A detection within 30 m of a building outline keeps 0.3 of its
   verifier score: flat yards look like pads. On validation this raised top-100 precision
   at 30 m from 50% to 54%. Rotated second looks and a boost for spots near other strong
   spots gave nothing and were dropped.
4. **Scoring.** Detections are merged across overlapping chips, each well location
   counts once, and results are reported at 15, 30 and 50 m, each with chance (the share
   of the area within r of a well). `eval/evaluate.py` does the same on the test block,
   with the U-Net and logistic baseline alongside.
5. **Ranking.** `lidar/scan.py` writes two-stage detections (verifier prob >= 0.7) to
   `peaks.parquet`, so the stacker and ranker use them. The U-Net heatmap and encoder
   vectors stay for the refit and the known-orphan lookup.

## Results (validation block, 96 km² of val chips, 2,123 well locations)
| | P@25 | P@100 | P@500 | AP | recall |
|---|---|---|---|---|---|
| Chance, 30 m | 6% | 6% | 6% | | |
| Logistic baseline, 30 m | 4% | 8% | 5% | 0.050 | 0.87 |
| U-Net, 30 m | 4% | 11% | 11% | 0.057 | 1.00 |
| Pad filter alone, 30 m | 24% | 21% | 12% | 0.051 | 0.87 |
| Pad + 64 m verifier, 30 m | 48% | 44% | 40% | 0.141 | 0.86 |
| Pad + 128 m verifier, 30 m | 60% | 44% | 37% | 0.129 | 0.86 |
| **Pad + both verifiers, 30 m** | **52%** | **54%** | **44%** | **0.151** | 0.86 |
| Pad + both verifiers, 50 m (chance 15%) | 68% | 67% | 56% | 0.242 | 0.96 |
| Pad + both verifiers, 15 m (chance 1.5%) | 40% | 41% | 26% | 0.050 | 0.48 |

These are from the code on this branch, before the building down-weight. Averaging the
two views helps most at 15 m (top-100 precision 25% -> 41%): the detections land closer
to the well. On 256 m chips the 128 m view is shifted inward near chip edges, so its
numbers here are a floor; full tiles in scan and eval give it its whole view. The prototype run behind the
first report (same method, slightly different candidate cut-off) gave 68% / 50% / 39%
and AP 0.152 at 30 m. The gap shows how much a top-100 figure moves between training
runs: about +/-5 points, the sampling error on 100 spots.

In the prototype run, of the top 200 detections, 102 have no DEP well within 30 m. Of those 102, 38% are
30-60 m from a DEP record (coordinate error) and 38% are more than 100 m from any record.
Image grids of both groups look alike: pads at the ends of lease-road spurs. We cannot
yet say how many are undocumented wells; a blind review and field checks are needed.

## Update, Dec 9: full-tile validation, v2 recipe, ensemble
Chip numbers above are optimistic: training-style chips sit around wells, so a hit is
easier (chance 6% at 30 m). Scoring every DEM tile over the val block (375 km², the
code path of `scan.py` and `eval/`) is the honest measure; chance there is 1.4% at 30 m.

The v2 recipe fixes problems found in review: only centred crops (36% of 64 m and 71% of
128 m chip crops were shifted), positives only where a pad sits within 15 m of a clean
well, per-sample augmentation, dropout 0.3, soft negatives at 0.05 with class balance as
a per-sample weight (BCE `pos_weight` would have pulled negatives to ~0.45), and best
epoch by chip-val AP. `tests/test_verify.py` checks the negative target and crop centring.

Full tiles, 30 m (chance 1.4%); 15 m and 50 m in `data/lidar/verifier*_scored.json`:
| Set | AP | P@25 | P@100 | P@200 | P@500 |
|---|---|---|---|---|---|
| First-round pair | 0.067 | 24% | 30% | 34% | 33% |
| v2 (U-Net init) | 0.070 | 32% | 30% | 29% | 31% |
| v2 (ImageNet init) | 0.071 | 36% | 33% | 30% | 30% |
| **All six averaged** | **0.074** | 24% | 28% | 34% | 34% |

No single change beat the first-round pair by the agreed margin (+0.01 AP and P@200).
We keep the six-model average: best AP at 15, 30 and 50 m, and level or better at
P@200/P@500, which is the length of list field teams work through. Differences at P@25
are within sampling noise (±9 points on 25 spots). A "centre" head was tried and
dropped: its layer3 centre cells see the whole 64 px patch as much as the average does.
At 128 m the v2 runs collapsed at the top of the ranking for single epochs (P@100 3%)
before recovering, so keep best-epoch selection.

## Update, Dec 9 (late): the trained U-Net heatmap replaces the two-stage detector
The first U-Net comparison used a 1-epoch CPU model. Trained for 30 epochs on the laptop
GPU (`data/lidar/unet_e30.pt`, best val epoch kept) and scored on the same whole val
tiles (`lidar.unet_val`), it beats every verifier set. "Found" = share of listed wells
with a detection within 30 m when the list is 1x / 2x the number of wells in the area.

| Ranking of detections | AP@30 | Modern wells found | Pre-1980 found |
|---|---|---|---|
| Pad filter + six verifiers (previous choice) | 0.074 | 33% / 38% | 8% / 11% |
| v2 ImageNet verifier alone | 0.071 | 29% / 36% | 8% / 12% |
| **U-Net heatmap peaks** | 0.095 | **43% / 54%** | **11% / 17%** |
| U-Net peaks re-scored by the verifiers | 0.078 | 34% / 41% | 9% / 13% |
| Geometric mean of U-Net and verifiers | 0.103 | 43% / 53% | 10% / 16% |

The blend raises AP but finds no more wells, so we keep the simpler U-Net alone.
`lidar.scan` now writes U-Net peaks (building down-weight, the strongest 20 per km2,
about twice Warren's listed-well density) to `peaks.parquet`. The verifiers stay as the
comparison baseline in `eval/evaluate.py`. Validation AP was still rising at epoch 30,
so longer training and the extra counties are the next tests.

Tried after the switch, on the same whole val tiles (modern found at 30 m, 1x / 2x):
30 more epochs from e30 overfit (41% / 56%, AP@30 0.089). Adding about 21,000 chips from
Venango, McKean and Clarion gave 39% / 51% (AP@30 0.085), and a 10-epoch Warren
fine-tune of that model 39% / 49% (0.088). Both scored *higher* than e30 on the chip
check used for epoch selection (0.063-0.065 vs 0.054), so models are judged on whole
tiles only. `unet_e30` stays the detector.

## Consequences
- Precision at the top of the list is what the product shows users, and it rises about 4x over the U-Net.
  Recall stays capped by wells that have nothing to see at the surface.
- On a laptop RTX 4060 a v2 pair trains in 35-80 minutes. Scoring a candidate costs six
  small forward passes; the val block scores in about 13 minutes.
- The epoch count (3) was chosen with the val block in view, a light selection.
- The U-Net stays as the comparison model and as the source of the refit vectors.
- Next: fuse map-reader symbols as a second, independent source, and run a blind review
  of the top 100 detections against 100 random points to estimate true precision.
