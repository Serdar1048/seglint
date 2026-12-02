# Check catalog

Every check reports something *suspicious*, never a verdict: datasets may use unusual but
intentional conventions. `score` (0..1) ranks issues in reports. Structural checks describe
file-level facts, so their score is always 1.0.

Accuracy numbers for the S checks below come from `tests/test_structural.py` on the synthetic set
built by `tests/fixtures/make_dataset.py` (seed 0): 62 clean samples and 24 injected ones, 86 in
total. Per check: recall 100% and 0 false alarms (no S issue on clean samples, no other check id
on injected ones). The T and G checks (phase 2) are documented in the second part of this file.
These are results on synthetic data; real datasets can behave differently.

## Structural (S), scope: sample

None of the S checks has a numeric threshold; all are exact comparisons, so nothing was tuned.

### S001 - image without a mask (ERROR)
- Catches: an image file with no mask matched by stem (case-insensitive, any extension,
  optional `mask_suffix` / `_mask` / `_segmentation` / `_gt`).
- Threshold: none.
- False-positive risk: unlabeled negative images that are intentionally left without a mask,
  or a mask naming scheme not covered by the suffix list (set `mask_suffix`).
- Measured: recall 3/3, 0 false alarms.

### S002 - orphan mask (ERROR)
- Catches: a mask file with no matching image.
- Threshold: none.
- False-positive risk: same naming-scheme caveat as S001; images stored outside the scanned
  `images` directory.
- Measured: recall 3/3, 0 false alarms.

### S003 - image/mask size mismatch (ERROR)
- Catches: image and mask pixel sizes differ (image read in raw orientation, no EXIF transpose).
  When the mask equals the image with width and height swapped, the message and
  `data.transposed` say so.
- Threshold: none (exact equality).
- False-positive risk: low. Datasets that deliberately store masks at lower resolution would
  be flagged on every sample.
- Measured: recall 3/3, 0 false alarms.

### S004 - unreadable or corrupt file (ERROR)
- Catches: an image or mask that Pillow cannot decode. Emitted by the pipeline itself
  (`pipeline.run_pass1`), not by `checks/structural.py`; the pipeline then skips the checks that
  need both files for that sample. Not emitted when S004 is excluded via `--select/--ignore`.
- Threshold: none.
- False-positive risk: very low; formats Pillow does not support (e.g. some TIFF variants) are
  reported as unreadable.
- Measured: recall 4/4 (2 images, 2 masks), 0 false alarms.

### S005 - class value outside the declared list (ERROR)
- Catches: mask pixels whose value is neither in `classes` nor `ignore_index`. `data.values`
  lists up to 20 offending values, `data.fraction` the share of pixels.
- Threshold: none; any single pixel counts. Only runs when a class list is configured. Skipped
  for multichannel masks (see S006) and for JPEG masks, where compression noise creates bogus
  values (S008 reports those).
- False-positive risk: an incomplete `classes` list; masks that encode instances rather than
  classes; masks whose ignore label is not `ignore_index`. A lone stray pixel is flagged too.
- Measured: recall 3/3, 0 false alarms.

### S006 - unexpected mask mode (WARNING)
- Catches: masks that are not single-channel or indexed (accepted PIL modes: `P`, `L`, `1`, `I`,
  `I;16*`), e.g. RGB/RGBA or two-channel masks. RGB/RGBA is accepted when a palette is configured.
- Threshold: none.
- False-positive risk: color-coded masks that are intentional but the palette was not passed
  (use `--palette`).
- Measured: recall 2/2, 0 false alarms.

### S007 - EXIF orientation vs. mask size (WARNING)
- Catches: an image with EXIF orientation 5-8 (width and height swap when displayed) whose mask
  has exactly the raw image size, so the mask may be misaligned with the displayed image.
- Threshold: none. Square images are skipped (size never changes). If the mask instead matches
  the swapped size, S003 reports it and S007 stays quiet.
- False-positive risk: pipelines that ignore EXIF consistently for image and mask are
  self-consistent and fine, but would still be flagged. Orientations 2-4 never change size and
  are not flagged.
- Measured: recall 3/3, 0 false alarms; clean controls with orientation 3 and a square
  orientation-6 image were not flagged.

### S008 - lossy mask format (WARNING)
- Catches: mask files whose actual format (from the header, not the extension) is JPEG/MPO,
  since compression alters class ids.
- Threshold: none.
- False-positive risk: very low; a JPEG mask can still be harmless if it was never classified by
  pixel value, but that is rare.
- Measured: recall 3/3, 0 false alarms.

---

# Phase 2: statistical (T) and geometric (G) checks

All numbers in this part were measured; where a threshold was chosen, the measurement it came
from is given next to it. "Synthetic" = `tests/fixtures/make_stat_geo.py` (smooth blobs, exact
ground truth), "ISIC" = ISIC 2018 Task 1, 2594 image/mask pairs, used as the real-data tuning set
(aggregate counts only; how to reproduce: `docs/benchmarks.md`). Everything flagged is
*suspicious*, not wrong; ISIC masks in particular contain many intentional-looking oddities.

## Features and the analysis grid

Pass 1 loads image and mask once and builds a `SampleRecord`: true-size class pixel counts plus,
per non-background class, 8-connected components with area, bbox, perimeter and holes.

- **Perimeter** is `cv2.arcLength(contour, closed=True)` of the component's outer contour
  (`CHAIN_APPROX_NONE`; contour points are boundary pixel centres, so a filled w x h rectangle has
  perimeter `2*((w-1)+(h-1))`; unit-tested in `tests/test_geometric.py`). G005 uses exactly this.
- **Holes** are 4-connected non-class regions that do not touch the image border (exact pixel
  area each).
- **Analysis grid.** When the longer mask side exceeds `analysis_max_side` (default 1024) the
  mask is downscaled with nearest-neighbour before component analysis; class pixel counts and the
  structural checks (S003 etc.) stay at true size. Every area limit is a fraction of the grid
  area, so it does not depend on the scale; the absolute floor of 4 px in G002 is in grid pixels.
  Consequence: components smaller than the downscale stride can vanish, and nearest-neighbour
  sampling can also split a connected mask into fragments (an artifact); G002/G003 therefore
  confirm their candidates at true resolution (see "Pre-tour revision" below, which supersedes
  the ISIC numbers of G002/G003 in this part that were measured on the grid only).
  `--analysis-max-side 0` disables it. Perimeter ratios are resolution dependent, so G005
  compares masks on comparable grids.
- Dataset-scope checks (T002-T004, G005) run in pass 2 over the records only.
- Multichannel masks without a palette (S006) produce records marked `valid_labels=False`; T/G
  checks skip them.

**Measured effect of the downscaling on ISIC** (200 random samples, seed 0; images up to
~4500x6700): full pass 1 with 8 workers 18.5 s without vs 11.4 s with it (1.6x); feature
extraction alone, 1 process, masks preloaded: 38.2 s vs 15.7 s (2.4x). The rest of pass 1 is
image decoding and hashing the file, which this does not touch. Cost: with 2x2 px specks injected
at true resolution, G002 recall is 80/100 with downscaling and 100/100 without (specks smaller
than the stride can be dropped; specks defined relative to the image area are all found, 100/100).

## Statistical (T)

### T001 - empty mask (WARNING, scope: sample)
- Catches: a mask with no pixels of any class other than background / `ignore_index`.
  `allow_empty_masks = true` turns it off; `background_index` (default 0, -1 = none) says which
  class is background.
- Threshold: none.
- False-positive risk: datasets that deliberately contain negative samples (healthy tissue, empty
  scenes). Use `allow_empty_masks`.
- Measured: synthetic recall 50/50, 0/1200 clean false alarms (10 seeds); ISIC 0 flagged;
  injection (mask emptied) 100/100.

### T002 - missing or very rare class per split (WARNING, scope: dataset)
- Catches: (a) a class present in other splits but with zero pixels in this split; (b) a class
  whose share of labelled pixels in a split is below `rare_class_pixel_frac`; (c) a class declared
  in `classes` that never appears. Findings are per split/class, with pseudo sample ids
  `split:<name>/class:<id>` (or `dataset/class:<id>`). The per-class pixel distribution is in
  `data` of (b); `seglint stats` prints the full distribution.
- Threshold: `rare_class_pixel_frac = 3e-4`. Measured on synthetic data: the smallest class share
  of any clean (split, class) is 1.6e-3, the injected rare class is 3e-5 to 4e-5 (10 seeds); 3e-4
  is about the geometric mean of the two (7x above the injected, 5x below the smallest clean share). ISIC (binary; lesion share of
  a split about 0.2) has 0 findings for any value from 1e-4 to 1e-2, so it did not constrain the
  value.
- False-positive risk: genuinely rare classes (small objects, rare pathologies) are reported in
  every split where they stay under the limit; a small split can miss a class by chance. Tune per
  class with `thresholds.per_class`.
- Measured: synthetic recall 20/20, 0 false alarms.

### T003 - resolution outliers (INFO, scope: dataset)
- Catches: images whose log-area or log-aspect-ratio is a robust outlier (median +- MAD):
  `|z| > resolution_mad_z` **and** at least `resolution_min_rel_dev` away from the median in
  relative terms. If more than half of the values equal the median (MAD = 0, e.g. all images the
  same size) the scale falls back to the mean absolute deviation, so a few odd images still
  stand out and a 40% minority does not.
- Thresholds: `resolution_mad_z = 5`, `resolution_min_rel_dev = 0.5` (area or aspect ratio at
  least 1.5x / below 1/1.5 of the median). Measured on ISIC (206 distinct sizes, multimodal,
  median area 6 megapixels, up to 30): flagged share by `resolution_min_rel_dev` = 0.1: 37.0%,
  0.25: 3.2%, 0.5: 0.27% (7 images), 1.0: 0.19%; `resolution_mad_z` from 3.5 to 10 changed
  nothing, the relative-deviation floor decides. Synthetic: clean sizes jitter by up to 21% in
  area (max `|log(area/median)|` 0.19), injected outliers are 3.8x or smaller (`|log|` >= 1.33).
  0.5 separates both.
- False-positive risk: datasets that mix resolutions on purpose; with `rel_dev` < 0.25 a
  multi-resolution set is flagged wholesale. INFO severity only.
- Measured: synthetic recall 50/50, 0/1200 clean false alarms; ISIC 0.27% flagged.

### T004 - class distribution drift between splits (INFO, scope: dataset)
- Catches: a split whose class mix differs from `train` (or, without a `train` split, from the
  other splits pooled). A split is reported when a Welch z-test on the per-sample class fractions
  gives `|z| > split_drift_z` for some class **and** the pooled class distributions differ by
  more than `split_drift_min_tv` in total variation. Splits (or references) with fewer than
  `min_split_samples` samples are skipped. Pseudo id `split:<name>`.
- Thresholds from measurement: random 3-way splits of ISIC (no real drift, 300 repetitions per
  size, a split of `m` samples against the rest) give max z of 8.2 (m=10), 4.9 (m=20), 5.5
  (m=30), 4.6 (m=50), 3.9 (m=100), 3.0 (m=648); share of repetitions above z=5: 1.7% (m=10), 0%
  (m=20), 0.3% (m=30), 0% for m>=50. Hence `split_drift_z = 5` and `min_split_samples = 30`.
  Total variation of the same null splits: p99 0.14 (m=30), 0.036 (m=648);
  `split_drift_min_tv = 0.03` is only a practical-significance floor (the injected drift has TV
  about 0.05) and is not derived from the null. Synthetic drifted split: z = 6.6 to 7.1; no
  clean split flagged.
- False-positive risk: splits that are small or stratified differently on purpose; datasets where
  a drift is intended (e.g. test set from another site). INFO severity.
- Measured: synthetic recall 10/10 (10 seeds), 0 false alarms; ISIC has no splits (calibrated on
  random splits as described).

## Geometric (G), scope: sample (G005: dataset, see below)

### G001 - fragmented class (WARNING)
- Catches: more than `max_components_per_class` components (speckles excluded, they are G002)
  of one class. Overridable per class (`thresholds.per_class`).
- Threshold: `max_components_per_class = 10`. Measured: ISIC non-speckle components per mask:
  p99.9 3.4, max 5, so any cap from 5 to 10 flags 0 ISIC masks (cap 3: 0.12%, 2: 0.35%, 1:
  1.5%); synthetic clean masks have at most 2 components per class, injected ones 11-16. The
  range 5..10 is flat on both sets; 10 (the spec default) was kept.
- False-positive risk: datasets of many small instances of a class (cells, crowds). Raise it per
  class.
- Measured: synthetic recall 60/60, 0/1200 clean false alarms; ISIC 0 flagged; injection (12
  disks) 98/98 injectable.

### G002 - speckle noise (WARNING from 3 specks per class, else INFO)
- Catches: components with area <= `max(4, speckle_max_area_frac * grid area)` (grid pixels).
- Threshold: `speckle_max_area_frac = 1e-4` (spec default). Measured ISIC flag rate by value: 0
  (only the 4 px floor) 15.3%, 1e-5 15.7%, 3e-5 16.2%, 1e-4 16.4%, 3e-4 16.5%, 1e-3 16.5%. The
  rate is flat over two orders of magnitude (the specks are tiny), so the value is not
  critical; 1e-4 kept. Synthetic: clean masks have 0 specks, injected ones 3-6 specks of 1-4 px.
- False-positive risk: tiny legitimate objects; if the only component of a class is tiny it is
  still reported. On ISIC about 16% of masks carry stray components, so expect many hits.
- Measured (grid only, SUPERSEDED: see "Pre-tour revision"): synthetic recall 80/80, 0/1200
  clean false alarms; ISIC 16.4% flagged (all downscale artifacts); injection
  (5 specks of 3e-5 of the area) 100/100; 2x2 px specks at true size: 80/100 with the 1024 px
  analysis grid, 100/100 without.

### G003 - small holes (INFO; WARNING from 1000 holes per class)
- Catches: holes inside a class with area <= `small_hole_max_area_frac * grid area`, found via
  the `findContours` (RETR_CCOMP) hierarchy, exact area from the complement's components.
- Threshold: `small_hole_max_area_frac = 5e-4`. Measured ISIC flag rate by value: 1e-5 15.8%,
  1e-4 15.9%, 5e-4 16.0%, 1e-3 16.0%, 5e-3 16.0% (flat). Hole sizes over all 29145 ISIC holes
  (fraction of image): p99 5e-5, p99.9 3.9e-4, max 0.097; 5e-4 sits just above p99.9, so larger
  holes (probably real structure) are not "small". Synthetic: clean 0 holes, injected 1-3 holes
  of 1-4 px.
- False-positive risk: real holes (ring-shaped objects) and boundary pockets of ragged masks
  (synthetic jagged masks trigger it in 69 of 80 cases, ISIC 16%). INFO only.
- Measured: synthetic recall 60/60, 0/1200 clean false alarms; ISIC 16.0%; injection 100/100.

### G004 - mask touches the image border (INFO)
- Catches: a non-speckle component whose bounding box touches the image edge; score = share of the
  outline cut by the edge (revised, see the pre-tour section; was share of foreground).
- Threshold: none (any contact counts), so nothing to tune; the measurement is the ISIC rate.
- False-positive risk: high where objects are routinely cropped (ISIC: 8.8% of masks) or fill the
  frame; it says "possibly cropped", not "wrong".
- Measured: synthetic recall 80/80, 0/1200 clean false alarms (clean blobs sit >= 2 px from the
  border); ISIC 8.8%; injection (disk centred on a border point) 100/100.

### G005 - jagged boundary (WARNING, scope: dataset)
- Catches: components (speckles excluded) whose `perimeter / sqrt(area)` (perimeter from
  `cv2.arcLength`) has a robust z-score (median/MAD, per class, over the whole dataset) above
  `jagged_mad_z`. One finding per sample and class; only the largest component per class is judged (revised,
  see the pre-tour section). Skipped for classes with
  fewer than 20 components. It is dataset scope (not per sample as in the spec table) because
  the reference is the dataset median; it still reads records only.
- Threshold: `jagged_mad_z = 10` (spec default was 3.5). Measured ISIC flagged share by value:
  3.5: 9.6%, 5: 5.3%, 7: 2.7%, 10: 1.0% (25 masks), 15: 0.2%; the ratio distribution there is
  wide and right-skewed (median 4.5, p95 9.6, p99 13.7, max 45), so 3.5 would put every tenth
  mask on the list. Injection recall (per-pixel noise of +-a * short side on the object
  boundary, 100 clean ISIC masks) by `jagged_mad_z`:

  | amplitude a | z=3.5 | z=5 | z=7 | z=10 |
  |---|---|---|---|---|
  | 1% | 100% | 100% | 73% | 16% |
  | 2% | 100% | 100% | 100% | 97% |
  | 4% | 100% | 100% | 100% | 100% |

  So 10 finds clearly ragged masks (2% and up) and misses mild roughening (1%); lower values
  trade a longer list on real data for sensitivity. 10 was chosen to keep the ISIC list around
  1%. Synthetic: clean components have max robust z 5.5, border-cut blobs 3.2; all 80 jagged
  ones are above 10.
- False-positive risk: real objects with intricate outlines (the ratio is shape dependent),
  and mask resolution (perimeter grows with resolution; masks are compared on the 1024 px
  analysis grid only if they exceed it).
- Measured: synthetic recall 80/80, 0/1200 clean false alarms.

## Pre-tour revision (PROVISIONAL, measured on ISIC 2018 Task 1, 2594 masks)

Everything here is a first revision after looking at real data; the tier values are provisional
and not validated on a second dataset. "Flag rate" = share of masks with at least one finding.
Reproduce with `docs/benchmarks.md` (ISIC masks, binary 0/255); counts below are aggregate.

### 1. Downscaling creates G002/G003 findings that do not exist at true resolution
Random 200 masks (`numpy.random.default_rng(0).choice(2594, 200, replace=False)` over the
sorted file list; 143 of them are longer than 1024 px), flags at true resolution vs the old
default grid (`analysis_max_side=1024`, nearest-neighbour):

| check | flagged full res | flagged 1024 | both | only full | only 1024 | Jaccard |
|---|---|---|---|---|---|---|
| G002 | 0 (0%) | 31 (15.5%) | 0 | 0 | 31 | 0.00 |
| G003 | 29 (14.5%) | 31 (15.5%) | 29 | 0 | 2 | 0.94 |

Over all 2594: G002 0 at full res vs 426 at 1024 (every one is an artifact: a connected mask is
cut into fragments by the nearest-neighbour sampling of thin or ragged outlines); G003 321 vs 415
(320 common, 1 only full, 95 only 1024, Jaccard 0.77). Nothing is lost by downscaling in G002;
G003 loses 1 of 321. Alternatives (flagged G002/G003; agreement with full res on the 200):
nearest 1536 px 31/31, nearest 2048 px 30/30 (all 2594: 395/399), area-average then >=0.5
(28/31; 384/388 on all), max-pool (any pixel, 0/31 on 200; G002 0 on all 2594 but G003 428 with
7 missed and 114 extra). No downscaling method or side length removes the artifacts, so
downscaling by itself is not the fix.

**Change (not a new default of `analysis_max_side`; it stays 1024):** when the grid is a
downscale and shows a speckle or a small hole (candidate, 459 of 2594 masks = 17.7%), pass 1
re-extracts that mask's components at true resolution (`SampleRecord.fine_components`) and
G002/G003 use them, with their area limits relative to the true area. G001, G004, G005 keep the
grid (comparable resolution for G005). Result on all 2594: G002 0 = full res (0 differences);
G003 320 vs 321 at full res (1 missed, 0 extra); identical on the 200. Cost (200 masks, 1
process, masks preloaded, `build_record` only): 24.5 s before, 37.6 s now (+53%), 58.5 s at full
resolution everywhere; image decoding and hashing, which dominate a real run, are unchanged.
Caveat: a speck smaller than the stride that the grid dropped is still not found (the earlier
2x2 px injection recall of 80/100 is unchanged).

### 2. Count-based severity tiers (new thresholds)
G002 and G003 report WARNING when a class has at least N specks / small holes, else INFO.
Old behaviour: G002 always WARNING, G003 always INFO.

| threshold | old | new (provisional) |
|---|---|---|
| `speckle_warn_count` (G002) | not existing (always WARNING = N 1) | 3 |
| `small_hole_warn_count` (G003) | not existing (always INFO) | 1000 |

G002 on ISIC at true resolution flags no mask, so the real-data distribution is empty and N=3
is not calibrated on ISIC: it is the smallest injected speck count of the synthetic set (3-6)
and keeps a lone one or two stray pixels at INFO. For information the old grid-only counts
(artifacts): p50 7, p75 21, p90 43, p95 62, p99 116, max 201.

G003 at true resolution, 320 flagged masks, holes per mask: p50 267, p75 1030, p90 1877, p95
2526, p99 3481, max 5376. Histogram (1 / 2 / 3 / 4 / 5 / 6-7 / 8-10 / 11-20 / 21-50 / 51+ holes):
3 / 2 / 1 / 0 / 3 / 3 / 5 / 12 / 20 / 271. Candidate N:

| N | 1 | 5 | 10 | 50 | 100 | 300 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|---|---|---|---|
| WARNING | 320 | 314 | 304 | 273 | 226 | 156 | 132 | 86 | 31 |
| INFO | 0 | 6 | 16 | 47 | 94 | 164 | 188 | 234 | 289 |

N=1000 keeps WARNING at 3.3% of the dataset (86 masks); it is a choice by list length (G005 lists 1.0%), not a proven boundary. Warning: the count at true resolution
depends on the image size (rank correlation with megapixels 0.72; median holes per flagged mask
12 at 0.5-2 Mpx, 98 at 2-8 Mpx, 614 above 8 Mpx; 228 of the 320 flagged masks are above 8 Mpx), so
a fixed N is partly a resolution filter. Both values are per-class overridable.

### 3. G005 vs G002/G003, and the largest-component rule
Before (grid components, all non-speckle components judged): 25 masks flagged (0.96%). All 25
also carried G002 and G003 findings of the grid-only kind (100%, against 16.4% / 16.0% base
rates, but those were artifacts of fragmenting outlines); 16 of 25 (64%) had two or more
non-speckle components (base rate 1.5%). So it largely caught multi-part masks and ragged outlines
that fragment under downscaling. Change: G005 now judges only the largest component per class.
After: 27 flagged (1.04%), 24 in common with the old 25. Overlap now: with G002 0 (G002 flags
nothing at true resolution), with G003 (confirmed) 26 of 27 (96%). G005 is therefore not
independent of G003 (both read a ragged outline), but no longer depends on fragments.
Synthetic (2 seeds): recall 100% (8/8 each) for G005, clean false alarms 0/120 for every G check.

### 4. G004 score
Old: score always 1.0 (share of foreground in touching components, which was 1 for one object).
New: the largest share of a touching component's outline that runs along the image edge
(`border_perimeter / perimeter`; both from `cv2.findContours` points: a segment counts when both
ends lie on the same edge). Known shape: a 50x50 square on one edge 49/196 = 0.25, in a corner
98/196 = 0.5, a mask that fills the frame 1.0 (`tests/test_geometric.py`). ISIC (228 flagged)
scores: min 0.0, p10 0.005, p25 0.02, p50 0.06, p75 0.14, p90 0.27, max 0.81.

## Cross-check summary (synthetic, 10 seeds, 120 clean + 46 injected samples each)

Recall is 100% for every T/G check (acceptance: >= 90%) and none of the 1200 clean samples is
flagged by any check, i.e. a clean-sample false alarm rate of 0.0% (0/1200). The only cross-flag
among injected samples: G003 on the jagged ones (69 of 80), a real property of those outlines.
These counts are for synthetic data with tight clean distributions; the ISIC flag rates are the
realistic picture of how often each check fires. `tests/test_tg_checks.py` asserts recall >= 90%
and clean false alarms <= 1% on two seeds.

## ISIC 2018 Task 1 summary (2594 samples, aggregate)

| check | flagged samples | share |
|---|---|---|
| G002 speckle | 0 (was 426 = 16.4% on the grid only, artifacts) | 0% |
| G003 small holes | 320 (was 415 = 16.0% on the grid only) | 12.3% |
| G004 border | 228 | 8.8% |
| G005 jagged | 27 (was 25 before the largest-component rule) | 1.0% |
| T003 resolution | 7 | 0.27% |
| G001, T001, T002, T004 | 0 | 0% |

Injection recall on 100 samples that no check flagged (modifications in memory, on the analysis
grid except where noted; T001 and G001-G005 only, T002-T004 cannot be injected on masks alone):
T001 100%, G001 100% (98 injectable: masks with room for 12 separated disks), G002 100%, G003
100%, G004 100%, G005 see the table above.

## Parallelism and timing

`--workers N` runs pass 1 in a `ProcessPoolExecutor` (spawn-safe: the worker entry point is a
module-level function and checks are re-resolved by id in the worker, so only built-in checks run
in the pool; custom registered checks fall back to serial). Samples are split into contiguous
chunks and results are consumed in submission order, so output is identical to `--workers 1`
(`tests/test_parallel.py`, also checked on the 10k run below). Pass 2 runs in the main process.

**10,000 synthetic samples** (`scripts/time_synthetic.py`: 9954 clean + 46 injected PNG pairs of
about 96x128 px, generated in a temporary directory outside the repository and deleted
afterwards; `seglint check <dir> --workers N --json ... -q` through the installed console
script, wall time, after one untimed warm-up run that fills the file cache):

| `--workers` | wall time |
|---|---|
| 1 | 46.5 s |
| 8 | 11.4 s |

That is 4.1x faster; the finding lists of both runs are identical (63 findings). Machine: 20
logical CPUs (Intel64 Family 6 Model 154), Windows 11 (10.0.26300), Python 3.13.1. With such
small images the per-sample work is tiny, so process start-up, file I/O and the main-process merge
limit the speed-up; with large images the compute share is bigger. A first attempt gave 370.8 s
vs 10.3 s, but other work was running on the machine and the code changed between the two runs;
that run was discarded and the table is from the repeat. Real-data reference: ISIC, 2594 pairs,
8 workers, all checks, 162.5 s (large JPEGs dominate: decoding and hashing the files).

# Phase 3: leakage and duplicates (L), COCO input

Same conventions as above: everything is *suspicious*, never a verdict; "flag rate" is the share
of samples with at least one finding; numbers were measured (ISIC = ISIC 2018 Task 1, 2594 images,
aggregate counts only, see `docs/benchmarks.md`; "synthetic" = `tests/fixtures/make_leakage.py`).

## Hashes and the banded index

- `seglint/hashing.py` (no third-party hashing library). Both hashes come from one 64x64
  area-averaged grayscale copy of the decoded image. **pHash**: 32x32 version, `cv2.dct`, the 8x8
  low-frequency block against its median (64 bits; the median split makes pHash distances
  *even* numbers). **dHash**: 9x8 version, each cell darker than its right neighbour.
- The record keeps both (`SampleRecord.phash/dhash`, filled in pass 1 from the image that was
  decoded anyway).
- **Index** (`find_near_pairs`): the 64-bit hash is split into k+1 bands; two hashes within
  Hamming distance k agree exactly on at least one band (pigeonhole), so only hashes sharing a
  band value are compared in full; identical hashes are collapsed first. Test
  (`tests/test_hashing.py`): on random hashes with planted pairs at distance 0..k+3 and exact
  duplicates, 6 seeds x k in {0, 1, 4, 8, 16}: the pair set equals the brute-force set in all 30
  cases. Limitation: a bucket shared by very many hashes (e.g. thousands of identical blank
  images) still produces all its pairs.
- **Cost** (ISIC, first 40 files, 1 process, ~0.8 Mpx): hashing from the decoded array 7.5 ms
  with a first version (separate gray conversion and resize per hash), 3.2 ms with the shared
  64x64 reduction (decode itself 10.7 ms). Decoding a JPEG with `draft` mode would cost 2.4 ms but
  the pipeline needs the full decode for the structural checks anyway, and the hash then differs
  from the full-decode hash by up to 4 bits, so it was not used. Whole pass 1 (S+T+G checks, 150
  random ISIC samples, 1 process, file cache warm): 75.5 s / 74.6 s without hashing, 83.9 s /
  83.3 s with it (two runs each), about +11% (59 ms per sample on images up to several Mpx).

## L001 - byte-identical image (ERROR across splits, WARNING in the same split)
- Catches: samples whose image files have the same sha256. Every member of a group is reported
  (severity ERROR if another member is in a different split). No threshold.
- False-positive risk: a dataset that deliberately repeats an image (augmentation copies on
  disk); samples without a split are always "same split".
- Measured: synthetic recall 100% (copies and originals) on 3 seeds, 0/150 clean false alarms
  per seed; ISIC: 0 duplicate groups.

## L002 / L003 - near duplicates in the same split (WARNING) / across splits (ERROR)
- Catches: pairs with pHash Hamming <= `near_dup_hamming` **and** dHash Hamming <=
  `near_dup_dhash_hamming`, not byte-identical (those are L001). A pair is "across" when both
  samples have a split and the splits differ. One finding per sample; `data.partners` lists the
  closest partners with both distances; score = 1 - pHash distance / (limit + 1).
- Thresholds (provisional):

  | threshold | old | new |
  |---|---|---|
  | `near_dup_hamming` (pHash) | 4 (spec default, pHash only) | 6 |
  | `near_dup_dhash_hamming` | not existing | 8 |

- Measurements behind them.
  1. *Unrelated baseline, ISIC.* Distance from every image to its nearest other image. pHash:
     p0.5 2, p1 2, p5 6, p10 8, p25 10, median 14; images whose nearest neighbour is within d:
     d=0 10, d=2 34, d=4 80, d=6 186, d=8 352, d=10 705. dHash: d=2 52, d=4 197, d=6 494, d=8 921.
     ISIC photos share a similar composition (round field, centred lesion), so pHash alone
     already links many different lesions: pHash <= 4 gives 51 pairs, but their dHash distances
     spread from 0 to 32 (only 24 pairs have dHash <= 6). By eye (subjective, not verified) a
     sample of the pairs with dHash <= 4 were re-photographs or re-processed versions of one
     lesion, and a sample of pairs with pHash <= 4 but dHash >= 16 were different lesions. Hence
     the second hash.
  2. *Lightly modified copies of real images.* 150 random ISIC images (seed 0, downscaled to
     600 px for speed), modified in memory only, recall by pair limits (pHash/dHash):

     | modification | 4 / 6 | 6 / 8 (chosen) |
     |---|---|---|
     | resize 0.75 / 0.5 | 100% / 99% | 100% / 100% |
     | JPEG quality 65 / 30 | 100% / 100% | 100% / 100% |
     | brightness +15 | 99% | 100% |
     | contrast x1.15 | 97% | 100% |
     | noise sigma 3 | 98% | 99% |
     | crop 1% / 2% / 3% / 5% per side | 82% / 43% / 20% / 3% | 95% / 72% / 43% / 11% |
     | horizontal flip | 0% | 0% |

  3. *Synthetic* (`make_leakage_dataset`, 150 clean images per seed, copies of other images
     injected: 10 exact across splits + 5 in the same split, and per modification 6 across + 3
     in the same split; the copy and its original must both be flagged). Over 3 seeds: L001,
     L002, L003 recall 100% each (pooled non-crop copies), clean false alarms 0/150 per seed and
     per check; the T/G synthetic dataset (2 seeds x 120 clean samples) gets no L finding either.
     Distances copy -> original, 10 seeds: resize, JPEG, brightness, noise <= 4 (pHash) and <= 3
     (dHash); the clean nearest-neighbour pHash distance is at least 14.
  4. *Why 6/8 and not larger.* Pairs on ISIC by limits (pHash/dHash): 2/4 14 pairs, 4/6 24, 6/8
     39 (76 images, 2.9%), 8/10 90, 10/12 214. Going from 4/6 to 6/8 adds 15 pairs and lifts the
     recall for a 1% crop from 82% to 95% on real images; by eye (subjective) about half of a
     random sample of those 15 added pairs looked related, so the extra recall costs precision.
     8/10 more than doubles the list and was not chosen.
- Known weak spot: pHash is not crop-robust. A crop of 1% per side is found in 95% of the real
  ISIC images with 6/8, a 2% crop only in 72%. In the synthetic set (1 px off every side of a
  96x128 image) the recall is 67% (60 of 90 over 10 seeds; 33% with the old 4/6 limits), so crops
  are excluded from the pooled recall above and tracked apart
  (`test_small_crop_is_the_known_weak_spot`). Mirrored or rotated copies are not found at all.
- False-positive risk: datasets of near-identical frames (video, burst, serial sections); there
  an L002 list is expected, not an error. L003 is an ERROR because train/test overlap inflates
  scores, but the pair may be intentional.

### ISIC result (suspicious pairs, aggregate)
ISIC has no splits, so the pair search is split independent. **L001: 0 groups** (no identical
files). **Near-duplicate pairs (6/8): 39 pairs over 76 images (2.9% of all images)**, forming 37
groups (36 pairs and one group of four); pHash distances 0 (5 pairs), 2 (11), 4 (10), 6 (13);
dHash 0-8. Without splits all of them are L002 (76 samples). To exercise L003, random splits
(seed 0, 70/15/15, assigned to the samples only for this experiment) give L002 on 32 samples
(1.2%) and L003 on 45 samples (1.7%). The pair list for manual review (ids and distances) is
written to `bench_out/isic/near_duplicate_pairs.csv`; whether a pair is a real duplicate has to
be decided by looking at it.

## COCO input (`--format coco --coco-json FILE [--images DIR]`)
- `seglint/loaders/coco.py`. Each COCO image becomes a sample whose mask is rasterized from its
  annotations when it is loaded (pass 1), so every S/T/G/L check works unchanged. Sample id =
  `file_name` without extension; no splits; images are looked up under `--images`, else
  `<json dir>/images`, else the json's directory.
- Category ids map to contiguous classes 1..N in ascending id order (0 = background); the names
  become `cfg.classes` unless `--classes` is given. Polygons: `cv2.fillPoly`. RLE: uncompressed
  (`counts` a list) is decoded in seglint; compressed RLE needs `pycocotools`
  (`pip install "seglint[coco]"`, imported only when needed; the core imports without it and the
  CLI exits 2 with that message). Painting order: crowd annotations (`iscrowd=1`) first as
  `ignore_index`, then instances largest area first, so smaller objects stay on top.
- Declared `height`/`width` define the mask size, so a mismatch with the real image is S003;
  images without annotations give an empty mask (T001); bbox-only annotations are skipped.
- Test (`tests/test_coco.py`): one synthetic dataset (32 samples, hand-made integer polygons)
  written as PNG masks and as COCO polygons gives identical records (class pixel counts, sha256,
  pHash/dHash) and the identical list of findings (check, sample, severity, score), which
  includes S003, T001, G001, G002, G004, L001, L002. pycocotools 2.0.11 was installed into the
  development venv to test compressed RLE (the test is skipped without it); the missing-package
  message has its own test (module import blocked).
