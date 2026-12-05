# Check catalog

Docs: [Getting started](usage.md) · [Reading the report](report.md) · [Configuration](configuration.md) · [Commands](cli.md) · [Python API](api.md) · [Checks](checks.md) · [Benchmarks](benchmarks.md) · [Troubleshooting](faq.md) · [Related work](related-work.md) · [README](../README.md)

Every check reports something *suspicious*, never a verdict: datasets may use unusual but
intentional conventions. `score` (0..1) ranks issues in reports. Structural checks describe
file-level facts, so their score is always 1.0.

Accuracy numbers for the S checks below come from `tests/test_structural.py` on the synthetic set
built by `tests/fixtures/make_dataset.py` (seed 0): 62 clean samples and 24 injected ones, 86 in
total. Per check: recall 100% and 0 false alarms (no S issue on clean samples, no other check id
on injected ones). The T and G checks are documented in the second part of this file.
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

# Statistical (T) and geometric (G) checks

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
  confirm their candidates at true resolution (see "First real-data revision" below, which supersedes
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

### T003 - resolution outliers (INFO, scope: dataset) - PROFILE CHECK, off by default
> **Status:** moved to the dataset profile. Image size says nothing about mask quality, so T003
> no longer produces findings or enters the review budget by default. The resolution spread is
> shown as information (report panel "Dataset profile", `seglint stats`). Turn it back on with
> `--include-profile-checks`, `include_profile_checks = true` in seglint.toml, or `--select T003`.
> Reason: on Oxford-IIIT Pet it flagged 784 of 7390 images (10.6%), none of them a mask problem.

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
  range 5..10 is flat on both sets; 10 (the initial default) was kept.
- False-positive risk: datasets of many small instances of a class (cells, crowds). Raise it per
  class.
- Measured: synthetic recall 60/60, 0/1200 clean false alarms; ISIC 0 flagged; injection (12
  disks) 98/98 injectable.

### G002 - speckle noise (WARNING from 3 specks per class; 1-2 specks INFO only when extreme for this dataset)
> **Current behaviour:** 3 or more specks in a class are a WARNING everywhere. 1-2 specks give an
> INFO only when the class's speck count is extreme relative to this dataset (relative tier); see
> "What changed in G001-G005" below. The measurements in this section were taken before that tier.
>
> **Ignore pixels (post-hoc change, found on a second dataset):** a component with a pixel next
> to an ignore pixel (8-neighbourhood) is not counted as a speck: it is a piece that an ignore
> band cut off. Where a void band outlines every object (Pascal VOC), G002 therefore sees only
> specks away from the band. ISIC results are unchanged. See docs/benchmarks.md, "Post-hoc
> change: ignore pixels".

- Catches: components with area <= `max(4, speckle_max_area_frac * grid area)` (grid pixels).
- Threshold: `speckle_max_area_frac = 1e-4` (initial default). Measured ISIC flag rate by value: 0
  (only the 4 px floor) 15.3%, 1e-5 15.7%, 3e-5 16.2%, 1e-4 16.4%, 3e-4 16.5%, 1e-3 16.5%. The
  rate is flat over two orders of magnitude (the specks are tiny), so the value is not
  critical; 1e-4 kept. Synthetic: clean masks have 0 specks, injected ones 3-6 specks of 1-4 px.
- False-positive risk: tiny legitimate objects; if the only component of a class is tiny it is
  still reported. The ~16% ISIC rate measured here was a downscaling artifact (SUPERSEDED): at
  true resolution G002 flags 0 of 2594 ISIC masks (first real-data revision, commit `4194a43`; ISIC
  summary table below) and 0 of 300 on the ISIC development set (commit `fdd3cce`).
- Measured (grid only, SUPERSEDED: see "First real-data revision"; current ISIC value 0 of 2594 at true
  resolution, commit `4194a43`): synthetic recall 80/80, 0/1200 clean false alarms; ISIC 16.4%
  flagged (all downscale artifacts); injection
  (5 specks of 3e-5 of the area) 100/100; 2x2 px specks at true size: 80/100 with the 1024 px
  analysis grid, 100/100 without.

### G003 - small holes (WARNING when the holes cover >= 0.2% of the class area; below it INFO only when extreme for this dataset)
> **Current behaviour:** a small-hole share of at least 0.2% of the class area is a WARNING. Below
> it, a finding (INFO) is raised only when the share is extreme relative to this dataset (relative
> tier); see "What changed in G001-G005" below. The measurements in this section were taken before
> that tier.
>
> **Ignore pixels (post-hoc change, found on a second dataset):** an enclosed region that holds
> at least one ignore pixel is a void region, not a hole, and is not counted (also when part of
> it is background). ISIC results are unchanged. See docs/benchmarks.md, "Post-hoc change: ignore
> pixels".

- Catches: holes inside a class with area <= `small_hole_max_area_frac * grid area`, found via
  the `findContours` (RETR_CCOMP) hierarchy, exact area from the complement's components.
- Threshold: `small_hole_max_area_frac = 5e-4`. Measured ISIC flag rate by value: 1e-5 15.8%,
  1e-4 15.9%, 5e-4 16.0%, 1e-3 16.0%, 5e-3 16.0% (flat). Hole sizes over all 29145 ISIC holes
  (fraction of image): p99 5e-5, p99.9 3.9e-4, max 0.097; 5e-4 sits just above p99.9, so larger
  holes (probably real structure) are not "small". Synthetic: clean 0 holes, injected 1-3 holes
  of 1-4 px.
- False-positive risk: real holes (ring-shaped objects) and boundary pockets of ragged masks
  (synthetic jagged masks trigger it in 69 of 80 cases). On ISIC 12.3% of the masks are flagged
  (320 of 2594 at true resolution, commit `4194a43`; the 16% measured here on the analysis grid
  is SUPERSEDED), 12.0% (36 of 300) on the ISIC development set (commit `fdd3cce`); these are flag
  rates, not false-alarm rates.
- Measured: synthetic recall 60/60, 0/1200 clean false alarms; ISIC 16.0% on the grid only
  (SUPERSEDED; current 12.3%, see above); injection 100/100.

### G004 - mask touches the image border (INFO) - PROFILE CHECK, off by default
> **Status:** moved to the dataset profile. Border contact is a property of how the photos were
> framed, not of mask quality: on Oxford-IIIT Pet G004 flagged 5143 of 7390 masks (69.6%),
> ISIC 2018 Task 1 8.8%, the ISIC development set 6.0%. It no longer produces findings or enters
> the review budget by default. The profile reports "X% of the masks touch the image border" and,
> above 50%, adds "objects may be cropped by the frame; this can be normal for this dataset".
> Turn the finding back on with `--include-profile-checks`, `include_profile_checks = true`, or
> `--select G004` (exact id). Profile checks never enter the `--budget` ranking.

- Catches: a non-speckle component whose bounding box touches the image edge; score = share of the
  outline cut by the edge (revised, see the first real-data revision; was share of foreground).
- Threshold: none (any contact counts), so nothing to tune; the measurement is the ISIC rate.
- False-positive risk: high where objects are routinely cropped (ISIC: 8.8% of masks) or fill the
  frame; it says "possibly cropped", not "wrong".
- Measured: synthetic recall 80/80, 0/1200 clean false alarms (clean blobs sit >= 2 px from the
  border); ISIC 8.8%; injection (disk centred on a border point) 100/100.

### G005 - jagged boundary (WARNING, scope: dataset)
> **Status: EXPERIMENTAL, off by default.** The G005 roughness check scored at chance level in
> the controlled perturbation benchmark with a smooth, hole-free boundary perturbation (AUROC
> 0.49-0.53 in the "rough boundary v2" run, realistic layout, code `8cb46fa`; 0.48-0.52 in the
> final benchmark's "old defaults" run with G005 on, code `ba5a682`; both are AUROCs of the overall
> score with G005 on, see [docs/benchmarks.md](benchmarks.md#rough-boundary-v2-and-the-realistic-mix)),
> so it runs only with `--experimental` or `experimental = true` in seglint.toml.

- Catches: components (speckles excluded) whose `perimeter / sqrt(area)` (perimeter from
  `cv2.arcLength`) has a robust z-score (median/MAD, per class, over the whole dataset) above
  `jagged_mad_z`. One finding per sample and class; only the largest component per class is
  judged (revised, see the first real-data revision). Skipped for classes with fewer than 20 components. It is dataset scope (not per sample as first planned) because
  the reference is the dataset median; it still reads records only.
- Threshold: `jagged_mad_z = 10` (initial default was 3.5). Measured ISIC flagged share by value:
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

## First real-data revision (PROVISIONAL, measured on ISIC 2018 Task 1, 2594 masks)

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
| `small_hole_warn_count` (G003) | not existing (always INFO) | 1000, REPLACED in the second revision (section 5) by `small_hole_warn_area_frac` = 0.002 |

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

(This count table is kept as history: the count depends on the image size, see section 5
for the resolution-independent measure that replaced it.)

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

### 5. G003 tier measure made resolution independent (second revision, PROVISIONAL)
The hole count of section 2 grows with image size (rank correlation with megapixels 0.72), so
`small_hole_warn_count` was partly a resolution filter. Candidates measured on the 320 ISIC masks
G003 flags (true-resolution holes, areas of the holes at or below the small-hole limit, summed per
class); Spearman correlation of the measure with the image size in megapixels, and with the
class area as a fraction of the image (lesion size):

| measure | corr. with Mpx | corr. with lesion size | p50 / p90 / p99 |
|---|---|---|---|
| hole count (old) | +0.72 | +0.62 | 267 / 1877 / 3481 |
| holes per megapixel | +0.29 | +0.63 | 20.7 / 77 / 154 |
| holes per 1000 px of outline | +0.15 | +0.02 | 17.9 / 36.5 / 59 |
| small-hole area / image area | +0.44 | +0.71 | 1.3e-4 / 6.9e-4 / 1.8e-3 |
| **small-hole area / class area** | **+0.03** | **-0.20** | 1.3e-3 / 4.2e-3 / 1.1e-2 |

The last one (what share of the object's area is made of small holes) is the least resolution
dependent and easy to read, so it replaces the count. The flag rate of G003 itself (any small
hole) is unchanged: 320 masks (12.3%) before and after. Tier table (WARNING when the share is at
least T):

| T | 1e-4 | 5e-4 | 1e-3 | 2e-3 | 3e-3 | 5e-3 | 1e-2 |
|---|---|---|---|---|---|---|---|
| WARNING | 316 | 259 | 197 | 95 | 59 | 26 | 7 |
| INFO | 4 | 61 | 123 | 225 | 261 | 294 | 313 |

| threshold | old | new (provisional) |
|---|---|---|
| `small_hole_warn_count` (WARNING from N holes) | 1000 (86 masks WARNING, 3.3%) | removed |
| `small_hole_warn_area_frac` (WARNING from this share of the class area) | not existing | 0.002 (95 masks WARNING, 3.7%) |

T = 0.002 was chosen so that the WARNING list stays about as long as the old one (3.3% -> 3.7%
of the dataset); there is no gap in the distribution that proves the value, so it stays
provisional. Per size band (0.5-2 / 2-8 / above 8 Mpx) WARNING masks at 0.002: 2 of 25, 30 of 67,
63 of 228. Synthetic: G003 recall 6/6 on two seeds, 0/120 clean false alarms per seed (any
severity). `Issue.data` of G003 keeps the raw values (`n_holes`, `hole_area_px`,
`class_area_px`, `hole_area_frac`, `megapixels`, `holes_per_mpx`, `areas`, `limit`), so a later
score can be built from them; the score itself was still `n / (n + 3)` at this point; see section 6.

**G005 is not an independent signal.** Re-measured after this change: 26 of the 27 G005 masks
(96%) also carry a G003 finding, and 20 of 27 (74%) a G003 WARNING, against base rates of 12.3%
and 3.7% (about 3.3 of 27 expected if independent). Both read a ragged outline; treat a G005
finding as a stronger version of the same suspicion, not as a second opinion.

### 6. G003 score on a log scale of the hole share (third revision, PROVISIONAL)
Old score `n / (n + 3)` (n = number of small holes): saturates. On ISIC (320 G003 findings) 156
have a score >= 0.99 and 118 >= 0.995; the report's top 20 all print as 1.00 (exact values differ
only in the 4th decimal), so the ranking told nothing, and it ranked by hole COUNT, which grows
with image size and ragged outlines (top 20 had 2400-5400 holes but a hole share of only 0.1-1.4%
of the class).

New score = `clip(log10(hole_area_frac / 1e-5) / 4, 0, 1)`, i.e. a log scale of the same measure
that already sets the severity tier (small-hole area / class area), mapped from 1e-5 (3x below the
smallest ISIC value 3.3e-5) to 1e-1 (3x above the largest, 3.1e-2). Chosen over a percentile rank
because it is stable between runs and datasets (a rank within the run changes whenever samples are
added) and keeps the score consistent with the tier; the cap values are constants
(`HOLE_SCORE_LO/HI` in `checks/geometric.py`), provisional like the tier.

| ISIC, 320 G003 findings | old | new |
|---|---|---|
| distinct scores (exact / 2 decimals) | 269 / 27 | 320 / 54 |
| findings at the cap (score 1.00) | 118 at >= 0.995 | 0 |
| top 20: distinct values (exact / 2 decimals) | 20 / 1 | 20 / 9 (0.69 - 0.88) |
| score p10 / p50 / p90 | n/a (saturated) | 0.39 / 0.53 / 0.66 |
| Spearman, old vs new (all 320) | | 0.29 |
| overlap of the old and new top 20 | | 1 of 20 |

The low rank correlation is intended: the old order was a hole count, the new one the hole share.
Reviewer lists (`--review-checks`) are sorted by severity, then score, then id, and by default
show only the top 30 rows (`--review-limit N`, `--review-all` for the whole list).

## Injection recall on ISIC, second measurement (after the G002/G003/G005/L changes)

`scripts/benchmark_real.py --inject --inject-n 200 --seed 0` (fixed seed, in memory, nothing is
written). For every check the "clean" pool is 200 random ISIC samples that this check does not
flag on the real data. Mask injections are made on the 1024 px analysis grid (the 2x2 px speck
test at true size); duplicate injections modify the full-size image (the image hashes are
computed from the modified copy; the originals keep their real record). Duplicates: the copy is
placed in split "test", all real samples in "train", so a hit is an L003 pair of (original, copy);
"tier" = share of those pairs in the near-identical tier; "transform" = share whose recorded
transform is the one expected.

| injection | check | injected | found | recall | notes |
|---|---|---|---|---|---|
| empty mask | T001 | 200 | 200 | 100% | |
| 12 separate disks | G001 | 196 | 196 | 100% | 4 masks without room |
| 5 specks of 3e-5 of the area | G002 | 200 | 200 | 100% | |
| 5 specks of 2x2 px at true size | G002 | 200 | 180 | 90% | 200/200 with the analysis grid off; the 20 misses are specks smaller than the grid stride |
| 3 holes of 1.5e-4 of the area | G003 | 200 | 200 | 100% | |
| disk on a border point | G004 | 200 | 200 | 100% | |
| boundary noise 0.5% of the short side | G005 | 200 | 73 / 27 / 9 | 36.5% / 13.5% / 4.5% | `jagged_mad_z` 5 / 7 / 10 |
| boundary noise 1% | G005 | 200 | 195 / 158 / 50 | 97.5% / 79% / 25% | 5 / 7 / 10 |
| boundary noise 2% | G005 | 200 | 198 / 196 / 191 | 99% / 98% / 95.5% | 5 / 7 / 10 |
| boundary noise 4% | G005 | 200 | 199 / 197 / 196 | 99.5% / 98.5% / 98% | 5 / 7 / 10 |
| mask at half size | S003 | 200 | 200 | 100% | unit-level: the check is called with the image shape and the resized mask |
| duplicate, JPEG q65 | L003 | 200 | 200 | 100% | 199 near-identical; transform 200/200 |
| duplicate, mirrored | L003 | 200 | 200 | 100% | 200 near-identical; transform 200/200 |
| duplicate, rotated 90 | L003 | 200 | 200 | 100% | 200 near-identical; transform 200/200 |
| duplicate, crop 1% per side | L003 | 200 | 192 | 96% | 164 near-identical; transform 192/192 |
| duplicate, crop 2% per side | L003 | 200 | 148 | 74% | 72 near-identical; transform 148/148 |

The default `jagged_mad_z` is 10: it finds 2% and 4% roughening (95.5%, 98%) but only a quarter of
1% and almost nothing of 0.5%. Lower values find more and lengthen the real-data list (see G005).
Crop-robustness stays a limitation: 2% per side is found in 74%, and only 72 of the 148 found copies reach the
near-identical tier; deferred to v0.2.

**Which checks fire on clean samples (no injection).** The pools are clean for their own check by
construction; the share of the same 200 samples that OTHER checks flag on the real data (flag
rates, not false-alarm rates: the findings may be correct): G003 8-16% (it is the most frequent
finding, 12.3% of ISIC overall), G004 7-11.5%, G005 0.5-2.5%, L002 1-3.5% (pairs), L004 1-1.5%,
T003 0.5%; T001, G001, S003 never. Cross-firing of injections (other record-level checks that also
fire on the injected mask): the boundary-noise injection makes isolated pixels, so G002 and G003
fire on all 200 of those masks (and G004 on 14-21%); the specks / holes / disks injections fire
G003 or G002 on 4-18% of the samples, which mirrors the pool rates above.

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
| L001 identical files | 0 groups | 0% |
| L002 near-duplicate pairs (no splits) | 48 pairs over 81 images: 17 near-identical (WARNING), 31 similar (INFO) | 3.1% of images |
| L004 near-identical pairs with different masks | 10 of the 17 (0 WARNING, IoU < 0.5; 10 INFO, IoU 0.5-0.9) | - |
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

# Leakage and duplicates (L), COCO input

Same conventions as above: everything is *suspicious*, never a verdict; "flag rate" is the share
of samples with at least one finding; numbers were measured (ISIC = ISIC 2018 Task 1, 2594 images,
aggregate counts only, see `docs/benchmarks.md`; "synthetic" = `tests/fixtures/make_leakage.py`).

## Hashes and the banded index

- `seglint/hashing.py` (no third-party hashing library). Both hashes come from one 64x64
  area-averaged grayscale copy of the decoded image. **pHash**: 32x32 version, `cv2.dct`, the 8x8
  low-frequency block against its median (64 bits; the median split makes pHash distances
  *even* numbers). **dHash**: 9x8 version, each cell darker than its right neighbour.
- The record keeps both (`SampleRecord.phash/dhash`, filled in pass 1 from the image that was
  decoded anyway), the hashes of the 7 dihedral variants (`hash_variants`) and a 128x128 mask
  thumbnail (`mask_thumb`, for L004).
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

## L002 / L003 - near duplicates in the same split / across splits (INFO, WARNING or ERROR by tier)
- Catches: pairs with pHash Hamming <= `near_dup_hamming` **and** dHash Hamming <=
  `near_dup_dhash_hamming`, not byte-identical (those are L001), also after mirroring or
  rotating one image (dihedral search, below). A pair is "across" when both samples have a split
  and the splits differ.
- **Two tiers** (provisional, see "Near-duplicate tiers" below). A pair inside the tight
  limits is `near_identical`; a pair that only passes the looser limits is `similar`.
  `Issue.data["tier"]` carries the tier. Severity (`checks/leakage.py` `tier_severity`, asserted
  in `tests/test_leakage.py`):

  | | `near_identical` | `similar` |
  |---|---|---|
  | L002, same split (equal splits, or either sample has no split) | WARNING | INFO |
  | L003, across splits (both have a split and the names differ) | ERROR | WARNING |

- **One finding per unordered pair** (not per sample). Primary `sample_id` = the lexicographically
  smaller id (A), `Issue.split` = A's split, B is in the data. `Issue.data` keys (L002, L003 and
  L004 share them): `sample_a`, `sample_b`, `split_a`, `split_b`, `phash_distance`,
  `dhash_distance`, `transform` (name) and `transform_id` (0-7: identity, flipH, flipV, rot90,
  rot180, rot270, transpose, antitranspose) = the transform to apply to image or mask B to align
  it with A (rot90 = `numpy.rot90`), `exact` (always false for L002/L003), `tier` (`near_identical` or `similar`). Score = 1 - pHash
  distance / (limit + 1). L001 stays one finding per sample (`duplicates`, `n_duplicates`).
- Thresholds (provisional):

  | threshold | old | new |
  |---|---|---|
  | `near_dup_hamming` (pHash, unmodified orientation) | 4 (initial default, pHash only) | 6 |
  | `near_dup_dhash_hamming` (same orientation) | not existing | 8 |
  | `near_dup_dihedral_hamming` (mirrored/rotated match) | not existing | 4 |
  | `near_dup_dihedral_dhash_hamming` (mirrored/rotated match) | not existing | 4 |
  | `near_identical_hamming` / `near_identical_dhash_hamming` (tight tier) | not existing | 4 / 4 |
  | `near_identical_dihedral_hamming` / `..._dhash_hamming` (tight tier, mirrored/rotated) | not existing | 2 / 4 |

- Measurements behind the unmodified-orientation limits.
  1. *Unrelated baseline, ISIC.* Distance from every image to its nearest other image. pHash:
     p0.5 2, p1 2, p5 6, p10 8, p25 10, median 14; images whose nearest neighbour is within d:
     d=0 10, d=2 34, d=4 80, d=6 186, d=8 352, d=10 705. dHash: d=2 52, d=4 197, d=6 494, d=8 921.
     ISIC photos share a similar composition (round field, centred lesion), so pHash alone
     already links many different lesions: pHash <= 4 gives 51 pairs, but their dHash distances
     spread from 0 to 32 (only 24 pairs have dHash <= 6). By eye (subjective, not verified) a
     sample of the pairs with dHash <= 4 were re-photographs or re-processed versions of one
     lesion, and a sample of pairs with pHash <= 4 but dHash >= 16 were different lesions. Hence
     the second hash. (Numbers of this item were taken with the first hashing version, two-step
     reduction came later and moves a few distances: 39 pairs became 41 at 6/8.)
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

  3. *Synthetic* (`make_leakage_dataset`, 150 clean images per seed, copies of other images
     injected: 10 exact across splits + 5 in the same split, and per modification 6 across + 3
     in the same split; the copy and its original must both be flagged). Over 3 seeds in the
     test, 10 seeds measured: resize, JPEG, brightness, noise, flip, rot90, rot180 and
     mirrored+rotated (transpose) copies are all found: 100% each (90/90 per kind over 10
     seeds); L001/L002/L003 recall 100% on 3 seeds; **clean false alarms 0/1500 over 10 seeds**
     (every L check; 0/150 per seed in the test); the T/G synthetic dataset (2 seeds x 120 clean
     samples) gets no L finding either. Distances copy -> original: resize, JPEG, brightness,
     noise <= 4 (pHash) and <= 3 (dHash); the clean nearest-neighbour pHash distance is >= 14.
  4. *Why 6/8 and not larger.* ISIC pairs by limits (pHash/dHash): 2/4 14 pairs, 4/6 24, 6/8 39,
     8/10 90, 10/12 214 (first hashing version). 4/6 -> 6/8 adds 15 pairs and lifts the recall
     for a 1% crop from 82% to 95% on real images; by eye (subjective) about half of a random
     sample of those 15 looked related, so the extra recall costs precision. 8/10 more than
     doubles the list.

### Dihedral search (mirrored and rotated copies)
- How: the banded index is built from the original pHashes only. Every record also carries the
  (pHash, dHash) of the 7 non-identity symmetries of the square (`flipH, flipV, rot90, rot180,
  rot270, transpose, antitranspose`), computed from the same 64x64 reduction (area averaging
  commutes with these symmetries; unit-tested to equal the hashes of the transformed image).
  Each sample is queried with its 8 variant hashes; the pHash + dHash confirmation is done per
  transform; the best match per unordered pair (smallest summed distance, identity preferred on
  ties) is reported and its transform recorded. The index returns exactly the brute-force pairs
  also for the variant queries (`tests/test_hashing.py`, 4 seeds x k in {0, 4, 6, 12}).
- Cost, measured on the 64x64 reductions (decoding excluded): hashing 0.036 ms/image (identity
  only) -> 0.301 ms/image with the 7 variants; query: ISIC 2594 images 0.03 s -> 0.24 s; 10,000
  synthetic unrelated images 0.46 s -> 2.23 s (0.22 ms/image). A full ISIC run (all checks,
  16 workers) took 128 s; the added hashing is negligible next to decoding.
- Recall on real images: 150 ISIC images, JPEG quality 65, then each of the 7 transforms: pHash
  distance max 4 (p95 2), dHash max 5 (p95 2), the same for all transforms; recall 99% at 4/4,
  100% at 4/6.
- **Why the dihedral limits are tighter (4/4, was: no such search).** With 7 more chances for
  a coincidence, the unmodified limits 6/8 give 129 pairs on ISIC instead of 41 (88 extra,
  mirrored or rotated matches); none of a by-eye sample of 12 of the extra pairs looked like a
  mirrored or rotated copy (subjective; a small dark blob in the centre of a light field looks alike under every symmetry).
  By limits (non-identity matches only): 2/4 1 pair, 4/4 7, 4/5 13, 4/6 17, 6/8 90. 4/4 keeps
  99% recall on transformed copies. **ISIC pairs before -> after: 41 -> 48** (81 images, 3.1%;
  7 non-identity matches), still unreviewed; with the 6/8 limits it would have been 129.
- Known limitation, deferred to v0.2: copies cropped by 2% per side or more are mostly missed
  (see below), and so is anything beyond the 8 symmetries (small rotations, shear, perspective).

- Crop: pHash is not crop-robust. A crop of 1% per side is found in 95% of the real ISIC images
  with 6/8, a 2% crop in 72%, 3% in 43%, 5% in 11%. In the synthetic set (3-4 px off every side
  of a 96x128 image, i.e. 3% per side; an earlier version of this text said 1 px, that was wrong)
  the recall is 67% (60 of 90 over 10 seeds; 33% with the old 4/6 limits). Crops are therefore
  excluded from the pooled recall and tracked apart (`test_small_crop_is_the_known_weak_spot`).
- False-positive risk: datasets of near-identical frames (video, burst, serial sections); there
  an L002 list is expected, not an error. L003 is an ERROR because train/test overlap inflates
  scores, but the pair may be intentional.

### Near-duplicate tiers (PROVISIONAL)
The author looked at some of the ISIC pairs by eye (anecdotal, no systematic review) and saw two
kinds: the same photo (re-processed), and "very similar, not the same". The pairs are therefore
split into two tiers by the hash distances; the limits below come from the measurements, not
from those few looks.

**ISIC distances of the 48 pairs** (identity = original orientation, 41 pairs; dihedral =
mirrored/rotated match, 7 pairs; pHash distances are even numbers):

| | pHash min / p25 / median / p75 / p90 / max | pHash histogram | dHash min / p25 / median / p75 / p90 / max | dHash histogram (0..8) |
|---|---|---|---|---|
| identity (41) | 0 / 2 / 4 / 6 / 6 / 6 | 0: 4, 2: 11, 4: 9, 6: 17 | 0 / 2 / 5 / 6 / 8 / 8 | 3, 4, 5, 5, 2, 6, 6, 3, 7 |
| dihedral (7) | 0 / 4 / 4 / 4 / 4 / 4 | 0: 1, 4: 6 | 2 / 3 / 3 / 4 / 4 / 4 | 2: 1, 3: 3, 4: 3 |

**Candidate tight limits** (pHash / dHash). Recall = share of lightly modified copies of 150 real
ISIC images (resize 0.75 and 0.5, JPEG 65 and 30, brightness, contrast, noise; 1050 copies) that
stay inside; ISIC = how many of the 41 identity / 7 dihedral pairs stay inside; coincidence =
mirrored/rotated best matches among unrelated ISIC image pairs (all 3.36 million pairs x 7
transforms), per million comparisons:

| limits | 2/2 | 2/3 | 2/4 | 4/4 | 4/6 | 6/8 (loose) |
|---|---|---|---|---|---|---|
| recall, real copies | 88% | 93% | 97% | 98% | 99% | 100% |
| recall, 1% crop | 35% | 43% | 51% | 75% | 82% | 95% |
| ISIC identity pairs inside (of 41) | 10 | 11 | 12 | 16 | 23 | 41 |
| ISIC dihedral pairs inside (of 7) | 1 | 1 | 1 | 7 | 7 | 7 |
| coincidences, mirrored/rotated (pairs; per million) | 1; 0.04 | 1; 0.04 | 1; 0.04 | 7; 0.30 | 17; 0.72 | 90; 3.8 |

Synthetic copies (5 seeds; resize, JPEG, brightness, noise, flip, rot90, rot180, mirrored+rotated):
100% inside 4/4 for every kind; inside the 2/x limits noise copies reach 98%, all other kinds 100%. In 10,000
synthetic unrelated images there were 0 mirrored/rotated matches at any of these limits.

**Choice (provisional).** Tight tier for the original orientation: pHash <= 4 and dHash <= 4
(98% of modified real copies, 100% synthetic; 16 of the 41 ISIC identity pairs). Tight tier for
a mirrored/rotated match: pHash <= 2 and dHash <= 4 (97% recall; the coincidence rate at 4/4 is
7x that at 2/4, with 7 more chances for a chance match this tier must be stricter; 1 of the 7
ISIC dihedral pairs). The loose limits (6/8 and 4/4) are unchanged and define "similar".
Everything else of the two tiers is a judgement call; there is no gap in the data.

**ISIC result.** 48 pairs: 17 near-identical (16 identity + 1 dihedral), 31 similar (25 + 6);
L002 gives 17 WARNING and 31 INFO. The 5 pairs with the lowest mask IoU (0.30-0.41) all fall in
the similar tier.

### Are the dihedral ISIC matches real copies? (numbers, no verdict)
- 7 pairs; 5 of the 7 involve the same image (ISIC_0010356), two more images appear twice.
  Such a hub is what a generic image (a dark blob centred on a light field) does under any
  symmetry.
- Matched transform maximises the mask IoU in 5 of 7 pairs (71%) and the 64x64 image
  correlation in 6 of 7 (86%); for the 41 identity pairs it is 93% and 100%.
- Image correlation at the matched transform: dihedral pairs 0.74-0.85 (mean 0.81), identity
  pairs median 0.97 (min 0.64). For 20,000 random ISIC pairs the best of the 8 transforms has
  p90 0.62 and p99 0.81, so the dihedral pairs sit at the top 1% of chance, the identity pairs far
  above it.
- Mask IoU at the matched transform: dihedral mean 0.59, median 0.66 (n=7); identity mean 0.75,
  median 0.82 (n=41). The rot180 pair with IoU 0.359 has its best IoU under rot90 (0.362), i.e.
  the masks agree under no transform; by the author's eye it shows two different lesions.
- Reading: most or all dihedral matches in ISIC are probably coincidences of similar-looking
  images; this cannot be proven from hashes. That is why the dihedral limits are tighter.

### ISIC result (suspicious pairs, aggregate)
ISIC has no splits, so the search is split independent. **L001: 0 groups** (no identical
files). **Near-duplicate pairs: 48 pairs over 81 images (3.1% of all images)** with the final
limits (41 in the original orientation at 6/8, 7 mirrored/rotated at 4/4), all L002 because there
is no split. The pair list for manual review (ids, transform, distances, mask IoU) is written to
`bench_out/isic/near_duplicate_pairs_iou.csv`; whether a pair is a real duplicate has to be
decided by looking at it.

## L004 - duplicate pair with different masks (WARNING below IoU 0.5, INFO below 0.9)
- Catches: for every byte-identical pair (L001; each group member against the group's smallest id)
  and every **near-identical-tier** pair (L002/L003; "similar"-tier pairs are not examined, a
  merely similar image has no reason to share a mask), the masks disagree. Both masks are sampled
  with nearest neighbour at the centres of a common 128x128 grid (so different sizes compare;
  kept in the record as a zlib-compressed thumbnail, a few hundred bytes), mask B is aligned with
  A by the pair's transform, and IoU is computed over the foreground: **IoU = sum over foreground
  classes of |A and B| / sum of |A or B|**, foreground = every class except the background and the
  ignore class (for one foreground class, e.g. binary masks, the ordinary IoU; per-class IoUs are
  in `data.class_iou`). Pairs where neither mask has foreground are skipped (T001's job).
  Score = 1 - IoU. Same pair keys as L002/L003 plus `iou`, `class_iou`, `iou_warn`, `iou_info`
  and `iou_threshold` (= `iou_info`, kept for the report).
- Thresholds (provisional):

  | threshold | history | now |
  |---|---|---|
  | `mask_iou_min` (single threshold, WARNING) | 0.8 proposed, then 0.9 | removed |
  | `mask_iou_warn` (IoU below: WARNING) | not existing | 0.5 |
  | `mask_iou_info` (IoU from `mask_iou_warn` to here: INFO; above: nothing) | not existing | 0.9 |

  **Why the single 0.9 was dropped.** It rested on the author's eyeball check of two pairs
  (anecdotal): a pair seen as different had IoU 0.859, a pair seen as the same 0.998; any value
  between them separates two points, which is no evidence about the distribution. The ISIC
  distribution has no gap: over the 48 pairs IoU min 0.30, p25 0.57, median 0.78, p75 0.89, max
  1.00; pairs below 0.5 / 0.6 / 0.7 / 0.8 / 0.9: 7 / 13 / 19 / 25 / 38. A single 0.9 flagged 38
  of 48 pairs as WARNING. The tier split removed most of that: all 7 pairs below 0.5 belong to the
  similar tier (the lowest near-identical IoU is 0.52), i.e. they are probably different lesions,
  and are no longer examined. Tiers: below 0.5 the masks hardly overlap (WARNING); 0.5-0.9 they
  overlap but outlines differ, as annotators do (INFO); the 0.5 and 0.9 are round numbers,
  provisional.
- ISIC result: L004 examines 17 near-identical pairs; 10 findings, **0 WARNING, 10 INFO**
  (IoU min 0.52, median 0.76, max 0.89); 7 pairs have IoU >= 0.9 and give nothing. For the
  31 similar-tier pairs (not examined) the IoU median is 0.73. Thumbnail vs full-resolution IoU
  over 41 identity pairs: mean absolute difference 0.0025, max 0.0099.
- Synthetic analogues (no ISIC image is a fixture): consistent pair (identical, JPEG,
  brightness, noise, flip, rot90, rot180, transpose with the mask transformed alike) IoU 1.000;
  inconsistent pair (same image, another mask) IoU ~0 -> WARNING; the dihedral alignment is
  unit-tested for all 7 transforms. 3 seeds in the test: recall 100% of the inconsistent pairs,
  0/150 clean false alarms. Pairs that legitimately differ in frame or resolution can be reported
  (INFO): a 3%-per-side crop (IoU min 0.73, median 0.83) and a 0.75x resize of a tiny 96x128 mask
  (min 0.85, median 0.92); the tests list them as "allowed", not as expected.
- False-positive risk: a duplicate whose mask is legitimately in another frame (cropped, resized
  with a different crop), annotators who outline the same object differently (ISIC).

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

# Scope change: image-independent mask checks (T005, T006, R001-R004)

seglint judges a mask on its own (absolute) and relative to the rest of the dataset (relative).
Image-mask agreement is out of scope. The leakage checks L001-L004 stay as a secondary
"dataset hygiene" module. Absolute findings are *suspicious*; relative findings are *extreme
relative to this dataset* or *unusual for this dataset*, never "error" or "wrong": a rare but
correct mask is exactly what the R checks list. (The budget classes "absolute" and "uncertain"
are a separate split: absolute there means a definite or near-certain defect; see `--budget` below.)

Numbers in this part: "dev set" = 300 ISIC 2018 Task 1 samples (seed 9001, disjoint from the
benchmark sets), used only to sanity-check these checks; the defaults below were fixed first
(reasons given per check) and the dev flag rates were measured afterwards. They are flag rates,
not false-alarm rates. "Synthetic" = `tests/fixtures/make_relative.py` (140 clean ellipse masks at
two resolutions + 34 injected ones, 2 seeds), asserted in `tests/test_relative.py`.

### M001 - image-mask alignment: OUT OF SCOPE (v0.1)

M001 was the planned (experimental) check that compares a mask with the edges and colours of its
image to find a shifted, dilated, coarsely drawn or wrong mask. It is **not implemented and not
part of v0.1**: seglint is an image-independent mask health check, by design. Those errors are
geometrically clean masks, so no mask-only check can see them; the measurements are in
`docs/benchmarks.md` (blind test, controlled perturbation benchmark). This entry stays so the
decision is visible; it is not a roadmap promise.

## Mask-only features (`SampleRecord.class_features`, pass 1)

Per foreground class (background and `ignore_index` excluded) a `ClassFeatures` record:

| Feature | Definition | Scale independent because |
|---|---|---|
| `area_frac` | class pixels / image pixels | true-size pixel counts, not the analysis grid |
| `cx`, `cy` | centroid of all class pixels, pixel centres, divided by width / height | normalised |
| `n_objects` | 8-connected components above the speckle limit (G002 limit) | speckles are G002's business |
| `solidity` | component pixels / pixels of the rasterised convex hull (<= 1) | ratio |
| `elongation` | sqrt(l1/l2) of the pixel-coordinate covariance (PCA axis ratio, >= 1) | ratio |
| `circularity` | 4 pi A / P^2, P = `cv2.arcLength` outer contour, clipped to 1 | ratio |

- **Shape features use the largest component, not the whole class.** The hull of a fragmented
  class mostly measures the gap between fragments, which G001 already reports; the largest
  component is the "main object". If a class only has speckles, the shape features are `None`.
- **Elongation uses PCA, not the min-area rectangle**: it uses every pixel, changes smoothly with
  the shape and has no rotation jumps. 1/12 (the variance of one pixel) is added to both
  eigenvalues so a 1 px line stays finite. Disc and square give 1.0, an a:b ellipse a/b (tested,
  also rotated).
- **Circularity** is stored for reports and calibration but no check uses it yet. The contour
  runs through pixel centres, so an ideal disc measures about 0.9 and a square 0.8, not 1.0.
- Centroid, solidity, elongation and circularity are measured on the analysis grid (same
  downscaling as the components); they are ratios, so a 9x larger copy of a mask gives the same
  values within ~0.02 (tested). Area fraction is exact at any size.

## Absolute checks (fixed thresholds, not calibrated)

Both are sample scope, use true-size class pixel counts, and are skipped when
`background_index < 0` (dense labelling: every pixel belongs to a class, so "foreground share" says
nothing). T001 (empty mask) is reused as is; T005 only fires for a non-zero share.

### T005 - near-empty mask (WARNING below 0.01% of the image, INFO below 0.1%)
- Measures: share of the image covered by foreground classes (everything but background/ignore).
- Thresholds: `near_empty_info_frac = 0.001`, `near_empty_warn_frac = 0.0001`. Fixed by reasoning,
  not by data: below 0.1% of the image (about 1000 px of a 1 MP image) an object is a speck;
  below 0.01% it is about 10 x 10 px on a 1 MP image, indistinguishable from a click.
- False-positive risk: datasets of tiny objects (stars, cells at low magnification, small
  defects); raise the limits or disable. A speck also triggers G002.
- Measured: synthetic recall 6/6 (both seeds), 0/140 clean flagged. Dev set: 0 of 300.

### T006 - mask covers (almost) the whole image (WARNING from 99%, INFO from 95%)
- Measures: the same foreground share. Typical cause: inverted mask (background labelled as
  foreground), a filled placeholder mask, or a missing background class.
- Thresholds: `full_mask_info_frac = 0.95`, `full_mask_warn_frac = 0.99`. Fixed by reasoning: a
  segmentation target that leaves less than 5% for the rest of the image is rarely a real
  object-in-context; 1% is not a margin an annotator would leave on purpose.
- False-positive risk: close-up datasets where the object really fills the frame, and datasets
  where class 0 is not a background.
- Measured: synthetic recall 4/4, 0/140 clean flagged. Dev set: 0 of 300.

## Relative checks (R001-R004, dataset scope, pass 2)

Method for every measure: the same measure over the dataset, per class, as median and scaled MAD
(1.4826 x MAD). Elongation and object count are log-transformed first (they are right-skewed
and multiplicative). Area fraction is **logit**-transformed since the first post-hoc change, log(p / (1 - p)) with p
clipped to [1e-4, 1 - 1e-4] (`relative.LOGIT_EPS`). Before the first post-hoc change it was log-transformed. Logit
keeps the normal range inside 0-100% and uses the same scale floor as the log measures (0.2). The normal range is `median +- k * scale` in the transformed
space, mapped back to the measure's unit; a finding is a value outside it on the measure's
"extreme" side. Reusable code: `seglint/relative.py` (see "Statistics API" below).

- **k**: one global knob `thresholds.relative_k` (default 3.5, the conventional cut-off of the
  modified z-score; not tuned on ISIC), with per-check overrides `relative_k_area_frac`,
  `relative_k_position`, `relative_k_shape`, `relative_k_object_count`, `relative_k_holes` (G003),
  `relative_k_speckles` (G002) (0 = use `relative_k`).
  Both can also be set per class (`thresholds.per_class`).
- **Severity**: INFO beyond k, WARNING beyond `relative_warn_factor` x k (default 2). Score is
  `|z| / (warn_factor * k)`, so 1.0 marks the WARNING boundary.
- **Per-class statistics**: a class with fewer than `min_class_samples` (30) samples uses the
  statistics of all classes pooled, and the issue says so (`data.stats_source` is `"class"` or
  `"global_fallback"`). If even the pooled sample is smaller than 30, the measure is not judged.
- **Small datasets**: under `min_relative_samples` (50) samples with usable masks the R checks
  are skipped and ONE notice (`R000`, INFO, `sample_id` "dataset") explains why. INFO, not
  WARNING, so that a small dataset does not fail `--fail-on warning` for something it cannot fix.
- **MAD = 0 rule** (more than half the values equal the median, typical for object count): the
  scale falls back to 1.2533 x mean absolute deviation (a few odd values still stand out in an
  otherwise constant set); then it is raised to a floor, `relative_min_scale_log = 0.2` for
  log measures and `relative_min_scale_unit = 0.03` for measures in [0, 1]. The floor is an effect
  size: with k = 3.5 a value within a factor exp(3.5 x 0.2) = 2.0 of the median (log measures) or
  within 0.105 (unit measures) is never extreme however tight the rest of the data is. Without
  it a dataset where 95% of the masks have one object would list every 2-object mask. The rule
  is in `robust_stats()` and never divides by zero (tested for constant data too).
- `Issue.data` of every finding: `measure`, `value`, `median`, `scaled_mad` (raw, may be 0),
  `scale` (effective), `scale_rule` (`mad` | `mean_ad` | `floor`), `normal_range` `[lo, hi]` as
  used (clipped to [0, 1] for fractions/positions, to >= 1 for counts), `k`, `z`, `direction`,
  `stats_source`, `n_stats`, `class`, and `others` (further extreme measures of the same check
  for the same sample and class). One issue per sample, class and check; the message reads like
  "class 1 area fraction 91.0% is extreme relative to this dataset (median 12.0% in this class,
  normal range 3.0%-38.0%) (unusual for this dataset)".

Dev-set flag rates (300 samples, share of samples with at least one finding), by `relative_k`:

| k | R001 | R002 | R003 | R004 |
|---|---|---|---|---|
| 2.5 | 0% | 10.7% | 4.7% | 2.0% |
| 3 | 0% | 5.0% | 3.3% | 2.0% |
| **3.5 (default)** | 0% | 3.0% | 2.0% | 0.3% |
| 5 | 0% | 0.7% | 0.7% | 0.3% |

Dev-set distributions (class 1, median; p1 / p99): area fraction 13.0% (0.7% / 76.8%),
centroid x 0.49 (0.33 / 0.63), centroid y 0.50 (0.37 / 0.65), solidity 0.95 (0.75 / 1.00),
elongation 1.30 (1.02 / 2.30), object count 1 (p99 2). Other checks on the same set: G003 12.0%,
G004 6.0%, G005 0.7% (both measured while they were still on by default; G004 is now a
dataset-profile fact and G005 is experimental, both off by default), G001/G002/T001/T005/T006 0%.

### R001 - area fraction extreme for this dataset (INFO / WARNING)
- Measures: class area / image area, logit scale since the first post-hoc change (log before), both tails. Why it
  matters: an unusually tiny or huge mask for this dataset often means a truncated annotation, a
  wrong class or a wrong crop.
- **First post-hoc change (after the pre-registered final benchmark):** the scale changed from log to
  logit, as measured in the review below. The upper limit of the normal range can no longer pass
  100%, so the high side can fire. A side effect was measured on synthetic data: when about half the masks of a
  dataset (almost) fill the image, the near-full masks spread out on the logit scale and widen the
  normal range. R001 then flags nothing, where the log scale flagged the untouched half. At 75%
  near-full masks R001 still flags the minority (16 of 60; `tests/test_majority.py`).
- False alarms: datasets whose objects legitimately range over orders of magnitude. On the dev
  set (log scale 1.3, area fraction 0.7% to 77%) the normal range at k = 3.5 is wider than
  0.0004%-100%, so R001 flags nothing there at any k from 2.5 to 5. That is the honest answer:
  a dataset this broad has no extreme area in the relative sense; the absolute T005/T006 cover
  the absurd ends. R001 is meant for datasets with a narrow area distribution.
- Measured: synthetic recall 6/6 (3 tiny, 3 huge), 0/140 clean flagged, both seeds.
- **Review that led to the first post-hoc change (log vs logit scale; measured while the scale was still
  log).** The area fraction lives in [0, 1] but was judged on a log scale, whose upper limit exp(median + k*scale) is unbounded: with a
  wide spread it passes 100% and the high side can never fire. Not an arithmetic error, but a scale
  that ignores the upper bound. Logit, log(p / (1 - p)), respects both bounds. Same k = 3.5, same
  scale floor 0.2, per-class statistics:

  | Data | log (before the first post-hoc change): range, low/high flags | logit (since the first post-hoc change): range, low/high flags |
  |---|---|---|
  | ISIC dev, class 1 (n 300; p1 0.7%, median 13.0%, p99 76.8%) | 0.14%-100% (unclipped 1253%), 0/0 | 0.06%-97.4%, 0/0 |
  | Pet, class 1 pet (n 7367; median 27.5%, max 94.7%) | 3.2%-100% (unclipped 236%), 41/0 | 1.8%-88.7%, 11/8 |
  | Pet, class 3 border band (n 7367; median 11.4%) | 3.3%-38.8%, 46/3 | 3.1%-34.0%, 34/6 |

  ISIC: R001 is not discriminative on either scale. Lesion size varies too much (0.7%-88% of the
  image), so no area is extreme relative to this dataset. Pet: logit makes the high side reachable
  (0 → 8 on class 1) but flags fewer masks in total (41 → 19 on class 1). At the time the scale was
  left as it was (log) until a decision was made; the first post-hoc change then switched R001 to logit (commit
  `fca47ec`). The probe script is not part of the repository.

### R002 - centroid position extreme for this dataset (INFO / WARNING)
- Measures: centroid x and y separately (identity scale, both tails); the larger deviation is
  reported. Why it matters: a mask far from where the dataset normally puts its object can be
  a shifted or misplaced mask.
- False alarms: datasets whose composition varies by design (multiple objects, scene images), and
  off-centre but correct objects (it is the position of the whole class, so a class with two
  objects sits between them). On the dev set the 9 findings (centroid 0.24-0.34 or 0.64-0.68)
  are lesions that sit off-centre in the mask; this check does not look at the image, so it
  cannot tell whether the lesion really is there.
- Measured: synthetic recall 6/6, 0/140 clean flagged, both seeds. Dev 3.0%.

### R003 - shape extreme for this dataset (INFO / WARNING)
- Measures: solidity of the largest component (low tail only: convex is never suspicious) and
  elongation (log scale, both tails). Why it matters: a mask that is far more concave or
  stretched than the rest can be a bad polygon, a merged or cut object.
- False alarms: datasets with legitimately varied shapes (vessels, roads, cracks); then the
  spread is broad and the check stays quiet.
- Measured: synthetic recall 6/6 (3 C shapes, 3 thin bars), 0/140 clean flagged. Dev 2.0%
  (all low solidity, 0.67-0.76).

### R004 - object count extreme for this dataset (INFO / WARNING)
- Measures: number of components above the speckle limit, log scale, both tails (in practice the
  high tail: the floor keeps a count of 1 or 2 normal when the median is 1). Companion of G001,
  which has an absolute cap (`max_components_per_class = 10`).
- False alarms: datasets that mix single and multi-instance images.
- Measured: synthetic recall 6/6 (6 objects against a median of 1), 0/140 clean flagged. Dev
  0.3% (one mask with 3 objects).

## What changed in G001-G005

- **G001 (fragments)**: unchanged. It stays an absolute cap by decision (more than `max_components_per_class`
  non-speckle components is always suspicious); the relative companion is R004. Merging them would
  weaken the cap on datasets that are fragmented throughout.
- **G002 (speckles)**: now scope dataset, with an absolute floor and a relative tier.
  - Old: any class with a speck component (area <= `max(4, speckle_max_area_frac * area)`) was a
    finding, INFO for 1-2 specks, WARNING from `speckle_warn_count` (3).
  - New: the WARNING tier is unchanged and independent of the dataset (3 or more specks are
    suspicious everywhere). Below it, a finding (INFO) is raised only when the class's speck count
    is extreme relative to this dataset: measure `speck_count` over all samples that have the class
    (zero included), `log1p` transform, high tail only, median +- k * scaled MAD with the shared
    mechanism (per class, global fallback below `min_class_samples`, MAD = 0 rule and floor of the
    R checks). k = `relative_k_speckles` (0 = `relative_k`). 1-2 specks in a dataset where most
    masks have a couple are therefore nothing; 1-2 specks in an otherwise clean dataset are INFO
    with R-style data (`measure`, `value`, `median`, `scaled_mad`, `normal_range`, `k`,
    `stats_source`, `class`, `tier = "relative"`) and the "extreme relative to this dataset" wording.
  - Datasets under `min_relative_samples` have no statistics: only the WARNING floor remains and
    the R000 notice is emitted.
  - Measured: dev set 0 of 300 flagged before and after (ISIC masks have no specks at true
    resolution). Synthetic recall 8/8 on both seeds (the injected 3-6 specks are above the floor),
    0/120 clean flagged.
- **G003 (small holes)**: same construction.
  - Old: any class with a small hole was a finding, INFO below `small_hole_warn_area_frac` (0.2% of
    the class area), WARNING from it.
  - New: the WARNING floor (share >= 0.2%) is unchanged. Below it a finding (INFO) only when the
    small-hole share (small-hole area / class area) is extreme relative to this dataset: measure
    `hole_share` over all samples that have the class, log transform, high tail only, k =
    `relative_k_holes`. A sample without small holes counts as `HOLE_FLOOR = 1e-6` (zero cannot be
    log-transformed; about 3x below the smallest ISIC hole share). Choice: "has a small hole, value
    within the dataset's normal range" now gives NOTHING (not INFO), because in a dataset where
    pockets are routine (ragged upsampled masks) an INFO on each of them is the list-flooding that
    made G003 the most frequent finding.
  - Measured on the dev set (300 ISIC samples, k = 3.5): old 12.0% flagged (36: 28 INFO + 8
    WARNING); new 12.0% (8 WARNING from the floor + 28 INFO relative). Nothing was filtered: only
    12% of the ISIC masks have a small hole, so the median is the floor value and every hole is
    extreme for this dataset (normal range up to 0.004% of the class area, holes 0.01%-0.18%). The
    relative tier removes findings only in datasets where holes are the norm (tested with
    synthetic records: 70% of masks with 1-3 px holes gives no INFO, a 45 px hole there still
    does). Synthetic recall 6/6 on both seeds, 0/120 clean flagged.
- **G004 (border)**: unchanged (no threshold) in this step; later moved to the dataset profile,
  off as a finding by default (commit `7b1f3e4`, see "Dataset profile").
- **G005 (jagged boundary)**: now experimental, off by default (commit `2e3340f`). Statistic
  and threshold unchanged (per class median/MAD of
  perimeter/sqrt(area), `jagged_mad_z = 10`, minimum 20 components): it already was the relative
  pattern, with the same MAD = 0 fallback as the R checks (`robust_z`). Only `Issue.data` gained
  `measure`, `value`, `median`, `k`, `stats_source` so reports can print it like the R findings.
  It is NOT converted to the shared mechanism, because that would change its behaviour and
  `jagged_mad_z` must not be re-tuned on the perturbation benchmark. **G005 is weak**: it finds
  pixel-level ragged outlines but 0% of smoothly roughened boundaries (docs/benchmarks.md, "Rough
  boundary v2": 0% on the perturbed samples of the realistic mix), because smooth displacement
  barely changes perimeter/sqrt(area) relative to the natural spread of lesion shapes. Treat G005
  as "finds ragged masks", not as a boundary-quality measure; no check covers the smooth case.

## Statistics API (for `seglint calibrate`)

All in `seglint/relative.py`; thresholds stay in `Config.thresholds`.
- `MEASURES: dict[str, MeasureSpec]`: `area_frac`, `centroid_x`, `centroid_y`, `solidity`,
  `elongation`, `object_count`, `hole_share`, `speck_count` (group, ClassFeatures attribute, transform, tail, label).
- `robust_stats(values, transform="identity"|"log"|"log1p"|"logit", min_scale=0.0, source="class") -> RobustStats | None`
  with `n`, `median` (own unit), `scaled_mad` (raw), `scale` (effective), `scale_rule`,
  `transform`, `percentiles {1,5,25,50,75,95,99}` (own unit), `source`.
- `measure_stats(records, cfg, measure) -> {class_id: RobustStats, None: global RobustStats}`
  (classes below `min_class_samples` map to the pooled stats with `source="global_fallback"`;
  `{}` when the pool is too small); `dataset_stats(records, cfg) -> {measure: that dict}`.
- `normal_range(stats, k) -> (lo, hi)`, `deviation(stats, value) -> signed z`,
  `collect_values(records, measure) -> {class_id: [(record, value)]}`, `k_for(cfg, spec, cls)`.

## `seglint calibrate`, sensitivity, budget and config precedence

**`seglint calibrate DATASET -o seglint.toml`** scans the dataset (pass 1 only, no checks) and
writes the statistics of every relative measure (per class with at least `min_class_samples`
samples, plus all classes) with a plain-English comment above each threshold: what it measures,
the normal range in this dataset (real numbers), what raising or lowering it does, when to adjust
it. The absolute checks (T005/T006, G001-G003 floors) are written as "fixed, not calibrated".

**File layout.** Text above the line `# ===== generated by seglint calibrate ...` belongs to the
user (commented template: `[thresholds] relative_k = ...`) and survives a re-run; everything below
is generated and rewritten: `[calibrated]`, `[calibrated.options]` (mask suffix, binary, ignore and
background index), `[calibrated.thresholds]` (`relative_k` and the fixed absolute values) and the
frozen statistics `[calibrated.stats.<measure>.<global|class_N>]`. `calibrate` refuses to overwrite
a file it did not write unless `--force`. The normal ranges in the comments and the `normal_lo/hi`
keys are informational; the effective range is always recomputed from the statistics and k.

**Precedence:** CLI flags > user keys in the file > `[calibrated]` values > built-in defaults.
`seglint check --explain-config` prints every effective value with its source (cli, user config,
calibrated, default) and exits 0 without scanning; the JSON output carries the same under
`config.provenance`.

**Reference mode.** With `[calibrated.stats.*]` present, `check` judges the scanned data against
the FROZEN statistics instead of recomputing them (a new batch against a reference set, however
small the batch). If the reference has fewer than `min_relative_samples` samples, relative checks
are skipped with an R000 notice that says so; a dataset below `min_class_samples` gets no
statistics at all (`calibrate` warns, nothing is frozen). A class missing from the reference, or
with fewer than `min_class_samples` reference samples, uses the all-class reference statistics.
Delete the `[calibrated.stats.*]` tables to go back to judging a dataset against itself.

**`--sensitivity strict|balanced|relaxed`** sets `relative_k` to 2.5 / 3.5 (default) / 5.0 and
clears the per-check `relative_k_*` overrides (one flag moves every relative check); on
`calibrate` it chooses the k written to the file. It has no effect on absolute checks.

**`--budget N`** (revised after the final benchmark): **every sample with an absolute finding + the N
most suspicious uncertain samples.** Absolute findings are never cut by the budget; N only
limits the second list. The output says so, for example "40 samples with absolute findings + the
30 most suspicious uncertain samples", and counts the absolute findings by kind (for
example "12 empty mask (T001), 3 mask fills the image (T006)"). The report shows the same counts
at the top.
- **Absolute checks** (`review.ABSOLUTE_IDS`, since the second post-hoc change; T005/T006 split in the third post-hoc change):
  - S001-S008 and T001 (empty): objective, definite defects that are not open to interpretation.
  - T005 / T006 count only with their WARNING tier: below 0.01% / from 99% of the image. That tier
    is a near-certain defect.
  - Their INFO tier (below 0.1% / from 95%) is uncertain and limited by the budget, like the
    relative checks.
- **Uncertain, limited by the budget** (second post-hoc change): G001 (fragment cap) and the fixed
  WARNING floors of G002 (speckles) and G003 (small holes). Their thresholds are fixed but
  heuristic:
  - G001: more than 10 parts is the initial default cap.
  - G003: the 0.2% hole-share floor was chosen on ISIC, where about 12% of the masks get G003.
  - Severity and exit code are unchanged; only the budget group differs.
  - In the first post-hoc change they counted as absolute: the ISIC budget list grew from 30 to 69 rows and its
    precision fell from 73% to 43%.
- **Not absolute here:** T002 and T004 report per split (pseudo ids), so they are never sample
  rows. L004 is dataset hygiene and is ranked with the rest.
- **JSON:** `budget.absolute_rows` (all), `budget.absolute_by_check`, `budget.n_absolute`,
  `budget.summary`, `budget.rule`; `budget.rows` holds the min(N, remaining) uncertain
  rows; `rank` restarts at 1 in each list.
- **Why:** In the final perturbation benchmark all 30 empty masks got a T001 WARNING, but only 73%
  of them made the 30-row list (63% for image-filling masks). The rarity-first ranking put rarer
  WARNINGs of untouched masks ahead of them.

`--budget` wins over `--sensitivity` (which is then ignored, said in the output and in
`budget.overrides_sensitivity`). Each row has `why` (class, measure, value, median, normal range,
k). The exit code still follows the findings and `--fail-on`, not the budget.

**Budget ranking (revised).** Sort key per sample: `(highest severity, suspicion, ratio)`.
- *Severity first* (ERROR > WARNING > INFO), so structural ERRORs (S001-S008) are always on top.
- *suspicion* (0-1, `budget.rows[].suspicion`): each check's raw score is replaced by its
  **percentile rank in this dataset**: over all scanned samples, with 0 for a sample the check did
  not flag, the share of samples with a lower score, ties counting half. The sample's suspicion is
  the maximum over its checks.
- *ratio* = max over the sample's classes and measures of |z| / k (1.0 = exactly the threshold);
  it orders the rows without a finding, which are `below_threshold` and fill the list up to N.
- Not ranked: dataset-profile checks (G004, T003), the R000 notice and L001-L003 (duplicates are
  dataset hygiene, not mask quality). L004 (duplicate pair whose masks disagree) is ranked.

Why: raw scores are not on one scale. The old key put any absolute finding before any relative
one and then compared raw numbers, so an INFO border contact with score 0.3 sat above a relative
G003 finding with ratio 2.0 (ISIC development set, budget 30: rows 18-25 vs 26-30). A percentile
rank makes every check speak the same language ("how unusual is this score for this check here")
and rewards rarity: the top finding of any check gets the same suspicion (1 - 0.5/N), and a check
that fires on many samples spreads its findings lower. Alternative considered: dividing each score
by the check's threshold (|z|/k for relative checks). It is natural for relative checks but has no
counterpart for rule-based checks (a hole share 3x the floor is not "3x as suspicious" as 3x the
fragment cap), so it would bring back a hand-made exchange rate between checks.

JSON additions: `dataset_normal` (k, k source, sensitivity, budget, reference, per measure and
class: n, median, scaled MAD, normal range, percentiles), `config.provenance`, `budget`; absolute
findings of T005, T006, G001-G003 carry `threshold` (and `warn_threshold`).

# Majority notice (added after the final benchmark)

When one relative check flags more than `thresholds.majority_warn_fraction` (default 0.20, fixed
before measuring) of the samples with usable masks, seglint prints a warning, adds it to the JSON
`warnings` list (`kind`, `check`, `n_flagged`, `n_samples`, `fraction`, `threshold`, `message`)
and shows it at the top of the report. Counted: R001-R004, G005 and the relative tiers of
G002/G003 (as "G003 (relative tier)"); absolute findings are not counted. It is a notice only;
findings and exit code are unchanged. It is not emitted when the relative checks are skipped
(fewer than `min_relative_samples`).
- **Why:** In the paired layout of the final benchmark (50% image-filling masks) the area median
  moved to 99.1% and 192 untouched masks got an R001 WARNING. The relative checks assume that
  defects are a minority.
- **calibrate:** writes `majority_warn_fraction` with a comment.

# Note for masks that hold only 0 and 255

Some masks hold only the values 0 and 255, which usually means binary masks saved as 0/255.
seglint shows a note for them when all of these hold:
- every readable single-channel mask has no class other than 0;
- at least one mask has pixels with the value 255;
- `--binary` is off;
- the user did not set `ignore_index`, a `palette` or a class 255.

The note is: "All sampled masks contain only 0 and 255. 255 is treated as 'ignore' by default; if
255 means foreground, run with --binary." It appears in the terminal (as `note:`), in the JSON
`warnings` list (`kind: binary_hint`, `n_masks`, `n_with_255`, `message`) and in a box at the top
of the report's Overview.

It is information, not a finding: severities, counts and the exit code are unchanged.
- **Why:** Without `--binary`, the 255 pixels count as "ignore", so the masks look empty. On ISIC
  2018 Task 1 without `--binary`, all 2594 masks got T001 (empty mask, WARNING).

# Evidence status per check (final perturbation benchmark, v0.1 defaults)

From the final controlled perturbation benchmark (`docs/benchmarks.md`, "Final perturbation
benchmark: results"; seglint `ba5a682`, ISIC realistic layout: 30 perturbed among 300; Pet: pet
class as a binary mask). "Top check" = the check whose finding ranked a caught perturbed mask
highest. Synthetic accuracy is in the per-check sections above.

| Check | Default | Budget class (after the second post-hoc change) | Evidence status | Basis |
|---|---|---|---|---|
| S001-S008 | on | absolute | synthetic only | not perturbed in this benchmark |
| T001 empty | on | absolute | **measured, strong** | `empty`: 30/30 WARNING on ISIC and on Pet, AUROC 0.97 / 0.99 |
| T005 near-empty | on | absolute for WARNING (< 0.01%, near-certain); INFO (< 0.1%) uncertain | not directly measured | no near-empty perturbation; appears on a few eroded masks |
| T006 full image | on | absolute for WARNING (>= 99%, near-certain); INFO (>= 95%) uncertain | **measured, strong** | `full`: 30/30 WARNING on ISIC and Pet; also the hits of `dilate_heavy_50` |
| G001 fragments | on | uncertain (heuristic cap) | **measured, strong** | top check of specks 10/30 and fragment 15 (with G002) |
| G002 speckles | on | uncertain (heuristic floor) | **measured, strong** | top check of specks and fragments; ISIC originals rarely flagged |
| G003 small holes | on | uncertain (heuristic floor) | **measured, strong** | `holes`: 73% / 87% / 97% WARNING, AUROC 0.91-0.98 |
| G004 border, T003 resolution | off (profile) | not ranked (profile) | measured: no ranking value | old defaults raise the flag rate of shifted/dilated masks (13% -> 30%) but not their AUROC (0.44-0.55) |
| G005 jagged boundary | off (experimental) | uncertain | measured: chance | with G005 on (old-defaults run) smooth `rough_boundary` AUROC 0.48-0.52 (final benchmark, ISIC realistic, `ba5a682`); earlier "rough boundary v2" run 0.49-0.53 (realistic layout, `8cb46fa`) |
| R001 area fraction | on | uncertain | measured: weak on ISIC, partly on Pet | heavy dilation/erosion not caught on ISIC (wide size range); Pet `erode_heavy_25` AUROC 0.81, R001 top check in 8 of 13 |
| R002 position | on | uncertain | **measured, strong for relocation** | `relocate_heavy` 0.89, `relocate_far` 0.96; with R off both fall to 0.50 (ablation) |
| R003 shape | on | uncertain | rarely decisive | top check in at most 3 caught masks per variant |
| R004 object count | on | uncertain | **measured** | top check of `specks_light` (17/30) and `fragment_light` (25/30); INFO only for 4-6 objects |
| L001-L004 | on | L001-L003 not ranked; L004 uncertain | not measured here | turned off in this benchmark (copies of the same image); see the leakage sections |

**Pascal VOC 2012 note (flag rates only, no ground truth; one run; see `docs/benchmarks.md`,
"Second dataset: Pascal VOC 2012").** On the 2913 VOC segmentation masks (multi-class, void 255)
the defaults flagged 46.0% of the samples (ISIC: 21.2%). Per check: S and T001/T002/T004 0; T005 3;
T006 8; G001 4.4%; **G002 31.9%** (specks of median 1 px along thin structures cut by the void band;
far above the pre-registered 3-12%); G003 18.5% (90% of them WARNING); R001 1.0%; R002 3.5%; R003
3.2%; R004 2.7%; L001-L004 0. These rates say nothing about how many of the flags are correct. The
evidence status above is unchanged and stays provisional.

# Known limitations (per check)

Read every finding as *suspicious*. **ISIC rates in this catalog are flag rates** (share of masks
or images a check marks), not false-alarm rates: ISIC contains real annotation problems, so a
flag there may be correct. Numbers below were measured on ISIC (2594 images) or on the synthetic
sets unless stated otherwise.

- **S001/S002**: pairing is by file name (with a mask suffix); a dataset with another naming rule
  shows up as many orphans. **S003**: compares sizes only, not content. **S004**: reports files
  that cannot be decoded, nothing about wrong content. **S005**: needs a declared class list.
  **S006**: only the mode, an RGB mask with a palette is accepted without checking the palette.
  **S007**: only EXIF orientations 5-8 with a matching raw size. **S008**: judged from the file
  format, not from actual compression damage.
- **T001**: intentional negative samples are flagged unless `allow_empty_masks`. **T002**: rare is
  relative to pixel share per split. **T003** (profile check, off by default): dataset-relative, silent when most images share a
  size by design. **T004**: needs enough samples per split; calibrated on random splits only.
- **G001**: ISIC flags 0 masks, so its recall is known from injected data only (98 of 98
  injectable). **G002**: it found nothing on real ISIC masks at true resolution (0 of 2594; the
  earlier 16% was a downscaling artifact), so its recall is measured only on injected data:
  200/200 for 5 specks of 3e-5 of the area, and 180/200 (90%) for 2x2 px specks (80/100 before the
  true-resolution confirmation); a speck smaller than the analysis-grid stride that the grid dropped
  is not found. **G003**: pixel-level pockets of ragged or upsampled masks are common (12.3% of
  ISIC masks), so the INFO level is very frequent; the WARNING tier (share of class area, 0.002)
  is provisional. **G004** (profile check, off by default): any contact with the border counts (8.8% of ISIC
  masks, 69.6% of Oxford-IIIT Pet).
- **T005/T006/R001-R004**: see "Scope change". R001 flags nothing on ISIC (wide area
  distribution); R002 and R003 list off-centre or concave masks that may be correct; T006 fires on
  genuine close-ups; none of them looks at the image.
- **G005** (experimental, off by default): weak on mild roughness and blind to smooth boundary
  deformation (0% in the v2
  perturbation benchmark). Injected boundary noise of 0.5% of the short side is found in
  4.5% of the cases at the default `jagged_mad_z = 10` (13.5% at 7, 36.5% at 5), 1% in 25% (79%
  at 7, 97.5% at 5), 2% in 95.5%, 4% in 98% (200 clean ISIC masks, current code; the older
  100-mask run before the largest-component rule gave 16% / 73% / 97% for 1%). Lower thresholds find more but lengthen
  the real-data list (3.5: 9.6% of ISIC masks, 10: 1.0%). It also overlaps G003 (26 of 27) and is
  not an independent signal.
- **L001**: byte equality only; the same picture re-saved differently is L002's job.
- **L002/L003**: pHash+dHash on a 64x64 reduction. Misses crops of 2% per side or more (ISIC
  images: 1% crop 95%, 2% 72%, 3% 43%, 5% 11%; synthetic 3% crop 67%) and anything beyond the 8
  mirror/rotation symmetries (small rotations, shear, perspective, colour inversions); deferred
  to v0.2. Similar-looking but different images (same composition) can pair up; the second hash
  reduces this but does not remove it. Very large groups of identical hashes (blank images)
  produce all their pairs.
- **L004**: only meaningful for pairs that L001-L003 found; compares masks on a 128x128 grid, so
  thin structures are coarse, and masks of a cropped or differently scaled duplicate can differ
  legitimately (3% crop: IoU min 0.73; 0.75x resize of a tiny mask: min 0.85). The IoU tiers (0.5 /
  0.9) rest on the ISIC distribution (median 0.78), not on labelled pairs, and are provisional.
- **COCO input**: crowd regions become ignore pixels, bbox-only annotations are skipped,
  overlapping instances of different classes keep the smaller object; compressed RLE needs
  pycocotools.

## Dataset profile (G004, T003)

Facts about the dataset that are not mask-quality judgements. They appear in the report panel
"What is normal in this dataset" (sub-heading "Dataset profile"), in the JSON
(`dataset_normal.profile`) and in `seglint stats` (text and `--json`):

- border contact: share of masks with a non-speckle component touching the image edge (the G004
  rule), with a one-line cropping note above 50%;
- resolution: number of distinct image sizes, the five most common, median size, megapixel range,
  number of size outliers (the T003 rule).

The checks themselves are unchanged and still tested for accuracy; they are only off by default.
