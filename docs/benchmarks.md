# Real-data benchmark (ISIC 2018 Task 1)

`scripts/benchmark_real.py` runs seglint on a real dataset and writes
`summary.json` (flag rates, threshold sweeps, injection recall, timings) plus `suspicious.csv`
(a short list of the most suspicious samples per check, for manual review) into `--out`.
It is not part of CI and no test imports it. The dataset is only read, never copied or modified.

## Getting the data

ISIC 2018 Task 1 (lesion boundary segmentation) is distributed through the official ISIC
challenge site. Find the "ISIC 2018" challenge there, open its data section and download the
Task 1 training images and the Task 1 training ground-truth masks. The site asks you to accept its
terms before downloading; read and accept them yourself, this repository does not redistribute
the data and makes no statement about them. Names and file counts below describe what we tested
with (2594 images, 2594 masks) and may change on the site.

Unzip the two archives into two separate directories. The layout the benchmark expects:

```
<ISIC_IMAGES_DIR>/ISIC_0000000.jpg ...             # RGB JPEG photos, up to ~4500x6700 px
<ISIC_MASKS_DIR>/ISIC_0000000_segmentation.png ...  # single-channel PNG, values 0 and 255
```

Masks carry the suffix `_segmentation` and are binary 0/255, hence `--mask-suffix
_segmentation --binary` (255 is normalised to class 1, 0 stays background class 0).

## Command

```
python scripts/benchmark_real.py \
    --images <ISIC_IMAGES_DIR> --masks <ISIC_MASKS_DIR> \
    --mask-suffix _segmentation --binary \
    --workers 8 --out bench_out/isic \
    --sweep --inject --inject-n 100 --time-downscale 200 --seed 0
```

- `--out` is required and must be outside the repository or git-ignored; `bench_out/` is in
  `.gitignore`.
- `--sweep` prints how flag rates change with every threshold (the tuning tables in
  `docs/checks.md` come from it) and calibrates T004 on random splits.
- `--inject` injects known problems in memory into samples that no check flags and measures
  recall per check (T001, G001-G005). Modified masks never touch the disk.
- `--time-downscale N` times the first N samples with and without the mask downscaling used for
  component analysis.
- `--threshold NAME=VALUE` (repeatable) overrides a threshold, e.g. `--threshold jagged_mad_z=8`.

The same flags work for any dataset. A second dataset with other labels needs no code change,
for example trimaps with values 1 (pet), 2 (background), 3 (border/unclassified):

```
python scripts/benchmark_real.py --images <IMAGES_DIR> --masks <TRIMAPS_DIR> \
    --background 2 --ignore-index 3 --workers 8 --out bench_out/trimaps --sweep --inject
```

Use `--root <DATASET_ROOT>` instead of `--images/--masks` for layouts A/B (train/val/test splits),
and `--classes classes.json` to declare the class list as for the CLI.

## What the list of suspicious samples is

`suspicious.csv` holds, per check, the highest-scoring findings (`sample_id, check, severity,
score, reason`). Everything in it is *suspicious*, not a verdict: open the image and the mask and
decide yourself. Real masks often have unusual but intentional properties.

Results are in `docs/checks.md` (aggregate counts only; no claims about specific images).

## Blind test (kör test) on ISIC 2018 Task 1

> **Scope note.** Errors that are only visible by comparing the mask with its image (a shifted or dilated mask, a coarse polygon, a wrong mask; the planned check M001) are **out of scope for v0.1 by design**: seglint judges masks without the image. This section measures how it does on them anyway; the numbers below are unchanged and were taken with an earlier version.

A single human reviewer labelled 60 masks without knowing which ones seglint had flagged.
Nothing (checks, thresholds, tests) was changed before or after the labelling.

**Method** (`scripts/blind_test.py`, outputs kept in the gitignored `bench_out/`):
- Run: seglint 0.0.1, commit `00ef8a1`, default thresholds, `--mask-suffix _segmentation --binary`.
  2594 samples, 640 findings.
- Flagged group (30): one entry per sample, its highest-scoring finding, taken in score order,
  with at most 15 samples per check. G003 hit that cap (60 higher-ranked G003 candidates were
  skipped). Final mix: G003 15, G005 7, T003 7, G004 1. Pair checks (L001-L004) were left out: a
  single image | mask panel cannot show whether two images are duplicates.
- Unflagged group (30): random draw (seed 42) from the 2035 samples that no check mentions at
  all, including as the second sample of a pair.
- The 60 were shuffled (seed 42), renumbered 001-060 and shown as image | mask | overlay with no
  id, check name or score. Allowed labels: OK, SORUNLU (clearly wrong or suspicious mask),
  EMIN_DEGILIM (unsure). The reviewer used no EMIN_DEGILIM label.

> **Old defaults.** These results were measured with seglint's earlier defaults, when G004
> (border contact), T003 (resolution outliers) and G005 (jagged boundary) were on. 15 of the 30
> flagged samples came from those three checks (T003 7, G005 7, G004 1). G004 and T003 are now
> dataset-profile information and G005 is experimental, all off by default, so the flagged group
> would look different with the current defaults. A re-measurement with the new defaults is planned.

**Results** ("problematic" = labelled SORUNLU; 95% intervals are Wilson score intervals):

| Group | Problematic | Rate | 95% interval |
|---|---|---|---|
| Flagged, all checks | 8 / 30 | 27% | 14%-44% |
| Flagged, mask checks only (without T003) | 8 / 23 | 35% | 19%-55% |
| Unflagged | 6 / 30 | 20% | 10%-37% |

| Check (of the flagged sample) | Problematic | Rate | 95% interval |
|---|---|---|---|
| G003 small holes (all WARNING) | 5 / 15 | 33% | 15%-58% |
| G005 jagged boundary | 2 / 7 | 29% | 8%-64% |
| T003 resolution outlier | 0 / 7 | 0% | 0%-35% |
| G004 touches border | 1 / 1 | 100% | 21%-100% |

**Reading the numbers.** The flagged and unflagged rates overlap heavily, so this test gives **no
evidence that seglint's top flags separate problematic ISIC masks from the rest**. T003 does not
judge the mask at all (it reports an unusual image size), so 0/7 there is expected and says
nothing about mask quality. With n = 60 the intervals are wide; the result is not conclusive in
either direction.

**What the misses looked like** (reviewer's labels; the explanation is the author's reading of the
panels, not a measured cause): several masks labelled problematic but not flagged are coarse
polygons that cover much more than the lesion, or a mask placed over the wrong area. Such masks are
geometrically clean (one smooth component, no holes, no specks), so the model-free geometric
checks have nothing to see. Detecting them needs the image content, not the mask shape alone.
Image-mask agreement (the planned check M001) is **out of scope for v0.1 by design**; it is not
implemented (see the scope note at the top of this section and
[M001 in docs/checks.md](checks.md#m001---image-mask-alignment-out-of-scope-v01)).

**What the noisy flags looked like** (again a reading, not a measurement): G003/G005 often fire on
finely detailed outlines; a detailed annotation of an irregular lesion produces small boundary
pockets and a rough outline without being wrong.

**Limits:** one reviewer, one dataset, n = 60 (30 per group), labels judged on downscaled panels,
no inter-rater agreement, and the flagged group is the top of a score ranking (it does not estimate
precision over all 640 findings).

## Controlled perturbation benchmark

> **Scope note.** Errors that are only visible by comparing the mask with its image (a shifted or dilated mask, a coarse polygon, a wrong mask; the planned check M001) are **out of scope for v0.1 by design**: seglint judges masks without the image. This section measures how it does on them anyway; the numbers below are unchanged and were taken with an earlier version.

How well does seglint rank masks that were damaged on purpose, with a known kind and severity?
This is a measurement only: no check, threshold or existing test was changed because of it, and
the perturbation parameters were committed (`8cb46fa`) before the first run.

**Method** (`scripts/perturb_benchmark.py build | run | analyze`; data and raw outputs stay in the
gitignored `bench_out/`):
- 300 ISIC 2018 Task 1 samples, drawn with seed 1234 (4 of them were also in the blind test; that
  is information only). Perturbation seed 5678, bootstrap seed 2468 (1000 resamples).
- seglint commit `8cb46fa` (no uncommitted changes under `src/`), default configuration,
  `--mask-suffix _segmentation --binary --workers 16`.
- Baseline run: the 300 originals alone, all checks.
- One run per (perturbation, level): the 300 originals plus their perturbed copies (images are hard
  links of the same files). Leakage checks (L001-L004) are turned off in these runs: every perturbed
  sample is a byte-identical image copy of an original, so they would fire on every pair, and they
  do not look at the mask. All other checks run with default settings.
- Perturbed masks that end up empty are "invalid" and left out of that row (count in the table).
- Combined suspicion score = the maximum score over the sample's findings (0 if none).
- Detection is measured against the *same original in the same run*, so both sit in the same
  dataset context.
  - Rule (i): some check gives a new finding or a higher severity than on the original.
  - Rule (ii): the combined score is higher than the original's.
  - "New WARNING+" is the stricter variant of rule (i): some check reaches WARNING or ERROR where the
    original stayed below WARNING.
- AUROC compares the 300 originals with the valid perturbed copies by combined score (ties count
  half). Top-30 / Top-60 is the expected share of perturbed samples among the 30 / 60
  highest-scored samples of that mixed run (ties split evenly).

**Perturbations** (L = long side of the mask's bounding box; levels light / medium / heavy):

| Kind | Light | Medium | Heavy | What it does |
|---|---|---|---|---|
| shift | 2% | 5% | 10% | translate by that fraction of L, random direction |
| dilate | 2% | 5% | 10% | grow by that radius (Euclidean distance) |
| erode | 2% | 5% | 10% | shrink by that radius |
| simplify | 20 | 10 | 5 | outer contours reduced to about that many vertices (`cv2.approxPolyDP`) |
| relocate | 25% | 50% | 100% | translate by that fraction of L, cropped at the image border |
| holes | 3 | 10 | 30 | discs removed inside the mask, radius 1-2% of L |
| specks | 3 | 10 | 30 | discs added outside the mask, radius 1-2% of L |
| rough_boundary | 0.5% | 1% | 2% | each contour point jittered by up to that fraction of L, refilled |
| wrong_mask | - | - | - | mask of another of the 300 samples, resized to this image |

> **Old defaults.** These results were measured with seglint's earlier defaults, when G004
> (border contact), T003 (resolution outliers) and G005 (jagged boundary) were on. Most of the
> shift and relocate detections came from G004 (see the last column). G004 is now off by default,
> so with the current defaults these rates should be lower. A re-measurement with the new defaults
> is planned.

**Results (v1):**

> **INVALID TEST: the three `rough_boundary` rows below.** The v1 rough_boundary perturbation
> punched hundreds of holes into the masks, so it measured hole detection (G003), not boundary
> roughness. It was replaced by a hole-free version (v2). The v2 results are in
> [Rough boundary v2 and the realistic mix](#rough-boundary-v2-and-the-realistic-mix). The other rows are unaffected.

| Perturbation | Level | Param | Valid | Rule (i) | Rule (ii) | New WARNING+ | AUROC [95% CI] | Top-30 | Top-60 | Check giving the top score when caught |
|---|---|---|---|---|---|---|---|---|---|---|
| shift | light | 0.02 | 300/300 | 6% | 9% | 1% | 0.51 [0.48, 0.54] | 50% | 51% | G004 25, G003 2, G002 1 |
| shift | medium | 0.05 | 300/300 | 9% | 12% | 1% | 0.53 [0.49, 0.56] | 50% | 52% | G004 35, G002 1 |
| shift | heavy | 0.1 | 300/300 | 13% | 18% | 2% | 0.55 [0.51, 0.58] | 50% | 53% | G004 50, G002 4 |
| dilate | light | 0.02 | 300/300 | 11% | 16% | 0% | 0.49 [0.46, 0.53] | 17% | 33% | G004 45, G003 4 |
| dilate | medium | 0.05 | 300/300 | 14% | 19% | 0% | 0.49 [0.45, 0.52] | 13% | 23% | G004 57, G003 1 |
| dilate | heavy | 0.1 | 300/300 | 20% | 24% | 0% | 0.49 [0.46, 0.53] | 7% | 23% | G004 72 |
| erode | light | 0.02 | 300/300 | 3% | 3% | 1% | 0.45 [0.42, 0.48] | 10% | 27% | G004 5, G002 4 |
| erode | medium | 0.05 | 299/300 | 0% | 0% | 0% | 0.43 [0.40, 0.45] | 0% | 13% | G004 1 |
| erode | heavy | 0.1 | 299/300 | 0% | 0% | 0% | 0.41 [0.39, 0.44] | 0% | 7% | G004 1 |
| simplify | light | 20 | 300/300 | 1% | 5% | 0% | 0.43 [0.41, 0.46] | 0% | 18% | G004 13, G003 1 |
| simplify | medium | 10 | 300/300 | 0% | 2% | 0% | 0.41 [0.39, 0.44] | 0% | 8% | G004 5 |
| simplify | heavy | 5 | 300/300 | 0% | 1% | 0% | 0.39 [0.37, 0.42] | 0% | 5% | G004 2 |
| relocate | light | 0.25 | 300/300 | 26% | 31% | 1% | 0.61 [0.58, 0.65] | 50% | 57% | G004 90, G003 2, G002 2 |
| relocate | medium | 0.5 | 300/300 | 43% | 46% | 1% | 0.68 [0.64, 0.72] | 50% | 67% | G004 132, G003 4, G002 2 |
| relocate | heavy | 1.0 | 272/300 | 64% | 69% | 2% | 0.78 [0.74, 0.82] | 63% | 67% | G004 171, G002 8, G003 8 |
| holes | light | 3 | 300/300 | 89% | 92% | 73% | 0.95 [0.93, 0.97] | 90% | 95% | G003 276 |
| holes | medium | 10 | 300/300 | 94% | 97% | 86% | 0.98 [0.97, 0.99] | 97% | 98% | G003 292 |
| holes | heavy | 30 | 300/300 | 97% | 99% | 95% | 0.99 [0.98, 1.00] | 97% | 98% | G003 297 |
| specks | light | 3 | 300/300 | 41% | 39% | 25% | 0.69 [0.66, 0.73] | 50% | 70% | G002 117 |
| specks | medium | 10 | 300/300 | 91% | 89% | 84% | 0.94 [0.91, 0.96] | 97% | 98% | G002 137, G001 128, G004 1 |
| specks | heavy | 30 | 300/300 | 99% | 99% | 99% | 1.00 [0.99, 1.00] | 99% | 99% | G001 205, G002 91 |
| rough_boundary | light | 0.005 | 300/300 | 97% | 97% | 52% | 0.95 [0.93, 0.96] | 93% | 97% | G003 278, G002 13 |
| rough_boundary | medium | 0.01 | 300/300 | 99% | 99% | 94% | 0.99 [0.98, 1.00] | 100% | 100% | G003 289, G002 8 |
| rough_boundary | heavy | 0.02 | 300/300 | 100% | 100% | 100% | 1.00 [1.00, 1.00] | 100% | 100% | G003 299, G002 1 |
| wrong_mask | - | - | 300/300 | 22% | 22% | 9% | 0.52 [0.49, 0.56] | 80% | 53% | G002 29, G004 20, G003 15, G005 1 |

![Detection rate (rule ii) by perturbation and level](img/perturb_detection.png)

![AUROC with 95% bootstrap intervals by perturbation and level](img/perturb_auroc.png)

**Baseline (no perturbation).** On the 300 originals alone, 57 (19%) get at least one finding:
G003 34, G004 31, G005 4. 10 (3%) get a WARNING or higher. These are flag rates on real ISIC masks,
which have their own defects; they are not false-alarm rates.

**Reading the numbers:**
- **Caught well:**
  - holes: rule (ii) 92-99%, AUROC 0.95-0.99, all by G003.
  - specks from 10 per mask on: rule (ii) 89-99%, by G002 and G001. 3 specks are caught 39%.
- **Rough boundary (artifact):** It also scores 97-100%, but **this is an artifact of the
  perturbation, not a measurement of boundary roughness**. Refilling the jittered contour makes it
  cross itself, which punches hundreds to thousands of small holes into the mask (mean holes on 20
  checked samples: 1 → 491 light, → 2769 heavy). G003 catches those holes. G005, the roughness
  check, flagged none of the 900 rough-boundary copies. This row should be read as "many small
  holes", and the roughness question remains unanswered.
- **Caught partly:** relocate reaches 31% / 46% / 69% (rule ii), almost entirely via G004 (the moved
  mask touches the image border). It is caught for touching the border, not for missing the lesion.
- **Barely or not caught:**
  - shift: 9-18%, mostly G004.
  - dilate: 16-24%, G004.
  - wrong_mask: 22%. Its top-30 share is 80% while its AUROC is 0.52: a minority of wrong masks
    score very high (top check G002 in 29 caught cases, G004 20, G003 15). Unverified guess: the
    nearest-neighbour resize of a donor mask from another image size breaks thin parts into specks.
  - erode: 0-3%.
  - simplify: 1-5%.
- **AUROC below 0.5:** erode, simplify and dilate have AUROC below 0.5, so the perturbed copies score
  *lower* than the originals. Two measured reasons:
  - These operations remove the small holes and ragged edges that G003/G005 report on the
    originals; erode and simplify leave 0 holes on the 20 checked samples, against 1 on average
    before.
  - G005 is relative to the dataset median. With 300 smoothed copies in the run, the median
    roughness drops and up to 54 of the 300 originals get a different G005 score than in the
    baseline run (dilate heavy 54, simplify heavy 43, erode heavy 22). No other check changed the
    originals' scores between runs.

**Consistency with the blind test.** The blind test's missed masks were coarse polygons covering
far more than the lesion and a mask on the wrong area. Here the matching perturbations (simplify,
dilate, relocate without touching the border, wrong_mask) are the ones seglint barely detects. The
two results agree: the checks see local mask defects (holes, specks, fragments, border contact) and
do not see whether the mask covers the right part of the image.

**Limits:**
- Synthetic perturbations are not human annotation errors.
- ISIC's own defects shape the baseline: some originals already score high, which caps what a
  perturbation can add.
- 50% of each mixed run is perturbed, far more than in a real dataset. This shifts
  dataset-relative checks (G005).
- One dataset (ISIC 2018 Task 1).
- The rough_boundary perturbation is confounded by the holes it creates.
- Thresholds were not tuned with this test.

### Rough boundary v2 and the realistic mix

**Why:** The v1 `rough_boundary` perturbation was invalid because it created holes, so it measured G003.
- **New perturbation (v2):** Each outer contour is displaced along its normal by smooth noise.
  The noise is Gaussian-smoothed along the contour (sigma = 0.5% of the contour length) and scaled
  to a peak of 0.5% / 1% / 2% of L.
- **No new holes:** Holes the new outline would create are filled, and the original holes are
  kept, so the hole count never grows. A unit test checks this, and checks that perimeter / sqrt(area)
  grows with the level.
- **Process:** Parameters were committed (`bec89cd`) before the run. seglint source unchanged
  since `8cb46fa`.

**Realistic mix:** The paired layout puts 300 originals next to 300 perturbed copies, so 50% of
the dataset is perturbed. That shifts dataset-relative checks such as G005. The realistic layout
uses the same 300 samples, with a fixed 30 of them (seed 5679) perturbed and the other 270 left
untouched. No sample appears twice.
- **Detection:** Measured against the same sample's score in the baseline run (the 300 originals
  scanned alone).
- **AUROC:** Compares the 30 perturbed samples with the 270 originals.
- **Top-30 share:** The share of perturbed samples among the 30 highest scores. Chance level is 10%.

Paired (300 + 300):

| Perturbation | Level | Param | Valid | Rule (i) | Rule (ii) | New WARNING+ | AUROC [95% CI] | Top-30 | Top-60 | Check giving the top score when caught |
|---|---|---|---|---|---|---|---|---|---|---|
| rough_boundary | light | 0.005 | 300/300 | 11% | 12% | 8% | 0.51 [0.48, 0.54] | 83% | 50% | G002 23, G004 13 |
| rough_boundary | medium | 0.01 | 300/300 | 12% | 12% | 8% | 0.51 [0.48, 0.55] | 73% | 50% | G002 20, G004 17 |
| rough_boundary | heavy | 0.02 | 300/300 | 14% | 15% | 8% | 0.52 [0.49, 0.55] | 73% | 48% | G002 23, G004 22 |

Realistic (30 perturbed among 300):

| Perturbation | Level | Perturbed / originals | Rule (i) | Rule (ii) | AUROC [95% CI] | Top-30 share | G005 on perturbed | G005 on originals |
|---|---|---|---|---|---|---|---|---|
| rough_boundary | light | 30 / 270 | 7% | 13% | 0.49 [0.42, 0.56] | 7% | 0% | 1% |
| rough_boundary | medium | 30 / 270 | 17% | 20% | 0.53 [0.46, 0.60] | 7% | 0% | 1% |
| rough_boundary | heavy | 30 / 270 | 17% | 20% | 0.53 [0.45, 0.61] | 3% | 0% | 1% |

**G005 (jagged boundary) specifically:**

| Layout | G005 on perturbed (light / medium / heavy) | G005 on originals |
|---|---|---|
| paired | 0.7% / 0.3% / 0.3% | 1.3% |
| realistic | 0% / 0% / 0% | 1.1% |

**Reading:**
- **G005 does not detect the v2 boundary roughness at any level, in either layout.** Perturbed masks
  are flagged by G005 no more often than the originals, and AUROC is at chance (0.49-0.53).
- The realistic top-30 share (3-7%) is at or below the 10% chance level.
- The paired-vs-realistic comparison cannot show a median-dependence effect for G005, because G005
  fires on almost nothing in both layouts.
- **Paired top-30 share (73-83%):** It is high while the paired AUROC is about 0.5. A minority of
  perturbed masks get high scores from G002 (specks) and G004 (border contact): the displaced
  outline occasionally pinches off a small piece or reaches the image edge. This is a side effect
  of the perturbation, not roughness detection.
- **Possible reasons, not measured:**
  - The heavy level raises perimeter / sqrt(area) by about 10% on a test ellipse, which is small next
    to the natural spread of ISIC outlines.
  - The threshold is 10 scaled MADs.
  - The measure is taken on the 1024 px analysis grid, which smooths fine wiggles.

## Final perturbation benchmark: pre-registered expectations

Written and committed **before any run** of this benchmark. Nothing below may be edited after the
results exist; results go into a separate "Results" section further down. Measurement only: no
check, threshold or existing test expectation is changed because of it.

**Design**
- Code: `scripts/perturb_benchmark.py` (subcommands build, run, analyze), outputs in the
  gitignored `bench_out/perturb_final/` and `bench_out/pet_final/`. seglint source as of commit
  `a31045a` (no source change planned); the exact commit of every run is written to the result
  files.
- Base set: the same 300 ISIC 2018 Task 1 samples as before (selection seed 1234). Overlaps with
  the blind test (60) and the development set (seed 9001) are reported as information.
- Existing 9 kinds with unchanged parameters and seed 5678: shift, dilate, erode, simplify,
  relocate, holes, specks, rough_boundary (smooth v2), wrong_mask.
- New kinds (parameters fixed in a separate commit before any run, perturbation seed 5679):
  empty (mask deleted), full (mask fills the image), fragment (5 / 15 / 40 pieces cut by thin
  lines, gap about 1% of L), dilate_heavy and erode_heavy (25% / 50% of L; an erosion that removes
  the mask is "invalid" and reported), relocate_far (150% of L, cropped at the border; empty
  results reported as invalid). L = long side of the mask's bounding box.
- Primary layout **realistic**: 300 samples, a fixed 30 of them (selection seed 5679) perturbed,
  270 untouched, no sample twice. Secondary layout **paired**: 300 originals + their perturbed
  copies (50%).
- Configuration: v0.1 defaults (balanced, k = 3.5; G004/T003 profile only; G005 off). Leakage
  checks L001-L004 are turned off (`--ignore L`): the paired layout contains byte-identical image
  copies, and these checks do not judge masks. Realistic runs: `seglint calibrate` and then
  `seglint check --config <that file> --budget 30` on the **same** dataset, as a user would.
  Paired runs: `check` only (judging against the dataset's own statistics, which is what a
  calibration of the same dataset freezes).

**Measures** (per kind x level; realistic is primary)
- (a) caught: share of perturbed masks with a WARNING-or-higher finding; second column: any
  finding (INFO included).
- (b) AUROC of perturbed vs original masks on the common ranking score (severity first, then the
  per-check percentile suspicion of `--budget`), 95% bootstrap interval (1000 resamples).
- (c) precision@30: share of perturbed samples among the 30 rows of `--budget 30` (chance: 10%).
- (d) originals: WARNING+ rate and any-finding rate of the 270 untouched masks. These are flag
  rates on ISIC, which has its own defects, not false-alarm rates.
- (e) which check gave the top-ranked finding of each caught perturbed mask.
- (f) ablation: empty, full, dilate_heavy, erode_heavy, relocate (100%) and relocate_far again
  with the relative checks R001-R004 off (`--ignore L,R`).
- (g) old defaults: the 9 existing kinds again with `--include-profile-checks --experimental`
  (G004, T003, G005 on), to test the claim that the old shift/relocate detections came from G004.
- Oxford-IIIT Pet, limited, one round: 300 samples (seed 1234), class 1 (pet) as a binary mask,
  border band (class 3) and background as "no object". Kinds: holes, specks, fragment, empty,
  full, dilate_heavy, erode_heavy, relocate_far; realistic layout only; measures (a)-(e). No
  threshold is tuned on Pet.

**Success criterion (fixed now).** For the in-scope kinds, medium and heavy levels (single-level
kinds: that level), realistic layout: lower 95% bound of AUROC >= 0.80 means "catches"; 0.60-0.80
means "partly"; below 0.60 means "does not catch". The WARNING+ rate of the 270 originals is
reported next to it.

**Expectations** (from the check definitions in `docs/checks.md` and the ISIC distributions
documented there, not from running anything):

| Kind | Levels | Scope | Expected | Reasoning from the definitions |
|---|---|---|---|---|
| empty | 1 | in | catches | T001 (empty mask) is a WARNING |
| full | 1 | in | catches | T006 is WARNING from 99% foreground |
| holes | 3 / 10 / 30 | in | catches at all levels | each hole of radius 1-2% of L is about 0.1% of the class area, so 3 holes pass the G003 WARNING floor of 0.2% |
| specks | 3 | in | partly | at 1-2% of L a speck is usually larger than the G002 speck limit (1e-4 of the grid area), so it counts as an extra object: 4 objects against a median of 1 is R004 INFO, not always WARNING |
| specks | 10 / 30 | in | catches | more than 10 objects: G001 (WARNING) |
| fragment | 5 | in | catches | 5 objects is beyond 2k for R004 (WARNING above a factor 4 of the median count of 1) |
| fragment | 15 / 40 | in | catches | G001 cap 10 (WARNING) |
| dilate_heavy | 25% / 50% | in | partly at best, likely does not catch | area grows about 2.3x / 4x, but on ISIC the R001 normal range is very wide (dev set 0.14%-100%), so R001 is expected to stay quiet; dilation makes masks more convex (R003 only flags low solidity); some large lesions may reach T006 |
| erode_heavy | 25% | in | does not catch | area shrinks about 4x, still inside the wide R001 range; erosion keeps shapes convex |
| erode_heavy | 50% | in | partly | most masks vanish (invalid); survivors are tiny and may hit T005 or R001's low side |
| relocate | 25% / 50% | borderline | does not catch / partly | centroid moves by a fraction of the lesion size; R002 flags only centroids outside the dataset's normal position range |
| relocate | 100% | in | partly | the cropped mask sits near the image edge: R002 |
| relocate_far | 150% | in | catches or partly | mask mostly cropped, centroid at the edge: R002; area shrinks |
| shift | 2 / 5 / 10% | out | does not catch (by design) | a shifted mask is geometrically normal |
| dilate, erode | 2 / 5 / 10% | out | does not catch (by design) | area and shape stay within the normal range |
| simplify | 20 / 10 / 5 vertices | out | does not catch (by design) | a coarse polygon is convex, one piece, no holes |
| rough_boundary | 0.5 / 1 / 2% | out | does not catch | G005, the only roughness check, is off by default |
| wrong_mask | 1 | out | does not catch (by design) | another lesion's mask looks like a normal mask |

Pet: the same expectations for the eight kinds, except that dilate_heavy and erode_heavy may be
caught more often if Pet's area distribution is narrower than ISIC's (not known before the run).
