# Real-data benchmark (ISIC 2018 Task 1)

Docs: [Getting started](usage.md) · [Reading the report](report.md) · [Configuration](configuration.md) · [Commands](cli.md) · [Python API](api.md) · [Checks](checks.md) · [Benchmarks](benchmarks.md) · [Troubleshooting](faq.md) · [Related work](related-work.md) · [README](../README.md)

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

## Blind test on ISIC 2018 Task 1

> **Scope note.** Errors that are only visible by comparing the mask with its image (a shifted or dilated mask, a coarse polygon, a wrong mask; the planned check M001) are **out of scope for v0.1 by design**: seglint judges masks without the image. This section measures how it does on them anyway; the numbers below are unchanged and were taken with an earlier version.

A single human reviewer, the project author, labelled 60 masks without knowing which ones seglint
had flagged.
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
  id, check name or score. Allowed labels: OK, PROBLEM (clearly wrong or suspicious mask),
  UNSURE. The reviewer used no UNSURE label. The run reported here used the labels SORUNLU
  (= PROBLEM) and EMIN_DEGILIM (= UNSURE); the script now writes English names and still reads
  the old ones.

> **Old defaults.** These results were measured with seglint's earlier defaults, when G004
> (border contact), T003 (resolution outliers) and G005 (jagged boundary) were on. 15 of the 30
> flagged samples came from those three checks (T003 7, G005 7, G004 1). G004 and T003 are now
> dataset-profile information and G005 is experimental, all off by default, so the flagged group
> would look different with the current defaults. A re-measurement with the new defaults is planned.

**Results** ("problematic" = labelled PROBLEM; 95% intervals are Wilson score intervals):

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

**Which run each G005 AUROC range comes from** (added later; the numbers above are unchanged).
Two ranges are quoted for G005 in these docs. Both are AUROCs of seglint's overall suspicion score
on smooth `rough_boundary` masks with G005 switched on, not of G005 alone:
- **0.49-0.53**: this v2 run (code `8cb46fa`, parameters `bec89cd`; G005 was on by default then),
  realistic layout, light / medium / heavy = 0.49 / 0.53 / 0.53 (the paired layout gives
  0.51 / 0.51 / 0.52, inside the same range).
- **0.48-0.52**: the final benchmark below, ISIC realistic layout, the "old defaults" run (code
  `ba5a682` with `--include-profile-checks --experimental`, so G004, T003 and G005 on), light /
  medium / heavy = 0.48 / 0.52 / 0.51. With the v0.1 defaults (G005 off) the same kinds give
  0.46-0.48.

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

## Final perturbation benchmark: results

Measured after the pre-registration above (commit `da9a976`), with the perturbation kinds fixed in
`0bc8671`. Every run used seglint at commit `ba5a682` with a clean `src/` (recorded in each run's
`run_meta.json`). Example of the commands used for one realistic dataset:

```
seglint calibrate --images <DATASET>/images --masks <DATASET>/masks --mask-suffix _segmentation --binary --workers 5 -o <RUN>/holes_heavy.toml --force
seglint check --images <DATASET>/images --masks <DATASET>/masks --mask-suffix _segmentation --binary --workers 5 --ignore L --budget 30 --json <RUN>/holes_heavy.json --quiet --config <RUN>/holes_heavy.toml
```

- **Same perturbations as before.** The masks of the 25 existing variants are identical to the
  earlier build (same 300 samples, same realistic 30).
- **Overlaps:** 4 of the 300 samples were in the blind test, 0 in the development set.
- **Invalid masks:** Perturbed masks that became empty are "invalid": `erode_heavy_50` 299 of 300
  (all 30 of the realistic subset, so that variant could not be measured in the primary layout),
  `relocate_far` 143 (13 of the realistic 30), the existing `relocate_heavy` 28 (3), `erode_heavy_25`
  11 (0).
- **Naming:** `dilate_heavy` / `erode_heavy` (no number) are the heavy levels (10% of L) of the
  existing kinds; `dilate_heavy_25` / `_50` and `erode_heavy_25` / `_50` are the new kinds.
- **Score used:** AUROC and P@30 use the ranking score of `--budget`: severity first, then the
  per-check percentile suspicion.

![AUROC per variant, ISIC realistic mix](img/final_auroc_isic_realistic.png)

### Headline

1. **Expectations held for 32 of the 34 measurable ISIC variants in the primary (realistic)
   layout.**
   - The two misses were better than expected: `specks_light` (expected partly, AUROC 0.94
     [0.91, 0.96]) and `relocate_heavy` (expected partly, 0.89 [0.82, 0.95]).
   - Every in-scope kind with a clear mask-level signature is caught: empty, full, holes, specks,
     fragment, `relocate_heavy`, `relocate_far`. AUROC lower bounds are 0.82-0.96.
   - Every out-of-scope kind sits at chance: shift, dilate/erode 2-10%, simplify, smooth
     `rough_boundary`, `wrong_mask`. AUROC 0.42-0.50, upper bounds <= 0.58.
2. **Heavy dilation and erosion are not caught on ISIC**, as pre-registered.
   - `dilate_heavy_25` 0.55, `dilate_heavy_50` 0.61 [0.51, 0.72]: the few hits are T006 on lesions
     that grow over 95% of the image.
   - `erode_heavy_25` 0.48.
   - ISIC lesion sizes vary too much for R001 to call an area extreme.
3. **The relative checks carry all of the relocation signal** (ablation). With R001-R004 off,
   AUROC falls to chance:
   - `relocate_heavy`: 0.89 -> 0.50.
   - `relocate_far`: 0.96 -> 0.50.
   - `relocate_medium`: 0.77 -> 0.47.

   Empty, full and heavy dilation are unchanged, because absolute checks (T001, T006) catch them.

**Unexpected results** (measured; the explanations are readings of the data, labelled as such):
- **P@30 is far below 100% even when every perturbed mask is caught.** `empty` has 30 of 30
  WARNINGs (T001) but P@30 = 73%; `full` has 30 of 30 (T006) but P@30 = 63%. Reading: the budget
  ranks by each check's percentile in this dataset, and a check that fires on 30 of 300 samples
  gets a lower percentile (about 0.95) than a WARNING of a rarer check on an original mask (G003
  floor WARNINGs on 8 originals). This is how the ranking was designed (rarity first), but it means
  a widespread defect does not fill the review list by itself.
- **The paired layout (50% perturbed) breaks the dataset-relative checks**, measured:
  - In `full`, 300 of 600 masks cover the image, so the dataset median area becomes 99.1%. 192
    untouched originals then get an R001 WARNING ("area 20.6% ... median 99.1%"). AUROC 0.35, P@30
    0%, originals WARNING+ up to 65%.
  - In `fragment_light`, half the masks have about 6 parts, so R004 stops firing: WARNING+ 16%
    (paired) vs 90% (realistic).

  The relative checks assume that defects are a minority. This is a property of the method, not a
  bug, and it is why realistic is the primary layout.
- **Pet `erode_heavy_25` is partly caught** (AUROC 0.81 [0.70, 0.91], expected: not caught). Pet's
  pet-area distribution is narrower than ISIC's lesion sizes, so R001 can flag a mask that shrank
  4x (R001 is the top check in 8 of 13 caught). This matches the pre-registered note that Pet may
  behave differently here.
- **Pet `specks_light`:** AUROC 0.96, but 0% WARNING. All hits are R004 INFO (4 objects against a
  median of 1).

### Rates on untouched masks (not false-alarm rates)

- ISIC realistic runs, 270 untouched originals: WARNING+ 3-4%, any finding 10-20% (range over the
  35 runs).
- Pet: WARNING+ 0-1%, any finding 3-9%.
- Old defaults on ISIC: any finding 18-26%; G004 and T003 add flags without adding ranking value.

### Old defaults vs v0.1 defaults (claim: "the old shift/relocate detections came from G004")

With G004/T003/G005 on, the "any finding" rate of shift and dilate roughly triples (shift_heavy 13%
-> 30%, dilate_heavy 7% -> 33%; G004 is the top check in 5-8 of the caught). AUROC stays at chance
either way (0.44-0.55). The claim holds for the flag rate. These flags never separated perturbed
from original masks. Relocate is caught equally well with and without G004 (heavy 0.89 vs 0.88);
under v0.1 defaults R002 does it.

### Tables

#### ISIC, realistic mix (primary): expectation vs result

| Kind | Scope | Perturbed (invalid) | WARNING+ | Any finding | AUROC [95% CI] | Verdict | Pre-registered | Held | P@30 | Top check (caught) |
|---|---|---|---|---|---|---|---|---|---|---|
| shift_light | out | 30 (0) | 3% | 10% | 0.45 [0.40, 0.52] | does not catch | does not catch | yes | 3% | R002 1, G003 1, G002 1 |
| shift_medium | out | 30 (0) | 0% | 7% | 0.44 [0.39, 0.49] | does not catch | does not catch | yes | 3% | G003 2 |
| shift_heavy | out | 30 (0) | 3% | 13% | 0.47 [0.42, 0.55] | does not catch | does not catch | yes | 10% | R002 2, G003 1, G002 1 |
| dilate_light | out | 30 (0) | 0% | 10% | 0.45 [0.40, 0.51] | does not catch | does not catch | yes | 3% | R002 1, G003 1, T006 1 |
| dilate_medium | out | 30 (0) | 3% | 7% | 0.44 [0.39, 0.50] | does not catch | does not catch | yes | 3% | R002 1, T006 1 |
| dilate_heavy | out | 30 (0) | 3% | 7% | 0.44 [0.39, 0.50] | does not catch | does not catch | yes | 3% | R002 1, T006 1 |
| erode_light | out | 30 (0) | 3% | 10% | 0.46 [0.40, 0.52] | does not catch | does not catch | yes | 7% | R002 1, G002 1, R003 1 |
| erode_medium | out | 30 (0) | 0% | 7% | 0.44 [0.39, 0.50] | does not catch | does not catch | yes | 3% | R002 1, R003 1 |
| erode_heavy | out | 30 (0) | 0% | 7% | 0.44 [0.40, 0.50] | does not catch | does not catch | yes | 7% | R002 1, R003 1 |
| simplify_light | out | 30 (0) | 0% | 7% | 0.44 [0.39, 0.50] | does not catch | does not catch | yes | 3% | R002 1, T006 1 |
| simplify_medium | out | 30 (0) | 0% | 7% | 0.44 [0.39, 0.49] | does not catch | does not catch | yes | 3% | R002 1, T006 1 |
| simplify_heavy | out | 30 (0) | 0% | 3% | 0.42 [0.39, 0.47] | does not catch | does not catch | yes | 3% | R002 1 |
| relocate_light | borderline | 30 (0) | 0% | 30% | 0.56 [0.47, 0.65] | does not catch | does not catch | yes | 13% | R002 7, G003 2 |
| relocate_medium | borderline | 30 (0) | 10% | 70% | 0.77 [0.68, 0.86] | partly | partly | yes | 40% | R002 20, G002 1 |
| relocate_heavy | in | 27 (3) | 63% | 89% | 0.89 [0.82, 0.95] | catches | partly | **NO** | 57% | R002 22, G003 1, R003 1 |
| holes_light | in | 30 (0) | 73% | 90% | 0.91 [0.84, 0.96] | catches | catches | yes | 73% | G003 27 |
| holes_medium | in | 30 (0) | 87% | 90% | 0.93 [0.87, 0.99] | catches | catches | yes | 83% | G003 27 |
| holes_heavy | in | 30 (0) | 97% | 97% | 0.98 [0.94, 1.00] | catches | catches | yes | 87% | G003 29 |
| specks_light | in | 30 (0) | 40% | 100% | 0.94 [0.91, 0.96] | catches | partly | **NO** | 43% | R004 17, G002 12, T006 1 |
| specks_medium | in | 30 (0) | 97% | 100% | 0.98 [0.96, 0.99] | catches | catches | yes | 73% | G001 13, G002 11, R004 5 |
| specks_heavy | in | 30 (0) | 97% | 100% | 0.97 [0.96, 0.99] | catches | catches | yes | 73% | G001 16, G002 10, R004 3 |
| rough_boundary_light | out | 30 (0) | 7% | 13% | 0.48 [0.41, 0.55] | does not catch | does not catch | yes | 10% | G002 2, R002 1, T006 1 |
| rough_boundary_medium | out | 30 (0) | 3% | 10% | 0.46 [0.41, 0.52] | does not catch | does not catch | yes | 7% | G002 2, R002 1 |
| rough_boundary_heavy | out | 30 (0) | 3% | 13% | 0.47 [0.41, 0.55] | does not catch | does not catch | yes | 7% | R002 1, G003 1, G002 1 |
| wrong_mask | out | 30 (0) | 7% | 17% | 0.50 [0.43, 0.58] | does not catch | does not catch | yes | 10% | G002 3, R002 2 |
| empty | in | 30 (0) | 100% | 100% | 0.97 [0.95, 0.99] | catches | catches | yes | 73% | T001 30 |
| full | in | 30 (0) | 100% | 100% | 0.96 [0.94, 0.98] | catches | catches | yes | 63% | T006 30 |
| fragment_light | in | 30 (0) | 90% | 100% | 0.96 [0.94, 0.98] | catches | catches | yes | 73% | R004 25, G002 5 |
| fragment_medium | in | 30 (0) | 100% | 100% | 0.98 [0.96, 0.99] | catches | catches | yes | 73% | G001 12, G002 12, R004 6 |
| fragment_heavy | in | 30 (0) | 100% | 100% | 0.97 [0.96, 0.99] | catches | catches | yes | 73% | R004 17, G002 13 |
| dilate_heavy_25 | in | 30 (0) | 10% | 27% | 0.55 [0.47, 0.65] | does not catch | does not catch / partly | yes | 23% | T006 7, R002 1 |
| dilate_heavy_50 | in | 30 (0) | 33% | 37% | 0.61 [0.51, 0.72] | does not catch | does not catch / partly | yes | 33% | T006 10, R002 1 |
| erode_heavy_25 | in | 30 (0) | 3% | 13% | 0.48 [0.42, 0.55] | does not catch | does not catch | yes | 13% | R003 3, R002 1 |
| erode_heavy_50 | in | 0 (30) | - | - | n/a | n/a | partly | n/a (all perturbed masks invalid) | 0% | - |
| relocate_far | in | 17 (13) | 82% | 100% | 0.96 [0.94, 0.98] | catches | catches / partly | yes | 47% | R002 17 |

Untouched originals in these runs (n = 270): WARNING+ 3%-4%, any finding 10%-20% (range over the 35 runs; flag rates on ISIC, not false-alarm rates).

#### Ablation: relative checks R001-R004 off (`--ignore L,R`), ISIC realistic

| Kind | WARNING+ default -> R off | Any default -> R off | AUROC default -> R off |
|---|---|---|---|
| relocate_light | 0% -> 0% | 30% -> 7% | 0.56 [0.47, 0.65] -> 0.47 [0.43, 0.52] |
| relocate_medium | 10% -> 3% | 70% -> 7% | 0.77 [0.68, 0.86] -> 0.47 [0.43, 0.53] |
| relocate_heavy | 63% -> 4% | 89% -> 11% | 0.89 [0.82, 0.95] -> 0.50 [0.44, 0.57] |
| empty | 100% -> 100% | 100% -> 100% | 0.97 [0.95, 0.99] -> 0.97 [0.95, 0.99] |
| full | 100% -> 100% | 100% -> 100% | 0.96 [0.94, 0.98] -> 0.97 [0.95, 0.99] |
| dilate_heavy_25 | 10% -> 10% | 27% -> 23% | 0.55 [0.47, 0.65] -> 0.56 [0.49, 0.65] |
| dilate_heavy_50 | 33% -> 33% | 37% -> 33% | 0.61 [0.51, 0.72] -> 0.62 [0.53, 0.71] |
| erode_heavy_25 | 3% -> 0% | 13% -> 0% | 0.48 [0.42, 0.55] -> 0.44 [0.42, 0.46] |
| erode_heavy_50 | - -> - | - -> - | n/a -> n/a |
| relocate_far | 82% -> 0% | 100% -> 12% | 0.96 [0.94, 0.98] -> 0.50 [0.43, 0.59] |

#### Old defaults (G004, T003, G005 on) vs v0.1 defaults, ISIC realistic, existing kinds

| Kind | Any finding v0.1 -> old | AUROC v0.1 -> old | G004 among caught (old) |
|---|---|---|---|
| shift_light | 10% -> 17% | 0.45 [0.40, 0.52] -> 0.45 [0.38, 0.53] | 2 |
| shift_medium | 7% -> 27% | 0.44 [0.39, 0.49] -> 0.51 [0.43, 0.60] | 6 |
| shift_heavy | 13% -> 30% | 0.47 [0.42, 0.55] -> 0.53 [0.45, 0.63] | 5 |
| dilate_light | 10% -> 27% | 0.45 [0.40, 0.51] -> 0.51 [0.43, 0.60] | 7 |
| dilate_medium | 7% -> 30% | 0.44 [0.39, 0.50] -> 0.53 [0.44, 0.63] | 7 |
| dilate_heavy | 7% -> 33% | 0.44 [0.39, 0.50] -> 0.55 [0.47, 0.65] | 8 |
| erode_light | 10% -> 17% | 0.46 [0.40, 0.52] -> 0.46 [0.38, 0.53] | 2 |
| erode_medium | 7% -> 10% | 0.44 [0.39, 0.50] -> 0.42 [0.36, 0.49] | 1 |
| erode_heavy | 7% -> 10% | 0.44 [0.40, 0.50] -> 0.42 [0.37, 0.49] | 1 |
| simplify_light | 7% -> 17% | 0.44 [0.39, 0.50] -> 0.45 [0.38, 0.52] | 3 |
| simplify_medium | 7% -> 17% | 0.44 [0.39, 0.49] -> 0.44 [0.38, 0.51] | 3 |
| simplify_heavy | 3% -> 13% | 0.42 [0.39, 0.47] -> 0.43 [0.38, 0.49] | 3 |
| relocate_light | 30% -> 43% | 0.56 [0.47, 0.65] -> 0.60 [0.51, 0.71] | 8 |
| relocate_medium | 70% -> 70% | 0.77 [0.68, 0.86] -> 0.76 [0.66, 0.85] | 5 |
| relocate_heavy | 89% -> 89% | 0.89 [0.82, 0.95] -> 0.88 [0.81, 0.94] | 0 |
| holes_light | 90% -> 93% | 0.91 [0.84, 0.96] -> 0.91 [0.85, 0.96] | 2 |
| holes_medium | 90% -> 93% | 0.93 [0.87, 0.99] -> 0.94 [0.88, 0.99] | 1 |
| holes_heavy | 97% -> 100% | 0.98 [0.94, 1.00] -> 0.99 [0.97, 1.00] | 1 |
| specks_light | 100% -> 100% | 0.94 [0.91, 0.96] -> 0.93 [0.90, 0.95] | 0 |
| specks_medium | 100% -> 100% | 0.98 [0.96, 0.99] -> 0.97 [0.95, 0.99] | 0 |
| specks_heavy | 100% -> 100% | 0.97 [0.96, 0.99] -> 0.97 [0.95, 0.99] | 0 |
| rough_boundary_light | 13% -> 20% | 0.48 [0.41, 0.55] -> 0.48 [0.40, 0.56] | 2 |
| rough_boundary_medium | 10% -> 30% | 0.46 [0.41, 0.52] -> 0.52 [0.43, 0.60] | 6 |
| rough_boundary_heavy | 13% -> 30% | 0.47 [0.41, 0.55] -> 0.51 [0.44, 0.60] | 5 |
| wrong_mask | 17% -> 20% | 0.50 [0.43, 0.58] -> 0.48 [0.40, 0.57] | 1 |

Originals with any finding under the old defaults: 18%-26% (v0.1 defaults: see above).

#### ISIC, paired layout (secondary, 50% perturbed)

| Kind | WARNING+ | Any | AUROC [95% CI] | Verdict | Held | P@30 | Originals WARNING+ |
|---|---|---|---|---|---|---|---|
| shift_light | 4% | 17% | 0.49 [0.46, 0.52] | does not catch | yes | 57% | 3% |
| shift_medium | 3% | 17% | 0.50 [0.46, 0.53] | does not catch | yes | 50% | 3% |
| shift_heavy | 4% | 16% | 0.50 [0.47, 0.53] | does not catch | yes | 53% | 3% |
| dilate_light | 1% | 9% | 0.45 [0.42, 0.48] | does not catch | yes | 27% | 3% |
| dilate_medium | 1% | 8% | 0.43 [0.40, 0.45] | does not catch | yes | 30% | 3% |
| dilate_heavy | 1% | 8% | 0.43 [0.40, 0.45] | does not catch | yes | 37% | 3% |
| erode_light | 1% | 8% | 0.45 [0.42, 0.48] | does not catch | yes | 37% | 3% |
| erode_medium | 0% | 7% | 0.44 [0.42, 0.47] | does not catch | yes | 30% | 3% |
| erode_heavy | 0% | 10% | 0.46 [0.43, 0.48] | does not catch | yes | 37% | 3% |
| simplify_light | 0% | 8% | 0.44 [0.42, 0.47] | does not catch | yes | 30% | 3% |
| simplify_medium | 0% | 7% | 0.43 [0.40, 0.46] | does not catch | yes | 27% | 3% |
| simplify_heavy | 0% | 7% | 0.41 [0.38, 0.44] | does not catch | yes | 20% | 3% |
| relocate_light | 3% | 14% | 0.50 [0.47, 0.53] | does not catch | yes | 57% | 3% |
| relocate_medium | 3% | 23% | 0.55 [0.52, 0.58] | does not catch | **NO** | 57% | 3% |
| relocate_heavy | 8% | 57% | 0.71 [0.68, 0.75] | partly | yes | 73% | 3% |
| holes_light | 76% | 77% | 0.86 [0.83, 0.89] | catches | yes | 90% | 3% |
| holes_medium | 88% | 89% | 0.93 [0.91, 0.95] | catches | yes | 93% | 3% |
| holes_heavy | 98% | 98% | 0.98 [0.97, 0.99] | catches | yes | 93% | 3% |
| specks_light | 27% | 42% | 0.63 [0.60, 0.67] | does not catch | **NO** | 73% | 3% |
| specks_medium | 84% | 87% | 0.90 [0.87, 0.92] | catches | yes | 73% | 3% |
| specks_heavy | 99% | 100% | 0.97 [0.95, 0.99] | catches | yes | 73% | 3% |
| rough_boundary_light | 8% | 18% | 0.50 [0.47, 0.53] | does not catch | yes | 73% | 3% |
| rough_boundary_medium | 8% | 17% | 0.50 [0.47, 0.53] | does not catch | yes | 73% | 3% |
| rough_boundary_heavy | 8% | 19% | 0.51 [0.47, 0.54] | does not catch | yes | 70% | 3% |
| wrong_mask | 9% | 20% | 0.51 [0.48, 0.55] | does not catch | yes | 73% | 3% |
| empty | 100% | 100% | 0.97 [0.95, 0.99] | catches | yes | 73% | 3% |
| full | 100% | 100% | 0.35 [0.30, 0.40] | does not catch | **NO** | 0% | 65% |
| fragment_light | 16% | 24% | 0.54 [0.51, 0.57] | does not catch | **NO** | 70% | 3% |
| fragment_medium | 100% | 100% | 0.97 [0.95, 0.99] | catches | yes | 83% | 3% |
| fragment_heavy | 100% | 100% | 0.97 [0.95, 0.99] | catches | yes | 77% | 3% |
| dilate_heavy_25 | 10% | 23% | 0.48 [0.44, 0.51] | does not catch | yes | 57% | 4% |
| dilate_heavy_50 | 29% | 42% | 0.56 [0.53, 0.60] | does not catch | yes | 47% | 5% |
| erode_heavy_25 | 3% | 21% | 0.51 [0.48, 0.55] | does not catch | yes | 57% | 3% |
| erode_heavy_50 | 100% | 100% | 1.00 [0.99, 1.00] | catches | **NO** | 3% | 3% |
| relocate_far | 8% | 82% | 0.83 [0.79, 0.86] | partly | yes | 67% | 3% |

#### Oxford-IIIT Pet (pet class as a binary mask), realistic mix

| Kind | Perturbed (invalid) | WARNING+ | Any finding | AUROC [95% CI] | Verdict | Pre-registered | Held | P@30 | Top check (caught) |
|---|---|---|---|---|---|---|---|---|---|
| holes_light | 30 (0) | 63% | 90% | 0.92 [0.86, 0.97] | catches | catches | yes | 63% | G003 26, R004 1 |
| holes_medium | 30 (0) | 87% | 97% | 0.97 [0.92, 0.99] | catches | catches | yes | 87% | G003 29 |
| holes_heavy | 30 (0) | 97% | 100% | 0.99 [0.98, 1.00] | catches | catches | yes | 93% | G003 30 |
| specks_light | 30 (0) | 0% | 100% | 0.96 [0.94, 0.98] | catches | partly | **NO** | 67% | R004 28, G002 2 |
| specks_medium | 30 (0) | 80% | 100% | 0.99 [0.98, 1.00] | catches | catches | yes | 80% | G001 23, R004 5, G002 2 |
| specks_heavy | 30 (0) | 100% | 100% | 1.00 [0.99, 1.00] | catches | catches | yes | 97% | G001 27, G002 3 |
| empty | 30 (0) | 100% | 100% | 0.99 [0.97, 1.00] | catches | catches | yes | 90% | T001 30 |
| full | 30 (0) | 100% | 100% | 0.99 [0.98, 1.00] | catches | catches | yes | 90% | T006 30 |
| fragment_light | 30 (0) | 0% | 87% | 0.90 [0.84, 0.96] | catches | catches | yes | 73% | R004 25, G002 1 |
| fragment_medium | 30 (0) | 100% | 100% | 1.00 [0.99, 1.00] | catches | catches | yes | 97% | G001 24, G002 6 |
| fragment_heavy | 30 (0) | 100% | 100% | 1.00 [0.99, 1.00] | catches | catches | yes | 97% | G001 18, G002 12 |
| dilate_heavy_25 | 30 (0) | 13% | 17% | 0.55 [0.48, 0.62] | does not catch | does not catch / partly | yes | 17% | T006 5 |
| dilate_heavy_50 | 30 (0) | 57% | 67% | 0.80 [0.71, 0.89] | partly | does not catch / partly | yes | 57% | T006 20 |
| erode_heavy_25 | 19 (11) | 5% | 68% | 0.81 [0.70, 0.91] | partly | does not catch | **NO** | 43% | R001 8, R002 3, R003 2 |
| erode_heavy_50 | 0 (30) | - | - | n/a | n/a | partly | n/a (all perturbed masks invalid) | 0% | - |
| relocate_far | 4 (26) | 0% | 100% | 0.98 [0.96, 0.99] | catches | catches / partly | yes | 13% | R002 3, R001 1 |

Untouched Pet originals (n = 270): WARNING+ 0%-1%, any finding 3%-9%.


![AUROC per variant, Oxford-IIIT Pet realistic mix](img/final_auroc_pet_realistic.png)

### Pet limits
- The trimap was reduced to a binary mask: class 1 (pet) is the object; the border band (class 3)
  and the background are "no object". The border band is therefore part of the background, and
  multi-class behaviour was not tested here.
- Pets fill the frame, so `relocate_far` left only 4 valid masks of 30 (26 invalid); that row
  rests on 4 samples.
- No threshold was tuned on Pet.

### Limits of this benchmark
- **Not real annotation errors.** Synthetic perturbations do not replace human annotation errors.
- **Datasets.** One base dataset (ISIC 2018 Task 1, 300 samples), plus a partial check on Pet
  (8 kinds, binary).
- **No independent labeller.** No test with an independent labeller has been done.
- **ISIC baseline.** ISIC's own defects shape the baseline: 3-4% of the untouched masks have a
  WARNING.
- **Relative checks always flag some samples.** By definition, the relative checks flag a few
  masks of any dataset.
- **Realistic layout.** It has 30 perturbed masks, so the AUROC intervals are wide (often ±0.05 to
  ±0.10).
- **Paired layout.** The secondary layout (50%) is not representative of real datasets; see above.

## Post-hoc changes after the final benchmark (post-hoc 1): NOT part of the pre-registered test

**Names used in this part.** "v0.1" is the pre-registered code (`ba5a682`). "post-hoc 1", "post-hoc 2" and "post-hoc 3" are the three rounds of post-hoc changes described below, made in that order after the final benchmark (code `fca47ec`, `22a534f` and `9f3c638`). The first public release, 0.1.0, includes all three.

> **Label: outside the pre-registered test.** The three changes below were made **after** the
> pre-registered final benchmark, in response to its results. The pre-registration and the results
> above are kept unchanged. The numbers in this section re-run the same datasets (same samples,
> perturbations and seeds) with the changed code, so they measure the effect of the changes. They
> are not an independent confirmation: the changes were chosen after seeing these data.

**Changes** (seglint commit `fca47ec`; each with its own commit):
1. **`--budget` never cuts absolute findings** (`f27a50e`).
   - Every sample with an absolute finding (S001-S008, T001, T005, T006, G001, fixed floors of
     G002/G003) is listed. N limits only the relative/geometric rest.
   - Counts by kind in the CLI and the report.
   - Reason, measured: all 30 empty masks were flagged, but only 73% made the 30-row list (63% for
     image-filling masks).
2. **Majority notice** (`2eaed79`).
   - Fires when one relative check flags more than 20% of the samples (threshold fixed before
     measuring). Notice only.
   - Reason, measured: in the paired layout, 50% image-filling masks moved the area median to 99.1%,
     and 192 untouched masks got an R001 WARNING.
3. **R001 on a logit scale** (`fca47ec`, clip 1e-4).
   - Reason, measured: on the log scale the upper limit of the normal range passed 100% (ISIC
     development set: 1253%), so the high side could never fire.

**Re-run:** ISIC realistic (35 variants), ISIC paired (35), Pet realistic (16). All at commit
`fca47ec` with a clean `src/`, same commands as above. Re-analysing the v0.1 runs with the updated
analysis code reproduces the published v0.1 numbers exactly.

#### 1. Budget: are the perturbed masks in the `--budget 30` output? (ISIC and Pet, realistic)

| Data | Kind | In the list, v0.1 (30 rows) | In the list, post-hoc 1 (absolute + 30) | List size post-hoc 1 | Precision of the whole list v0.1 -> post-hoc 1 |
|---|---|---|---|---|---|
| ISIC | empty | 73% | 100% | 69 | 73% -> 43% |
| ISIC | full | 63% | 100% | 69 | 63% -> 43% |
| ISIC | holes_heavy | 87% | 97% | 68 | 87% -> 43% |
| ISIC | fragment_medium | 73% | 100% | 69 | 73% -> 43% |
| ISIC | specks_heavy | 73% | 100% | 69 | 73% -> 43% |
| ISIC | relocate_far | 82% | 82% | 40 | 47% -> 35% |
| ISIC | dilate_heavy_50 | 33% | 37% | 49 | 33% -> 22% |
| Pet | empty | 90% | 100% | 61 | 90% -> 49% |
| Pet | full | 90% | 100% | 61 | 90% -> 49% |
| Pet | holes_heavy | 93% | 100% | 60 | 93% -> 50% |
| Pet | fragment_medium | 97% | 100% | 61 | 97% -> 49% |
| Pet | specks_heavy | 97% | 100% | 61 | 97% -> 49% |
| Pet | relocate_far | 100% | 100% | 31 | 13% -> 13% |
| Pet | dilate_heavy_50 | 57% | 70% | 51 | 57% -> 41% |

#### 2. R001-affected kinds (logit scale), realistic

| Data | Kind | AUROC v0.1 | AUROC post-hoc 1 | R001 on perturbed v0.1 -> post-hoc 1 | R001 on originals v0.1 -> post-hoc 1 |
|---|---|---|---|---|---|
| ISIC | relocate_light | 0.56 [0.47, 0.65] | 0.56 [0.47, 0.65] | 0% -> 0% | 0% -> 0% |
| ISIC | relocate_medium | 0.77 [0.68, 0.86] | 0.77 [0.68, 0.86] | 0% -> 0% | 0% -> 0% |
| ISIC | relocate_heavy | 0.89 [0.82, 0.95] | 0.89 [0.82, 0.95] | 4% -> 4% | 0% -> 0% |
| ISIC | empty | 0.97 [0.95, 0.99] | 0.97 [0.95, 0.99] | 0% -> 0% | 0% -> 0% |
| ISIC | full | 0.96 [0.94, 0.98] | 0.96 [0.94, 0.98] | 0% -> 100% | 0% -> 0% |
| ISIC | dilate_heavy_25 | 0.55 [0.47, 0.65] | 0.55 [0.47, 0.65] | 0% -> 17% | 0% -> 0% |
| ISIC | dilate_heavy_50 | 0.61 [0.51, 0.72] | 0.61 [0.51, 0.72] | 0% -> 33% | 0% -> 0% |
| ISIC | erode_heavy_25 | 0.48 [0.42, 0.55] | 0.48 [0.42, 0.55] | 0% -> 0% | 0% -> 0% |
| ISIC | erode_heavy_50 | n/a | n/a | - -> - | 0% -> 0% |
| ISIC | relocate_far | 0.96 [0.94, 0.98] | 0.96 [0.94, 0.98] | 0% -> 0% | 0% -> 0% |
| Pet | empty | 0.99 [0.97, 1.00] | 0.99 [0.97, 1.00] | 0% -> 0% | 1% -> 1% |
| Pet | full | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0% -> 100% | 1% -> 0% |
| Pet | dilate_heavy_25 | 0.55 [0.48, 0.62] | 0.58 [0.50, 0.66] | 0% -> 23% | 1% -> 0% |
| Pet | dilate_heavy_50 | 0.80 [0.71, 0.89] | 0.82 [0.73, 0.91] | 0% -> 70% | 1% -> 0% |
| Pet | erode_heavy_25 | 0.81 [0.70, 0.91] | 0.76 [0.65, 0.87] | 58% -> 42% | 0% -> 0% |
| Pet | erode_heavy_50 | n/a | n/a | - -> - | 1% -> 1% |
| Pet | relocate_far | 0.98 [0.96, 0.99] | 0.98 [0.96, 0.99] | 75% -> 75% | 1% -> 1% |

#### 3. Majority notice in the runs (post-hoc 1)

- ISIC realistic: no notice in any run
- ISIC paired: `relocate_heavy`: R002 25%; `fragment_medium`: R004 44%; `relocate_far`: R002 28%
- Pet realistic: no notice in any run

#### 4. Untouched originals: WARNING+ and any finding (range over runs)

| Data | WARNING+ v0.1 | WARNING+ post-hoc 1 | Any v0.1 | Any post-hoc 1 |
|---|---|---|---|---|
| ISIC realistic (270) | 3%-4% | 3%-4% | 10%-20% | 10%-20% |
| Pet realistic (270) | 0%-1% | 0%-1% | 3%-9% | 3%-9% |
| ISIC paired (300) | 3%-65% | 3%-6% | 9%-88% | 9%-34% |

#### 5. Every kind: did anything else change? (AUROC, ISIC realistic / Pet realistic / ISIC paired)

| Kind | ISIC realistic v0.1 -> post-hoc 1 | Pet realistic v0.1 -> post-hoc 1 | ISIC paired v0.1 -> post-hoc 1 |
|---|---|---|---|
| shift_light | unchanged | - | unchanged |
| shift_medium | unchanged | - | unchanged |
| shift_heavy | unchanged | - | unchanged |
| dilate_light | unchanged | - | unchanged |
| dilate_medium | unchanged | - | unchanged |
| dilate_heavy | unchanged | - | unchanged |
| erode_light | unchanged | - | unchanged |
| erode_medium | unchanged | - | unchanged |
| erode_heavy | unchanged | - | unchanged |
| simplify_light | unchanged | - | unchanged |
| simplify_medium | unchanged | - | unchanged |
| simplify_heavy | unchanged | - | unchanged |
| relocate_light | unchanged | - | unchanged |
| relocate_medium | unchanged | - | unchanged at 2 decimals |
| relocate_heavy | unchanged | - | 0.71 [0.68, 0.75] -> 0.71 [0.67, 0.75] |
| holes_light | unchanged | unchanged | unchanged |
| holes_medium | unchanged | unchanged | unchanged |
| holes_heavy | unchanged | unchanged | unchanged |
| specks_light | unchanged | unchanged | unchanged |
| specks_medium | unchanged | unchanged | unchanged |
| specks_heavy | unchanged | unchanged | unchanged |
| rough_boundary_light | unchanged | - | unchanged |
| rough_boundary_medium | unchanged | - | unchanged |
| rough_boundary_heavy | unchanged | - | unchanged |
| wrong_mask | unchanged | - | unchanged |
| empty | unchanged | unchanged | unchanged |
| full | unchanged | unchanged | 0.35 [0.30, 0.40] -> 0.94 [0.92, 0.97] |
| fragment_light | unchanged | unchanged | unchanged |
| fragment_medium | unchanged | unchanged | unchanged |
| fragment_heavy | unchanged | unchanged | unchanged |
| dilate_heavy_25 | unchanged | 0.55 [0.48, 0.62] -> 0.58 [0.50, 0.66] | unchanged |
| dilate_heavy_50 | unchanged | 0.80 [0.71, 0.89] -> 0.82 [0.73, 0.91] | unchanged |
| erode_heavy_25 | unchanged | 0.81 [0.70, 0.91] -> 0.76 [0.65, 0.87] | unchanged |
| erode_heavy_50 | unchanged | unchanged | unchanged |
| relocate_far | unchanged | unchanged | unchanged |

**Reading (measured; explanations marked as readings):**
- **Budget:** every perturbed empty, image-filling, heavily holed or fragmented mask is now in the
  list (100%, was 63-87% on ISIC).
  - The cost is a longer list: 69 rows on ISIC (39 absolute + 30).
  - The precision of the whole list falls (ISIC empty: 73% -> 43%). The absolute part also holds
    the fixed-floor G003 WARNINGs of untouched masks, and the 30 relative rows are mostly
    untouched masks.
- **R001 / logit:** on ISIC realistic, no AUROC changed. R001 now also flags 100% of the
  image-filling masks and 17% / 33% of the heavily dilated ones. Those samples already had a T006
  WARNING or were ranked by other checks, so the ranking did not move. R001 still flags 0% of the
  untouched ISIC masks.
  - Pet: `dilate_heavy_50` 0.80 -> 0.82, `dilate_heavy_25` 0.55 -> 0.58.
  - **Pet `erode_heavy_25` got worse:** 0.81 [0.70, 0.91] -> 0.76 [0.65, 0.87]. R001 now catches
    42% instead of 58% of those masks. Reading: for small shares logit and log are close, but the
    scale of the whole Pet distribution grew on the logit scale.
  - ISIC paired `full`: 0.35 -> 0.94; untouched masks with a WARNING 65% -> 6%; R001 on untouched
    masks 85% -> 0%.
- **Majority notice:** it fires in 3 paired runs (`relocate_heavy` R002 25%, `relocate_far` R002
  28%, `fragment_medium` R004 44%) and in no realistic run.
  - **It does not fire in the paired `full` run**, the case that motivated it. Logit removed the
    over-flagging there: R001 flags none of the untouched masks.
  - On synthetic data an exact 50/50 mix of near-full and normal masks no longer makes R001 flag
    the normal half. At 75% near-full masks it flags the minority and the notice fires
    (`tests/test_majority.py`).
- **Untouched originals, realistic:** unchanged. ISIC WARNING+ 3-4%, any finding 10-20%; Pet
  0-1% / 3-9%.
- **Everything else:** all other AUROCs are identical or identical at two decimals. Exception:
  paired `relocate_heavy`, where only the lower bound moved by 0.01.

## Second round of post-hoc changes (post-hoc 2): NOT part of the pre-registered test

> **Label: outside the pre-registered test.** A second post-hoc change, made after the post-hoc 1
> re-run. The pre-registration, the v0.1 results and the post-hoc 1 section above are unchanged.

**Change** (`22a534f`): G001 and the fixed WARNING floors of G002 and G003 moved from "absolute"
(never cut by `--budget`) to "uncertain" (limited by the budget, ranked with the relative checks).
Their findings, severities and effect on the exit code are unchanged; only the budget group
differs.

**Rationale (criterion: definite defect or heuristic threshold?):**
- **Absolute:** an objective, definite defect that is not open to interpretation. These are file
  and structure errors (S001-S008), an empty mask (T001), a near-empty mask (T005) and a mask
  filling the image (T006).
- **Uncertain:** the thresholds of G001-G003 are fixed but heuristic.
  - G001: "more than 10 parts" is the initial default cap.
  - G003: the 0.2% hole-share floor was chosen on ISIC, where about 12% of the untouched masks
    get G003.
- **Measured consequence in post-hoc 1:** with G001-G003 counted as absolute, the ISIC budget list
  grew from 30 to 69 rows and its precision fell from 73% to 43%.

**Re-run:** ISIC realistic (35 variants), Pet realistic (16), the ISIC development set (300
samples, seed 9001). Same datasets and seeds. Code `22a534f` for post-hoc 2; for the development
set the v0.1 (`ba5a682`) and post-hoc 1 (`fca47ec`) code was run from temporary checkouts.
- **Verified unchanged** from post-hoc 1 for every variant: AUROC and its interval, caught rates, and
  the WARNING+ and any-finding rates of the untouched masks.
- **What changed:** only the composition of the budget list.

#### ISIC realistic (300 samples, 30 perturbed)

| Kind | List length v0.1 / post-hoc 1 / post-hoc 2 | Absolute rows post-hoc 1 / post-hoc 2 | Precision of the list v0.1 / post-hoc 1 / post-hoc 2 | Perturbed masks in the list v0.1 / post-hoc 1 / post-hoc 2 |
|---|---|---|---|---|
| shift_light | 30 / 40 / 31 | 10 / 1 | 3% / 5% / 3% | 3% / 7% / 3% |
| shift_medium | 30 / 39 / 31 | 9 / 1 | 3% / 3% / 3% | 3% / 3% / 3% |
| shift_heavy | 30 / 40 / 31 | 10 / 1 | 10% / 8% / 10% | 10% / 10% / 10% |
| dilate_light | 30 / 40 / 32 | 10 / 2 | 3% / 5% / 6% | 3% / 7% / 7% |
| dilate_medium | 30 / 40 / 32 | 10 / 2 | 3% / 5% / 6% | 3% / 7% / 7% |
| dilate_heavy | 30 / 40 / 32 | 10 / 2 | 3% / 5% / 6% | 3% / 7% / 7% |
| erode_light | 30 / 40 / 31 | 10 / 1 | 7% / 8% / 6% | 7% / 10% / 7% |
| erode_medium | 30 / 39 / 31 | 9 / 1 | 3% / 5% / 3% | 3% / 7% / 3% |
| erode_heavy | 30 / 39 / 31 | 9 / 1 | 7% / 5% / 6% | 7% / 7% / 7% |
| simplify_light | 30 / 40 / 32 | 10 / 2 | 3% / 5% / 6% | 3% / 7% / 7% |
| simplify_medium | 30 / 40 / 32 | 10 / 2 | 3% / 5% / 6% | 3% / 7% / 7% |
| simplify_heavy | 30 / 39 / 31 | 9 / 1 | 3% / 3% / 3% | 3% / 3% / 3% |
| relocate_light | 30 / 39 / 31 | 9 / 1 | 13% / 18% / 13% | 13% / 23% / 13% |
| relocate_medium | 30 / 40 / 31 | 10 / 1 | 40% / 38% / 42% | 40% / 50% / 43% |
| relocate_heavy | 30 / 41 / 32 | 11 / 2 | 57% / 46% / 53% | 63% / 70% / 63% |
| holes_light | 30 / 61 / 31 | 31 / 1 | 73% / 44% / 71% | 73% / 90% / 73% |
| holes_medium | 30 / 65 / 31 | 35 / 1 | 83% / 42% / 81% | 83% / 90% / 83% |
| holes_heavy | 30 / 68 / 31 | 38 / 1 | 87% / 43% / 84% | 87% / 97% / 87% |
| specks_light | 30 / 52 / 32 | 22 / 2 | 43% / 56% / 41% | 43% / 97% / 43% |
| specks_medium | 30 / 66 / 32 | 36 / 2 | 73% / 45% / 72% | 73% / 100% / 77% |
| specks_heavy | 30 / 69 / 32 | 39 / 2 | 73% / 43% / 72% | 73% / 100% / 77% |
| rough_boundary_light | 30 / 42 / 32 | 12 / 2 | 10% / 10% / 9% | 10% / 13% / 10% |
| rough_boundary_medium | 30 / 40 / 31 | 10 / 1 | 7% / 8% / 6% | 7% / 10% / 7% |
| rough_boundary_heavy | 30 / 41 / 32 | 11 / 2 | 7% / 7% / 9% | 7% / 10% / 10% |
| wrong_mask | 30 / 41 / 31 | 11 / 1 | 10% / 12% / 13% | 10% / 17% / 13% |
| empty | 30 / 69 / 61 | 39 / 31 | 73% / 43% / 49% | 73% / 100% / 100% |
| full | 30 / 69 / 61 | 39 / 31 | 63% / 43% / 49% | 63% / 100% / 100% |
| fragment_light | 30 / 43 / 31 | 13 / 1 | 73% / 63% / 71% | 73% / 90% / 73% |
| fragment_medium | 30 / 69 / 31 | 39 / 1 | 73% / 43% / 71% | 73% / 100% / 73% |
| fragment_heavy | 30 / 69 / 31 | 39 / 1 | 73% / 43% / 71% | 73% / 100% / 73% |
| dilate_heavy_25 | 30 / 46 / 38 | 16 / 8 | 23% / 17% / 21% | 23% / 27% / 27% |
| dilate_heavy_50 | 30 / 49 / 41 | 19 / 11 | 33% / 22% / 27% | 33% / 37% / 37% |
| erode_heavy_25 | 30 / 39 / 31 | 9 / 1 | 13% / 10% / 13% | 13% / 13% / 13% |
| erode_heavy_50 | 30 / 40 / 32 | 10 / 2 | 0% / 0% / 0% | - / - / - |
| relocate_far | 30 / 40 / 32 | 10 / 2 | 47% / 35% / 44% | 82% / 82% / 82% |

#### Pet realistic (300 samples, 30 perturbed)

| Kind | List length v0.1 / post-hoc 1 / post-hoc 2 | Absolute rows post-hoc 1 / post-hoc 2 | Precision of the list v0.1 / post-hoc 1 / post-hoc 2 | Perturbed masks in the list v0.1 / post-hoc 1 / post-hoc 2 |
|---|---|---|---|---|
| holes_light | 30 / 50 / 30 | 20 / 0 | 63% / 54% / 63% | 63% / 90% / 63% |
| holes_medium | 30 / 57 / 30 | 27 / 0 | 87% / 51% / 87% | 87% / 97% / 87% |
| holes_heavy | 30 / 60 / 30 | 30 / 0 | 93% / 50% / 93% | 93% / 100% / 93% |
| specks_light | 30 / 31 / 30 | 1 / 0 | 67% / 68% / 67% | 67% / 70% / 67% |
| specks_medium | 30 / 55 / 30 | 25 / 0 | 80% / 55% / 80% | 80% / 100% / 80% |
| specks_heavy | 30 / 61 / 30 | 31 / 0 | 97% / 49% / 97% | 97% / 100% / 97% |
| empty | 30 / 61 / 60 | 31 / 30 | 90% / 49% / 50% | 90% / 100% / 100% |
| full | 30 / 61 / 60 | 31 / 30 | 90% / 49% / 50% | 90% / 100% / 100% |
| fragment_light | 30 / 31 / 30 | 1 / 0 | 73% / 74% / 73% | 73% / 77% / 73% |
| fragment_medium | 30 / 61 / 30 | 31 / 0 | 97% / 49% / 97% | 97% / 100% / 97% |
| fragment_heavy | 30 / 61 / 30 | 31 / 0 | 97% / 49% / 97% | 97% / 100% / 97% |
| dilate_heavy_25 | 30 / 36 / 35 | 6 / 5 | 17% / 19% / 20% | 17% / 23% / 23% |
| dilate_heavy_50 | 30 / 51 / 50 | 21 / 20 | 57% / 41% / 42% | 57% / 70% / 70% |
| erode_heavy_25 | 30 / 32 / 31 | 2 / 1 | 43% / 34% / 35% | 68% / 58% / 58% |
| erode_heavy_50 | 30 / 31 / 30 | 1 / 0 | 0% / 0% / 0% | - / - / - |
| relocate_far | 30 / 31 / 30 | 1 / 0 | 13% / 13% / 13% | 100% / 100% / 100% |

#### ISIC development set (300 samples, seed 9001, no perturbation)

| Version | List length | Absolute rows | Budget rows |
|---|---|---|---|
| v0.1 | 30 | 0 | 30 |
| post-hoc 1 | 38 | 8 | 30 |
| post-hoc 2 | 30 | 0 | 30 |
**Reading (measured):**
- **Empty and image-filling masks stay fully visible.** 100% on ISIC and Pet. The list shrinks
  from 69 to 61 rows on ISIC (31 absolute + 30), and its precision rises from 43% to 49%.
- **Other kinds return to v0.1-like lists.** For every other kind the list is back to 30-32 rows
  on ISIC (30-35 on Pet; up to 41 / 50 for heavy dilation, whose T006 hits stay absolute). On the
  development set the list is 30 rows again, as in v0.1 (post-hoc 1: 38).
- **Expected consequence:** holes, specks and fragments are limited by the budget again. Their
  visibility in the list returns from 90-100% (post-hoc 1) to the v0.1 values, 73-87% on ISIC, 63-97%
  on Pet. Every such mask is still reported as a WARNING finding; only the 30-row review list cuts
  them.
- **Accepted cost (post-hoc 1, logit):** the logit scale of R001 slightly lowered Pet
  `erode_heavy_25` (AUROC 0.81 -> 0.76; the 95% intervals overlap). This is an accepted cost of
  keeping the R001 normal range inside 0-100%.

**Third round of post-hoc changes (post-hoc 3, outside the pre-registered test).** T005/T006 count as absolute only for
their WARNING tier (near-certain: below 0.01% / from 99% of the image); their INFO tier (below
0.1% / from 95%) moved to the uncertain, budget-limited group (commit `9f3c638`). Measured on
the same data:
- **ISIC realistic `empty` and `full`:** visibility in the budget list stays 100% and the AUROC is
  unchanged. The list goes from 61 to 60 rows (absolute 31 -> 30, precision 49% -> 50%): one
  untouched mask covering 98.2% of the image (T006 INFO) moved from the absolute part into the 30
  budget rows; it is still listed.
- **ISIC development set:** unchanged (30 rows, 0 absolute).

**Names.** post-hoc 1, 2 and 3 are the three rounds of changes above, in order; the first public
release, 0.1.0, includes all of them.

## Runtime

One machine, one setup; this is not a general speed claim. The times depend on the disk, the
image sizes, other programs and the operating system's file cache.

`scripts/time_report.py` runs `seglint.check()` and `Result.write_report()` 3 times on the same
dataset and reports the median, minimum and maximum of each stage, as measured by
`Result.timing` (`time.perf_counter`). Defaults otherwise, `--budget 30`, 8 workers.

```
python scripts/time_report.py <ISIC_ROOT> --mask-suffix _segmentation --binary --workers 8 --runs 3
python scripts/time_report.py <SYNTHETIC_10K> --workers 8 --runs 3
```

Machine: Windows 11 (10.0.26300), 20 logical CPU cores (Intel64 Family 6 Model 154), Python
3.13.1, 8 workers.

| stage (median of 3 runs, s) | ISIC 2018 Task 1 (2594 samples) | synthetic (9999 samples) |
|---|---:|---:|
| discovery | 0.57 | 1.21 |
| pass 1 (reading every mask and image) | 182.21 | 18.86 |
| pass 2 (dataset checks) | 0.65 | 4.59 |
| total scan | 184.67 | 26.42 |
| report writing | 45.35 | 1.01 |

The range over the 3 runs: ISIC total scan 178.60-220.33 s, report 45.30-68.85 s; synthetic total
scan 26.06-29.48 s, report 1.00-1.03 s. The first run had the slowest scan in both cases.

ISIC images are JPEGs of up to about 4500x6700 px, so pass 1 (decoding the image for hashing and
the size checks) and the report (image thumbnails) take most of the time. The synthetic set
(`tests/fixtures/make_stat_geo.py`, small PNGs) is faster per sample. The Pascal VOC 2012 time is
in the VOC results below.

## Second dataset: Pascal VOC 2012 (pre-registered)

> **Context (added after the run; the pre-registration below is unchanged).** Pascal VOC 2012
> (everyday photos) is outside seglint's target domain, medical image segmentation. It was used as
> a second dataset with a different labelling convention, and it exposed a problem with ignore
> pixels in G002 (see "Post-hoc change: ignore pixels" further below).

Written and committed **before** seglint was run on VOC. The expectations below are not changed
after the run; the results section that follows compares against them as they stand here.

**Data.** Pascal VOC 2012 trainval, from the official site (`VOCtrainval_11-May-2012.tar`, MD5
`6cd6e144f989b92b3379bac3b3de84fd`). The segmentation subset: 2913 class masks
(`SegmentationClass`), split by `ImageSets/Segmentation/train.txt` (1464) and `val.txt` (1449).
The images are Flickr photos and are not redistributed here; no VOC image, mask or report is in
this repository.

**Layout.** seglint pairs images and masks by file name and reads splits from folders. VOC keeps
all 17,125 photos in one folder and the split in text files, so `scripts/prepare_voc.py` builds
layout A (`train/images`, `train/masks`, `val/images`, `val/masks`, hard links, the source is only
read) and a `classes.json` with the 21 class names. The loader is unchanged.

**Settings.** The masks are palette PNGs (mode `P`) whose pixel values are the class ids: 0
background, 1-20 the object classes, 255 the "void" band drawn around every object and over
difficult regions. So: classes 0..20 declared with `--classes`, `ignore_index` 255 (the default),
multi-class (no `--binary`), no `--palette` (the palette colours only matter for display), and the
defaults otherwise (`balanced`, k = 3.5, `--budget 30`):

```
python scripts/prepare_voc.py <VOC>/VOCdevkit/VOC2012 <VOC_PREPARED>
seglint check <VOC_PREPARED> --classes <VOC_PREPARED>/classes.json --workers 8 --budget 30 \
    --report bench_out/voc/report.html --json bench_out/voc/results.json
```

**How an expectation is judged.** Rates are shares of the 2913 samples flagged by the check (any
severity unless stated). *Held* = the measured value is inside the stated range; *partly* = outside
it, but by less than a factor of 2 (or by at most 5 samples for ranges that start at 0); *no* =
otherwise. ISIC numbers for comparison are from the same commit and defaults (`--binary`, 2594
samples).

### Expectations per check

| Check | Expected on VOC | Reasoning |
|---|---|---|
| S001 / S002 missing mask or image | 0 | `prepare_voc.py` links only listed ids that have both files. |
| S003 size mismatch | 0 | The masks were drawn on these images. |
| S004 unreadable | 0 | Official archive, MD5 checked. |
| S005 unknown class value | 0 | Values are 0..20 and 255; 255 is the ignore index, not a class. |
| S006 unexpected mode | 0 | Mode `P` is an indexed single-channel mode: the index is read as the class id and the palette colours are not used. (Converting the masks to RGB first would make every mask an S006 finding.) |
| S007 EXIF orientation | 0 (range 0-5) | I expect no orientation tags 5-8 in the VOC JPEGs; not checked beforehand. |
| S008 lossy mask format | 0 | All masks are PNG. |
| T001 empty mask | 0 (0-3) | Every image in the segmentation subset was chosen because it holds labelled objects; only a mask whose objects are entirely void could fire. |
| T005 near-empty | 0-10 (WARNING 0-2) | Foreground below 0.1% of a ~500x375 image is below ~190 px; only images whose objects are all tiny. |
| T006 full image | 0-15, mostly INFO | Close-ups (cats, sofas) exist, but the void band and some background usually keep the foreground below 95%. ISIC: 9 INFO. |
| T002 rare / missing class per split | 0 | Every class is far above 0.03% of the labelled pixels in both splits. |
| T004 class mix drift | 0 | The organisers split train/val with similar class mixes. |
| G001 fragments (> 10 components of one class) | 1-5% | Crowds, flocks, rows of bottles or chairs; the void band also splits touching instances and occluded objects into pieces. ISIC: 0. |
| G002 specks (<= 18 px on a 500x375 image) | 3-12% (WARNING, >= 3 specks in a class: 0.5-3%) | Pieces of occluded objects and very small far objects. ISIC: 0. |
| G003 small holes (<= ~93 px) | 4-15%; WARNING 40-70% of the G003 samples | Polygon outlines have few pixel-level pockets (the main ISIC source), but void islands and small gaps inside objects (wheels, chair backs, arms) count as holes. Objects are smaller than ISIC lesions, so one hole is a larger share of the class: more of the flagged samples reach the WARNING share. ISIC: 12.3%, WARNING 30% of those. |
| R001 area | 0.5-3% | Object size varies widely within a class, so the normal range is wide. ISIC: 3 samples (0.1%). |
| R002 position | 1-5% | Objects are anywhere in the frame, so the per-class spread is wide. ISIC: 5.6%. |
| R003 shape | 1-5% | Poses vary within a class. ISIC: 1.5%. |
| R004 object count | 10-25% | For most classes more than half of the images hold one component of that class, so the scale falls to the mean-absolute-deviation rule or the floor, and 3 or more components (groups of people, sheep, bottles, chairs, objects split by the void band) become extreme. This is the most uncertain line; the majority notice (> 20% for one check) may appear. ISIC: 9 samples (0.3%). |
| R001-R004 fallback | no class falls back | Fallback to all-class statistics needs fewer than 30 samples of a class; I expect every VOC class to appear in more than 30 of the 2913 masks. |
| L001 byte-identical images | 0 (0-2) | Curated photos, one file per id. |
| L002 near-duplicates in a split | 0-20 pairs, mostly INFO ("similar") | Series of shots of the same scene by one photographer. ISIC: 48 findings (17 WARNING, 31 INFO). |
| L003 near-duplicates across train/val | 0-10 pairs | The same series can fall into both lists. |
| L004 duplicate pair, masks disagree | 0-5 | Runs only on near-identical pairs, which should be rare. ISIC: 10 INFO. |

### Total

- **Samples with at least one finding: 25-45%** (ISIC: 21.2%, 549 of 2594). Main drivers:
  R004, G003, G002, G001.
- **Samples whose most severe finding is WARNING or ERROR: 5-15%**; the rest INFO (ISIC: WARNING
  5.0%, INFO 16.2%, ERROR 0).

### Where VOC will differ from ISIC, and why

1. **R004 will flag far more than on ISIC**, because several objects of one class are normal in
   VOC while the per-class median is one component.
2. **G001 and G002 will fire on VOC (0 on ISIC)**, because VOC images hold several objects and the
   void band splits instances into components.
3. **R002 will flag fewer samples than on ISIC**, because a dermoscopy lesion is centred by
   protocol while VOC objects are anywhere in the photo.
4. **G003 will be WARNING more often among its findings than on ISIC**, because VOC objects are
   smaller, so the same hole is a larger share of the class.
5. **L002 will find fewer pairs than on ISIC**, because ISIC holds several photos of the same
   lesion and VOC holds distinct photos.

Limits stated in advance: VOC has no ground truth for annotation errors, so a flag rate is not a
false-alarm rate; this is one run on one machine.

## Second dataset: Pascal VOC 2012 results

Compared with the pre-registered expectations above (commit `7d207cb`, not edited since). seglint
commit `7d207cb`, defaults (`balanced`, k = 3.5, `--budget 30`), classes 0..20, ignore index 255,
8 workers. The command is the one given in the pre-registration. No crash, and no check flagged
more than 50% of the samples, so no stop condition was reached. No threshold was changed because of
VOC.

**Honesty notes.** VOC has no ground truth for annotation errors, so every rate below is a **flag
rate, not a false-alarm rate**: a flagged mask may be a real annotation problem, an intentional
property of VOC (such as the void band), or a false alarm, and this run cannot tell which. It is
one run on one machine.

### Expected vs actual

"samples" = share of the 2913 samples with at least one finding of the check (both samples of a
pair count).

| Check | Expected | Actual | Held |
|---|---|---|---|
| S001-S008 | 0 each (S007 0-5) | 0 each | yes |
| T001 empty | 0 (0-3) | 0 | yes |
| T005 near-empty | 0-10, WARNING 0-2 | 3 INFO, 0 WARNING | yes |
| T006 full image | 0-15, mostly INFO | 8 (7 INFO, 1 WARNING) | yes |
| T002 rare / missing class | 0 | 0 | yes |
| T004 class mix drift | 0 | 0 | yes |
| G001 fragments | 1-5% | 4.4% (129, all WARNING) | yes |
| G002 specks | 3-12%; WARNING 0.5-3% | 31.9% (930); WARNING 31.7% (923) | no |
| G003 small holes | 4-15%; WARNING 40-70% of them | 18.5% (539); WARNING 485 of 539 (90%) | partly; partly |
| R001 area | 0.5-3% | 1.0% (29, INFO) | yes |
| R002 position | 1-5% | 3.5% (101, INFO) | yes |
| R003 shape | 1-5% | 3.2% (93: 11 WARNING, 82 INFO) | yes |
| R004 object count | 10-25% | 2.7% (79: 9 WARNING, 70 INFO); no majority notice | no |
| R001-R004 fallback | no class falls back | none; the smallest class has 120 samples | yes |
| L001 byte-identical | 0 (0-2) | 0 | yes |
| L002 near-duplicates | 0-20 pairs | 0 | yes |
| L003 across train/val | 0-10 pairs | 0 | yes |
| L004 masks disagree | 0-5 | 0 | yes |
| Samples with any finding | 25-45% | **46.0%** (1339 of 2913) | partly |
| Most severe WARNING or ERROR | 5-15% | **40.4%** (1176) | no |

The five "different from ISIC" statements: R004 flags more than on ISIC (79 samples against 9;
held in direction, far below the expected size), G001 and G002 fire on VOC and not on ISIC (held),
R002 flags fewer (3.5% against 5.6%, held), G003 findings are WARNING more often (90% against 30%,
held), L002 finds fewer pairs (0 against 40 samples in pairs on ISIC, held).

### Flag rates next to ISIC

Samples flagged per check and severity (ISIC: same commit and defaults, `--binary`, 2594 samples).

| Check | VOC WARNING | VOC INFO | ISIC WARNING | ISIC INFO |
|---|---|---|---|---|
| G001 | 129 (4.4%) | 0 | 0 | 0 |
| G002 | 923 (31.7%) | 8 (0.3%) | 0 | 0 |
| G003 | 485 (16.6%) | 72 (2.5%) | 95 (3.7%) | 224 (8.6%) |
| L002 | 0 | 0 | 34 (1.3%) | 51 (2.0%) |
| L004 | 0 | 0 | 0 | 20 (0.8%) |
| R001 | 0 | 29 (1.0%) | 0 | 3 (0.1%) |
| R002 | 0 | 101 (3.5%) | 7 (0.3%) | 139 (5.4%) |
| R003 | 11 (0.4%) | 82 (2.8%) | 2 (0.1%) | 37 (1.4%) |
| R004 | 9 (0.3%) | 70 (2.4%) | 1 (0.0%) | 8 (0.3%) |
| T005 | 0 | 3 (0.1%) | 0 | 0 |
| T006 | 1 (0.0%) | 7 (0.2%) | 0 | 9 (0.3%) |
| **samples by most severe finding** | **40.4%** | **5.6%** | **5.0%** | **16.2%** |
| **any finding** | | **46.0%** | | **21.2%** |

A sample can appear in several check rows (G003 includes 18 samples with both a WARNING and an INFO
class). No ERROR on either dataset.

### Where the expectations failed: possible reasons (not verified)

- **G002 (31.9%, WARNING 31.7%).** The specks are tiny: median 1 px, p90 5 px, a median of 8 per
  finding (up to 440), spread over every class (person 156, potted plant 88, bicycle 85, cat 71 ...).
  The eight highest-scoring examples (contact sheet) show thin structures (spokes, masts and
  rigging, fur edges) whose class pixels the void band cuts into islands of a few pixels. Possible
  reason: VOC's void band leaves stray class pixels along fine outlines in a large share of the
  masks. Not verified beyond those eight; whether such pixels count as annotation noise is a
  question about VOC's labelling convention, not something this run measures. Because 3 specks
  in a class already reach WARNING, G002 alone makes most of the WARNING rate (40.4%).
- **G003 WARNING share (90%).** VOC objects are smaller (median class area 11% of the image), so a few
  holes reach the 0.2% share; the holes are larger than on ISIC (p90 23-38 px against 7-10 px, see
  bench_out small-mask diagnosis). Possibly void islands inside objects (bicycle 100 findings,
  potted plant 78, person 62, chair 60). Not verified.
- **R004 (2.7% instead of 10-25%).** My assumption about the scale was wrong, and this part is
  measured: the per-class normal ranges of the object count are wide (all classes 1-14.8
  components; bird up to 8.7, bottle up to 5.7, person and chair up to 73, sheep up to 68), so 3 or
  4 components are not extreme. The scale came from the data, not from the 0.2 floor I expected.
- **Total (46.0%) and WARNING (40.4%).** Mostly G002 (see above); G003 adds to it.

### seglint calibrate next to the defaults

`seglint calibrate` (same settings) proposed the same value as the default for every threshold;
what it adds is the frozen reference statistics of VOC. Global (all-class) values:

| Threshold / measure | Default | calibrate on VOC |
|---|---|---|
| relative_k (balanced) | 3.5 | 3.5 |
| near_empty_info_frac / near_empty_warn_frac | 0.001 / 0.0001 | 0.001 / 0.0001 |
| full_mask_info_frac / full_mask_warn_frac | 0.95 / 0.99 | 0.95 / 0.99 |
| speckle_max_area_frac / speckle_warn_count | 0.0001 / 3 | 0.0001 / (not written: default 3) |
| small_hole_max_area_frac / small_hole_warn_area_frac | 0.0005 / 0.002 | 0.0005 / 0.002 |
| max_components_per_class | 10 | 10 |
| majority_warn_fraction | 0.2 | 0.2 |
| area fraction: median, normal range | computed per run | 0.113, 0.0005-0.972 |
| centroid x / y: median, normal range | computed per run | 0.500, 0.059-0.941 / 0.544, 0.084-1.0 |
| solidity: median, normal range | computed per run | 0.775, 0.140-1.0 |
| elongation: median, normal range | computed per run | 1.90, 0.42-8.64 |
| object count: median, normal range | computed per run | 1, 1-14.8 |
| small-hole share / speck count: normal upper end | computed per run | 0.042 / 22.6 |

The `--explain-config` output (bench_out, not in the repository) lists every value with source
"default" except `classes` ("cli").

### Runtime: VOC next to ISIC

Same machine and commit (`7d207cb`), `scripts/time_report.py`, 3 runs, median (range), 8 workers,
report with `--budget 30`. One machine, one setup; no general speed claim.

| stage (s) | Pascal VOC 2012 (2913 samples, ~500x375 JPEG) | ISIC 2018 Task 1 (2594 samples, up to ~4500x6700 JPEG) |
|---|---:|---:|
| discovery | 0.31 (0.26-0.36) | 0.57 (0.55-0.71) |
| pass 1 | 13.22 (11.98-13.97) | 177.61 (176.36-188.29) |
| pass 2 | 0.70 (0.66-0.73) | 0.66 (0.62-0.98) |
| total scan | 14.69 (13.34-15.35) | 179.07 (177.91-190.25) |
| report writing | 3.93 (3.77-4.02) | 45.98 (45.17-66.96) |

The ISIC numbers agree with the earlier ISIC measurement in "Runtime" (184.67 s scan, 45.35 s
report; same `src/`, the commits differ only in scripts and docs).

Contact sheets of the 8 highest-scoring findings per check were looked at locally; they contain
VOC images and are not in this repository.

### Post-hoc change: ignore pixels (made after the VOC run; not pre-registered)

Everything above in this VOC part (the pre-registration and the results) is unchanged. This
change was made **after** looking at the VOC results, so VOC is no test of it: the numbers below
only show what it does on VOC (a regression check), and they are flag rates, not error rates.

**What was found.** VOC outlines every object with a band of 255 (ignore). In masks such as
`train/2010_002938` (class 12: all 307 specks next to 255), the band cuts class pixels along thin
outlines into islands of 1-5 px, which G002 counted as specks. In `train/2007_001487` (class 4)
the two "small holes" behind a G003 WARNING hold only 255 pixels: void regions, not gaps in the
annotation.

**What changed** (same principle for both checks; thresholds unchanged):
- G002: a component with a pixel next to an ignore pixel (8-neighbourhood, 1 px) is not counted
  as a speck, also in the speck count of its relative tier.
- G003: an enclosed non-class region that holds at least one ignore pixel is not a hole, also in
  the hole share of its relative tier.

Same command before and after (`--workers 8 --budget 30`; ISIC with `--mask-suffix _segmentation
--binary`, VOC with `--classes classes.json`); before = commit `0fa1171`, after = the commit that
adds this section. Samples flagged per check:

| Check | ISIC before | ISIC after | VOC before | VOC after |
|---|---:|---:|---:|---:|
| G001 | 0 | 0 | 129 (4.4%) | 129 (4.4%) |
| G002 | 0 | 0 | 930 (31.9%), 923 WARNING | 3 (0.1%), 1 WARNING |
| G003 | 319 (12.3%), 95 WARNING | 319 (12.3%), 95 WARNING | 539 (18.5%), 485 WARNING | 16 (0.5%), 1 WARNING |
| L002 | 81 (3.1%), 34 WARNING | 81 (3.1%), 34 WARNING | 0 | 0 |
| L004 | 20 (0.8%) | 20 (0.8%) | 0 | 0 |
| R001 | 3 (0.1%) | 3 (0.1%) | 29 (1.0%) | 29 (1.0%) |
| R002 | 146 (5.6%) | 146 (5.6%) | 101 (3.5%) | 101 (3.5%) |
| R003 | 39 (1.5%) | 39 (1.5%) | 93 (3.2%) | 93 (3.2%) |
| R004 | 9 (0.3%) | 9 (0.3%) | 79 (2.7%) | 79 (2.7%) |
| T005 | 0 | 0 | 3 (0.1%) | 3 (0.1%) |
| T006 | 9 (0.3%) | 9 (0.3%) | 8 (0.3%) | 8 (0.3%) |
| **any finding** | 549 (21.2%) | 549 (21.2%) | 1339 (46.0%) | 385 (13.2%) |
| **most severe WARNING or ERROR** | 130 (5.0%) | 130 (5.0%) | 1176 (40.4%) | 145 (5.0%) |

Samples are counted as in "Flag rates next to ISIC": a sample counts once, under its most severe
finding, and both samples of a duplicate pair count.

- **ISIC is unchanged:** the JSON output (583 findings, the review list and the dataset normals)
  is byte-identical before and after. With `--binary` an ISIC mask holds no ignore pixel.
- **VOC:** only G002 and G003 change, and only the speck-count and hole-share normals in "This
  dataset's normal". The findings of every other check are identical. The VOC "before" column
  reproduces the results above.

**Limits of this change.**
- On VOC the band outlines almost every object: 11665 of the 11671 objects (components above the
  speck limit) touch an ignore pixel. G002 therefore sees only specks away from the band, and a
  real stray pixel inside the band is no longer found.
- A background region that holds both background and ignore pixels (for example
  `train/2007_001487`, a 197 px region of 22 background and 175 ignore pixels) is no longer a
  hole, even if part of it is a real gap.
- After the change the median small-hole share is about 0 in most VOC classes, so the relative
  tier of G003 gives INFO for shares as small as 0.0007% (15 INFO findings). Not changed.

**Relative checks and the background class (checked, not changed).** The background class
(`background_index`, 0 on VOC) has no components, so it is in none of the relative statistics.
The wide VOC normal ranges of R004 (all classes 1-14.8 objects; person, chair, boat, motorbike,
horse and cow 1-73) come from the scale: the object count is judged on a log scale, and for small
counts (person: median 2, p25 1, p75 3) the scaled MAD of the logs is about 1.03, so median 2
times exp(3.5 x 1.03) gives about 73. Applying the ignore rule to R004 would not help: nearly every VOC
object touches the band. A possible change (not made): a different transform or an upper bound on
the scale for object counts.

## External reference check (post-hoc)

**Source.** Xu and Hwang, "Automatic Skin Lesion Segmentation Using Deep Fully Convolutional
Networks" ([arXiv:1807.06466](https://arxiv.org/abs/1807.06466), ISIC Challenge 2018), excluded 4
ISIC 2018 Task 1 training images for poor quality ground truth: the segmented lesion is not a
continuous region (section 2.1 and Fig. 1 of the paper). This
list was noticed **after** all the runs above; nothing in seglint was set with it in mind.

**Run.** The committed code with every threshold at its default (`--mask-suffix _segmentation
--binary` only make the ISIC masks readable), all 2594 samples, `--budget 30 --json`. No HTML
report was used.

| Sample | Checks (severity) | Highest | Review-list rank (budget 30) | In the list | Suspicion | Position by suspicion (of 494) |
|---|---|---|---:|---|---:|---:|
| ISIC_0015251 | R003 solidity 0.44 (WARNING), G003 486 small holes (WARNING) | WARNING | 1 | yes | 0.9998 | 1-4 (tie) |
| ISIC_0015353 | R003 solidity 0.18 (WARNING), G003 3031 small holes (WARNING), R004 4 objects (INFO) | WARNING | 3 | yes | 0.9996 | 5 |
| ISIC_0012356 | G003 1722 small holes (WARNING), R003 solidity 0.63 (INFO), R004 3 objects (INFO) | WARNING | 6 | yes | 0.9990 | 10-12 (tie) |
| ISIC_0015013 | R004 3 objects (INFO), G003 small-hole share 0.19% (INFO), R003 solidity 0.76 (INFO) | INFO | 115 | no | 0.9977 | 32-35 (tie) |

- *Suspicion* is the score the review list sorts by (after severity): for the sample's strongest
  ranked check, the share of all 2594 scanned samples with a lower score of that check (ties count
  half), as defined in [report.md](report.md).
- *Position by suspicion* places the sample among the 494 samples with at least one ranked finding
  (L002 alone is not ranked). The review list sorts by severity first, so ISIC_0015013 (INFO only)
  comes after all 101 samples with a WARNING: rank 115, outside the 30.
- No absolute (definite) finding was raised for any of the 4, so the list has no absolute rows
  and the 30 places are all relative ones. G001 (more than 10 components) did not fire on any of
  them; the fragmentation shows up as low solidity (R003), many holes (G003) and an unusual object
  count (R004).

**Random expectation (illustrative).** If the 30 places were drawn at random from the 2594
samples, the number of these 4 in the list is hypergeometric (N = 2594, K = 4, n = 30): expected
4 x 30 / 2594 = 0.046; P(at least 1) = 0.045, P(at least 3) = 5.5e-6. This is illustrative only:
the checks target exactly this failure type, so the null is not purely random.

**Limits.**
- Only 4 samples.
- A paper's visual exclusion is an independent judgement, but not a definitive reference; other
  masks with the same defect may not have been listed.
- The paper's criterion (a fragmented lesion) is exactly what seglint's fragmentation and shape
  checks look for; this is the case they are built for, not a test of other error types.
- The list was noticed after the runs (post-hoc), not chosen in advance.
- This is not a recall estimate; there is no complete list of bad ISIC masks to compare with.
- 21.2% of ISIC samples have some finding
  ([Flag rates next to ISIC](#flag-rates-next-to-isic)), so being flagged at all carries limited
  information; the review-list rank says more.
