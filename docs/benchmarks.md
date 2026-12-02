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
checks have nothing to see. Detecting them needs the image content (see the experimental
alignment check, M001), not the mask shape alone.

**What the noisy flags looked like** (again a reading, not a measurement): G003/G005 often fire on
finely detailed outlines; a detailed annotation of an irregular lesion produces small boundary
pockets and a rough outline without being wrong.

**Limits:** one reviewer, one dataset, n = 60 (30 per group), labels judged on downscaled panels,
no inter-rater agreement, and the flagged group is the top of a score ranking (it does not estimate
precision over all 640 findings).
