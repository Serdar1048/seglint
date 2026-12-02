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
