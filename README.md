# seglint

A model-free health check for segmentation masks: it flags masks that look broken (empty,
speckled, holed, fragmented) and duplicated images before you train, without a model and without
judging the image content.

[![CI](https://github.com/Serdar1048/seglint/actions/workflows/ci.yml/badge.svg)](https://github.com/Serdar1048/seglint/actions/workflows/ci.yml)
![Python 3.10-3.13](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Status: alpha (0.x). Some default thresholds were tuned on ISIC 2018 and have not been validated
on other datasets; run `seglint calibrate` for yours.

**For** anyone who prepares or receives a segmentation dataset (medical, industrial, everyday
photos). **Use it** before training, after a labelling round, or when a new batch of masks
arrives. It reads image and mask files, checks the masks for problems that are visible in the
mask itself (missing files, empty masks, masks filling the image, specks, holes, fragments,
unusual masks for this dataset, duplicate images and leakage between splits) and writes one HTML
report. **It does not** judge whether a mask matches its image: a shifted mask or a mask that is
slightly too large looks normal to it. Every finding is a suspicion for you to look at, not a
verdict.

![Report overview: summary, samples by severity and "Where to start"](docs/img/report_overview.png)

![WARNING tab: findings grouped by check, with image, mask and overlay](docs/img/report_warning.png)

The screenshots come from the demo's synthetic data. Open the full example report:
[docs/sample_report.html](docs/sample_report.html) (download it and open it in a browser).

## Quick start

```
pip install seglint
seglint demo --out demo
seglint check path/to/dataset --report report.html
```

1. Install. The development version: `pip install git+https://github.com/Serdar1048/seglint.git`.
2. `seglint demo` builds a small synthetic dataset with planted defects, checks it and writes
   `demo/report.html`: a report to look at before you use your own data.
3. `seglint check` scans your dataset (folders `images/` and `masks/`) and writes the report.

Masks stored as 0/255 need `--binary`; masks named other than `<image>_mask`,
`<image>_segmentation` or `<image>_gt` need `--mask-suffix`. The full walk-through, with the
supported folder layouts and a complete example on ISIC 2018, is in
[docs/usage.md](docs/usage.md).

## What it checks

| Family | Codes | Looks for |
|---|---|---|
| Structure | S001-S008 | Files that do not pair up, unreadable files, image and mask of different sizes, class values outside your list, RGB or JPEG masks, EXIF rotation that may not match the mask. |
| Absurd on its own | T001, T005, T006 | An empty mask, a nearly empty mask, a mask covering (almost) the whole image. |
| Splits | T002, T004 | A class missing or very rare in one split; a split whose class mix differs from train. |
| Geometry | G001-G003 | A class broken into many parts, tiny specks, small holes. |
| Extreme for this dataset | R001-R004 | Area, position, shape or object count far from what is normal in this dataset. |
| Duplicates and leakage | L001-L004 | Identical and near-duplicate images (also mirrored or rotated), the same image in two splits, duplicate pairs whose masks disagree. |

Each check, its threshold, how it was measured and its known weak spot:
[docs/checks.md](docs/checks.md). Two dataset-profile checks (G004 border contact, T003 image
size) and one experimental check (G005 jagged outline) are off by default.

## What it cannot catch

- **Errors that are visible only against the image.** A shifted mask, a mildly grown or shrunk
  mask, a coarse polygon or the mask of another image look like normal masks. In the controlled
  benchmark these damage kinds ranked at chance level (AUROC 0.42-0.50,
  [benchmarks.md, "Headline"](docs/benchmarks.md#headline)). This is by design: seglint does not
  judge the image content.
- **Cropped duplicates.** Near-duplicates are found less often the more they are cropped: on ISIC
  images 95% at 1% per side, 72% at 2%, 43% at 3%, 11% at 5%
  ([checks.md, "Known limitations"](docs/checks.md#known-limitations-per-check)).
- **Specks next to ignore pixels.** A small component that touches an ignore pixel is not counted
  as a speck: it is usually a piece that a void band cut off. Where a void band outlines every
  object, specks inside the band are not found
  ([benchmarks.md, "Post-hoc change: ignore pixels"](docs/benchmarks.md#post-hoc-change-ignore-pixels-made-after-the-voc-run-not-pre-registered)).
- **Masks that are unusual on purpose.** Relative checks compare a mask with the rest of the
  dataset; they assume that defects are a minority.

## How to read results

A **finding is a suspicious sample, not a confirmed error**. Open the image and the mask and
decide. ERROR means a file, structure or leakage problem; WARNING a likely defect; **INFO is
worth a look but has low priority**. The report's first page separates **definite defects**
(missing files, empty masks and similar, never cut by `--budget`) from **samples to review**
(heuristic limits and dataset-relative findings). How to read every part of the report:
[docs/report.md](docs/report.md).

## Validation

Everything below is in [docs/benchmarks.md](docs/benchmarks.md) and
[docs/checks.md](docs/checks.md), with the exact commits and commands.

- **Synthetic data:** in our synthetic tests every T/G check flagged all injected defects, and
  none of the 1200 clean synthetic samples was flagged ([checks.md, "Cross-check summary"](docs/checks.md#cross-check-summary-synthetic-10-seeds-120-clean--46-injected-samples-each)).
  Synthetic distributions are tighter than real ones.
- **ISIC 2018 Task 1 (2594 masks):** 21.2% of the samples have at least one finding, 5.0% a
  WARNING. These are **flag rates, not false-alarm rates**: ISIC has its own annotation problems,
  and a flag may be right
  ([benchmarks.md, "Flag rates next to ISIC"](docs/benchmarks.md#flag-rates-next-to-isic)).
- **Pre-registered controlled damage test** (expectations committed before the run; 300 ISIC
  masks, 30 of them damaged per variant): the expectation held for **32 of 34** measurable
  variants ([benchmarks.md, "Headline"](docs/benchmarks.md#headline)). Code changes made after
  this run are listed in [benchmarks.md, "Post-hoc changes after the final benchmark"](docs/benchmarks.md#post-hoc-changes-after-the-final-benchmark-post-hoc-1-not-part-of-the-pre-registered-test)
  (and the second round that follows it).
  - Ranked high in this test: empty, image-filling, holed, speckled and fragmented masks, and
    masks moved far from their place (AUROC lower bounds 0.82-0.96).
  - Not separated from undamaged masks: shift, mild grow or shrink, coarse polygons, smooth boundary changes, another
    image's mask (AUROC 0.42-0.50), and heavy grow or shrink on ISIC, whose lesion sizes vary
    too much.
- **Negative results:** the jagged-outline check G005 measured at chance level (AUROC 0.48-0.52)
  and is off by default ([checks.md, "Evidence status"](docs/checks.md#evidence-status-per-check-final-perturbation-benchmark-v01-defaults)).
- **External reference (post-hoc):** of 4 ISIC masks that Xu and Hwang
  ([arXiv:1807.06466](https://arxiv.org/abs/1807.06466)) excluded as fragmented, 3 are at ranks 1, 3 and 6 of the `--budget 30` review list and the 4th has only INFO
  findings (rank 115); a small, post-hoc check, not a recall estimate ([benchmarks.md, "External reference check"](docs/benchmarks.md#external-reference-check-post-hoc)).
- **Precision has not been established:** how many of the flagged samples are really wrong is not
  known. No test with an independent labeller has been done.
- A second, non-medical dataset (Pascal VOC) exposed a false-alarm source around ignore pixels,
  which was fixed; details in [docs/benchmarks.md](docs/benchmarks.md#post-hoc-change-ignore-pixels-made-after-the-voc-run-not-pre-registered).

## Runtime

Time depends mostly on image size: the scan reads every image for the duplicate checks. One
machine (Windows 11, 20 logical cores, Python 3.13, 8 workers), median of 3 runs
([benchmarks.md, "Runtime"](docs/benchmarks.md#runtime)):

| Dataset | Scan | Report |
|---|---:|---:|
| ISIC 2018 Task 1, 2594 JPEGs up to about 4500x6700 px | 184.67 s | 45.35 s |
| Synthetic, 9999 small PNGs | 26.42 s | 1.01 s |

## Configuration

Most datasets need only command-line options. To keep settings with the dataset or change a
threshold, put a `seglint.toml` next to it:

```toml
mask_suffix = "_mask"

[classes]
0 = "background"
1 = "lesion"

[thresholds]
small_hole_warn_area_frac = 0.004   # G003: WARNING only from 0.4% of the class area
```

Command-line options override your file, which overrides values written by `seglint calibrate`,
which override the defaults. `seglint check <DATASET> --explain-config` prints every value and
its source. All keys, `seglint calibrate` and the sensitivity presets:
[docs/configuration.md](docs/configuration.md). Every option: [docs/cli.md](docs/cli.md).
Python API: [docs/api.md](docs/api.md). Problems: [docs/faq.md](docs/faq.md).

## Roadmap

- Change thresholds in the report and see the result live (a planned `serve` command).
- A GitHub Action and a pre-commit hook.
- Experimental checks that look at the image (mask-image agreement).
- Validation on more datasets (for example BUSI, breast ultrasound).
- A precision measurement with an independent labeller.

## Related work

Tools such as cleanlab find label errors from a trained model's predictions. seglint works
before any model exists and needs none; the two are complementary: cleanlab can catch errors
that need the image, seglint flags suspicious masks without training. A comparison with other
tools: [docs/related-work.md](docs/related-work.md).

## Citation and acknowledgments

The measurements use the ISIC 2018 Task 1 data, of which only measured numbers appear here.
ISIC 2018 data are distributed by the ISIC archive under its own terms; this repository contains
no ISIC data. If you use the data, cite:

- N. Codella et al., "Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by
  the International Skin Imaging Collaboration (ISIC)", 2019,
  [arXiv:1902.03368](https://arxiv.org/abs/1902.03368).
- P. Tschandl, C. Rosendahl, H. Kittler, "The HAM10000 dataset, a large collection of
  multi-source dermatoscopic images of common pigmented skin lesions", Scientific Data 5, 180161
  (2018), [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161).

## License

MIT, see [LICENSE](LICENSE).
