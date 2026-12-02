# seglint

An **image-independent health check for segmentation masks**. It looks only at the masks (and
their files), never at the pixels of the images, and tells you which samples are *suspicious*:

- **Absolute checks** (fixed rules): missing or unreadable files, size mismatches, empty,
  near-empty or full-image masks, fragmented masks, speckles, small holes.
- **Relative checks** (judged against the rest of *this* dataset): a mask whose area fraction,
  position, shape or object count is extreme relative to this dataset's own median and spread
  (`R001`-`R004`, relative tiers of `G002`/`G003`). A relative finding means "unusual for
  this dataset", **not** "error": a rare but correct mask is exactly what it lists.
- **Dataset profile** (information, not findings): how many masks touch the image border and
  how image resolutions are spread (`G004`/`T003` as findings only with `--include-profile-checks`).
- **Dataset hygiene** (secondary module): byte-identical and near-duplicate images, also across
  splits, and duplicate pairs whose masks disagree (`L001`-`L004`).

> Status: pre-alpha, not on PyPI yet. Install from source.

## Quick start

```bash
pip install -e .[dev]                      # from a clone of this repository
seglint calibrate data/ -o seglint.toml    # optional: write thresholds + frozen statistics
seglint check data/ --report report.html   # one offline HTML file
seglint check data/ --sensitivity strict   # strict (k=2.5) | balanced (k=3.5, default) | relaxed (k=5.0)
seglint check data/ --budget 30            # the 30 most suspicious samples, whatever the thresholds
seglint check data/ --explain-config       # every effective setting and where it comes from
```

Layouts and options: `--images DIR --masks DIR`, `--mask-suffix _segmentation`, `--binary`
(0/255 masks), `--format coco --coco-json FILE`, `--workers N`, `--select/--ignore IDS`,
`--fail-on error|warning|info` (exit code 1 when reached, 2 on usage errors). Config precedence:
CLI flags > your keys in `seglint.toml` > values written by `calibrate` > defaults
(see [docs/checks.md](docs/checks.md), "`seglint calibrate`, sensitivity, budget and config precedence").

## Report

`--report FILE` writes a single HTML file with inline CSS/JS (no network access needed):

- a panel "What is normal in this dataset" (median and normal range per class and measure, the k or
  budget used, and whether frozen calibration statistics were used instead of this dataset's);
- one card per suspicious sample: image | mask | overlay, and a one-line "why flagged" sentence built
  from the numbers (for example `area fraction 91.0%; dataset median 12.0%, normal range
  3.0%-38.0%`);
- near-duplicate pairs as one card per pair (image A | image B | mask A | mask B | mask difference);
- filters by check, severity and split, text search, and a slider that hides relative findings
  below a multiple of the threshold (it can only tighten: findings under the current threshold are
  not in the file);
- with `--budget N`, the list of N rows with below-threshold rows marked;
- `--review-checks G002,G003` adds a merged "samples to verify by hand" list (top 30 by
  default, `--review-limit N` or `--review-all`); `--export-examples DIR` writes the same panels as
  PNG; the config provenance (value and source) is in a collapsible section.

The header shows only the dataset's folder name unless `--report-full-path` is given.

## Known limits (by design)

seglint never compares a mask with its image. Errors that make a mask wrong **only in relation to
the image** are therefore out of scope for v0.1 (the experimental alignment check M001 is not
part of this release):

- a **shift** of an otherwise correct mask,
- a **dilated** or **eroded** mask,
- a **coarse polygon** that covers much more than the object,
- a **wrong mask** (a mask belonging to another image).

Measured evidence (ISIC 2018 Task 1, one dataset; details and caveats in
[docs/benchmarks.md](docs/benchmarks.md)). **These numbers were measured with seglint's earlier
defaults, when G004 (border contact), T003 and G005 were still on.** Most of the shift and relocate
detections came from G004, which is now off by default, so with the current defaults those rates
should be lower; a re-measurement with the new defaults is planned.

- Blind test (60 masks, one reviewer): 8 of 30 flagged and 6 of 30 unflagged masks were labelled
  problematic (27% vs 20%, intervals overlap): no evidence that the flags separate them.
  Several unflagged problematic masks were coarse polygons or masks over the wrong area.
  See [Blind test](docs/benchmarks.md#blind-test-kör-test-on-isic-2018-task-1).
- Controlled perturbation (300 masks, damaged on purpose): at the heaviest level shift is
  detected in 18%, dilate in 24%, wrong mask in 22% of the cases (AUROC 0.55, 0.49, 0.52, i.e.
  about chance), whereas holes (99%, AUROC 0.99) and specks (99%, AUROC 1.00) are found.
  Smooth boundary roughness was not detected by `G005` at any level (AUROC 0.49-0.53); the
  G005 roughness check is therefore **off by default** (`--experimental` turns it on). See
  [Controlled perturbation benchmark](docs/benchmarks.md#controlled-perturbation-benchmark).

Other limits: relative checks need enough samples (50 in total, 30 per class; otherwise they are
skipped with a notice, or use calibrated reference statistics); a dataset made of many different
kinds of objects makes "normal" wide and the relative checks quiet; absolute thresholds are fixed
and provisional. Every number in this repository is a flag rate on the stated data, not proof of
an error. Full catalog with per-check measurements: [docs/checks.md](docs/checks.md).

## Development

```bash
pip install -e .[dev]
seglint version
ruff check . && ruff format --check .
pytest                      # fast: skips tests marked slow
pytest --runslow --cov      # everything, as CI runs it (coverage gate 80%)
```

The default `pytest` run is fast: slow accuracy and integration tests (synthetic datasets with
injected errors, parallel workers, end-to-end report runs) are marked `slow` and skipped. They run
with `--runslow` and always in CI, on ubuntu and windows with Python 3.10, 3.11 and 3.12.

## Related work

See [docs/related-work.md](docs/related-work.md).

## License

MIT
