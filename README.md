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
seglint check data/ --budget 30            # all absolute findings + the 30 most suspicious other samples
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
- with `--budget N`, every absolute finding (never cut: S001-S008, T001, WARNING tier of
  T005/T006) plus the N
  most suspicious uncertain samples (relative checks and the heuristic fixed thresholds of
  G001-G003), below-threshold rows marked, and counts of the absolute findings by kind;
- `--review-checks G002,G003` adds a merged "samples to verify by hand" list (top 30 by
  default, `--review-limit N` or `--review-all`); `--export-examples DIR` writes the same panels as
  PNG; the config provenance (value and source) is in a collapsible section.

The header shows only the dataset's folder name unless `--report-full-path` is given.

## What it finds, measured

Final controlled perturbation benchmark, **pre-registered**, v0.1 defaults (seglint `ba5a682`).
Base: 300 ISIC 2018 Task 1 masks. In the primary "realistic" layout 30 of them are damaged on
purpose and 270 are left untouched. AUROC = how well the ranking separates damaged from untouched
masks (0.5 = chance); the interval is a 95% bootstrap interval. Details, all levels, the secondary
layout and a partial check on Oxford-IIIT Pet:
[docs/benchmarks.md](docs/benchmarks.md#final-perturbation-benchmark-results).

The v0.1.1 changes (budget, majority notice, R001 on a logit scale) were made after this test and
re-measured on the same data ([post-hoc section](docs/benchmarks.md#post-hoc-changes-v011-not-part-of-the-pre-registered-test)).
On ISIC every value below is **unchanged** in that re-run. The Pet shrink value is marked where it
differs.

| Damage (heaviest measured level) | Caught? | Lower 95% bound of AUROC (pre-registered) | Main check |
|---|---|---|---|
| empty mask | yes | 0.95 | T001 |
| mask filling the image | yes | 0.94 | T006 |
| holes inside the mask | yes | 0.84-0.94 (3-30 holes) | G003 |
| specks outside the mask | yes | 0.91-0.96 (3-30 specks) | G002, G001, R004 |
| mask cut into 5-40 pieces | yes | 0.94-0.96 | R004, G001, G002 |
| mask moved by 1-1.5 lesion sizes | yes | 0.82-0.94 | R002 (relative) |
| mask moved by half a lesion size | partly | 0.68 | R002 |
| mask grown by 25-50% of its size | no on ISIC | 0.47-0.51 | T006 on a few |
| mask shrunk by 25% of its size | no on ISIC (partly on Pet: 0.70; 0.65 in the v0.1.1 re-run, post hoc) | 0.42 | - |

Untouched ISIC masks in the same runs: 3-4% get a WARNING, 10-20% any finding (flag rates on real
data with its own defects, not false-alarm rates). Pet: 0-1% WARNING, 3-9% any finding.

## Known limits (by design)

seglint never compares a mask with its image. Errors that make a mask wrong **only in relation to
the image** are therefore out of scope for v0.1 (the image-mask alignment check M001 is not
implemented):

- a **shift** of an otherwise correct mask,
- a **dilated** or **eroded** mask (2-10% of its size),
- a **coarse polygon** that covers much more than the object,
- a **wrong mask** (a mask belonging to another image),
- a **smoothly roughened** boundary.

Measured in the final benchmark (v0.1 defaults, ISIC realistic): every one of these sits at
chance, AUROC 0.42-0.50 with upper bounds of 0.58 or less. The earlier blind test (60 masks, one
reviewer, older defaults) found no evidence that the flags separate masks a person judged
problematic (27% vs 20%; [Blind test](docs/benchmarks.md#blind-test-kör-test-on-isic-2018-task-1)).
The old G004 (border contact) used to raise the flag rate of shifted and dilated masks (for example
13% -> 30% for the heaviest shift) but never their AUROC (0.44-0.55). The G005 roughness check is
**off by default** because smooth roughening stays at chance (`--experimental` turns it on).

**Relative checks assume that defects are a minority.** In the pre-registered test, half of a
dataset was damaged (50% image-filling masks). The relative checks shifted their notion of
"normal", and 192 untouched masks got an "area extreme" WARNING.
- **Majority notice (v0.1.1, post hoc), an extra safeguard, not a detection feature.** When one
  relative check flags more than 20% of the samples (`majority_warn_fraction`), the CLI, the JSON
  (`warnings`) and the top of the report say that this dataset's "normal" may be different or
  that a defect may be in the majority.
  - It is a notice only: findings and exit code do not change.
  - It is not shown when the relative checks are skipped (fewer than 50 samples).
  - In the re-run it fired in 3 of 35 half-damaged runs, but not in the image-filling case that
    motivated it: there the logit scale of R001 removed the over-flagging (untouched masks with a
    WARNING: 65% -> 6%).
- **Dilation and erosion.** Large heavy dilation or erosion is not caught on ISIC, because lesion
  sizes vary too much there for an area to be extreme.
- **Position (R002).** It is only informative when objects sit in a consistent place across the
  dataset, as ISIC lesions do (centred). In datasets where the object can be anywhere (for
  example satellite images) it says nothing.

**`--budget` (v0.1.1 / v0.1.1b, post hoc).** The list is "all samples with absolute findings +
the N most suspicious uncertain samples".
- **Absolute** means a definite or near-certain defect, never cut: S001-S008, T001 (empty), and
  the WARNING tier of T005 (near-empty) and T006 (fills the image).
- **Uncertain** covers the relative checks and also G001-G003, whose thresholds are fixed but
  heuristic (v0.1.1b). The budget limits these. Their severity and the exit code are unchanged.
- Before v0.1.1, a defect present in 10% of the masks filled only 63-73% of a 30-row list. In
  the v0.1.1b re-run (post hoc, same data) every perturbed empty or image-filling mask is in the
  list (ISIC: 61 rows, 31 absolute + 30). For the other kinds the list stays at 30-32 rows (v0.1.1
  had up to 69). Numbers in
  [docs/benchmarks.md](docs/benchmarks.md#post-hoc-changes-v011b-not-part-of-the-pre-registered-test).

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
