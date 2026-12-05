# Changelog

All notable changes to seglint are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [0.2.0] - unreleased

### Changed

- **The HTML report is easier to read.** It is still one offline file, and the findings,
  thresholds and ranking are unchanged. New, from top to bottom:
  - a summary card ("12 of 56 samples have at least one suspicious finding") with a bar of
    samples by their most severe finding;
  - "Where to start": up to three sentences, with definite defects kept apart from the
    samples to review;
  - a table of every check that ran: its plain name, counts, the threshold, where that value
    comes from (default, calibrate, your config, command line), and a short description;
  - one list of all findings that can be filtered by severity, check, split, class and file
    name, shown 100 rows at a time;
  - the duplicates and leakage section starts with any leakage across splits;
  - a footer with the command, how to change a threshold, and the image-independence limit;
  - light and dark themes, print and narrow-screen layouts.
- **The mask panel shows the mask as it is stored.**
  - A one-class mask is white on black.
  - A multi-class mask uses its own palette (palette PNG or `--palette`) or a fixed colour per
    class, with a key of the classes in that mask.
  - The ignore index is light gray.
  - The overlay keeps its bright class colours. The duplicate-pair difference panel is
    unchanged.
- Duplicate items in "Where to start" and the leakage notice show the severity that the findings
  carry, split by tier (for example "1 near-identical (WARNING), 2 similar (INFO)").
- When no definite defect is found, the report lists the definite checks that ran and found
  nothing.
- Report wording and layout:
  - the split and class filters are hidden when they cannot filter anything;
  - the strength slider is explained;
  - a per-check k of 0 is shown with the k it falls back to;
  - the samples and findings columns are merged into one.
- **The report is split into tabs.**
  - The first page holds only the summary and "Where to start".
  - `ERROR (n)`, `WARNING (n)` and `INFO (n)` show the findings of one severity, grouped by
    check. Each group shows its example cards first ("N findings, M with images"), 30 at a
    time; the table of all its findings is below them, closed ("Show all N findings as a
    table"). A "view" link in the table scrolls to its card and highlights it.
  - On narrow screens the filters are folded into "Filters" and the image, mask and overlay
    panels are stacked.
  - Further tabs: Review list, Duplicates & leakage, This dataset's normal, Checks reference,
    Reproduce.
  - The selected tab is kept in the URL (`#tab=warning`), so the browser's back button works.
  - The tabs can be used with the keyboard.
  - Without JavaScript and in print, all sections are shown one after another.
  - Card headers show the split only when there is one.
- **New note for masks that hold only 0 and 255.** If `--binary` and `ignore_index` were not
  set, seglint says that 255 is read as "ignore", and that `--binary` reads it as foreground.
  The note appears in the terminal, the JSON warnings and the report. It is not a finding.
- **Timing.** `seglint check` ends with one line such as "Scanned 2594 samples in 41.2 s
  (8 workers); report written in 3.1 s" (not with `-q`). The report shows "scanned in X s" in
  its header and a Timing table (discovery, pass 1, pass 2, total) in the Reproduce tab.
  `Result.timing` holds the same numbers. Timing never changes a finding and is not in the JSON.
- New script (not part of the package): `scripts/time_report.py`, the median time per stage
  over several runs.
- `scripts/prepare_voc.py` arranges Pascal VOC 2012 in layout A. VOC 2012 is now a second,
  pre-registered dataset in docs/benchmarks.md (flag rates only; it has no ground truth).
- `scripts/diagnose_small_masks.py`: flag rates per check in equal-count bins of mask size, hole
  and speck sizes, and a what-if for absolute hole-size floors (analysis only).
- S004 (unreadable file) is listed with the checks that ran. It is emitted while files are
  loaded, so it was missing from that list before.
- Check names and descriptions now come from one source (`seglint/checks/catalog.py`), and a
  test keeps it in step with docs/checks.md. All report text is in `seglint/report/text.py`.
- In "Definite defects", T006 (mask fills the image) carries the note "(an object can
  legitimately fill the image)". Its severity is unchanged.

### Added

- **`--max-examples N`** and the `max_examples` key in seglint.toml: the most example cards per
  check in the report and per check in `--export-examples`. The default (50) is unchanged.
- **A note for files that were not used.** When several mask files pair with one image, or one
  image name exists with several extensions, only one file is used (unchanged: the first in
  sorted order). A note now gives the count, up to 3 examples and a hint, in the terminal (not
  with `-q`), the report's Overview tab, the JSON warnings and `Result.warnings`. It is not a
  finding and changes no count, exit code or review list.
- A report larger than 10 MB prints one hint: "report is X MB; use --max-examples N to shrink
  it" (not with `-q`).
- **A second dataset:** Pascal VOC 2012 (2913 samples, 21 classes, ignore index 255) is measured
  in docs/benchmarks.md with a pre-registration, flag rates next to ISIC, calibrate output and
  runtime. VOC has no ground truth, so these are flag rates, not error rates; it is outside the
  target domain (medical segmentation).

### Fixed (found on a second dataset; a post-hoc behaviour change)

- **Ignore pixels no longer count as specks (G002) or holes (G003).** Found on Pascal VOC 2012,
  whose 255 void band cuts class pixels into islands and leaves void regions inside objects; the
  change was made after that run, so VOC is no test of it.
  - G002: a component next to an ignore pixel (8-neighbourhood) is not a speck.
  - G003: an enclosed region that holds an ignore pixel is not a hole.
  - Both also apply to the relative tier of each check. Thresholds are unchanged.
  - ISIC 2018 results are byte-identical. On VOC, G002 flags 3 samples instead of 930 and G003
    16 instead of 539; every other check is unchanged (docs/benchmarks.md, "Post-hoc change:
    ignore pixels").

### Packaging and cleanup

- The source distribution holds only `src/`, `tests/`, README, LICENSE, CHANGELOG and
  pyproject.toml. Tests that need `scripts/` or `docs/` are skipped when those are missing.
- `rich>=13.0,<16`: rich 13.0 passes the full test suite, 12.6 fails the closed-pipe test.
- Python 3.13 is tested in CI (Ubuntu and Windows) and listed in the classifiers.
- Internal development labels are replaced in the docs and the code; the internal spec, the
  coding-assistant instructions and the Turkish copy of the check reference are no longer in the
  repository.
- Unused functions removed: `hashing.image_hashes`, `png_masks._files`, `review.is_relative`.
- docs/benchmarks.md says which run each G005 AUROC range comes from.
- Fixed: package description (it said seglint never reads the images; the duplicate checks do).

## [0.1.0] - 2026-12-03

First public release. It includes the changes labelled v0.1.1, v0.1.1b and v0.1.1c in
[docs/benchmarks.md](docs/benchmarks.md); those were internal development labels.

### Added

- **Mask health checks that need no model and do not look at the image content**
  ([docs/checks.md](docs/checks.md)):
  - Structural checks S001-S008: missing mask or image, size mismatch, unreadable file, unknown
    class value, unexpected mask mode, EXIF orientation, lossy mask format.
  - Absolute mask checks: T001 empty mask, T005 near-empty mask, T006 mask filling the image.
  - Split checks: T002 class missing or rare in a split, T004 class mix drift between splits.
  - Geometry checks with fixed, heuristic thresholds: G001 fragments, G002 specks, G003 small
    holes.
  - Relative checks R001-R004: area, position, shape and object count that are extreme relative
    to this dataset (median and scaled MAD; R001 on a logit scale).
  - Dataset hygiene L001-L004: byte-identical and near-duplicate images, also across splits, and
    duplicate pairs whose masks disagree.
  - Dataset profile (information only, off as findings by default): G004 border contact, T003
    image-size spread.
- **`seglint check`** for PNG folders and COCO JSON, with:
  - `--select` / `--ignore` and `--workers`;
  - `--fail-on`; the exit codes are 0, 1 (a finding reaches `--fail-on`) and 2 (usage or input
    error). If the reader of the output closes the pipe early (`| head -1`), seglint stops quietly
    with 141 (128 + SIGPIPE), after the report and JSON files are written.
- **Review list:**
  - `--sensitivity strict|balanced|relaxed` (k = 2.5 / 3.5 / 5.0).
  - `--budget N`: all absolute findings plus the N most suspicious uncertain samples. Absolute
    findings are never cut.
  - A notice when one relative check flags more than 20% of the samples.
- **`seglint calibrate`:** writes a commented `seglint.toml` with thresholds and frozen
  reference statistics. Precedence is: command-line flags > your keys > calibrated values >
  defaults. `--explain-config` shows where each value comes from.
- **Output:**
  - an offline, single-file HTML report, with a "what is normal in this dataset" panel and a
    dataset profile;
  - `--json` output;
  - `--export-examples`.
- **`seglint demo`:** a synthetic dataset with 10 planted defects, checked end to end. It needs
  no download and no network.
- **Python API:** `seglint.check`, `seglint.calibrate`, `Result`, `Calibration`. The CLI is
  built on it ([docs/api.md](docs/api.md)).
- **Measurement:** a pre-registered controlled perturbation benchmark on ISIC 2018 Task 1, with a
  partial check on Oxford-IIIT Pet ([docs/benchmarks.md](docs/benchmarks.md)). In the primary
  layout, 32 of the 34 measurable perturbation kinds met their pre-registered expectation.

### Known limits

- **Errors that are only visible against the image are not found.** This covers shift, mild
  grow/shrink, coarse polygons, another image's mask and smooth roughening (AUROC 0.42-0.50).
- **The evidence is limited.** It rests on one base dataset (ISIC 2018 Task 1) and a partial
  check on Oxford-IIIT Pet. No test with an independent labeller has been done.
- **G005 (jagged boundary) is experimental and off by default** (`--experimental`); it measured
  at chance level.
- **Relative checks need data.** They need at least 50 samples and assume that defects are a
  minority.
- **The package is not on PyPI yet.** Install it from GitHub:
  `pip install git+https://github.com/Serdar1048/seglint`.

[0.2.0]: https://github.com/Serdar1048/seglint/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Serdar1048/seglint/releases/tag/v0.1.0
