# Reading the report

Docs: [Getting started](usage.md) · [Reading the report](report.md) · [Configuration](configuration.md) · [Commands](cli.md) · [Python API](api.md) · [Checks](checks.md) · [Benchmarks](benchmarks.md) · [Troubleshooting](faq.md) · [Related work](related-work.md) · [README](../README.md)

`seglint check <DATASET> --report report.html` writes one HTML file. It works offline (no
server, no internet; images are embedded) and can be sent to a colleague as it is. To see one
without your own data, run `seglint demo --out demo` and open `demo/report.html`, or open
[sample_report.html](sample_report.html) (made from the demo data).

- [The one rule: a finding is a suspicion](#the-one-rule-a-finding-is-a-suspicion)
- [Severity: ERROR, WARNING, INFO](#severity-error-warning-info)
- [Tabs](#tabs)
- [Where to start: definite defects and samples to review](#where-to-start-definite-defects-and-samples-to-review)
- [Finding cards and "why it was flagged"](#finding-cards-and-why-it-was-flagged)
- [Review list](#review-list)
- [Duplicates and leakage](#duplicates-and-leakage)
- [This dataset's normal](#this-datasets-normal)
- [Is this finding an error?](#is-this-finding-an-error)
- [A smaller report](#a-smaller-report)
- [Timing](#timing)

## The one rule: a finding is a suspicion

Every finding marks a sample to look at, not a confirmed error. seglint judges masks without
looking at the image content, so it cannot know whether an unusual mask is wrong or just unusual.
Open the image and the mask, then decide.

Many findings are relative: the mask is extreme compared with the rest of **this** dataset
(R001-R004, and the relative tiers of G002/G003). "Extreme" is not the same as "wrong".

## Severity: ERROR, WARNING, INFO

| Badge | Meaning | Examples |
|---|---|---|
| ERROR | A file or structure problem, or leakage between splits | image without a mask (S001), unreadable file (S004), the same image in train and test (L001/L003) |
| WARNING | A likely defect | empty mask (T001), mask covering 99% of the image (T006), 3 or more specks in a class (G002) |
| INFO | Worth a look, lower priority | 1-2 specks that are extreme for this dataset, a mask whose position is unusual (R002) |

Start with ERROR, then WARNING; read INFO when you have time. The exact severity rules of every
check are in [checks.md](checks.md).

## Tabs

| Tab | What it holds |
|---|---|
| Overview | A summary ("N of M samples have at least one suspicious finding"), a bar of samples by their highest severity, and "Where to start" |
| ERROR (n), WARNING (n), INFO (n) | The findings of one severity, grouped by check. Each group shows example cards with image, mask and overlay first, then a table of all its findings ("Show all N findings as a table") |
| Review list | The list made by `--budget N` or `--review-checks` (empty otherwise) |
| Duplicates & leakage | Pairs of identical or near-duplicate images, leakage across splits first |
| This dataset's normal | The median and normal range of every measure the relative checks use, and the dataset profile |
| Checks reference | One row per check: what it looks for, counts, the threshold and where that value comes from |
| Reproduce | The command, how to change a threshold, and the timing table |

The selected tab is kept in the address (`report.html#tab=warning`), so the browser's back
button works and a link can point to one tab. Without JavaScript, and when printed, all sections
are shown one after another.

## Where to start: definite defects and samples to review

The Overview tab sorts the work into up to three sentences:

- **Leakage across splits** (if any): the same image is in more than one split, so evaluation
  scores can look better than they are. Fix these first.
- **Definite defects:** objective problems that are not a matter of judgement: missing or
  unreadable files, size mismatches, unknown class values, empty masks, and the WARNING level of
  near-empty (T005) and image-filling (T006) masks. T006 carries the note "(an object can
  legitimately fill the image)". `--budget` never cuts these.
- **To review:** masks that cross a fixed but heuristic limit (G001-G003) or are extreme
  relative to this dataset (R001-R004). Often a defect, sometimes a correct but unusual mask.

When nothing is found, the report says so and adds that a clean report is not proof of correct
masks (see [what it cannot catch](../README.md#what-it-cannot-catch)).

## Finding cards and "why it was flagged"

A card shows the image, the mask as it is stored (one-class masks white on black, multi-class
masks in their palette colours, ignore pixels light gray) and an overlay. Its sentence says what
was measured and against which limit, for example:

- `class 1 has 3 small hole(s) (<= 94 px); possible annotation gaps (suspicious)` (a fixed limit);
- `class 8 object count 6 is extreme relative to this dataset (median 1 in this class, normal
  range 1-2)` (a relative finding: the value, the dataset median and the normal range).

The filters (severity, check, split, class, file name) narrow the findings table. The slider
"Show only the strongest findings" keeps only relative findings further past their threshold; it
can only narrow the list.

## Review list

Two options build a list of samples to check by hand:

- `--budget N`: first **all** samples with a definite defect (never cut), then the **N** most
  suspicious other samples, ranked by how rare their finding is within its check in this
  dataset. If fewer than N samples cross a threshold, the list is filled with the closest
  samples below the threshold, marked "below threshold". The terminal prints the same list.
- `--review-checks G002,G003`: one row per sample flagged by the named checks, highest severity
  first; `--review-limit` (default 30) or `--review-all` sets its length.

A rarity-based ranking means that a defect present in many samples (say 30 empty masks out of
300) does not fill the list by itself; the definite defects are listed separately for that
reason ([benchmarks.md](benchmarks.md#post-hoc-changes-after-the-final-benchmark-post-hoc-1-not-part-of-the-pre-registered-test)).

## Duplicates and leakage

seglint compares small perceptual fingerprints of the images (not the masks) and lists:

- byte-identical files (L001);
- near-duplicates inside one split (L002) and across splits (L003, leakage), in two tiers:
  "near-identical" (only resized, re-encoded or slightly brighter) and "similar" (a looser match,
  possibly another photo of the same scene); mirrored and rotated copies are found too;
- duplicate pairs whose two masks disagree (L004): the same picture annotated twice in different
  ways.

Copies cropped by 2% or more per side are mostly missed
([checks.md](checks.md#known-limitations-per-check)).

## This dataset's normal

The relative checks compare each mask with this dataset's own statistics: the median and the
normal range (median ± k × a robust spread) of area, position, shape, object count, small-hole
share and speck count, per class. This panel lists them, so you can see why a mask counts as
extreme. It also holds the dataset profile (border contact, image sizes), which is information,
not findings. If the dataset has fewer than 50 usable samples, the relative checks do not run
and a notice (R000) says so.

If one relative check flags more than 20% of the samples, the report starts with "Read this
first": the dataset's "normal" may itself be unusual (for example when most masks share a
defect).

## Is this finding an error?

Honest answer: **seglint cannot tell you, and how often its findings are right has not been
measured.**

- The share of samples a check flags is a **flag rate, not a false-alarm rate**. On ISIC 2018
  Task 1, 21.2% of the samples have at least one finding and 5.0% a WARNING
  ([benchmarks.md, "Flag rates next to ISIC"](benchmarks.md#flag-rates-next-to-isic)); some of
  them are real annotation problems, some are correct masks.
- A small blind test with older defaults (n = 60 ISIC masks, one non-expert reviewer) found no
  evidence that the top flags separate problematic masks from the rest: 8 of 30 flagged and 6 of
  30 unflagged masks were labelled problematic
  ([benchmarks.md, "Blind test"](benchmarks.md#blind-test-on-isic-2018-task-1)).
- In our tests on ISIC 2018 masks damaged on purpose, seglint ranked empty, image-filling,
  holed, speckled and fragmented masks high, and did not separate errors that need the image
  ([README, Validation](../README.md#validation)).

So: definite defects are worth fixing; for the rest, look at the image and decide.

## A smaller report

Example cards embed images, so a large dataset can give a large file. When the report is larger
than 10 MB, seglint prints `hint: report is X MB; use --max-examples N to shrink it`.

- `--max-examples N`: at most N example cards per check (default 50; also `max_examples` in
  seglint.toml). The findings tables stay complete; only fewer cards carry images.
- `--budget N` does **not** shrink the report: it adds the review list (with its own images) and
  leaves every finding in place. Use it to get a shorter list to work through.

## Timing

The header shows "scanned in X s". The Reproduce tab has a Timing table: finding the files,
pass 1 (reading each mask and image), pass 2 (dataset checks), the total, and the number of
workers. The times depend on the machine and never change a finding. The terminal prints the
same in one line: `Scanned N samples in X s (W workers); report written in Y s`. Measured times
on a real dataset are in [benchmarks.md](benchmarks.md#runtime).
