# Troubleshooting

Docs: [Getting started](usage.md) · [Reading the report](report.md) · [Configuration](configuration.md) · [Commands](cli.md) · [Python API](api.md) · [Checks](checks.md) · [Benchmarks](benchmarks.md) · [Troubleshooting](faq.md) · [Related work](related-work.md) · [README](../README.md)

Each entry: what you see, why, and what to do.

- [Every sample is S001 / S002 (image without a mask, mask without an image)](#every-sample-is-s001--s002)
- [Every mask is "empty" (T001) and a note mentions 0 and 255](#every-mask-is-empty-t001-and-a-note-mentions-0-and-255)
- ["could not detect the dataset layout"](#could-not-detect-the-dataset-layout)
- [My masks are colour images (S006)](#my-masks-are-colour-images-s006)
- [Palette PNG masks: which value is the class?](#palette-png-masks-which-value-is-the-class)
- [My void value is not 255, or 255 is a real class](#my-void-value-is-not-255-or-255-is-a-real-class)
- [Too many findings](#too-many-findings)
- [The scan is slow](#the-scan-is-slow)
- [The report is very large](#the-report-is-very-large)
- [Exit code 141 when piping the output](#exit-code-141-when-piping-the-output)
- ["unknown config keys"](#unknown-config-keys)
- [A note says some files were not used](#a-note-says-some-files-were-not-used)

## Every sample is S001 / S002

**You see:** every image is reported as "image has no matching mask file" (S001) and every mask
as "mask has no matching image file" (S002).

**Why:** seglint pairs an image and a mask by file name. `img1.jpg` matches `img1.png`,
`img1_mask.png`, `img1_segmentation.png` and `img1_gt.png`. Any other naming does not match.

**Fix:** give the part of the mask name that follows the image name:

```
seglint check <DATASET> --mask-suffix _label
```

for masks named `img1_label.png`. `seglint stats <DATASET>` shows the number of readable pairs
without running the checks, so you can try suffixes quickly.

## Every mask is "empty" (T001) and a note mentions 0 and 255

**You see:** `note: All sampled masks contain only 0 and 255. 255 is treated as 'ignore' by
default; if 255 means foreground, run with --binary.`, and an empty-mask WARNING (T001) on
(nearly) every sample.

**Why:** 255 is the default ignore value (void pixels, as in Pascal VOC). In a 0/255 mask the
object is 255, so seglint skips it and sees only background.

**Fix:**

```
seglint check <DATASET> --binary
```

`--binary` reads 255 as class 1 and every other value as 0. The note is information, not a
finding; it does not appear when you set `--binary` or `--ignore-index`.

## "could not detect the dataset layout"

**You see:** `error: could not detect the dataset layout under ...` and exit code 2.

**Why:** seglint expects the folders `images/` and `masks/` (optionally with one subfolder per
split inside each), or `<split>/images` and `<split>/masks`.

**Fix:** move the files into that layout, or name the two folders directly:

```
seglint check --images path/to/images --masks path/to/masks
```

The layouts are shown in [usage.md](usage.md#folder-layouts).

## My masks are colour images (S006)

**You see:** S006 "unexpected mask mode" on RGB masks, and no geometric findings for them.

**Why:** an RGB mask has no class ids until colours are mapped to classes.

**Fix:** write the colour of every class into a JSON file and pass it:

```json
{"0": [0, 0, 0], "1": [255, 0, 0], "2": [0, 255, 0]}
```

```
seglint check <DATASET> --palette palette.json
```

Colours that are not in the file become the ignore value.

## Palette PNG masks: which value is the class?

**You see:** masks that look coloured in an image viewer, but no S006.

**Why:** a palette (indexed) PNG stores one index per pixel plus a colour table. seglint reads
the index as the class id; the colours are not used. The report draws such a mask with its own
palette.

**Fix:** nothing to do if the indices are your class ids. Declare them with
`--classes classes.json` so that any other value is reported (S005).

## My void value is not 255, or 255 is a real class

**Why:** pixels equal to the ignore index (default 255) are skipped by every mask check.

**Fix:** set the value your dataset uses for void pixels:

```
seglint check <DATASET> --ignore-index 254
```

If 255 is a real class, choose an ignore index that never appears in your masks.

## Too many findings

Check these in order:

1. **Are the masks read correctly?** Many T001 (empty) or S005 (unknown value) findings usually
   mean a missing `--binary`, `--ignore-index` or `--classes`.
2. **Read this first notice.** When one relative check flags more than 20% of the samples, the
   report starts with "Read this first: the 'normal' of this dataset may be unusual". The
   relative checks assume that defects are a minority; if most masks share a property, the
   "normal" moves.
3. **Fewer relative findings:** `--sensitivity relaxed` (k = 5.0 instead of 3.5).
4. **A fixed-length list:** `--budget 30` lists every definite defect plus the 30 most
   suspicious other samples.
5. **A check that does not fit your data:** skip it with `--ignore G001`, or change its threshold
   in seglint.toml ([configuration.md](configuration.md#all-keys)). Every check's known weak
   spot is in [checks.md](checks.md#known-limitations-per-check) and in the report's "Checks
   reference" tab.

## The scan is slow

**Why:** pass 1 reads every mask and every image (the images for the duplicate checks and the
size checks). Large photos dominate: on ISIC 2018 Task 1 (2594 JPEGs of up to about 4500x6700
px) the scan took 184.67 s with 8 workers and the report 45.35 s
([benchmarks.md, "Runtime"](benchmarks.md#runtime)).

**Fix:**
- `--workers N` reads samples in N processes (default 1). Use about the number of CPU cores.
- `--select` / `--ignore` do not skip reading the images; image size is the main cost.

## The report is very large

**You see:** `hint: report is X MB; use --max-examples N to shrink it` (printed above 10 MB).

**Fix:** `--max-examples 10` keeps at most 10 example cards (with images) per check; all
findings stay in the tables. `--budget` does not shrink the report (it adds a review list). See
[report.md](report.md#a-smaller-report).

## Exit code 141 when piping the output

**You see:** `seglint check <DATASET> --report r.html | head -1` stops early and the exit code is
141.

**Why:** the program reading the output (`head`) closed the pipe. 141 is the usual code for a
closed pipe (128 + SIGPIPE). seglint writes `--report` and `--json` files before printing, so
they are complete. In Windows PowerShell, `| Select-Object -First 1` behaves the same way and
shows no error.

**Fix:** nothing; it is not a failure. Do not pipe when you need the exit code 0 / 1 / 2 (for
example in CI).

## "unknown config keys"

**You see:** `error: unknown config keys: ...` and exit code 2.

**Why:** a key in `seglint.toml` (or `[tool.seglint]` in pyproject.toml) is misspelled or not a
seglint key. seglint stops instead of ignoring it.

**Fix:** compare with the key tables in [configuration.md](configuration.md#all-keys).
`seglint check <DATASET> --explain-config` prints every key seglint knows.

## A note says some files were not used

**You see:** for example `note: 2 image(s) have more than one mask file: img4: used img4.png,
not used img4_mask.png; ... Hint: only one mask per image is read; merge masks or use separate
runs.`, or the same for one image name with several extensions.

**Why:** images and masks are paired by name. When several files have the same pairing name
(`img4.png` and `img4_mask.png` as masks of `img4.jpg`, or `img4.jpg` and `img4.png` as images),
seglint uses the first in sorted order and leaves the others out. The note lists the count and up
to 3 examples. It is information, not a finding: it changes no count, no exit code and no review
list. It also appears at the top of the report's Overview tab; `-q` hides it in the terminal.

**Fix:** merge several masks of one image into one class-index mask, or check the files in
separate runs; rename or remove duplicate image files.
