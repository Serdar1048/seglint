# Getting started

Docs: [Getting started](usage.md) · [Reading the report](report.md) · [Configuration](configuration.md) · [Commands](cli.md) · [Python API](api.md) · [Checks](checks.md) · [Benchmarks](benchmarks.md) · [Troubleshooting](faq.md) · [Related work](related-work.md) · [README](../README.md)

seglint checks the masks of a segmentation dataset and lists the samples that look suspicious.
It needs no model and no GPU, and it never judges the image content. This page takes you from
installation to a report on your own data.

- [Install](#install)
- [See a report without any data: seglint demo](#see-a-report-without-any-data-seglint-demo)
- [Check your own dataset](#check-your-own-dataset)
- [Folder layouts](#folder-layouts)
- [How masks are read](#how-masks-are-read)
- [Example: ISIC 2018 Task 1](#example-isic-2018-task-1)
- [Common recipes](#common-recipes)
- [What is not supported](#what-is-not-supported)

## Install

```
pip install seglint
```

Python 3.10 or newer. The development version from GitHub:

```
pip install git+https://github.com/Serdar1048/seglint.git
```

COCO files with compressed RLE masks also need `pycocotools`: `pip install "seglint[coco]"`.

Check the installation:

```
seglint --version
```

## See a report without any data: seglint demo

```
seglint demo --out demo
```

This builds a small synthetic dataset (56 masks with 10 planted defects), checks it and writes:

- `demo/report.html`: the HTML report; open it in a browser;
- `demo/demo_answer_key.json`: the planted defects, so you can compare them with the report;
- `demo/results.json`: the same results as JSON;
- `demo/data/`: the dataset itself, in layout A (see below).

The terminal shows a table "Planted defects" with each defect and whether it was reported. No
download and no network are needed. Without `--out` the files go to a new temporary folder,
whose path is printed at the end.

## Check your own dataset

```
seglint check <DATASET> --report report.html
```

`<DATASET>` is the folder that holds your images and masks (layouts below). seglint prints a
summary table and writes the report. Open the report and start with its first page, "Where to
start" ([report.md](report.md) explains every part).

Before the first full run, answer three questions about your masks; each answer is one option:

| Question | If yes | Option |
|---|---|---|
| Are masks named differently from their images (other than `_mask`, `_segmentation`, `_gt`)? | tell seglint the suffix | `--mask-suffix _label` |
| Do masks hold only 0 (background) and 255 (object)? | read 255 as the object | `--binary` |
| Is the void / unlabelled value something other than 255? | give the value | `--ignore-index 0` |
| Do you know the class list? (recommended) | values outside it are reported (S005) | `--classes classes.json` |

`classes.json` is a JSON object from class id to name, or a list of names in id order:

```json
{"0": "background", "1": "lesion"}
```

`seglint stats <DATASET>` prints the number of samples, the splits and a class histogram
without running the checks: a quick way to see whether the layout and the options are right.

## Folder layouts

seglint finds the layout by itself; `--layout A|B|C` forces one. Images and masks are paired by
file name: `img1.jpg` goes with `img1.png`, or with `img1<suffix>.png` when the mask has a suffix.
Subfolders inside `images/` are allowed if `masks/` has the same subfolders.

**C: one folder of images, one of masks** (no splits)

```
dataset/
  images/  img1.jpg  img2.jpg ...
  masks/   img1.png  img2.png ...
```

```
seglint check dataset
```

Images and masks somewhere else? Name both folders instead of a root:
`seglint check --images path/to/images --masks path/to/masks`.

**A: one folder per split**

```
dataset/
  train/  images/ ...  masks/ ...
  val/    images/ ...  masks/ ...
```

**B: one subfolder per split inside images/ and masks/**

```
dataset/
  images/  train/ ...  val/ ...
  masks/   train/ ...  val/ ...
```

With splits (A and B), the split checks run (T002 class missing in a split, T004 class mix
differs between splits) and duplicates across splits are reported as leakage (L003).

**COCO JSON** (instance annotations, rasterized into class masks)

```
seglint check --format coco --coco-json annotations.json --images path/to/images
```

Without `--images`, seglint looks for an `images/` folder next to the JSON file, then the JSON
file's own folder. Category ids become classes 1..N in ascending id order (0 is background);
crowd regions become ignore pixels; annotations without a segmentation are skipped.

Image and mask files: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`. Hidden and
system files (`._*`, `.DS_Store`, `__MACOSX/`, `Thumbs.db`, `desktop.ini`) are skipped and
counted.

## How masks are read

- **Single-channel masks** (8- or 16-bit grayscale PNG or TIFF): each pixel value is a class id.
- **Palette PNG** (indexed colour): the palette index is the class id; the colours themselves do
  not matter.
- **0/255 masks:** by default 255 is the ignore value, so the object would be skipped. Add
  `--binary` to read 255 as class 1 and everything else as 0. When all sampled masks hold only 0
  and 255 and you did not set `--binary` or `--ignore-index`, seglint prints a note saying so.
- **Ignore value** (default 255): pixels with this value are skipped by every mask check.
  Change it with `--ignore-index`.
- **Background** (default class 0): it has no objects of its own, so the geometric and relative
  checks skip it. `--background -1` means "no class is background".
- <a id="rgb-colour-masks"></a>**RGB colour masks:** pass a palette, a JSON object from class id
  to RGB colour, for example `{"0": [0, 0, 0], "1": [255, 0, 0]}`, with `--palette palette.json`.
  Colours not in the palette become the ignore value. Without a palette an RGB mask is reported
  as S006 and not analysed.
- **JPEG masks** are read but reported (S008): compression changes pixel values near edges.

## Example: ISIC 2018 Task 1

ISIC 2018 Task 1 (skin lesion segmentation) has 2594 dermoscopy photos and one mask per photo,
named `ISIC_0000000.jpg` and `ISIC_0000000_segmentation.png`, with values 0 and 255. The data is
not part of this repository; [benchmarks.md](benchmarks.md#getting-the-data) explains where to
get it. Put the two folders under one root:

```
isic2018/
  images/  ISIC_0000000.jpg ...
  masks/   ISIC_0000000_segmentation.png ...
```

```
seglint check isic2018 --mask-suffix _segmentation --binary --workers 8 --budget 30 --report isic_report.html
```

- `--mask-suffix _segmentation`: the mask name is the image name plus `_segmentation` (seglint
  also tries this suffix by itself; giving it keeps the command explicit).
- `--binary`: 255 is the lesion, 0 the skin.
- `--workers 8`: read the masks in 8 processes.
- `--budget 30`: next to all definite defects, list the 30 most suspicious other samples.

The scan reads every image (for the duplicate checks), so large photos take time; measured
times are in [benchmarks.md](benchmarks.md#runtime).

## Common recipes

| Goal | Command |
|---|---|
| A short list to review by hand | `seglint check <DATASET> --budget 30 --report report.html` |
| More or fewer relative findings | `--sensitivity strict` (more) or `--sensitivity relaxed` (fewer) |
| Faster on many cores | `--workers 8` |
| Run only some checks | `--select G002,G003` or skip some with `--ignore L` |
| Fail a CI job on warnings too | `--fail-on warning` (exit code 1 when a finding reaches it) |
| A smaller report | `--max-examples 10` (example cards per check) |
| Machine-readable results | `--json results.json` |
| Image, mask and overlay files of the examples | `--export-examples examples/` |
| Show every effective setting and its source | `--explain-config` |

A check id selects one check (`G002`), a letter selects a family (`L` = all L checks).
`--budget` and `--sensitivity` are explained in [configuration.md](configuration.md#sensitivity);
every option is listed in [cli.md](cli.md). The same checks are available from Python:
`seglint.check(...)` ([api.md](api.md)).

Exit codes: 0 = no finding reached `--fail-on` (default: ERROR); 1 = at least one did; 2 = a
usage or input problem. A finding is a suspicion, so exit code 1 does not prove an error.

## What is not supported

- **More than one mask per image** (one file per instance or per class): only one mask per
  image is read, the first in sorted file-name order. A note lists how many images have extra
  masks, with up to 3 examples (see [faq.md](faq.md#a-note-says-some-files-were-not-used)).
  Merge the masks into one class-index mask first.
- **Images and masks in the same folder**: put them into `images/` and `masks/`.
- **3D volumes** (NIfTI, DICOM) and video.
- **Two image files with the same name and different extensions** (`img1.jpg`, `img1.png`): only
  one of them is used (the first in sorted order), and the same note says which.
- **Errors that are visible only against the image** (a shifted mask, a coarse polygon, the mask
  of another image): seglint does not look at the image content, by design. See
  [the README](../README.md#what-it-cannot-catch).

Something unexpected? [faq.md](faq.md) lists the common problems with their fixes.
