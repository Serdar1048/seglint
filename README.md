# seglint

**A health check for segmentation masks that never needs a model or the images' content.**

[![CI](https://github.com/Serdar1048/seglint/actions/workflows/ci.yml/badge.svg)](https://github.com/Serdar1048/seglint/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](pyproject.toml)
<!-- PyPI badge: add once the package is published on PyPI. -->

## What it is, and what it isn't

seglint looks at segmentation **masks** (and their files) before you train anything. It lists
samples that are *suspicious*:

- **Absolute problems:** a definite or near-certain defect, such as a missing, unreadable or
  wrongly sized file, an empty mask, or a mask that is (almost) empty or fills (almost) the
  whole image.
- **Relative problems:** a mask that is extreme for *this* dataset in area, position, shape or
  number of parts, or that has holes, specks or many fragments. Thresholds come from the
  dataset itself (median and spread).
- **Dataset hygiene:** byte-identical and near-duplicate images, also across train/val/test,
  and duplicate pairs whose masks disagree.

It does **not** compare a mask with its image. A mask that is shifted, slightly grown or shrunk,
drawn as a coarse polygon, or belongs to another image looks like a normal mask on its own, and
seglint does not find it. The benchmark below measures this (AUROC 0.42-0.50, i.e. chance). It
is not a replacement for model-based label-error tools; it runs before them.

## Install

```bash
pip install git+https://github.com/Serdar1048/seglint
```

For development (from a clone):

```bash
pip install -e ".[dev]"
```

Python 3.10-3.12. For compressed COCO RLE masks, also install the optional `coco` extra
(pycocotools). Release notes: [CHANGELOG.md](CHANGELOG.md).

## 30-second quickstart

```bash
seglint demo
```

This builds a small synthetic dataset with 10 planted defects (no download, no network). It then
checks the dataset, writes an HTML report, and lists the planted defects next to what seglint
reported. It takes a few seconds. Every planted defect is reported by its expected check. The report
of this demo is [docs/sample_report.html](docs/sample_report.html):

![The seglint report for the demo dataset](docs/img/sample_report.png)

On your own data (`data/{train,val}/{images,masks}`, or `--images DIR --masks DIR`):

```bash
seglint check data/ --report report.html     # one offline HTML file
seglint check data/ --budget 30              # all absolute findings + the 30 most suspicious uncertain samples
seglint check data/ --sensitivity strict     # strict (k=2.5) | balanced (k=3.5, default) | relaxed (k=5.0)
seglint calibrate data/ -o seglint.toml      # write thresholds + frozen statistics, with comments
seglint check data/ --explain-config         # every effective setting and where it comes from
```

Other inputs: `--mask-suffix _segmentation`, `--binary` (0/255 masks), `--format coco
--coco-json FILE`, `--workers N`, `--select/--ignore IDS`. Exit code: 1 when a finding reaches
`--fail-on` (default `error`), 2 on usage or input errors, 0 otherwise. If the reader of the
output stops early (`seglint check data/ | head -1`), seglint stops quietly with exit code 141
(128 + SIGPIPE, the usual Unix code for a closed pipe; 1 is kept for findings). The report and
JSON files are written before anything is printed.

## What it checks

Full catalogue with measurements: [docs/checks.md](docs/checks.md).

**Budget class:** absolute findings are never cut by `--budget`. Uncertain findings are limited
by it.

| Checks | What they find | Budget class | Evidence |
|---|---|---|---|
| S001-S008 | missing mask or image, size mismatch, unreadable file, unknown class value, unexpected mask mode, EXIF orientation, lossy mask format | absolute | synthetic tests |
| T001 | empty mask | absolute | measured |
| T005 / T006 | near-empty mask / mask filling the image | absolute for WARNING (< 0.01% / >= 99%), uncertain for INFO | T006 measured; T005 not directly |
| T002, T004 | class missing or rare in a split; class mix drift between splits | per split | synthetic tests |
| G001, G002, G003 | too many fragments, specks, small holes (fixed, heuristic thresholds) | uncertain | measured |
| R001-R004 | area, position, shape, object count extreme for this dataset | uncertain | R002 measured (relocation); R001 weak on ISIC |
| L001-L004 | identical or near-duplicate images (also across splits), duplicates with different masks | hygiene | synthetic tests |
| G004, T003 | border contact, image-size spread | dataset profile (information only) | no ranking value measured |
| G005 | jagged boundary | off by default (`--experimental`) | chance level |

The image-mask alignment check (M001) is out of scope for v0.1 and not implemented.

## What it finds, measured

From a **pre-registered** controlled perturbation benchmark (design and expectations committed
before the run; seglint `ba5a682`, v0.1 defaults).
- **Data:** 300 ISIC 2018 Task 1 masks. In the primary "realistic" layout, 30 are damaged on
  purpose and 270 are untouched.
- **AUROC:** how well the ranking separates damaged from untouched masks (0.5 = chance); the
  95% bootstrap lower bound is shown.
- **Details:** all levels, a 50%-damaged layout and a partial check on Oxford-IIIT Pet are in
  [docs/benchmarks.md](docs/benchmarks.md#final-perturbation-benchmark-results).

| Damage (heaviest measured level) | Caught? | Lower 95% bound of AUROC | Main check |
|---|---|---|---|
| empty mask | yes | 0.95 | T001 |
| mask filling the image | yes | 0.94 | T006 |
| holes inside the mask | yes | 0.84-0.94 (3-30 holes) | G003 |
| specks outside the mask | yes | 0.91-0.96 (3-30 specks) | G002, G001, R004 |
| mask cut into 5-40 pieces | yes | 0.94-0.96 | R004, G001, G002 |
| mask moved by 1-1.5 lesion sizes | yes | 0.82-0.94 | R002 (relative) |
| mask moved by half a lesion size | partly | 0.68 | R002 |
| mask grown by 25-50% of its size | no on ISIC | 0.47-0.51 | T006 on a few |
| mask shrunk by 25% of its size | no on ISIC (partly on Pet: 0.70, 0.65 after v0.1.1) | 0.42 | - |
| shift, grow/shrink by 2-10%, coarse polygon, another image's mask, smooth roughening | no (by design) | upper bounds <= 0.58, AUROC 0.42-0.50 | - |

- **Untouched masks** in the same runs: 3-4% get a WARNING and 10-20% any finding on ISIC, 0-1%
  and 3-9% on Pet. These are flag rates on real data with its own defects, not false-alarm rates.
- **Post-hoc changes (v0.1.1, v0.1.1b, v0.1.1c).** These were made after the test: the budget
  rule, a majority notice, R001 on a logit scale, and the budget classes. They were re-measured
  on the same data and are labelled as outside the pre-registered test in
  [docs/benchmarks.md](docs/benchmarks.md#post-hoc-changes-v011-not-part-of-the-pre-registered-test).
  On ISIC every AUROC above is unchanged.
  - With `--budget 30`, every perturbed empty or image-filling mask is in the list (v0.1: 73% /
    63%).
  - The list stays 30-32 rows for the other kinds.

### Known limits

- **Errors visible only against the image are out of scope.** This covers shift, mild
  dilation/erosion, coarse polygons, wrong masks and smooth roughening. An earlier blind test (60
  masks, one reviewer, older defaults) found no evidence that the flags separate masks a person
  judged problematic (27% vs 20%, intervals overlap).
- **Evidence is limited.**
  - One base dataset (ISIC 2018 Task 1) and a partial check on Oxford-IIIT Pet (binary pet
    masks).
  - No test with an independent labeller has been done.
  - Most fixed thresholds were chosen on ISIC.
- **Relative checks assume defects are a minority.**
  - They also need 50 samples (30 per class; otherwise they are skipped with a notice).
  - A dataset of very varied objects makes "normal" wide and these checks quiet. For example, on
    ISIC R001 flags no area as extreme.
  - As an extra safeguard, seglint prints a notice when one relative check flags more than 20% of
    the samples. Findings and exit code are unchanged.
- **Position (R002)** is only informative when objects sit in a consistent place across the
  dataset (ISIC lesions are centred). For objects that can be anywhere, such as satellite
  images, it says nothing.
- **Leakage search** misses copies cropped by 2% per side or more, and transforms beyond the 8
  flips and rotations.
- **G001-G003 findings can be cut by `--budget`.** Their thresholds are heuristic, so the budget
  limits them. They are still reported as WARNING findings.

## Configuration

- `seglint calibrate data/ -o seglint.toml` writes the dataset's statistics and proposed
  thresholds, each with a plain-English comment.
  - With that file, `seglint check --config seglint.toml` judges new data against the frozen
    statistics.
  - Text above the generated marker is yours and survives a re-run.
- Precedence: command-line flags > your keys in `seglint.toml` > values written by `calibrate` >
  built-in defaults.
- `seglint check ... --explain-config` prints every effective value with its source.
- A `[tool.seglint]` table in `pyproject.toml` works as well. Details:
  [docs/checks.md](docs/checks.md) ("`seglint calibrate`, sensitivity, budget and config
  precedence").

## Python API

```python
import seglint

result = seglint.check("data/", budget=30)
print(result.summary["by_check"], result.failed)
result.write_report("report.html")

seglint.calibrate("data/").write_toml("seglint.toml")
```

The CLI is built on this API: the same options, defaults and findings. Reference:
[docs/api.md](docs/api.md).

## Related work

Model-based tools such as cleanlab find label errors from a trained model's predictions. They can
catch errors that need the image, which seglint cannot, but they need a model first. seglint is
complementary: it runs before training, without a model, and focuses on mask files and mask
geometry. Dataset frameworks such as Datumaro validate class statistics. Tools such as FiftyOne
Brain and fastdup find duplicate images, partly with embeddings. In our survey we found no
general, pip-installable, model-free linter focused on segmentation masks; that statement is
limited to the search described in [docs/related-work.md](docs/related-work.md).

## Contributing

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest                       # fast: skips tests marked slow
pytest --runslow --cov       # everything, as CI runs it (coverage gate 80%)
python scripts/make_sample_report.py   # after a change to the checks or the report
```

Use Conventional Commits. CI runs on ubuntu and windows with Python 3.10, 3.11 and 3.12. Every
number in the README and the docs must come from a measurement in the repository.

## License

MIT, see [LICENSE](LICENSE).
