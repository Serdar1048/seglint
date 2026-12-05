# Related work

Docs: [Getting started](usage.md) · [Reading the report](report.md) · [Configuration](configuration.md) · [Commands](cli.md) · [Python API](api.md) · [Checks](checks.md) · [Benchmarks](benchmarks.md) · [Troubleshooting](faq.md) · [Related work](related-work.md) · [README](../README.md)

Survey done on 2026-12-02 with GitHub/PyPI/web searches for `seglint`,
`segmentation dataset validator` and `mask checker`. Only claims that could be checked
against the tools' own documentation are listed; anything unverified is marked as such.

## Name availability

| Name | PyPI (`/pypi/<name>/json`) | GitHub/web search |
|---|---|---|
| `seglint` | 404, name free | no project with this name found |
| `segmentation-linter`, `mask-checker`, `segmentation-dataset-validator` | 404 | not searched individually |

## Closest tools

| Tool | What it does for segmentation | Needs a trained model? | Relation to seglint |
|---|---|---|---|
| [cleanlab](https://github.com/cleanlab/cleanlab) (`cleanlab.segmentation`) | `find_label_issues(labels, pred_probs)` and per-image label quality scores; finds per-pixel label issues | **Yes**: `pred_probs` of shape `(N, K, H, W)`, ideally out-of-sample via cross-validation ([docs](https://docs.cleanlab.ai/stable/cleanlab/segmentation/filter.html), [tutorial](https://docs.cleanlab.ai/v2.7.1/tutorials/segmentation.html)) | Complementary: seglint runs before any model exists; cleanlab can catch semantic errors seglint cannot. |
| [Datumaro](https://open-edge-platform.github.io/datumaro/latest/docs/command-reference/validate.html) (`datum validate --task-type segmentation`) | Dataset validator that writes a JSON report; thresholds such as `few_samples_thr`, `imbalance_ratio_thr`, `far_from_mean_thr` | No | Closest model-free tool. Focus is class distribution/statistics inside a broad dataset-management framework. The full list of segmentation anomaly types was **not verified**. |
| [FiftyOne Brain](https://docs.voxel51.com/brain.html) | Exact duplicates (file hash), near duplicates (embeddings + threshold), "leaky splits" analysis | Near-duplicate/leak search uses embeddings (a model); exact duplicates do not | Overlaps with seglint's leakage checks (L). Segmentation-mask-specific checks **not found** in its docs. |
| [fastdup](https://github.com/visual-layer/fastdup) | Duplicates, near duplicates, outliers, train/val leaks on image folders | Uses its own feature extractor | Overlaps with leakage checks only; image-level, does not look at masks. |
| [Deepchecks Vision](https://docs.deepchecks.com/dev/vision/auto_checks/train_test_validation/plot_label_drift.html) | Label/image property drift and outliers | No for data checks | Documented label properties cover classification and detection; segmentation support **not confirmed** in the docs we found. |

## Research / one-off code (not general tools)

- [automatic-label-error-detection](https://github.com/mrcoee/automatic-label-error-detection) (arXiv 2207.06104): needs network logits and predicted masks.
- [ProstateSeg_QC](https://github.com/meglaficus/ProstateSeg_QC): rule-based QC (small connected components, zone-sum consistency) for one prostate MRI dataset; closest in spirit, but dataset-specific.

## Takeaway for positioning

No general, pip-installable, model-free linter focused on segmentation masks was found.
Existing options either need model predictions/embeddings (cleanlab, FiftyOne near-dup,
fastdup) or are broad dataset frameworks where segmentation mask geometry is not the focus
(Datumaro, Deepchecks). seglint's niche: structural + geometric + statistical + leakage checks on
masks, CLI/CI-first, before training. This statement is limited to what the searches above found.
