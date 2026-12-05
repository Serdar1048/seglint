# Python API

Docs: [Getting started](usage.md) · [Reading the report](report.md) · [Configuration](configuration.md) · [Commands](cli.md) · [Python API](api.md) · [Checks](checks.md) · [Benchmarks](benchmarks.md) · [Troubleshooting](faq.md) · [Related work](related-work.md) · [README](../README.md)

The Python API runs the same checks, with the same defaults and the same configuration
precedence as the command line. `seglint check` and `seglint calibrate` are thin layers over it:
- arguments override your seglint.toml;
- your seglint.toml overrides calibrated values;
- calibrated values override the built-in defaults.

Public names (`seglint.__all__`): `check`, `calibrate`, `Result`, `Calibration`, `Finding`,
`Severity`, `SeglintError`, `__version__`. The package ships a `py.typed` marker.

The examples below were run against the demo dataset (`seglint demo --out demo`, data in
`demo/data`).

## Check a dataset

```python
import seglint

result = seglint.check("demo/data", budget=30)

print(result.summary["n_samples"], result.summary["by_check"])
for kind in result.summary["absolute_by_kind"]:
    print(kind["samples"], kind["label"], kind["check"])

for f in result.findings[:3]:
    print(f.check_id, f.severity.name, f.sample_id, f.message)

print(result.failed)  # True when a finding reaches fail_on ("error" by default)
print(result.budget["summary"])  # absolute findings + the 30 most suspicious uncertain samples
print(result.dataset_profile["border_touch"])

result.write_report("demo/report_api.html")
result.to_json("demo/results_api.json")  # same schema as `seglint check --json`
```

`check()` accepts the main options of `seglint check` as keyword arguments:

| Group | Arguments |
|---|---|
| Input | `path`, `images`, `masks`, `format` ("png" or "coco"), `coco_json`, `layout`, `mask_suffix` |
| Mask interpretation | `classes`, `ignore_index`, `binary`, `palette`, `background`, `analysis_max_side` |
| Which checks run | `select`, `ignore` (a list or a comma-separated string), `experimental`, `include_profile_checks` |
| Thresholds and output | `config`, `sensitivity`, `budget`, `workers`, `fail_on` |

`sensitivity=None` (the default) keeps the configured k: 3.5, unless your seglint.toml sets
another value. A `budget` makes `sensitivity` ignored, as on the command line.

Output-only options of the CLI are methods of `Result`:
- `--report`, `--review-checks`, `--review-limit`, `--review-all` and `--report-full-path` map to
  `Result.write_report(path, review_checks=..., review_limit=..., full_path=...)`;
- `--export-examples` maps to `Result.export_examples(folder)`;
- `--json` maps to `Result.to_json(path)`.

`--explain-config` has no API form; `result.config.sources` holds the source of every value
that is not a default.

`Result` fields and properties:
- `findings`: a list of `Finding`, each with `check_id`, `severity`, `sample_id`, `split`,
  `message`, `score` and `data`;
- `summary`;
- `budget` (None without a budget);
- `dataset_normal`;
- `dataset_profile`;
- `warnings`;
- `config`;
- `failed`;
- `timing`: seconds per stage (`discovery_s`, `pass1_s`, `pass2_s`, `total_s`, and `report_s` after `write_report`), plus `workers` and `n_samples`; it never changes the findings and is not in the JSON;
- `to_dict()`;
- `to_json(path=None)`;
- `write_report(path, ...)`;
- `export_examples(folder)`.

## Calibrate

```python
import seglint

cal = seglint.calibrate("demo/data", sensitivity="balanced")
print(cal.to_dict()["n_valid"], cal.to_dict()["k"])
cal.write_toml("demo/seglint.toml")  # keeps your text above the generated marker

result = seglint.check("demo/data", config="demo/seglint.toml")
print(result.dataset_normal["reference"])  # judged against the frozen statistics
```

`write_toml()` refuses to overwrite a file it did not write unless `force=True`.
`cal.to_toml()` returns the same TOML text without writing a file (for a preview or your own
writer).

## Errors

Usage and input problems raise `seglint.SeglintError`. Examples: a missing dataset, an unknown
`format` or `fail_on`, an unreadable config. The CLI turns these into exit code 2. Findings never
raise; check `result.failed`.
