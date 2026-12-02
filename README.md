# seglint

Model-free linter for image segmentation datasets. It runs **before training** and flags
*suspicious* samples (structural, statistical, geometric and leakage checks) with evidence.

> Status: pre-alpha, under active development. Nothing to use yet.

## Development

```bash
pip install -e .[dev]
seglint version
ruff check . && ruff format --check .
pytest --cov
```

## Report options

```bash
# self-contained HTML report (opens offline) + PNG triptychs of the suspicious examples
seglint check data/ --report report.html --export-examples examples/ --max-examples 50
# put a merged "samples to verify by hand" list at the top of the report
seglint check data/ --report report.html --review-checks G002,G003,G005
# the list shows the top 30 rows (severity, then score); --review-limit N changes it, --review-all shows all
seglint check data/ --report report.html --review-checks G002,G003,G005 --review-all
# the report header shows only the dataset's folder name; --report-full-path adds the full path
```

Near-duplicate findings (L002-L004) are shown as pair cards: image A | image B | mask A | mask B |
mask difference, with B aligned to A by the matched flip/rotation.

## Related work

See [docs/related-work.md](docs/related-work.md).

## License

MIT
