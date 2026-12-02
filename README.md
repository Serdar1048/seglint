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
```

## Related work

See [docs/related-work.md](docs/related-work.md).

## License

MIT
