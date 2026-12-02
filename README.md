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

## Related work

See [docs/related-work.md](docs/related-work.md).

## License

MIT
