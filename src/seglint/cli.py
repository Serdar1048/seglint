"""Command-line interface for seglint."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from seglint import __version__
from seglint.checks.base import get_checks, id_selected
from seglint.config import Config, ConfigError, load_config, parse_classes, parse_palette
from seglint.loaders.base import DatasetNotFoundError
from seglint.loaders.coco import discover_coco
from seglint.loaders.png_masks import discover
from seglint.models import Severity
from seglint.pipeline import PipelineResult, run_pipeline
from seglint.report.html import dataset_label, write_report
from seglint.report.html import export_examples as export_examples_png
from seglint.report.json_out import build_report, class_stats, write_json

app = typer.Typer(
    name="seglint",
    help="Model-free linter for image segmentation datasets.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)


@app.callback()
def main() -> None:
    """Model-free linter for image segmentation datasets."""


@app.command()
def version() -> None:
    """Print the installed seglint version."""
    typer.echo(f"seglint {__version__}")


def _fail(msg: str) -> typer.Exit:
    err_console.print(f"[red]error:[/red] {msg}")
    return typer.Exit(2)


def _split_ids(value: str | None) -> list[str]:
    return [p for p in (value or "").split(",") if p.strip()]


@dataclass
class _Run:
    cfg: Config
    layout: str
    result: PipelineResult
    check_ids: tuple[str, ...] = ()


def _run(
    path: Path | None,
    fmt: str,
    images: Path | None,
    masks: Path | None,
    layout: str | None,
    mask_suffix: str | None,
    classes: Path | None,
    ignore_index: int | None,
    binary: bool,
    palette: Path | None,
    select: str | None,
    ignore: str | None,
    experimental: bool,
    config_file: Path | None,
    run_checks: bool,
    workers: int = 1,
    background: int | None = None,
    analysis_max_side: int | None = None,
    coco_json: Path | None = None,
) -> _Run:
    if fmt not in ("png", "coco"):
        raise _fail(f"unknown format {fmt!r} (png or coco)")
    try:
        cfg = load_config(path, config_file)
        if mask_suffix is not None:
            cfg.mask_suffix = mask_suffix
        if ignore_index is not None:
            cfg.ignore_index = ignore_index
        if binary:
            cfg.binary = True
        if background is not None:
            cfg.background_index = background
        if analysis_max_side is not None:
            cfg.analysis_max_side = max(0, analysis_max_side)
        if classes is not None:
            raw = json.loads(classes.read_text(encoding="utf-8"))
            cfg.classes = parse_classes(raw)
        if palette is not None:
            cfg.palette = parse_palette(json.loads(palette.read_text(encoding="utf-8")))
        if fmt == "coco":
            found = discover_coco(coco_json or _json_path(path), images)
            if not cfg.classes:
                cfg.classes = dict(found.classes)
        else:
            found = discover(path, layout, images, masks, cfg.mask_suffix)
    except (ConfigError, DatasetNotFoundError) as e:
        raise _fail(str(e)) from e
    except (OSError, ValueError) as e:  # unreadable / malformed classes or palette JSON
        raise _fail(f"cannot read input file: {e}") from e
    sel, ign = _split_ids(select), _split_ids(ignore)
    checks = get_checks(sel, ign, experimental) if run_checks else []
    report_s004 = id_selected("S004", sel, ign) and run_checks
    result = run_pipeline(found.samples, checks, cfg, report_s004, workers=workers)
    return _Run(cfg, found.layout, result, tuple(c.id for c in checks))


def _json_path(path: Path | None) -> Path | None:
    return path if path is not None and path.suffix.lower() == ".json" else None


PathArg = Annotated[Path | None, typer.Argument(help="Dataset root directory.")]
FormatOpt = Annotated[str, typer.Option("--format", help="png or coco (needs --coco-json).")]
ImagesOpt = Annotated[Path | None, typer.Option("--images", help="Images directory (layout C).")]
MasksOpt = Annotated[Path | None, typer.Option("--masks", help="Masks directory (layout C).")]
LayoutOpt = Annotated[str | None, typer.Option("--layout", help="Force layout A, B or C.")]
SuffixOpt = Annotated[str | None, typer.Option("--mask-suffix", help="e.g. _mask")]
ClassesOpt = Annotated[Path | None, typer.Option("--classes", help="classes.json")]
IgnoreIdxOpt = Annotated[int | None, typer.Option("--ignore-index")]
BinaryOpt = Annotated[bool, typer.Option("--binary", help="Normalize 0/255 masks to 0/1.")]
PaletteOpt = Annotated[Path | None, typer.Option("--palette", help="palette.json")]
ConfigOpt = Annotated[Path | None, typer.Option("--config", help="seglint.toml path.")]
CocoOpt = Annotated[Path | None, typer.Option("--coco-json", help="COCO annotation file.")]


@app.command()
def check(
    path: PathArg = None,
    fmt: FormatOpt = "png",
    images: ImagesOpt = None,
    masks: MasksOpt = None,
    layout: LayoutOpt = None,
    mask_suffix: SuffixOpt = None,
    classes: ClassesOpt = None,
    ignore_index: IgnoreIdxOpt = None,
    binary: BinaryOpt = False,
    palette: PaletteOpt = None,
    select: Annotated[
        str | None, typer.Option("--select", help="Comma-separated check ids.")
    ] = None,
    ignore: Annotated[
        str | None, typer.Option("--ignore", help="Comma-separated check ids.")
    ] = None,
    experimental: Annotated[bool, typer.Option("--experimental")] = False,
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="Worker processes for pass 1 (1 = serial).")
    ] = 1,
    background: Annotated[
        int | None, typer.Option("--background", help="Background class id (-1: none; default 0).")
    ] = None,
    analysis_max_side: Annotated[
        int | None,
        typer.Option("--analysis-max-side", help="Downscale masks for component analysis (0=off)."),
    ] = None,
    fail_on: Annotated[str, typer.Option("--fail-on", help="error|warning|info")] = "error",
    report: Annotated[
        Path | None, typer.Option("--report", help="Write a self-contained HTML report.")
    ] = None,
    export_examples: Annotated[
        Path | None,
        typer.Option(
            "--export-examples", help="Write image|mask|overlay PNGs of the suspicious examples."
        ),
    ] = None,
    review_checks: Annotated[
        str | None,
        typer.Option(
            "--review-checks",
            help="Comma-separated check ids; the report starts with a merged list of samples "
            "to verify by hand (e.g. G002,G003,G005).",
        ),
    ] = None,
    review_limit: Annotated[
        int,
        typer.Option(
            "--review-limit",
            min=1,
            help="Rows of the --review-checks list (top by severity, score).",
        ),
    ] = 30,
    review_all: Annotated[
        bool, typer.Option("--review-all", help="Show every row of the --review-checks list.")
    ] = False,
    report_full_path: Annotated[
        bool, typer.Option("--report-full-path", help="Show the full dataset path in the report.")
    ] = False,
    json_out: Annotated[Path | None, typer.Option("--json", help="Write JSON report.")] = None,
    max_examples: Annotated[int, typer.Option("--max-examples")] = 50,
    config_file: ConfigOpt = None,
    coco_json: CocoOpt = None,
    quiet: Annotated[bool, typer.Option("-q", "--quiet")] = False,
) -> None:
    """Lint a segmentation dataset. Exit 1 if issues reach --fail-on, 2 on usage/IO errors."""
    try:
        threshold = Severity.parse(fail_on)
    except ValueError as e:
        raise _fail(str(e)) from e
    run = _run(path, fmt, images, masks, layout, mask_suffix, classes, ignore_index, binary,
               palette, select, ignore, experimental, config_file, True, workers, background,
               analysis_max_side, coco_json)  # fmt: skip
    res = run.result
    if report is not None:
        try:
            info = write_report(
                res,
                run.cfg,
                dataset_label(path, images, report_full_path),
                report,
                max_examples,
                _split_ids(review_checks),
                checks_run=run.check_ids,
                review_limit=None if review_all else review_limit,
            )
        except OSError as e:
            raise _fail(f"cannot write {report}: {e}") from e
        if not quiet:
            console.print(f"report: {report} ({info['file_bytes'] / 1e6:.1f} MB)")
    if export_examples is not None:
        try:
            files = export_examples_png(res, run.cfg, export_examples, max_examples)
        except OSError as e:
            raise _fail(f"cannot write to {export_examples}: {e}") from e
        if not quiet:
            console.print(f"exported {len(files)} example images to {export_examples}")
    if json_out is not None:
        try:
            write_json(
                build_report(res, run.cfg, str(path or images), run.layout, threshold), json_out
            )
        except OSError as e:
            raise _fail(f"cannot write {json_out}: {e}") from e
    if not quiet:
        _print_summary(res, max_examples=10)
    if any(i.severity >= threshold for i in res.issues):
        raise typer.Exit(1)


def _print_summary(res: PipelineResult, max_examples: int) -> None:
    console.print(f"{len(res.samples)} samples scanned, {len(res.issues)} suspicious findings")
    if not res.issues:
        return
    table = Table("check", "severity", "count")
    seen: dict[tuple[str, Severity], int] = {}
    for i in res.issues:
        seen[(i.check_id, i.severity)] = seen.get((i.check_id, i.severity), 0) + 1
    for (cid, sev), n in sorted(seen.items()):
        table.add_row(cid, sev.name, str(n))
    console.print(table)
    top = Table("score", "check", "sample", "message", title="Most suspicious")
    for i in sorted(res.issues, key=lambda i: -i.score)[:max_examples]:
        top.add_row(f"{i.score:.2f}", i.check_id, i.sample_id, i.message)
    console.print(top)


@app.command()
def stats(
    path: PathArg = None,
    fmt: FormatOpt = "png",
    images: ImagesOpt = None,
    masks: MasksOpt = None,
    layout: LayoutOpt = None,
    mask_suffix: SuffixOpt = None,
    classes: ClassesOpt = None,
    ignore_index: IgnoreIdxOpt = None,
    binary: BinaryOpt = False,
    palette: PaletteOpt = None,
    config_file: ConfigOpt = None,
    coco_json: CocoOpt = None,
    json_out: Annotated[Path | None, typer.Option("--json", help="Write stats as JSON.")] = None,
) -> None:
    """Summary only: sample count, split distribution, class histogram."""
    run = _run(path, fmt, images, masks, layout, mask_suffix, classes, ignore_index, binary,
               palette, None, None, False, config_file, False, coco_json=coco_json)  # fmt: skip
    res = run.result
    splits: dict[str, int] = {}
    for s in res.samples:
        splits[s.split or "-"] = splits.get(s.split or "-", 0) + 1
    cs = class_stats(res)
    if json_out is not None:
        data = {"n_samples": len(res.samples), "layout": run.layout, "splits": splits, **cs}
        json_out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    console.print(
        f"samples: {len(res.samples)} (layout {run.layout}, {len(res.records)} readable pairs)"
    )
    console.print("splits: " + ", ".join(f"{k}={v}" for k, v in sorted(splits.items())))
    total = sum(cs["pixels"].values()) or 1
    table = Table("class", "name", "pixels", "fraction")
    for k, v in cs["pixels"].items():
        table.add_row(k, run.cfg.classes.get(int(k), ""), str(v), f"{v / total:.4f}")
    console.print(table)
