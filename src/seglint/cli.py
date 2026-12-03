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
from seglint.calibrate import render as render_calibration
from seglint.calibrate import split_head
from seglint.checks.base import get_checks, id_selected
from seglint.config import (
    Config,
    ConfigError,
    apply_sensitivity,
    effective_values,
    load_config,
    parse_classes,
    parse_palette,
)
from seglint.loaders.base import DatasetNotFoundError
from seglint.loaders.coco import discover_coco
from seglint.loaders.png_masks import discover
from seglint.models import Severity
from seglint.pipeline import PipelineResult, run_pipeline
from seglint.profile import dataset_profile, profile_lines
from seglint.report.html import dataset_label, write_report
from seglint.report.html import export_examples as export_examples_png
from seglint.report.json_out import build_report, class_stats, write_json
from seglint.review import (
    absolute_counts,
    budget_summary,
    dataset_normal,
    majority_warnings,
    rank_samples,
    stats_for,
)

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
    skipped_junk: int = 0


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
    sensitivity: str | None = None,
    include_profile: bool = False,
) -> _Run:
    if fmt not in ("png", "coco"):
        raise _fail(f"unknown format {fmt!r} (png or coco)")
    try:
        cfg = _build_config(path, config_file, mask_suffix, ignore_index, binary, background,
                            analysis_max_side, classes, palette, sensitivity)  # fmt: skip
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
    if include_profile:
        cfg.include_profile_checks, cfg.sources["include_profile_checks"] = True, "cli"
    if experimental:
        cfg.experimental, cfg.sources["experimental"] = True, "cli"
    sel, ign = _split_ids(select), _split_ids(ignore)
    checks = (
        get_checks(sel, ign, cfg.experimental, cfg.include_profile_checks) if run_checks else []
    )
    report_s004 = id_selected("S004", sel, ign) and run_checks
    result = run_pipeline(found.samples, checks, cfg, report_s004, workers=workers)
    return _Run(cfg, found.layout, result, tuple(c.id for c in checks), found.skipped_junk)


def _build_config(
    path: Path | None,
    config_file: Path | None,
    mask_suffix: str | None,
    ignore_index: int | None,
    binary: bool,
    background: int | None,
    analysis_max_side: int | None,
    classes: Path | None,
    palette: Path | None,
    sensitivity: str | None,
) -> Config:
    """Config file layers (see config.py) with the CLI flags on top; sources are recorded."""
    cfg = load_config(path, config_file)
    cli = cfg.sources
    if mask_suffix is not None:
        cfg.mask_suffix, cli["mask_suffix"] = mask_suffix, "cli"
    if ignore_index is not None:
        cfg.ignore_index, cli["ignore_index"] = ignore_index, "cli"
    if binary:
        cfg.binary, cli["binary"] = True, "cli"
    if background is not None:
        cfg.background_index, cli["background_index"] = background, "cli"
    if analysis_max_side is not None:
        cfg.analysis_max_side, cli["analysis_max_side"] = max(0, analysis_max_side), "cli"
    if classes is not None:
        cfg.classes = parse_classes(json.loads(classes.read_text(encoding="utf-8")))
        cli["classes"] = "cli"
    if palette is not None:
        cfg.palette = parse_palette(json.loads(palette.read_text(encoding="utf-8")))
    if sensitivity is not None:
        apply_sensitivity(cfg, sensitivity)
    return cfg


def _json_path(path: Path | None) -> Path | None:
    return path if path is not None and path.suffix.lower() == ".json" else None


SensitivityOpt = Annotated[
    str | None,
    typer.Option(
        "--sensitivity",
        help="strict (k=2.5) | balanced (k=3.5, default) | relaxed (k=5.0): how far from the "
        "dataset's normal a mask must be to count as extreme.",
    ),
]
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
    experimental: Annotated[
        bool, typer.Option("--experimental", help="Also run experimental checks (G005).")
    ] = False,
    include_profile_checks: Annotated[
        bool,
        typer.Option(
            "--include-profile-checks",
            help="Also report the dataset-profile checks G004 (border contact) and T003 "
            "(resolution outliers) as findings. Off by default: they describe the dataset, "
            "not mask quality.",
        ),
    ] = False,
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
    sensitivity: SensitivityOpt = None,
    budget: Annotated[
        int | None,
        typer.Option(
            "--budget",
            min=1,
            help="Return the N most suspicious samples (below-threshold ones fill the list). "
            "Wins over --sensitivity.",
        ),
    ] = None,
    explain_config: Annotated[
        bool,
        typer.Option(
            "--explain-config",
            help="Print every effective config value with its source and exit 0 (no scan).",
        ),
    ] = False,
    quiet: Annotated[bool, typer.Option("-q", "--quiet")] = False,
) -> None:
    """Lint a segmentation dataset. Exit 1 if issues reach --fail-on, 2 on usage/IO errors."""
    try:
        threshold = Severity.parse(fail_on)
    except ValueError as e:
        raise _fail(str(e)) from e
    ignored_sensitivity = None
    if budget is not None and sensitivity is not None:
        ignored_sensitivity, sensitivity = sensitivity, None  # --budget wins
        if not quiet:
            err_console.print(
                f"note: --budget {budget} given, so --sensitivity {ignored_sensitivity} is "
                "ignored (the list has a fixed size; thresholds stay as configured)"
            )
    if explain_config:
        _explain(path, config_file, mask_suffix, ignore_index, binary, background,
                 analysis_max_side, classes, palette, sensitivity, budget)  # fmt: skip
        raise typer.Exit(0)
    run = _run(path, fmt, images, masks, layout, mask_suffix, classes, ignore_index, binary,
               palette, select, ignore, experimental, config_file, True, workers, background,
               analysis_max_side, coco_json, sensitivity, include_profile_checks)  # fmt: skip
    res = run.result
    need_stats = json_out is not None or report is not None or bool(budget)
    stats, skipped = stats_for(res, run.cfg) if need_stats else ({}, "")
    rows = rank_samples(res, run.cfg, stats) if budget else []
    normal = (
        dataset_normal(res, run.cfg, stats, skipped, sensitivity, budget) if need_stats else None
    )
    budget_block = budget_summary(rows, budget, ignored_sensitivity) if budget else None
    notices = majority_warnings(res, run.cfg)
    for w in notices:
        err_console.print(f"[yellow]warning:[/yellow] {w['message']}")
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
                dataset_normal=normal,
                budget=budget_block,
                provenance=effective_values(run.cfg),
                skipped_junk=run.skipped_junk,
                warnings=notices,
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
            data = build_report(res, run.cfg, str(path or images), run.layout, threshold)
            data["summary"]["skipped_junk"] = run.skipped_junk
            data["warnings"] = notices
            data["dataset_normal"] = normal
            if budget_block:
                data["budget"] = budget_block
            write_json(data, json_out)
        except OSError as e:
            raise _fail(f"cannot write {json_out}: {e}") from e
    if not quiet:
        if run.cfg.reference is not None:
            console.print(
                f"judging against calibrated reference statistics "
                f"({run.cfg.reference.n_samples} reference samples), not against this dataset"
            )
        _print_junk(run.skipped_junk)
        _print_summary(res, max_examples=10)
        if budget_block:
            _print_budget(budget_block)
    if any(i.severity >= threshold for i in res.issues):
        raise typer.Exit(1)


def _print_junk(n: int) -> None:
    if n:
        console.print(
            f"{n} hidden/junk file(s) skipped (._*, .DS_Store, __MACOSX/, Thumbs.db, desktop.ini)"
        )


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
    kinds = absolute_counts(res.issues)
    if kinds:
        console.print(
            "absolute findings by kind (samples): "
            + ", ".join(f"{a['samples']} {a['label']} ({a['check']})" for a in kinds)
        )
    if any(i.check_id in RELATIVE_NOTE_IDS or i.data.get("tier") == "relative" for i in res.issues):
        console.print(
            "note: relative findings (R001-R004, relative tiers of G002/G003, G005) mean "
            "'extreme relative to this dataset', not 'error'."
        )


RELATIVE_NOTE_IDS = {"R001", "R002", "R003", "R004", "G005"}


def _print_budget(block: dict) -> None:
    budget, rows, absolute = block["budget"], block["rows"], block["absolute_rows"]
    console.print(f"Review list: {block['summary']} (budget {budget} limits only the second part)")
    if absolute:
        console.print(
            "absolute findings by kind: "
            + ", ".join(
                f"{a['samples']} {a['label']} ({a['check']})" for a in block["absolute_by_check"]
            )
        )
        title = f"Absolute findings (all {len(absolute)}, never cut by --budget)"
        at = Table("#", "sample", "checks", "severity", "message", title=title)
        for r in absolute:
            at.add_row(str(r["rank"]), r["sample_id"], ",".join(r["checks"]),
                       r["max_severity"] or "", r["message"] or "")  # fmt: skip
        console.print(at)
    n_below = sum(1 for r in rows if r["below_threshold"])
    table = Table(
        "#", "sample", "status", "suspicion", "z/k", "why",
        title=f"Relative/geometric review list (budget {budget})",
    )  # fmt: skip
    for r in rows:
        why = r["why"]
        text = r["message"] or (
            f"class {why['class']} {why['label']} {why['value']:.4g} "
            f"(median {why['median']:.4g}, normal {why['normal_range'][0]:.4g}-"
            f"{why['normal_range'][1]:.4g})"
            if why
            else ""
        )
        status = "below threshold" if r["below_threshold"] else ",".join(r["checks"])
        table.add_row(
            str(r["rank"]), r["sample_id"], status, f"{r['suspicion']:.3f}", f"{r['ratio']:.2f}",
            text,
        )  # fmt: skip
    console.print(table)
    if n_below:
        console.print(
            f"{len(rows) - n_below} of {len(rows)} rows crossed a threshold; {n_below} are "
            "below threshold (filled up to the budget by suspicion score)."
        )


def _explain(path, config_file, mask_suffix, ignore_index, binary, background,
             analysis_max_side, classes, palette, sensitivity, budget) -> None:  # fmt: skip
    try:
        cfg = _build_config(path, config_file, mask_suffix, ignore_index, binary, background,
                            analysis_max_side, classes, palette, sensitivity)  # fmt: skip
    except (ConfigError, OSError, ValueError) as e:
        raise _fail(str(e)) from e
    table = Table("key", "value", "source", title="Effective configuration")
    for key, value, source in effective_values(cfg):
        table.add_row(key, str(value), source)
    console.print(table)
    ref = cfg.reference
    console.print(
        f"relative statistics: calibrated reference ({ref.n_samples} samples)"
        if ref
        else "relative statistics: computed from the scanned dataset"
    )
    if budget:
        console.print(f"budget: {budget} (list of the {budget} most suspicious samples)")


@app.command()
def demo(
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Folder for the demo data, report and answer key (default: a "
            "new temporary folder).",
        ),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Random seed of the synthetic data.")] = 0,
) -> None:
    """Build a small synthetic dataset with planted defects, check it and write an HTML report.

    No download and no network are needed. The planted defects are listed in
    demo_answer_key.json (and below), not in the report, so the report can be checked against
    them.
    """
    import tempfile
    import time

    from seglint.demo import build_dataset, caught, write_answer_key

    t0 = time.time()
    root = out if out is not None else Path(tempfile.mkdtemp(prefix="seglint-demo-"))
    data = root / "data"
    planted = build_dataset(data, seed)
    key = root / "demo_answer_key.json"
    write_answer_key(key, planted, seed)
    run = _run(data, "png", None, None, None, None, None, None, False, None, None, None, False,
               None, True)  # fmt: skip
    res = run.result
    stats, skipped = stats_for(res, run.cfg)
    normal = dataset_normal(res, run.cfg, stats, skipped, None, None)
    notices = majority_warnings(res, run.cfg)
    report = root / "report.html"
    write_report(res, run.cfg, dataset_label(data, None, False), report,
                 checks_run=run.check_ids, dataset_normal=normal,
                 provenance=effective_values(run.cfg), skipped_junk=run.skipped_junk,
                 warnings=notices)  # fmt: skip
    data_json = build_report(res, run.cfg, str(data), run.layout, Severity.ERROR)
    data_json["dataset_normal"] = normal
    data_json["warnings"] = notices
    write_json(data_json, root / "results.json")
    hits = caught(planted, res.issues)
    console.print(f"seglint demo: {len(res.samples)} synthetic samples (seed {seed}), "
                  f"{len(res.issues)} findings, {time.time() - t0:.1f} s")  # fmt: skip
    table = Table("planted defect", "sample", "expected check", "reported", title="Planted defects")
    for p in planted:
        table.add_row(p.defect, p.sample_id, p.expected_check, "yes" if hits[p.sample_id] else "NO")
    console.print(table)
    console.print(f"report: {report}")
    console.print(f"answer key: {key}")
    console.print(f"data: {data}")


@app.command()
def calibrate(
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
    workers: Annotated[int, typer.Option("--workers", min=1)] = 1,
    background: Annotated[int | None, typer.Option("--background")] = None,
    analysis_max_side: Annotated[int | None, typer.Option("--analysis-max-side")] = None,
    sensitivity: SensitivityOpt = None,
    output: Annotated[Path, typer.Option("-o", "--output", help="TOML file to write.")] = Path(
        "seglint.toml"
    ),
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite an existing file not written by calibrate.")
    ] = False,
) -> None:
    """Scan a dataset and write seglint.toml: proposed thresholds + frozen reference statistics."""
    head = split_head(output) if output.exists() else None
    if output.exists() and head is None and not force:
        raise _fail(f"{output} exists and was not written by `seglint calibrate`; use --force")
    run = _run(path, fmt, images, masks, layout, mask_suffix, classes, ignore_index, binary,
               palette, None, None, False, config_file, False, workers, background,
               analysis_max_side, coco_json, sensitivity or "balanced")  # fmt: skip
    text, info = render_calibration(
        run.cfg, run.result.records, len(run.result.samples), sensitivity or "balanced", head
    )
    try:
        output.write_text(text, encoding="utf-8")
    except OSError as e:
        raise _fail(f"cannot write {output}: {e}") from e
    console.print(
        f"wrote {output}: {len(run.result.samples)} samples scanned, {info['n_valid']} usable, "
        f"k = {run.cfg.thresholds.relative_k:g} ({sensitivity or 'balanced'})"
    )
    _print_junk(run.skipped_junk)
    for note in info["notes"]:
        err_console.print(f"[yellow]warning:[/yellow] {note}")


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
    prof = dataset_profile(res.records, run.cfg)
    if json_out is not None:
        data = {"n_samples": len(res.samples), "layout": run.layout, "splits": splits,
                "skipped_junk": run.skipped_junk, "profile": prof, **cs}  # fmt: skip
        json_out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    console.print(
        f"samples: {len(res.samples)} (layout {run.layout}, {len(res.records)} readable pairs)"
    )
    _print_junk(run.skipped_junk)
    console.print("splits: " + ", ".join(f"{k}={v}" for k, v in sorted(splits.items())))
    total = sum(cs["pixels"].values()) or 1
    table = Table("class", "name", "pixels", "fraction")
    for k, v in cs["pixels"].items():
        table.add_row(k, run.cfg.classes.get(int(k), ""), str(v), f"{v / total:.4f}")
    console.print(table)
    console.print("dataset profile (information, not findings):")
    for line in profile_lines(prof):
        console.print(f"  {line}")
