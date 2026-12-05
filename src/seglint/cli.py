"""Command-line interface for seglint."""

from __future__ import annotations

import errno
import json
import os
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from seglint import __version__, api
from seglint.api import SeglintError, _build_config, _Run
from seglint.api import _run as _api_run
from seglint.calibrate import split_head
from seglint.config import (
    ConfigError,
    effective_values,
)
from seglint.models import Severity
from seglint.pipeline import PipelineResult
from seglint.profile import dataset_profile, profile_lines
from seglint.report.html import dataset_label, write_report
from seglint.report.json_out import build_report, class_stats, write_json
from seglint.review import (
    absolute_counts,
    binary_hint,
    dataset_normal,
    majority_warnings,
    stats_for,
)

app = typer.Typer(
    name="seglint",
    help=(
        "A model-free health check for segmentation masks: flags masks that look broken and "
        "duplicate images before training."
    ),
    no_args_is_help=True,
    add_completion=False,
)
PIPE_CLOSED_EXIT = 141  # 128 + SIGPIPE (13)


class _Console(Console):
    """rich Console that exits with PIPE_CLOSED_EXIT when its reader has gone away.

    Recent rich (15.0.0 here) catches BrokenPipeError itself and calls `on_broken_pipe`, which exits
    with 1; on Linux and macOS that hid the closed pipe behind the "finding" exit code. Same
    steps as rich, other exit code. Windows reports a closed pipe as OSError EINVAL instead,
    which `run()` handles.
    """

    def on_broken_pipe(self) -> None:
        self.quiet = True
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        raise SystemExit(PIPE_CLOSED_EXIT)


console = _Console()
err_console = _Console(stderr=True)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"seglint {__version__}")
        raise typer.Exit(0)


@app.callback()
def main(
    version_flag: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_show_version,
            is_eager=True,
            help="Print the installed seglint version and exit.",
        ),
    ] = False,
) -> None:
    """A model-free health check for segmentation masks: flags masks that look broken and
    duplicate images before training."""


def _stdout_pipe_closed(exc: OSError) -> bool:
    """True when `exc` comes from writing to a stdout whose reader went away.

    POSIX raises BrokenPipeError (EPIPE). Windows raises OSError EINVAL instead; that errno is
    also used for unrelated problems, so it only counts when stdout itself still cannot be
    flushed.
    """
    if isinstance(exc, BrokenPipeError) or exc.errno == errno.EPIPE:
        return True
    if exc.errno != errno.EINVAL:
        return False
    try:
        sys.stdout.flush()
    except OSError:
        return True
    return False


def run() -> None:
    """Console entry point: the Typer app, plus a quiet exit when stdout is closed early.

    Follows the BrokenPipeError pattern of the Python docs (signal module): stdout is pointed
    at os.devnull so that the interpreter's final flush does not fail again. The exit code is
    PIPE_CLOSED_EXIT (141 = 128 + SIGPIPE 13, the usual Unix code for a closed pipe), not 1,
    which already means "a finding reached --fail-on".
    """
    try:
        app()
    except OSError as e:
        if not _stdout_pipe_closed(e):
            raise
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        sys.exit(PIPE_CLOSED_EXIT)


@app.command()
def version() -> None:
    """Print the installed seglint version."""
    typer.echo(f"seglint {__version__}")


def _fail(msg: str) -> typer.Exit:
    err_console.print(f"[red]error:[/red] {msg}")
    return typer.Exit(2)


def _split_ids(value: str | None) -> list[str]:
    return [p for p in (value or "").split(",") if p.strip()]


def _run(*args, **kwargs) -> _Run:
    """api._run with usage/input errors turned into exit code 2."""
    try:
        return _api_run(*args, **kwargs)
    except SeglintError as e:
        raise _fail(str(e)) from e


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
ImagesOpt = Annotated[
    Path | None,
    typer.Option("--images", help="Images folder; use with --masks instead of a dataset root."),
]
MasksOpt = Annotated[
    Path | None,
    typer.Option("--masks", help="Masks folder; use with --images instead of a dataset root."),
]
LayoutOpt = Annotated[
    str | None,
    typer.Option(
        "--layout",
        help="Force a folder layout instead of detecting it: A = <split>/images + "
        "<split>/masks, B = images/<split> + masks/<split>, C = images + masks.",
    ),
]
SuffixOpt = Annotated[
    str | None,
    typer.Option(
        "--mask-suffix",
        help="End of the mask file name after the image name, e.g. _mask for img1.jpg + "
        "img1_mask.png. _mask, _segmentation and _gt are always tried.",
    ),
]
ClassesOpt = Annotated[
    Path | None,
    typer.Option(
        "--classes",
        help='JSON class list, e.g. {"0": "background", "1": "lesion"}. Values outside it '
        "are reported (S005).",
    ),
]
IgnoreIdxOpt = Annotated[
    int | None,
    typer.Option(
        "--ignore-index", help="Mask value for void / unlabelled pixels, skipped (default 255)."
    ),
]
BinaryOpt = Annotated[
    bool,
    typer.Option(
        "--binary", help="For 0/255 masks: read 255 as the object (class 1), all else as 0."
    ),
]
PaletteOpt = Annotated[
    Path | None,
    typer.Option(
        "--palette",
        help='JSON colour -> class map for RGB masks, e.g. {"1": [255, 0, 0]}.',
    ),
]
ConfigOpt = Annotated[
    Path | None,
    typer.Option(
        "--config",
        help="seglint.toml to use (default: seglint.toml or pyproject.toml [tool.seglint] in "
        "the dataset folder, then in the current folder).",
    ),
]
CocoOpt = Annotated[Path | None, typer.Option("--coco-json", help="COCO annotation file.")]


def _command_text(ctx: typer.Context, full_paths: bool) -> str:
    """The command as typed, rebuilt from the parsed options (defaults left out). Paths keep only
    their last part unless `full_paths`, so the report does not reveal local folders."""
    parts = ["seglint", ctx.info_name or "check"]
    for p in ctx.command.params:
        v = ctx.params.get(p.name)
        if v is None or v == p.default or v is False:
            continue
        text = str(v)
        if isinstance(v, Path) and not full_paths:
            text = v.name or text
        if " " in text:
            text = f'"{text}"'
        if getattr(p, "opts", None) and p.opts[0].startswith("-"):
            parts.append(p.opts[0] if getattr(p, "is_flag", False) else f"{p.opts[0]} {text}")
        else:
            parts.append(text)
    return " ".join(parts)


@app.command()
def check(
    ctx: typer.Context,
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
    max_examples: Annotated[
        int | None,
        typer.Option(
            "--max-examples",
            min=0,
            help="Example cards per check in the report (default 50, or max_examples in "
            "seglint.toml).",
        ),
    ] = None,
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
    quiet: Annotated[
        bool,
        typer.Option(
            "-q",
            "--quiet",
            help="Print no summary tables and no note about unused same-name files; errors, "
            "warnings and the 0/255 note are still printed.",
        ),
    ] = False,
) -> None:
    """Check the masks of a dataset and list suspicious samples. Exit 1 if a finding reaches
    --fail-on, 2 on a usage or input error."""
    try:
        Severity.parse(fail_on)  # fail fast on a bad value, before any scan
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
    try:
        result = api.check(
            path, images=images, masks=masks, format=fmt, coco_json=coco_json, layout=layout,
            mask_suffix=mask_suffix, classes=classes, ignore_index=ignore_index, binary=binary,
            palette=palette, background=background, analysis_max_side=analysis_max_side,
            select=select, ignore=ignore, experimental=experimental,
            include_profile_checks=include_profile_checks, config=config_file,
            sensitivity=sensitivity, budget=budget, workers=workers, fail_on=fail_on,
        )  # fmt: skip
    except SeglintError as e:
        raise _fail(str(e)) from e
    res = result._pipeline
    if max_examples is not None:  # the flag wins over max_examples in seglint.toml
        result.config.max_examples, result.config.sources["max_examples"] = max_examples, "cli"
    max_examples = result.config.max_examples
    if result.budget and ignored_sensitivity:
        result.budget["overrides_sensitivity"] = ignored_sensitivity
    budget_block = result.budget
    for w in result.warnings:
        if w.get("kind") == "duplicate_files":  # information, not a finding; -q hides it
            if not quiet:
                err_console.print(f"[cyan]note:[/cyan] {w['message']}")
        elif w.get("kind") == "binary_hint":  # information, not a finding
            err_console.print(f"[cyan]note:[/cyan] {w['message']}")
        else:
            err_console.print(f"[yellow]warning:[/yellow] {w['message']}")
    # Write every file before printing to stdout, so that a reader closing the pipe early
    # (`seglint check ... | head -1`) cannot stop a file from being written.
    written: list[str] = []
    if report is not None:
        try:
            info = result.write_report(
                report,
                max_examples=max_examples,
                review_checks=_split_ids(review_checks),
                review_limit=None if review_all else review_limit,
                full_path=report_full_path,
                command=_command_text(ctx, report_full_path),
            )
        except OSError as e:
            raise _fail(f"cannot write {report}: {e}") from e
        written.append(f"report: {report} ({info['file_bytes'] / 1e6:.1f} MB)")
        if info["file_bytes"] > REPORT_HINT_BYTES and not quiet:
            err_console.print(size_hint(info["file_bytes"]))
    if export_examples is not None:
        try:
            files = result.export_examples(export_examples, max_examples)
        except OSError as e:
            raise _fail(f"cannot write to {export_examples}: {e}") from e
        written.append(f"exported {len(files)} example images to {export_examples}")
    if json_out is not None:
        try:
            result.to_json(json_out)
        except OSError as e:
            raise _fail(f"cannot write {json_out}: {e}") from e
    if not quiet:
        for line in written:
            console.print(line)
        if result.config.reference is not None:
            console.print(
                f"judging against calibrated reference statistics "
                f"({result.config.reference.n_samples} reference samples), not against this "
                "dataset"
            )
        _print_junk(result.skipped_junk)
        _print_summary(res, max_examples=10)
        if budget_block:
            _print_budget(budget_block)
        console.print(timing_line(result.timing))
    if result.failed:
        raise typer.Exit(1)


REPORT_HINT_BYTES = 10_000_000  # a larger report gets a one-line hint


def size_hint(n_bytes: int) -> str:
    return f"hint: report is {n_bytes / 1e6:.1f} MB; use --max-examples N to shrink it"


def timing_line(timing: dict) -> str:
    """One line with the scan time (and the report time, when a report was written)."""
    n, w = timing.get("n_samples", 0), timing.get("workers", 1)
    line = f"Scanned {n} samples in {timing.get('total_s', 0.0):.1f} s ({w} worker{'s' * (w != 1)})"
    if "report_s" in timing:
        line += f"; report written in {timing['report_s']:.1f} s"
    return line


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
        title=f"Uncertain review list (budget {budget})",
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
    notices = binary_hint(res, run.cfg) + majority_warnings(res, run.cfg)
    report = root / "report.html"
    write_report(res, run.cfg, dataset_label(data, None, False), report,
                 checks_run=run.check_ids, dataset_normal=normal,
                 provenance=effective_values(run.cfg), skipped_junk=run.skipped_junk,
                 warnings=notices,
                 command="seglint demo  (then: seglint check data --report r.html)")  # fmt: skip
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
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="Worker processes (1 = serial).")
    ] = 1,
    background: Annotated[
        int | None, typer.Option("--background", help="Background class id (-1: none; default 0).")
    ] = None,
    analysis_max_side: Annotated[
        int | None,
        typer.Option("--analysis-max-side", help="Downscale masks for component analysis (0=off)."),
    ] = None,
    sensitivity: SensitivityOpt = None,
    output: Annotated[Path, typer.Option("-o", "--output", help="TOML file to write.")] = Path(
        "seglint.toml"
    ),
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite an existing file not written by calibrate.")
    ] = False,
) -> None:
    """Scan a dataset and write seglint.toml: proposed thresholds + frozen reference statistics."""
    if output.exists() and split_head(output) is None and not force:
        raise _fail(f"{output} exists and was not written by `seglint calibrate`; use --force")
    try:
        cal = api.calibrate(
            path, images=images, masks=masks, format=fmt, coco_json=coco_json, layout=layout,
            mask_suffix=mask_suffix, classes=classes, ignore_index=ignore_index, binary=binary,
            palette=palette, background=background, analysis_max_side=analysis_max_side,
            config=config_file, sensitivity=sensitivity, workers=workers,
        )  # fmt: skip
        info = cal.write_toml(output, force=force)
    except SeglintError as e:
        raise _fail(str(e)) from e
    console.print(
        f"wrote {output}: {cal.n_samples} samples scanned, {info['n_valid']} usable, "
        f"k = {cal.config.thresholds.relative_k:g} ({cal.sensitivity})"
    )
    _print_junk(cal.skipped_junk)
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
