"""Python API: the same checks as the command line, returned as objects.

Example:
    >>> import seglint
    >>> result = seglint.check("data/", sensitivity="strict", budget=30)
    >>> result.summary["by_check"]
    >>> result.write_report("report.html")

The CLI (`seglint check`, `seglint calibrate`) is a thin layer over :func:`check` and
:func:`calibrate`; both share defaults, configuration precedence (arguments > user seglint.toml >
calibrated values > built-in defaults) and findings.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from seglint.calibrate import render as _render_calibration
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
from seglint.models import Issue, SampleRecord, Severity
from seglint.pipeline import PipelineResult, run_pipeline
from seglint.report.html import dataset_label as _dataset_label
from seglint.report.html import export_examples as _export_examples
from seglint.report.html import write_report as _write_report
from seglint.report.json_out import build_report
from seglint.review import (
    absolute_counts,
    binary_hint,
    budget_summary,
    dataset_normal,
    duplicate_notes,
    majority_warnings,
    rank_samples,
    stats_for,
)

PathLike = str | Path


class SeglintError(Exception):
    """A usage or input problem (unknown option value, dataset or config not found/unreadable).

    The command line reports it and exits with code 2."""


# ------------------------------------------------------------------------------ internals
@dataclass
class _Run:
    cfg: Config
    layout: str
    result: PipelineResult
    check_ids: tuple[str, ...] = ()
    skipped_junk: int = 0
    duplicates: list[dict] = field(default_factory=list)  # unused same-name files (notice)


def _p(x: PathLike | None) -> Path | None:
    return None if x is None else Path(x)


def _ids(value: str | Sequence[str] | None) -> list[str]:
    if value is None:
        return []
    parts = value.split(",") if isinstance(value, str) else list(value)
    return [p.strip() for p in parts if p and p.strip()]


def _json_path(path: Path | None) -> Path | None:
    return path if path is not None and path.suffix.lower() == ".json" else None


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
    """Config file layers (see config.py) with the arguments on top; sources are recorded."""
    cfg = load_config(path, config_file)
    src = cfg.sources
    if mask_suffix is not None:
        cfg.mask_suffix, src["mask_suffix"] = mask_suffix, "cli"
    if ignore_index is not None:
        cfg.ignore_index, src["ignore_index"] = ignore_index, "cli"
    if binary:
        cfg.binary, src["binary"] = True, "cli"
    if background is not None:
        cfg.background_index, src["background_index"] = background, "cli"
    if analysis_max_side is not None:
        cfg.analysis_max_side, src["analysis_max_side"] = max(0, analysis_max_side), "cli"
    if classes is not None:
        cfg.classes = parse_classes(json.loads(classes.read_text(encoding="utf-8")))
        src["classes"] = "cli"
    if palette is not None:
        cfg.palette = parse_palette(json.loads(palette.read_text(encoding="utf-8")))
    if sensitivity is not None:
        apply_sensitivity(cfg, sensitivity)
    return cfg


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
    select: str | Sequence[str] | None,
    ignore: str | Sequence[str] | None,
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
        raise SeglintError(f"unknown format {fmt!r} (png or coco)")
    try:
        cfg = _build_config(path, config_file, mask_suffix, ignore_index, binary, background,
                            analysis_max_side, classes, palette, sensitivity)  # fmt: skip
        t0 = time.perf_counter()
        if fmt == "coco":
            found = discover_coco(coco_json or _json_path(path), images)
            if not cfg.classes:
                cfg.classes = dict(found.classes)
        else:
            found = discover(path, layout, images, masks, cfg.mask_suffix)
        discovery_s = time.perf_counter() - t0
    except (ConfigError, DatasetNotFoundError) as e:
        raise SeglintError(str(e)) from e
    except (OSError, ValueError) as e:  # unreadable / malformed classes or palette JSON
        raise SeglintError(f"cannot read input file: {e}") from e
    if include_profile:
        cfg.include_profile_checks, cfg.sources["include_profile_checks"] = True, "cli"
    if experimental:
        cfg.experimental, cfg.sources["experimental"] = True, "cli"
    sel, ign = _ids(select), _ids(ignore)
    checks = (
        get_checks(sel, ign, cfg.experimental, cfg.include_profile_checks) if run_checks else []
    )
    report_s004 = id_selected("S004", sel, ign) and run_checks
    result = run_pipeline(found.samples, checks, cfg, report_s004, workers=workers)
    result.timing = {"discovery_s": discovery_s, **result.timing}
    # S004 is not a registered check: the pipeline emits it while loading files, so it ran
    # whenever it was selected (it must still be listed with the checks that ran)
    ids = sorted({c.id for c in checks} | ({"S004"} if report_s004 else set()))
    return _Run(cfg, found.layout, result, tuple(ids), found.skipped_junk, found.duplicates)


# ------------------------------------------------------------------------------ public API
@dataclass
class Result:
    """The outcome of :func:`check`.

    Attributes:
        findings: Every finding (``Finding`` = :class:`seglint.models.Issue`): ``check_id``,
            ``severity``, ``sample_id``, ``split``, ``message``, ``score``, ``data``.
        config: The effective configuration (with the source of every value).
        layout: Detected dataset layout ("A", "B" or "C"; "coco" input reports its own).
        dataset: The dataset path as given (used in the JSON output).
        checks_run: Ids of the checks that ran.
        skipped_junk: Number of hidden/OS junk files that were ignored.
        fail_on: The severity from which :attr:`failed` is true.
        dataset_normal: "What is normal in this dataset" (statistics per measure and class,
            k, reference, dataset profile).
        warnings: Notices such as the majority notice, the 0/255 note and unused same-name
            files ("duplicate_files"); findings, counts and the budget are not affected.
        budget: The ``--budget`` block, or None when no budget was requested.
        timing: Wall-clock seconds (``time.perf_counter``) per stage: ``discovery_s``,
            ``pass1_s``, ``pass2_s``, ``total_s`` (the whole :func:`check` call), plus
            ``workers`` and ``n_samples``; :meth:`write_report` adds ``report_s``. It never
            changes the findings and is not part of a comparison.
    """

    findings: list[Issue]
    config: Config
    layout: str
    dataset: str
    checks_run: tuple[str, ...]
    skipped_junk: int
    fail_on: Severity
    dataset_normal: dict[str, Any]
    warnings: list[dict[str, Any]]
    budget: dict[str, Any] | None = None
    timing: dict[str, Any] = field(default_factory=dict, compare=False)
    _pipeline: PipelineResult = field(default=None, repr=False)  # type: ignore[assignment]
    _label: str = field(default="", repr=False)
    _full_label: str = field(default="", repr=False)

    @property
    def records(self) -> list[SampleRecord]:
        """Pass-1 summaries of the samples that were read."""
        return self._pipeline.records

    @property
    def n_samples(self) -> int:
        return len(self._pipeline.samples)

    @property
    def failed(self) -> bool:
        """True when a finding reaches ``fail_on`` (the CLI then exits with code 1)."""
        return any(i.severity >= self.fail_on for i in self.findings)

    @property
    def dataset_profile(self) -> dict[str, Any]:
        """Border contact and resolution spread (information, not findings)."""
        return dict(self.dataset_normal.get("profile") or {})

    @property
    def summary(self) -> dict[str, Any]:
        """Counts: samples, findings by check and severity, absolute findings by kind,
        warnings, skipped junk files, fail_on and whether it was reached."""
        by_check: dict[str, int] = {}
        by_sev = {s.name: 0 for s in Severity}
        for i in self.findings:
            by_check[i.check_id] = by_check.get(i.check_id, 0) + 1
            by_sev[i.severity.name] += 1
        return {
            "n_samples": self.n_samples,
            "n_records": len(self._pipeline.records),
            "n_findings": len(self.findings),
            "by_check": dict(sorted(by_check.items())),
            "by_severity": by_sev,
            "absolute_by_kind": absolute_counts(self.findings),
            "warnings": list(self.warnings),
            "skipped_junk": self.skipped_junk,
            "fail_on": self.fail_on.name,
            "failed": self.failed,
        }

    def to_dict(self) -> dict[str, Any]:
        """The JSON document written by ``seglint check --json`` (same schema)."""
        data = build_report(self._pipeline, self.config, self.dataset, self.layout, self.fail_on)
        data["summary"]["skipped_junk"] = self.skipped_junk
        data["warnings"] = list(self.warnings)
        data["dataset_normal"] = self.dataset_normal
        if self.budget:
            data["budget"] = self.budget
        return data

    def to_json(self, path: PathLike | None = None) -> str:
        """The JSON document as text; also written to ``path`` when given."""
        text = json.dumps(self.to_dict(), indent=2, default=str)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def write_report(
        self,
        path: PathLike,
        *,
        max_examples: int | None = None,
        review_checks: Sequence[str] = (),
        review_limit: int | None = 30,
        full_path: bool = False,
        command: str | None = None,
    ) -> dict[str, int]:
        """Write the self-contained HTML report.

        Args:
            path: Output file.
            max_examples: Example cards per check (default: ``config.max_examples``, 50 unless
                seglint.toml sets ``max_examples``).
            review_checks: Check ids for the merged "samples to verify by hand" list.
            review_limit: Rows of that list (None: all).
            full_path: Show the full dataset path in the header (default: folder name only).
            command: Command line shown in the report footer (default: rebuilt from the
                settings, as `seglint check <dataset> ...`).

        Returns:
            Report statistics (cards, bytes, ...).
        """
        label = self._full_label if full_path else self._label
        if max_examples is None:
            max_examples = self.config.max_examples
        t0 = time.perf_counter()
        info = _write_report(
            self._pipeline,
            self.config,
            label,
            Path(path),
            max_examples,
            list(review_checks),
            checks_run=self.checks_run,
            review_limit=review_limit,
            dataset_normal=self.dataset_normal,
            budget=self.budget,
            provenance=effective_values(self.config),
            skipped_junk=self.skipped_junk,
            warnings=self.warnings,
            command=command,
        )
        self.timing["report_s"] = time.perf_counter() - t0
        return info

    def export_examples(self, folder: PathLike, max_examples: int | None = None) -> list[Path]:
        """Write image | mask | overlay PNGs of the suspicious examples into ``folder``
        (``max_examples`` per check; default ``config.max_examples``)."""
        n = self.config.max_examples if max_examples is None else max_examples
        return _export_examples(self._pipeline, self.config, Path(folder), n)


def check(
    path: PathLike | None = None,
    *,
    images: PathLike | None = None,
    masks: PathLike | None = None,
    format: str = "png",  # noqa: A002 (mirrors the CLI option --format)
    coco_json: PathLike | None = None,
    layout: str | None = None,
    mask_suffix: str | None = None,
    classes: PathLike | None = None,
    ignore_index: int | None = None,
    binary: bool = False,
    palette: PathLike | None = None,
    background: int | None = None,
    analysis_max_side: int | None = None,
    select: str | Sequence[str] | None = None,
    ignore: str | Sequence[str] | None = None,
    experimental: bool = False,
    include_profile_checks: bool = False,
    config: PathLike | None = None,
    sensitivity: str | None = None,
    budget: int | None = None,
    workers: int = 1,
    fail_on: str = "error",
) -> Result:
    """Check a segmentation dataset; the Python form of ``seglint check``.

    Args:
        path: Dataset root (layouts A/B/C), or a COCO JSON with ``format="coco"``.
        images: Images folder (layout C, with ``masks``).
        masks: Masks folder (layout C, with ``images``).
        format: "png" (mask files) or "coco".
        coco_json: COCO annotation file (``format="coco"``).
        layout: Force layout "A", "B" or "C".
        mask_suffix: Suffix of mask file names, e.g. "_mask".
        classes: classes.json file.
        ignore_index: Class id to ignore.
        binary: Treat 0/255 masks as 0/1.
        palette: palette.json for RGB masks.
        background: Background class id (-1: none).
        analysis_max_side: Downscale masks for component analysis (0: off).
        select: Check ids or prefixes to run ("S", "R001", ...), comma-separated or a list.
        ignore: Check ids or prefixes to skip.
        experimental: Also run experimental checks (G005).
        include_profile_checks: Also report G004/T003 as findings.
        config: seglint.toml path (default: seglint.toml / pyproject.toml next to ``path``).
        sensitivity: "strict" (k 2.5), "balanced" (k 3.5) or "relaxed" (k 5.0). None keeps
            the configured k (3.5 unless seglint.toml sets another). Ignored when ``budget``
            is given, as on the command line.
        budget: Return all absolute findings plus the ``budget`` most suspicious other samples
            in :attr:`Result.budget`.
        workers: Worker processes for pass 1.
        fail_on: "error", "warning" or "info": the severity that sets :attr:`Result.failed`.

    Returns:
        The :class:`Result`.

    Raises:
        SeglintError: on a usage or input problem (the CLI exits with code 2).
    """
    start = time.perf_counter()
    try:
        threshold = Severity.parse(fail_on)
    except ValueError as e:
        raise SeglintError(str(e)) from e
    ignored_sensitivity = None
    if budget is not None and sensitivity is not None:
        ignored_sensitivity, sensitivity = sensitivity, None  # the budget wins
    run = _run(_p(path), format, _p(images), _p(masks), layout, mask_suffix, _p(classes),
               ignore_index, binary, _p(palette), select, ignore, experimental, _p(config), True,
               workers, background, analysis_max_side, _p(coco_json), sensitivity,
               include_profile_checks)  # fmt: skip
    res = run.result
    stats, skipped = stats_for(res, run.cfg)
    normal = dataset_normal(res, run.cfg, stats, skipped, sensitivity, budget)
    block = None
    if budget:
        block = budget_summary(rank_samples(res, run.cfg, stats), budget, ignored_sensitivity)
    total = time.perf_counter() - start
    res.timing.update(total_s=total, workers=workers, n_samples=len(res.samples))
    return Result(
        findings=res.issues,
        config=run.cfg,
        layout=run.layout,
        dataset=str(_p(path) or _p(images)),
        checks_run=run.check_ids,
        skipped_junk=run.skipped_junk,
        fail_on=threshold,
        dataset_normal=normal,
        warnings=duplicate_notes(run.duplicates)
        + binary_hint(res, run.cfg)
        + majority_warnings(res, run.cfg),
        budget=block,
        timing=res.timing,
        _pipeline=res,
        _label=_dataset_label(_p(path), _p(images), False),
        _full_label=_dataset_label(_p(path), _p(images), True),
    )


@dataclass
class Calibration:
    """The outcome of :func:`calibrate`: statistics of a scanned dataset, ready to be frozen."""

    config: Config
    n_samples: int
    sensitivity: str
    skipped_junk: int = 0
    _records: list[SampleRecord] = field(default_factory=list, repr=False)

    def _render(self, head: str | None = None) -> tuple[str, dict]:
        return _render_calibration(self.config, self._records, self.n_samples, self.sensitivity,
                                   head)  # fmt: skip

    def to_toml(self) -> str:
        """The seglint.toml text (proposed thresholds + frozen statistics, with comments)."""
        return self._render()[0]

    def to_dict(self) -> dict[str, Any]:
        """Samples, usable samples, sensitivity, k, notes and the TOML text."""
        text, info = self._render()
        return {
            "n_samples": self.n_samples,
            "n_valid": info["n_valid"],
            "sensitivity": self.sensitivity,
            "k": self.config.thresholds.relative_k,
            "notes": list(info["notes"]),
            "toml": text,
        }

    def write_toml(self, path: PathLike, *, force: bool = False) -> dict[str, Any]:
        """Write seglint.toml, keeping the user part above the generated marker.

        Raises:
            SeglintError: if ``path`` exists, was not written by calibrate and ``force`` is
                False, or cannot be written.
        """
        path = Path(path)
        head = split_head(path) if path.exists() else None
        if path.exists() and head is None and not force:
            raise SeglintError(
                f"{path} exists and was not written by `seglint calibrate`; use --force"
            )
        text, info = self._render(head)
        try:
            path.write_text(text, encoding="utf-8")
        except OSError as e:
            raise SeglintError(f"cannot write {path}: {e}") from e
        return info


def calibrate(
    path: PathLike | None = None,
    *,
    images: PathLike | None = None,
    masks: PathLike | None = None,
    format: str = "png",  # noqa: A002 (mirrors the CLI option --format)
    coco_json: PathLike | None = None,
    layout: str | None = None,
    mask_suffix: str | None = None,
    classes: PathLike | None = None,
    ignore_index: int | None = None,
    binary: bool = False,
    palette: PathLike | None = None,
    background: int | None = None,
    analysis_max_side: int | None = None,
    config: PathLike | None = None,
    sensitivity: str | None = None,
    workers: int = 1,
) -> Calibration:
    """Scan a dataset for ``seglint calibrate`` (pass 1 only, no checks).

    Args:
        path, images, masks, format, coco_json, layout, mask_suffix, classes, ignore_index,
            binary, palette, background, analysis_max_side, config, workers: as in
            :func:`check`.
        sensitivity: k written to the file: "strict", "balanced" (default) or "relaxed".

    Returns:
        A :class:`Calibration`; write it with :meth:`Calibration.write_toml`.

    Raises:
        SeglintError: on a usage or input problem.
    """
    sens = sensitivity or "balanced"
    run = _run(_p(path), format, _p(images), _p(masks), layout, mask_suffix, _p(classes),
               ignore_index, binary, _p(palette), None, None, False, _p(config), False, workers,
               background, analysis_max_side, _p(coco_json), sens)  # fmt: skip
    return Calibration(run.cfg, len(run.result.samples), sens, run.skipped_junk,
                       list(run.result.records))  # fmt: skip
