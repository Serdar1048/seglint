"""Check interface and registry.

Writing a check::

    from seglint.checks.base import BaseCheck, register
    from seglint.models import Severity

    @register
    class S001(BaseCheck):
        id = "S001"
        default_severity = Severity.ERROR
        run_on_incomplete = True      # also run when image or mask is None/unreadable

        def run_sample(self, ctx, sample, image, mask):
            return [self.issue(sample, "image has no mask", score=1.0)]

`image` is HxWx3 uint8 RGB (or None), `mask` is HxW ints (HxWxC when the file is
multichannel and no palette is configured; or None). `ctx` is a `CheckContext`.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Literal, Protocol

from seglint.config import Config
from seglint.models import Issue, Sample, SampleRecord, Severity

# Modules that may define checks; missing ones are skipped (they arrive phase by phase).
CHECK_MODULES = ("structural", "statistical", "geometric", "relative", "leakage", "alignment")


@dataclass
class CheckContext:
    config: Config
    # sample_id -> error message for files that failed to load (pipeline emits S004 itself)
    load_errors: dict[str, str] = field(default_factory=dict)
    cache: dict = field(default_factory=dict)  # per-run scratch shared by the checks


class Check(Protocol):
    id: str
    default_severity: Severity
    scope: Literal["sample", "dataset"]
    experimental: bool
    profile: bool
    run_on_incomplete: bool

    def run_sample(self, ctx: CheckContext, sample: Sample, image, mask) -> list[Issue]: ...

    def run_dataset(self, ctx: CheckContext, records: list[SampleRecord]) -> list[Issue]: ...

    def run_record(self, ctx: CheckContext, record: SampleRecord) -> list[Issue]: ...


class BaseCheck:
    """Convenience base with defaults; subclass and override one of the run_* methods."""

    id: str = ""
    default_severity: Severity = Severity.WARNING
    scope: Literal["sample", "dataset"] = "sample"
    experimental: bool = False
    # Profile checks describe the dataset (e.g. border contact, resolution spread) instead of
    # judging mask quality: off by default, shown in the dataset profile, never in the budget.
    profile: bool = False
    run_on_incomplete: bool = False  # run even if image/mask missing or unreadable

    def run_sample(self, ctx: CheckContext, sample: Sample, image, mask) -> list[Issue]:
        return []

    def run_dataset(self, ctx: CheckContext, records: list[SampleRecord]) -> list[Issue]:
        return []

    def run_record(self, ctx: CheckContext, record: SampleRecord) -> list[Issue]:
        """Per-sample check on the extracted features (no image/mask access). Pass 1, in the
        worker, after the record is built; only called when the sample loaded completely."""
        return []

    def issue(
        self,
        sample: Sample | SampleRecord,
        message: str,
        score: float = 1.0,
        severity: Severity | None = None,
        **data,
    ) -> Issue:
        sid = sample.id if isinstance(sample, Sample) else sample.sample_id
        return Issue(
            self.id,
            severity if severity is not None else self.default_severity,
            sid,
            sample.split,
            message,
            max(0.0, min(1.0, score)),
            data,
        )


_REGISTRY: dict[str, Check] = {}


def register(cls):
    """Class decorator: instantiate and register a check under `cls.id`."""
    inst = cls()
    if not inst.id:
        raise ValueError(f"{cls.__name__} has no id")
    _REGISTRY[inst.id] = inst
    return cls


def unregister(check_id: str) -> None:
    _REGISTRY.pop(check_id, None)


def load_builtin_checks() -> None:
    """Import seglint.checks.* modules so their @register decorators run."""
    for name in CHECK_MODULES:
        full = f"seglint.checks.{name}"
        try:
            importlib.import_module(full)
        except ModuleNotFoundError as e:
            if e.name != full:
                raise


def checks_by_id(ids: list[str]) -> list[Check]:
    """Registered checks with exactly these ids (used by worker processes)."""
    load_builtin_checks()
    missing = [i for i in ids if i not in _REGISTRY]
    if missing:
        raise KeyError(f"checks not registered in this process: {missing}")
    return [_REGISTRY[i] for i in ids]


def _matches(check_id: str, patterns: set[str]) -> bool:
    return any(check_id.startswith(p) for p in patterns)


def id_selected(check_id: str, select: list[str] | None, ignore: list[str] | None) -> bool:
    """Whether `check_id` passes --select / --ignore filters."""
    sel = {s.strip().upper() for s in select or [] if s.strip()}
    ign = {s.strip().upper() for s in ignore or [] if s.strip()}
    return (not sel or _matches(check_id, sel)) and not (ign and _matches(check_id, ign))


def get_checks(
    select: list[str] | None = None,
    ignore: list[str] | None = None,
    experimental: bool = False,
    include_profile: bool = False,
) -> list[Check]:
    """Registered checks filtered by --select / --ignore (exact id or prefix like "S").

    Experimental checks need ``experimental``. Profile checks need ``include_profile`` or an
    exact id in ``select`` (``--select G004``).
    """
    load_builtin_checks()
    out = []
    for cid in sorted(_REGISTRY):
        c = _REGISTRY[cid]
        if c.experimental and not experimental:
            continue
        if getattr(c, "profile", False) and not (include_profile or cid in (select or ())):
            continue
        if not id_selected(cid, select, ignore):
            continue
        out.append(c)
    return out


def profile_check_ids() -> set[str]:
    load_builtin_checks()
    return {cid for cid, c in _REGISTRY.items() if getattr(c, "profile", False)}
