"""Loader interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from seglint.models import Sample


class DatasetNotFoundError(Exception):
    """The dataset path / layout could not be resolved."""


@dataclass
class LoadResult:
    samples: list[Sample]
    layout: str  # "A" | "B" | "C"
    splits: list[str] = field(default_factory=list)
    classes: dict[int, str] = field(default_factory=dict)  # index -> name (COCO categories)
    skipped_junk: int = 0  # hidden/OS junk files that were ignored (._*, .DS_Store, ...)
    # Files that were not used because another file had the same pairing name: per entry
    # {"kind": "mask" | "image", "sample": id, "used": rel. path, "ignored": [rel. paths]}.
    # Reported as a notice only; which file is used does not depend on it.
    duplicates: list[dict] = field(default_factory=list)


class Loader(Protocol):
    def discover(self) -> LoadResult: ...
