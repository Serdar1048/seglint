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


class Loader(Protocol):
    def discover(self) -> LoadResult: ...
