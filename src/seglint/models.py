"""Core data model shared by loaders, checks, pipeline and reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path


class Severity(IntEnum):
    INFO = 0
    WARNING = 1
    ERROR = 2

    @classmethod
    def parse(cls, value: str) -> Severity:
        try:
            return cls[value.strip().upper()]
        except KeyError:
            raise ValueError(f"unknown severity: {value!r}") from None


@dataclass(frozen=True)
class Sample:
    id: str  # unique; relative stem, prefixed with "<split>/" when a split exists
    split: str | None
    image_path: Path | None
    mask_path: Path | None
    ann_ref: object | None = None


@dataclass
class Issue:
    check_id: str
    severity: Severity
    sample_id: str
    split: str | None
    message: str
    score: float = 1.0  # 0..1 suspicion degree, used for ranking
    data: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ComponentStat:
    area: int
    bbox: tuple[int, int, int, int]  # x, y, w, h
    perimeter: float
    n_holes: int = 0


@dataclass
class SampleRecord:
    """Features extracted in pass 1 so pass 2 never touches the disk."""

    sample_id: str
    split: str | None
    height: int
    width: int
    class_pixel_counts: dict[int, int]
    components: dict[int, list[ComponentStat]]
    sha256: str
    phash: int = 0
    dhash: int = 0
