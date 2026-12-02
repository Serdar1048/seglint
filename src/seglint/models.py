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
    perimeter: float  # cv2.arcLength of the closed outer contour, in analysis-grid pixels
    n_holes: int = 0
    hole_areas: tuple[int, ...] = ()  # pixel area of each hole (enclosed non-class region)
    # Length of the outer contour that runs along the image border (same unit as `perimeter`);
    # border_perimeter / perimeter is the share of the outline that is cut by the image edge.
    border_perimeter: float = 0.0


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
    # (pHash, dHash) of the 7 non-identity dihedral variants (hashing.DIHEDRAL_NAMES[1:])
    hash_variants: tuple[tuple[int, int], ...] = ()
    # class-index thumbnail of the mask (zlib, see maskthumb.py), for the L004 mask comparison
    mask_thumb: bytes = b""
    # Components are measured on an analysis grid (the mask downscaled with nearest-neighbour when
    # its longer side exceeds `analysis_max_side`); 0 means "same as height/width".
    comp_height: int = 0
    comp_width: int = 0
    # Components at the TRUE mask resolution, only filled when the analysis grid is a downscale
    # and the grid showed a speckle or a small hole (candidate). G002/G003 then use these instead
    # of the grid components, because nearest-neighbour downscaling splits connected masks into
    # fragments (artifact). None: the grid components are used as they are.
    fine_components: dict[int, list[ComponentStat]] | None = None
    # False for multichannel masks without a palette: pixel counts/components are meaningless.
    valid_labels: bool = True

    @property
    def fine_area(self) -> int:
        """Pixel count of the true-resolution mask."""
        return self.height * self.width

    @property
    def grid_area(self) -> int:
        """Pixel count of the grid the component areas are expressed in."""
        return (self.comp_height or self.height) * (self.comp_width or self.width)
