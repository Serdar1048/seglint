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
    # pixel area of each hole: an enclosed non-class region that holds no ignore pixel
    hole_areas: tuple[int, ...] = ()
    # Length of the outer contour that runs along the image border (same unit as `perimeter`);
    # border_perimeter / perimeter is the share of the outline that is cut by the image edge.
    border_perimeter: float = 0.0
    # True when a pixel of the component is next to (8-neighbourhood) an ignore pixel: a piece the
    # ignore band cut off, not counted as a speck by G002.
    touches_ignore: bool = False


@dataclass(frozen=True)
class ClassFeatures:
    """Mask-only features of one foreground class in one sample (image independent).

    All values are dimensionless/normalised, so they do not depend on the mask resolution:
    `area_frac` = class pixels / image pixels (true-size mask); `cx`, `cy` = centroid of all class
    pixels in [0, 1] (pixel centres, x to the right, y downwards); `n_objects` = connected
    components larger than the speckle limit (speckles are G002, not objects). The shape values
    describe the LARGEST component only (a fragment's convex hull says "fragmented", which is
    G001's job) and are None when the class has no component above the speckle limit:
    `solidity` = area / convex hull area (0..1), `elongation` = sqrt(l1/l2) of the coordinate
    covariance (PCA axis ratio, >= 1), `circularity` = 4*pi*A/P^2 clipped to 0..1 (P = the
    cv2.arcLength of the outer contour, same as ComponentStat.perimeter).
    """

    area_frac: float
    cx: float
    cy: float
    n_objects: int
    solidity: float | None = None
    elongation: float | None = None
    circularity: float | None = None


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
    # class id -> mask-only features of every foreground class present (see ClassFeatures)
    class_features: dict[int, ClassFeatures] = field(default_factory=dict)

    @property
    def fine_area(self) -> int:
        """Pixel count of the true-resolution mask."""
        return self.height * self.width

    @property
    def grid_area(self) -> int:
        """Pixel count of the grid the component areas are expressed in."""
        return (self.comp_height or self.height) * (self.comp_width or self.width)
