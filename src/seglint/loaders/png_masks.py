"""Image/mask-pair loader for file-based datasets (PNG masks, layouts A/B/C)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from seglint.loaders.base import DatasetNotFoundError, LoadResult
from seglint.models import Sample

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
COMMON_MASK_SUFFIXES = ("_mask", "_segmentation", "_gt")
LOSSY_FORMATS = {"JPEG", "MPO"}


def _files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _subdirs(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.is_dir())


def detect_layout(root: Path) -> str:
    """Return "A" (split/images), "B" (images/split) or "C" (flat images + masks dirs)."""
    for d in _subdirs(root):
        if (d / "images").is_dir() and (d / "masks").is_dir():
            return "A"
    if (root / "images").is_dir() and (root / "masks").is_dir():
        imgs = root / "images"
        has_direct = any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in imgs.iterdir())
        if not has_direct and _subdirs(imgs) and _subdirs(root / "masks"):
            return "B"
        return "C"
    raise DatasetNotFoundError(
        f"could not detect dataset layout under {root} "
        "(expected data/{split}/{images,masks}, images/{split}, or use --images/--masks)"
    )


def _pairs(
    images: list[Path],
    masks: list[Path],
    img_root: Path,
    mask_root: Path,
    split: str | None,
    mask_suffix: str,
) -> list[Sample]:
    prefix = f"{split}/" if split else ""

    def rel_key(p: Path, root: Path) -> str:
        return p.relative_to(root).with_suffix("").as_posix()

    img_by_key: dict[str, Path] = {}
    for p in images:
        img_by_key.setdefault(rel_key(p, img_root).lower(), p)
    suffixes = ([mask_suffix] if mask_suffix else []) + [
        s for s in COMMON_MASK_SUFFIXES if s != mask_suffix
    ]

    def strip(key: str) -> str:
        """Map a mask key onto an image key (exact match wins over suffix stripping)."""
        if key in img_by_key:
            return key
        for suf in suffixes:
            if key.endswith(suf.lower()) and key[: -len(suf)] in img_by_key:
                return key[: -len(suf)]
        return key

    mask_by_key: dict[str, Path] = {}
    mask_orig: dict[str, str] = {}
    for p in masks:
        raw = rel_key(p, mask_root)
        k = strip(raw.lower())
        if k not in mask_by_key:
            mask_by_key[k] = p
            mask_orig[k] = raw
    samples = []
    for k in sorted(set(img_by_key) | set(mask_by_key)):
        ip = img_by_key.get(k)
        sid = rel_key(ip, img_root) if ip else mask_orig[k]
        samples.append(Sample(f"{prefix}{sid}", split, ip, mask_by_key.get(k)))
    return samples


def discover(
    path: Path | None,
    layout: str | None = None,
    images: Path | None = None,
    masks: Path | None = None,
    mask_suffix: str = "",
) -> LoadResult:
    """Find image/mask pairs. Orphans appear as samples with one path set to None."""
    layout = layout.upper() if layout else None
    if layout not in (None, "A", "B", "C"):
        raise DatasetNotFoundError(f"unknown layout {layout!r} (expected A, B or C)")
    if images is not None or masks is not None:
        if images is None or masks is None:
            raise DatasetNotFoundError("--images and --masks must be given together")
        for d in (images, masks):
            if not d.is_dir():
                raise DatasetNotFoundError(f"directory not found: {d}")
        s = _pairs(_files(images), _files(masks), images, masks, None, mask_suffix)
        return LoadResult(s, "C")
    if path is None or not path.is_dir():
        raise DatasetNotFoundError(f"dataset path not found: {path}")
    layout = layout or detect_layout(path)
    samples: list[Sample] = []
    splits: list[str] = []
    if layout == "A":
        for d in _subdirs(path):
            if (d / "images").is_dir() and (d / "masks").is_dir():
                splits.append(d.name)
                samples += _pairs(
                    _files(d / "images"),
                    _files(d / "masks"),
                    d / "images",
                    d / "masks",
                    d.name,
                    mask_suffix,
                )
    elif layout == "B":
        ir, mr = path / "images", path / "masks"
        if not (ir.is_dir() and mr.is_dir()):
            raise DatasetNotFoundError(f"layout B needs {ir} and {mr}")
        names = sorted({d.name for d in _subdirs(ir)} | {d.name for d in _subdirs(mr)})
        for name in names:
            di, dm = ir / name, mr / name
            splits.append(name)
            samples += _pairs(
                _files(di) if di.is_dir() else [],
                _files(dm) if dm.is_dir() else [],
                di,
                dm,
                name,
                mask_suffix,
            )
    else:
        ir, mr = path / "images", path / "masks"
        if not (ir.is_dir() and mr.is_dir()):
            raise DatasetNotFoundError(f"layout C needs {ir} and {mr} (or --images/--masks)")
        samples = _pairs(_files(ir), _files(mr), ir, mr, None, mask_suffix)
    return LoadResult(samples, layout, splits)


# --- pixel loading -------------------------------------------------------------------------


@dataclass(frozen=True)
class MaskInfo:
    """Header-level facts about a mask file (cheap; no full decode)."""

    format: str | None  # "PNG", "JPEG", ...
    mode: str  # PIL mode: "P", "L", "I;16", "RGB", ...
    size: tuple[int, int]  # (width, height)


def inspect_mask(path: Path) -> MaskInfo:
    with Image.open(path) as im:
        return MaskInfo(im.format, im.mode, im.size)


def read_exif_orientation(path: Path) -> int:
    """EXIF orientation tag (1 when absent)."""
    with Image.open(path) as im:
        return int(im.getexif().get(0x0112, 1))


def load_image(path: Path) -> np.ndarray:
    """Image as HxWx3 uint8 RGB, in raw (non-EXIF-transposed) orientation."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def load_mask(
    path: Path,
    binary: bool = False,
    palette: dict[tuple[int, int, int], int] | None = None,
    ignore_index: int = 255,
) -> np.ndarray:
    """Mask as HxW integer class ids; RGB masks are mapped via `palette` when given.

    Without a palette, RGB/multichannel masks are returned as HxWxC (checks flag S006).
    Unmapped palette colors become `ignore_index`.
    """
    with Image.open(path) as im:
        if im.mode in ("RGB", "RGBA") and palette:
            rgb = np.asarray(im.convert("RGB"))
            out = np.full(rgb.shape[:2], ignore_index, dtype=np.int32)
            for color, cls in palette.items():
                out[np.all(rgb == np.array(color, dtype=rgb.dtype), axis=-1)] = cls
            return out
        arr = np.array(im)  # P -> index values; L / I;16 -> values
    if binary and arr.ndim == 2:
        arr = (arr == 255).astype(np.uint8)
    return arr
