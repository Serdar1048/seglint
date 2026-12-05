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


JUNK_FILE_NAMES = {"thumbs.db", "desktop.ini"}
JUNK_DIR_NAMES = {"__macosx"}


def is_junk_name(name: str, is_dir: bool = False) -> bool:
    """Hidden or OS-generated entries that are never dataset files.

    Covers macOS AppleDouble files (``._x.png``), ``.DS_Store``, ``__MACOSX`` folders, and the
    Windows ``Thumbs.db`` / ``desktop.ini``.
    """
    low = name.lower()
    if name.startswith("."):
        return True
    return low in JUNK_DIR_NAMES if is_dir else low in JUNK_FILE_NAMES


def _is_junk_path(p: Path, root: Path) -> bool:
    parts = p.relative_to(root).parts
    return any(is_junk_name(d, is_dir=True) for d in parts[:-1]) or is_junk_name(parts[-1])


def _scan(directory: Path) -> tuple[list[Path], int]:
    """(image-like files under directory, number of hidden/junk files skipped)."""
    keep, junk = [], 0
    for p in directory.rglob("*"):
        if not p.is_file():
            continue
        if _is_junk_path(p, directory):
            junk += 1
        elif p.suffix.lower() in IMAGE_EXTS:
            keep.append(p)
    return sorted(keep), junk


def _subdirs(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.is_dir() and not is_junk_name(p.name, True))


def detect_layout(root: Path) -> str:
    """Return "A" (split/images), "B" (images/split) or "C" (flat images + masks dirs)."""
    for d in _subdirs(root):
        if (d / "images").is_dir() and (d / "masks").is_dir():
            return "A"
    if (root / "images").is_dir() and (root / "masks").is_dir():
        imgs = root / "images"
        has_direct = any(
            p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_junk_name(p.name)
            for p in imgs.iterdir()
        )
        if not has_direct and _subdirs(imgs) and _subdirs(root / "masks"):
            return "B"
        return "C"
    raise DatasetNotFoundError(
        f"could not detect the dataset layout under {root}: expected the folders images/ and "
        "masks/ (optionally with one subfolder per split inside each), or <split>/images and "
        "<split>/masks; or pass --images DIR --masks DIR"
    )


def _pairs(
    images: list[Path],
    masks: list[Path],
    img_root: Path,
    mask_root: Path,
    split: str | None,
    mask_suffix: str,
    duplicates: list[dict] | None = None,
) -> list[Sample]:
    """Pair images and masks by name. When several files share a pairing name, the first in
    sorted order is used and the others are recorded in `duplicates` (a notice, not a finding)."""
    prefix = f"{split}/" if split else ""
    dup_img: dict[str, list[Path]] = {}
    dup_mask: dict[str, list[Path]] = {}

    def rel_key(p: Path, root: Path) -> str:
        return p.relative_to(root).with_suffix("").as_posix()

    img_by_key: dict[str, Path] = {}
    for p in images:
        k = rel_key(p, img_root).lower()
        if k in img_by_key:
            dup_img.setdefault(k, []).append(p)
        img_by_key.setdefault(k, p)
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
        else:
            dup_mask.setdefault(k, []).append(p)
    samples = []
    for k in sorted(set(img_by_key) | set(mask_by_key)):
        ip = img_by_key.get(k)
        sid = rel_key(ip, img_root) if ip else mask_orig[k]
        samples.append(Sample(f"{prefix}{sid}", split, ip, mask_by_key.get(k)))
    if duplicates is not None:
        for kind, extra, used, root in (("mask", dup_mask, mask_by_key, mask_root),
                                        ("image", dup_img, img_by_key, img_root)):  # fmt: skip
            for k in sorted(extra):
                ip = img_by_key.get(k)
                sid = rel_key(ip, img_root) if ip else mask_orig.get(k, k)
                duplicates.append({
                    "kind": kind,
                    "sample": f"{prefix}{sid}",
                    "used": prefix + used[k].relative_to(root).as_posix(),
                    "ignored": [prefix + q.relative_to(root).as_posix() for q in extra[k]],
                })  # fmt: skip
    return samples


def discover(
    path: Path | None,
    layout: str | None = None,
    images: Path | None = None,
    masks: Path | None = None,
    mask_suffix: str = "",
) -> LoadResult:
    """Find image/mask pairs. Orphans appear as samples with one path set to None.

    Hidden/OS junk files (._*, .DS_Store, __MACOSX/, Thumbs.db, desktop.ini) are skipped and
    counted in ``LoadResult.skipped_junk``.
    """
    junk = 0
    dups: list[dict] = []

    def files(d: Path) -> list[Path]:
        nonlocal junk
        found, n = _scan(d)
        junk += n
        return found

    layout = layout.upper() if layout else None
    if layout not in (None, "A", "B", "C"):
        raise DatasetNotFoundError(f"unknown layout {layout!r} (expected A, B or C)")
    if images is not None or masks is not None:
        if images is None or masks is None:
            raise DatasetNotFoundError("--images and --masks must be given together")
        for d in (images, masks):
            if not d.is_dir():
                raise DatasetNotFoundError(f"directory not found: {d}")
        s = _pairs(files(images), files(masks), images, masks, None, mask_suffix, dups)
        return LoadResult(s, "C", skipped_junk=junk, duplicates=dups)
    if path is None:
        raise DatasetNotFoundError(
            "no dataset given: seglint check <DATASET>, or --images DIR --masks DIR"
        )
    if not path.is_dir():
        raise DatasetNotFoundError(f"dataset path not found: {path}")
    layout = layout or detect_layout(path)
    samples: list[Sample] = []
    splits: list[str] = []
    if layout == "A":
        for d in _subdirs(path):
            if (d / "images").is_dir() and (d / "masks").is_dir():
                splits.append(d.name)
                samples += _pairs(
                    files(d / "images"),
                    files(d / "masks"),
                    d / "images",
                    d / "masks",
                    d.name,
                    mask_suffix,
                    dups,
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
                files(di) if di.is_dir() else [],
                files(dm) if dm.is_dir() else [],
                di,
                dm,
                name,
                mask_suffix,
                dups,
            )
    else:
        ir, mr = path / "images", path / "masks"
        if not (ir.is_dir() and mr.is_dir()):
            raise DatasetNotFoundError(f"layout C needs {ir} and {mr} (or --images/--masks)")
        samples = _pairs(files(ir), files(mr), ir, mr, None, mask_suffix, dups)
    return LoadResult(samples, layout, splits, skipped_junk=junk, duplicates=dups)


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
