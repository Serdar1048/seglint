"""COCO instance-segmentation loader: annotations are rasterized into class-index masks.

Category ids are mapped to contiguous class indices 1..N in ascending category id order (0 is
the background). Polygons are filled with `cv2.fillPoly`; uncompressed RLE (`counts` a list) is
decoded here; compressed RLE (`counts` a string) needs `pycocotools` (extra `seglint[coco]`),
which is imported lazily so the core works without it. Annotations are painted largest area first
so small objects stay visible on top of big ones. Crowd annotations (`iscrowd=1`) are painted
first as `ignore_index` (COCO evaluates them as "ignore" regions), so real instances overwrite
them where they overlap.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from seglint.loaders.base import DatasetNotFoundError, LoadResult
from seglint.models import Sample

PYCOCOTOOLS_HINT = "compressed RLE segmentations need pycocotools: pip install 'seglint[coco]'"


class CocoError(DatasetNotFoundError):
    """The COCO file is unreadable or uses a feature that is not available."""


@dataclass(frozen=True)
class CocoAnn:
    segmentation: object  # polygon list, or RLE dict
    class_index: int
    iscrowd: bool
    area: float


@dataclass(frozen=True)
class CocoRef:
    """Everything needed to build one image's mask (small and picklable for worker processes)."""

    height: int
    width: int
    anns: tuple[CocoAnn, ...]


def _pycocotools():
    try:
        from pycocotools import mask as mask_utils
    except ImportError as e:
        raise CocoError(PYCOCOTOOLS_HINT) from e
    return mask_utils


def decode_uncompressed_rle(counts: list[int], h: int, w: int) -> np.ndarray:
    """COCO RLE: alternating runs of 0 and 1 over the column-major (Fortran order) mask."""
    flat = np.zeros(h * w, np.uint8)
    pos, val = 0, 0
    for run in counts:
        if val:
            flat[pos : pos + run] = 1
        pos += run
        val ^= 1
    return flat.reshape((w, h)).T  # column-major -> rows


def decode_rle(seg: dict, h: int, w: int) -> np.ndarray:
    counts = seg["counts"]
    size = seg.get("size", [h, w])
    if isinstance(counts, list):
        m = decode_uncompressed_rle(counts, int(size[0]), int(size[1]))
    else:
        mu = _pycocotools()
        rle = {"size": list(size), "counts": counts}
        if isinstance(counts, str):
            rle["counts"] = counts.encode("ascii")
        m = mu.decode(rle)
    if m.shape != (h, w):
        raise ValueError(f"RLE size {m.shape[1]}x{m.shape[0]} differs from the image {w}x{h}")
    return m.astype(bool)


def _polygon_mask(polys, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for poly in polys:
        pts = np.asarray(poly, np.float64).reshape(-1, 2)
        if len(pts) >= 1:
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def rasterize(ref: CocoRef, ignore_index: int = 255) -> np.ndarray:
    """HxW class-index mask (uint8 when the ids fit, else int32)."""
    h, w = ref.height, ref.width
    top = max([a.class_index for a in ref.anns] + [ignore_index, 0])
    mask = np.zeros((h, w), np.uint8 if top < 256 else np.int32)
    order = sorted(ref.anns, key=lambda a: (not a.iscrowd, -a.area))  # crowd first, big first
    for a in order:
        seg = a.segmentation
        m = decode_rle(seg, h, w) if isinstance(seg, dict) else _polygon_mask(seg, h, w)
        mask[m] = ignore_index if a.iscrowd else a.class_index
    return mask


def _ann_area(a: dict) -> float:
    if a.get("area"):
        return float(a["area"])
    seg = a.get("segmentation")
    if isinstance(seg, list) and seg:
        return float(sum(cv2.contourArea(np.asarray(p, np.float32).reshape(-1, 1, 2)) for p in seg))
    return 0.0


def discover_coco(coco_json: Path | None, images_dir: Path | None = None) -> LoadResult:
    """Samples for every image in the COCO file; `LoadResult.classes` maps index -> name."""
    if coco_json is None:
        raise CocoError("no COCO annotation file given: use --coco-json FILE")
    if not coco_json.is_file():
        raise CocoError(f"COCO annotation file not found: {coco_json}")
    try:
        data = json.loads(coco_json.read_text(encoding="utf-8"))
        images, annotations, cats = data["images"], data["annotations"], data["categories"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise CocoError(f"cannot read COCO file {coco_json}: {e}") from e
    if images_dir is None:
        sub = coco_json.parent / "images"
        images_dir = sub if sub.is_dir() else coco_json.parent
    if not images_dir.is_dir():
        raise CocoError(f"image directory not found: {images_dir}")
    cat_ids = sorted({int(c["id"]) for c in cats})
    index = {cid: i + 1 for i, cid in enumerate(cat_ids)}
    names = {0: "background", **{index[int(c["id"])]: str(c.get("name", c["id"])) for c in cats}}
    by_image: dict[int, list[CocoAnn]] = {}
    needs_tools = False
    for a in annotations:
        cid = int(a["category_id"])
        if cid not in index:
            raise CocoError(f"annotation {a.get('id')} uses unknown category_id {cid}")
        seg = a.get("segmentation")
        if not seg:
            continue  # bbox-only annotation: nothing to rasterize
        if isinstance(seg, dict) and not isinstance(seg.get("counts"), list):
            needs_tools = True
        by_image.setdefault(int(a["image_id"]), []).append(
            CocoAnn(seg, index[cid], bool(a.get("iscrowd", 0)), _ann_area(a))
        )
    if needs_tools:
        _pycocotools()  # fail early with a clear message
    samples = []
    for im in sorted(images, key=lambda d: str(d["file_name"])):
        h, w = int(im["height"]), int(im["width"])
        rel = Path(str(im["file_name"]))
        ref = CocoRef(h, w, tuple(by_image.get(int(im["id"]), ())))
        samples.append(Sample(rel.with_suffix("").as_posix(), None, images_dir / rel, None, ref))
    if not samples:
        raise CocoError(f"no images in {coco_json}")
    return LoadResult(samples, "COCO", [], names)
