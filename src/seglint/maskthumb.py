"""Small class-index thumbnails of masks, kept in the SampleRecord for the L004 comparison.

The mask is sampled with nearest neighbour at the centres of a THUMB x THUMB grid (symmetric under
flips and rotations, so a thumbnail of a flipped mask is the flipped thumbnail) and stored
zlib-compressed (a few hundred bytes for typical masks). Two masks of different sizes are
compared on this common grid.
"""

from __future__ import annotations

import zlib

import numpy as np

THUMB = 128


def make_thumb(mask: np.ndarray) -> bytes:
    """Compressed THUMB x THUMB int32 class-index thumbnail of an HxW mask (b"" if empty)."""
    if mask.ndim != 2 or mask.size == 0:
        return b""
    h, w = mask.shape
    rows = np.minimum(((np.arange(THUMB) + 0.5) * h / THUMB).astype(np.int64), h - 1)
    cols = np.minimum(((np.arange(THUMB) + 0.5) * w / THUMB).astype(np.int64), w - 1)
    return zlib.compress(
        np.ascontiguousarray(mask[np.ix_(rows, cols)]).astype(np.int32).tobytes(), 3
    )


def load_thumb(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    return np.frombuffer(zlib.decompress(data), np.int32).reshape(THUMB, THUMB)


def mask_iou(
    a: np.ndarray, b: np.ndarray, background: int, ignore: int
) -> tuple[float | None, dict[int, float]]:
    """(micro IoU over the foreground classes, IoU per class) of two same-size thumbnails.

    Foreground = every class except `background` and `ignore`. Micro IoU = sum of the per-class
    intersections / sum of the per-class unions, so for one foreground class it is the ordinary
    IoU. None when neither mask has foreground.
    """
    classes = sorted((set(np.unique(a)) | set(np.unique(b))) - {background, ignore})
    inter = union = 0
    per_class: dict[int, float] = {}
    for c in classes:
        ma, mb = a == c, b == c
        i, u = int(np.count_nonzero(ma & mb)), int(np.count_nonzero(ma | mb))
        inter, union = inter + i, union + u
        per_class[int(c)] = i / u if u else 1.0
    return (inter / union if union else None), per_class
