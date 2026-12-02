"""Shared helpers: tiny on-disk datasets built with numpy + Pillow."""

from pathlib import Path

import numpy as np
from PIL import Image


def write_pair(
    img_dir: Path,
    mask_dir: Path,
    name: str,
    mask: np.ndarray | bool | None = None,
    mask_name: str | None = None,
    size: tuple[int, int] = (16, 16),
    image: bool = True,
) -> None:
    """Write `name`.png image and a mask (default: class 1 square on 0 background).

    Pass mask=False to skip the mask file, image=False to skip the image file.
    """
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    h, w = size
    if image:
        rng = np.random.default_rng(sum(map(ord, name)))
        arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{name}.png")
    if mask is not False:
        if mask is None or mask is True:
            mask = np.zeros((h, w), np.uint8)
            mask[4:10, 4:10] = 1
        Image.fromarray(mask).save(mask_dir / f"{mask_name or name}.png")
