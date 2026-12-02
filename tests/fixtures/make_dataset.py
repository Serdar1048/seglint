"""Synthetic dataset generator with exact ground truth (spec 8.1).

Layout A (`root/{train,val,test}/{images,masks}`), 3 classes (0 background, 1, 2).
Structural problems (S001-S008) are injected into known samples; every other sample is clean.
`ground_truth.json` is written to `root` and also returned as `GroundTruth`.
Fully deterministic for a given seed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = ("train", "val", "test")
CLASSES = {0: "background", 1: "wheal", 2: "control"}
H, W = 24, 32  # non-square on purpose so EXIF 90-degree rotations change the size
IGNORE = 255

# injected structural problems: check id -> (number of samples, short description)
INJECTIONS = {
    "S001": (3, "image without mask"),
    "S002": (3, "orphan mask"),
    "S003": (3, "image/mask size mismatch"),
    "S004": (4, "corrupt file (2 images, 2 masks)"),
    "S005": (3, "class value outside the declared list"),
    "S006": (2, "RGB mask without palette"),
    "S007": (3, "EXIF orientation 5-8, mask only matches raw size"),
    "S008": (3, "JPEG mask"),
}


@dataclass
class GroundTruth:
    root: Path
    classes: dict[int, str]
    by_check: dict[str, set[str]] = field(default_factory=dict)
    clean: set[str] = field(default_factory=set)

    @property
    def n_samples(self) -> int:
        return len(self.clean) + sum(len(v) for v in self.by_check.values())

    def to_json(self) -> dict:
        return {
            "classes": {str(k): v for k, v in self.classes.items()},
            "by_check": {k: sorted(v) for k, v in sorted(self.by_check.items())},
            "clean": sorted(self.clean),
        }


def _blob_mask(
    rng: np.random.Generator, h: int = H, w: int = W, ignore: bool = False
) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for cls in (1, 2):
        bh, bw = int(rng.integers(5, 10)), int(rng.integers(5, 12))
        y, x = int(rng.integers(0, h - bh)), int(rng.integers(0, w - bw))
        m[y : y + bh, x : x + bw] = cls
    if ignore:
        m[:2, :] = IGNORE
    return m


def _image(rng: np.random.Generator, h: int = H, w: int = W) -> np.ndarray:
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def _save_mask(arr: np.ndarray, path: Path, mode: str = "L") -> None:
    if mode == "P":
        im = Image.frombytes("P", (arr.shape[1], arr.shape[0]), arr.tobytes())
        pal = [0, 0, 0, 200, 30, 30, 30, 30, 200] + [0] * (768 - 9)
        im.putpalette(pal)
    elif mode == "I;16":
        im = Image.fromarray(arr.astype(np.uint16))
    else:
        im = Image.fromarray(arr)
    im.save(path)


def make_dataset(root: Path, seed: int = 0, n_clean: int = 60) -> GroundTruth:
    """Create the dataset under `root` and return the exact ground truth."""
    rng = np.random.default_rng(seed)
    gt = GroundTruth(root, dict(CLASSES), {k: set() for k in INJECTIONS})
    counter = 0

    def dirs(split: str) -> tuple[Path, Path]:
        i, m = root / split / "images", root / split / "masks"
        i.mkdir(parents=True, exist_ok=True)
        m.mkdir(parents=True, exist_ok=True)
        return i, m

    def new(kind: str) -> tuple[str, str, Path, Path]:
        nonlocal counter
        split = SPLITS[counter % len(SPLITS)]
        stem = f"{kind}_{counter:04d}"
        counter += 1
        i, m = dirs(split)
        return f"{split}/{stem}", stem, i, m

    # clean samples: mixed mask modes, image formats, ignore_index borders
    for k in range(n_clean):
        sid, stem, i, m = new("clean")
        img = Image.fromarray(_image(rng))
        img.save(i / f"{stem}.jpg" if k % 7 == 3 else i / f"{stem}.png")
        mode = ("L", "P", "L", "I;16")[k % 4]
        _save_mask(_blob_mask(rng, ignore=k % 5 == 0), m / f"{stem}.png", mode)
        gt.clean.add(sid)
    # clean controls for S007: orientation 3 (no size change) and 6 on a square image
    for orient, (h, w) in ((3, (H, W)), (6, (W, W))):
        sid, stem, i, m = new("clean_exif")
        ex = Image.Exif()
        ex[0x0112] = orient
        Image.fromarray(_image(rng, h, w)).save(i / f"{stem}.jpg", exif=ex)
        _save_mask(_blob_mask(rng, h, w), m / f"{stem}.png")
        gt.clean.add(sid)

    def inject(check: str, kind: str):
        sid, stem, i, m = new(kind)
        gt.by_check[check].add(sid)
        return stem, i, m

    for _ in range(INJECTIONS["S001"][0]):  # image without mask
        stem, i, _m = inject("S001", "nomask")
        Image.fromarray(_image(rng)).save(i / f"{stem}.png")
    for _ in range(INJECTIONS["S002"][0]):  # orphan mask
        stem, _i, m = inject("S002", "orphan")
        _save_mask(_blob_mask(rng), m / f"{stem}.png")
    for k in range(INJECTIONS["S003"][0]):  # size mismatch (never the transposed size)
        stem, i, m = inject("S003", "size")
        Image.fromarray(_image(rng)).save(i / f"{stem}.png")
        h, w = ((H // 2, W // 2), (H + 8, W + 8), (H, W + 6))[k % 3]
        _save_mask(_blob_mask(rng, h, w), m / f"{stem}.png")
    for k in range(INJECTIONS["S004"][0]):  # corrupt files: 2 images, 2 masks
        stem, i, m = inject("S004", "corrupt")
        good_img, good_mask = Image.fromarray(_image(rng)), _blob_mask(rng)
        if k % 2 == 0:
            (i / f"{stem}.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really a png " + bytes(40))
            _save_mask(good_mask, m / f"{stem}.png")
        else:
            good_img.save(i / f"{stem}.png")
            (m / f"{stem}.png").write_bytes(b"this is not an image")
    for k in range(INJECTIONS["S005"][0]):  # undefined class value
        stem, i, m = inject("S005", "badclass")
        Image.fromarray(_image(rng)).save(i / f"{stem}.png")
        mask = _blob_mask(rng)
        mask[10:14, 10:14] = (3, 7, 200)[k % 3]
        _save_mask(mask, m / f"{stem}.png")
    for _ in range(INJECTIONS["S006"][0]):  # RGB mask, no palette configured
        stem, i, m = inject("S006", "rgbmask")
        Image.fromarray(_image(rng)).save(i / f"{stem}.png")
        rgb = np.zeros((H, W, 3), np.uint8)
        rgb[_blob_mask(rng) == 1] = (200, 30, 30)
        Image.fromarray(rgb).save(m / f"{stem}.png")
    for k in range(INJECTIONS["S007"][0]):  # EXIF 90-degree rotation, mask in raw size
        stem, i, m = inject("S007", "exif")
        ex = Image.Exif()
        ex[0x0112] = (5, 6, 8)[k % 3]
        Image.fromarray(_image(rng)).save(i / f"{stem}.jpg", exif=ex)
        _save_mask(_blob_mask(rng), m / f"{stem}.png")
    for _ in range(INJECTIONS["S008"][0]):  # lossy mask
        stem, i, m = inject("S008", "jpgmask")
        Image.fromarray(_image(rng)).save(i / f"{stem}.png")
        Image.fromarray(_blob_mask(rng) * 100).save(m / f"{stem}.jpg", quality=90)

    (root / "ground_truth.json").write_text(json.dumps(gt.to_json(), indent=2), encoding="utf-8")
    return gt
