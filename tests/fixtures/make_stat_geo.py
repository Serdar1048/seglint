"""Synthetic dataset for the statistical (T) and geometric (G) checks, with exact ground truth.

Layout A (`root/{train,val,test}/{images,masks}`), 5 classes. Clean samples use smooth, wobbly,
non-overlapping blobs placed in grid cells so none of them touches the image border, has holes,
speckles or too many components. Injected samples carry exactly one problem each; dataset-level
problems (T002, T004) are not tied to a file, so their ground truth uses the pseudo ids the
dataset checks emit as `sample_id` (see TG_T002_IDS / TG_T004_IDS).
Fully deterministic for a given seed.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .make_dataset import GroundTruth

TG_CLASSES = {0: "background", 1: "alpha", 2: "beta", 3: "gamma", 4: "delta"}
TG_SIZES = ((96, 128), (90, 120), (100, 132), (96, 136), (102, 128))  # clean resolution jitter
TG_SPLIT_SHARE = (("train", 0.5), ("val", 0.25), ("test", 0.25))
TG_MISSING_SPLIT, TG_MISSING_CLASS = "val", 3  # class 3 never appears in val -> T002
TG_RARE_SPLIT, TG_RARE_CLASS = "test", 4  # class 4: one tiny blob in test -> T002
TG_DRIFT_SPLIT = "test"  # class mix differs from train -> T004

# injected per-sample problems: check id -> (number of samples, short description)
TG_INJECTIONS = {
    "T001": (5, "empty mask"),
    "T003": (5, "resolution outlier (4x or 1/4 of the median area)"),
    "G001": (6, "fragmented class (11-16 components)"),
    "G002": (8, "speckle noise (3-6 specks of 1-4 px)"),
    "G003": (6, "small holes inside a blob"),
    "G004": (8, "blob cut by the image border"),
    "G005": (8, "jagged boundary"),
}
TG_T002_IDS = {
    f"split:{TG_MISSING_SPLIT}/class:{TG_MISSING_CLASS}",
    f"split:{TG_RARE_SPLIT}/class:{TG_RARE_CLASS}",
}
TG_T004_IDS = {f"split:{TG_DRIFT_SPLIT}"}


def _smooth_image(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Low-frequency colour field (compresses well, unlike per-pixel noise)."""
    small = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _blob_points(
    rng: np.random.Generator, cx: float, cy: float, rx: float, ry: float, jagged: float = 0.0
) -> np.ndarray:
    """Polygon of a smooth wobbly ellipse; `jagged` > 0 adds per-vertex radial noise."""
    if jagged:
        theta = np.sort(rng.uniform(0, 2 * np.pi, 70))
        r = 1 + rng.uniform(-jagged, jagged, theta.size)
    else:
        theta = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        p1, p2 = rng.uniform(0, 2 * np.pi, 2)
        a2, a3 = rng.uniform(0.02, 0.10), rng.uniform(0.02, 0.08)
        r = 1 + a2 * np.sin(2 * theta + p1) + a3 * np.sin(3 * theta + p2)
    pts = np.stack([cx + rx * r * np.cos(theta), cy + ry * r * np.sin(theta)], axis=1)
    return np.round(pts).astype(np.int32)


def _draw(mask: np.ndarray, pts: np.ndarray, cls: int) -> None:
    cv2.fillPoly(mask, [pts], int(cls))


def _cells(h: int, w: int, rows: int, cols: int) -> list[tuple[float, float, float, float]]:
    ch, cw = h / rows, w / cols
    return [(r * ch, c * cw, ch, cw) for r in range(rows) for c in range(cols)]


def _place(
    rng, cell, rscale: tuple[float, float], jagged: float = 0.0, cap: float = 0.38
) -> np.ndarray:
    """Blob polygon inside a grid cell, a few px away from the cell border."""
    y0, x0, ch, cw = cell
    r = rng.uniform(*rscale) * min(ch, cw)
    aspect = rng.uniform(1.0, 1.7)
    rx, ry = (r * aspect, r) if rng.random() < 0.5 else (r, r * aspect)
    rx, ry = min(rx, cap * cw), min(ry, cap * ch)
    cx = x0 + cw / 2 + rng.uniform(-0.03, 0.03) * cw
    cy = y0 + ch / 2 + rng.uniform(-0.03, 0.03) * ch
    return _blob_points(rng, cx, cy, rx, ry, jagged)


def _clean_mask(rng, split: str, h: int, w: int, rare_sample: bool = False) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cells = _cells(h, w, 2, 3)
    order = rng.permutation(len(cells))
    classes = [1]
    if split == TG_DRIFT_SPLIT:  # drifted class mix: class 1 twice as common, class 2 rare
        classes.append(1)
        if rng.random() < 0.3:
            classes.append(2)
    else:
        classes.append(2)
    if split not in (TG_MISSING_SPLIT, "injected") and rng.random() < 0.3:
        classes.append(3)
    if split not in (TG_RARE_SPLIT, "injected") and rng.random() < 0.4:
        classes.append(4)
    for k, cls in enumerate(classes):
        scale = (0.10, 0.16) if cls == 3 else (0.30, 0.37)  # class 3: small objects
        _draw(m, _place(rng, cells[order[k]], scale), cls)
    if rare_sample:  # a handful of pixels of the rare class, in a free cell
        y0, x0, ch, cw = cells[order[len(classes)]]
        _draw(m, _blob_points(rng, x0 + cw / 2, y0 + ch / 2, 2.0, 2.0), TG_RARE_CLASS)
    return m


def make_stat_geo_dataset(
    root: Path, seed: int = 0, n_clean: int = 120, inject: bool = True
) -> GroundTruth:
    """Create the dataset under `root` and return the exact ground truth.

    `GroundTruth.clean` holds the clean sample ids and `by_check[c]` the samples injected for
    check c (T002/T004: pseudo ids). With `inject=False` only clean samples are written (used
    for timing runs). Sample ids are "<split>/<stem>".
    """
    rng = np.random.default_rng(seed)
    by_check: dict[str, set[str]] = {k: set() for k in (*TG_INJECTIONS, "T002", "T004")}
    gt = GroundTruth(root, dict(TG_CLASSES), by_check)
    if inject:
        by_check["T002"], by_check["T004"] = set(TG_T002_IDS), set(TG_T004_IDS)
    counter = 0
    splits = [s for s, _ in TG_SPLIT_SHARE]

    def new(split: str | None, kind: str):
        nonlocal counter
        split = split or splits[counter % len(splits)]
        stem = f"{kind}_{counter:06d}"
        counter += 1
        i, m = root / split / "images", root / split / "masks"
        i.mkdir(parents=True, exist_ok=True)
        m.mkdir(parents=True, exist_ok=True)
        return f"{split}/{stem}", i / f"{stem}.png", m / f"{stem}.png"

    def save(img_path: Path, mask_path: Path, mask: np.ndarray) -> None:
        h, w = mask.shape
        Image.fromarray(_smooth_image(rng, h, w)).save(img_path, compress_level=1)
        Image.fromarray(mask).save(mask_path, compress_level=1)

    def size() -> tuple[int, int]:
        return TG_SIZES[int(rng.integers(len(TG_SIZES)))]

    for split, share in TG_SPLIT_SHARE:
        for k in range(int(round(n_clean * share))):
            sid, ip, mp = new(split, "clean")
            h, w = size()
            rare = inject and split == TG_RARE_SPLIT and k == 1
            save(ip, mp, _clean_mask(rng, split, h, w, rare))
            gt.clean.add(sid)

    def injected(check: str, kind: str) -> tuple[Path, Path]:
        sid, ip, mp = new(None, kind)
        by_check[check].add(sid)
        return ip, mp

    if inject:
        for _ in range(TG_INJECTIONS["T001"][0]):
            ip, mp = injected("T001", "empty")
            h, w = size()
            save(ip, mp, np.zeros((h, w), np.uint8))
        for k in range(TG_INJECTIONS["T003"][0]):
            ip, mp = injected("T003", "resolution")
            h, w = (192, 256) if k < 3 else (48, 64)
            save(ip, mp, _clean_mask(rng, "injected", h, w))
        for _ in range(TG_INJECTIONS["G001"][0]):
            ip, mp = injected("G001", "fragmented")
            h, w = size()
            m = np.zeros((h, w), np.uint8)
            cells = _cells(h, w, 4, 4)
            for ci in rng.permutation(len(cells))[: int(rng.integers(11, 17))]:
                y0, x0, ch, cw = cells[ci]
                _draw(m, _blob_points(rng, x0 + cw / 2, y0 + ch / 2, 3.5, 3.5), 1)
            save(ip, mp, m)
        for _ in range(TG_INJECTIONS["G002"][0]):
            ip, mp = injected("G002", "speckle")
            h, w = size()
            m = _clean_mask(rng, "injected", h, w)
            for _s in range(int(rng.integers(3, 7))):
                for _try in range(50):
                    sh, sw = int(rng.integers(1, 3)), int(rng.integers(1, 3))
                    y, x = int(rng.integers(3, h - 6)), int(rng.integers(3, w - 6))
                    if not m[max(0, y - 3) : y + sh + 3, max(0, x - 3) : x + sw + 3].any():
                        m[y : y + sh, x : x + sw] = int(rng.integers(1, 3))
                        break
            save(ip, mp, m)
        for _ in range(TG_INJECTIONS["G003"][0]):
            ip, mp = injected("G003", "holes")
            h, w = size()
            m = np.zeros((h, w), np.uint8)
            cells = _cells(h, w, 2, 3)
            pts = _place(rng, cells[0], (0.34, 0.38))
            _draw(m, pts, 1)
            cx, cy = pts.mean(axis=0).astype(int)
            for dx in rng.permutation([-4, 0, 4])[: int(rng.integers(1, 4))]:
                hh, ww = int(rng.integers(1, 3)), int(rng.integers(1, 3))
                m[cy : cy + hh, cx + int(dx) : cx + int(dx) + ww] = 0
            _draw(m, _place(rng, cells[4], (0.30, 0.37)), 2)
            save(ip, mp, m)
        for k in range(TG_INJECTIONS["G004"][0]):
            ip, mp = injected("G004", "border")
            h, w = size()
            m = np.zeros((h, w), np.uint8)
            ry, rx = (
                0.25 * h,
                0.3 * h,
            )  # the blob sticks out of the image by about 40% of its radius
            cx, cy = [
                (0.6 * rx, h / 2),
                (w - 1 - 0.6 * rx, h / 2),
                (w / 2, 0.6 * ry),
                (w / 2, h - 1 - 0.6 * ry),
            ][k % 4]
            _draw(m, _blob_points(rng, cx, cy, rx, ry), 1)
            save(ip, mp, m)
        for _ in range(TG_INJECTIONS["G005"][0]):
            ip, mp = injected("G005", "jagged")
            h, w = size()
            m = np.zeros((h, w), np.uint8)
            cells = _cells(h, w, 2, 3)
            _draw(m, _place(rng, cells[0], (0.26, 0.30), jagged=0.3, cap=0.28), 1)
            _draw(m, _place(rng, cells[4], (0.30, 0.37)), 2)
            save(ip, mp, m)
    (root / "ground_truth.json").write_text(json.dumps(gt.to_json(), indent=2), encoding="utf-8")
    return gt
