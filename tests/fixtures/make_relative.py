"""Synthetic dataset for the mask-only checks T005, T006 and R001-R004, with exact ground truth.

Layout C (`root/images`, `root/masks`, flat), one foreground class (1) on background 0. Clean
masks are one ellipse each: area 10-24% of the image, aspect 1-1.8, random rotation, centre near
the middle; 20% of them are stored at twice the resolution (same normalised geometry) so the
features are exercised across resolutions. Each injected sample carries one problem.
Fully deterministic for a given seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

H, W = 96, 128
N_CLEAN = 140
# check id -> number of injected samples
REL_INJECTIONS = {"T005": 6, "T006": 4, "R001": 6, "R002": 6, "R003": 6, "R004": 6}


@dataclass
class RelGT:
    clean: set[str] = field(default_factory=set)
    by_check: dict[str, set[str]] = field(default_factory=dict)


def _ellipse(h, w, cx, cy, area_frac, aspect, angle) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    b = np.sqrt(area_frac * h * w / (np.pi * aspect))
    a = aspect * b
    cv2.ellipse(m, (round(cx * w), round(cy * h)), (round(a), round(b)), angle, 0, 360, 1, -1)
    return m


def make_relative_dataset(root: Path, seed: int = 0) -> RelGT:
    rng = np.random.default_rng(seed)
    img_dir, mask_dir = root / "images", root / "masks"
    img_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    gt = RelGT()

    def save(name: str, mask: np.ndarray) -> None:
        h, w = mask.shape
        cv2.imwrite(str(mask_dir / f"{name}.png"), mask)
        cv2.imwrite(str(img_dir / f"{name}.png"), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))

    for i in range(N_CLEAN):
        s = 2 if i % 5 == 0 else 1
        m = _ellipse(
            H * s,
            W * s,
            0.5 + rng.uniform(-0.06, 0.06),
            0.5 + rng.uniform(-0.06, 0.06),
            rng.uniform(0.10, 0.24),
            rng.uniform(1.0, 1.8),
            rng.uniform(0, 180),
        )
        save(f"clean_{i:03d}", m)
        gt.clean.add(f"clean_{i:03d}")

    def inject(check: str, k: int, mask: np.ndarray) -> None:
        name = f"{check.lower()}_{k:02d}"
        save(name, mask)
        gt.by_check.setdefault(check, set()).add(name)

    for k in range(REL_INJECTIONS["T005"]):  # 3 x 3 px (INFO) / a single pixel (WARNING)
        m = np.zeros((H, W), np.uint8)
        y, x = int(rng.integers(20, 70)), int(rng.integers(20, 100))
        m[y : y + (3 if k < 4 else 1), x : x + (3 if k < 4 else 1)] = 1
        inject("T005", k, m)
    for k in range(REL_INJECTIONS["T006"]):  # (almost) the whole image
        m = np.ones((H, W), np.uint8)
        if k % 2:
            m[:2, :] = 0  # still > 95%
        inject("T006", k, m)
    for k in range(REL_INJECTIONS["R001"]):  # area far from the 8-30% of the dataset
        if k < 3:
            m = _ellipse(H, W, 0.5, 0.5, 0.004, 1.2, 0)
        else:
            m = np.zeros((H, W), np.uint8)
            m[4:-4, 6:-6] = 1  # ~85% of the image
        inject("R001", k, m)
    for k in range(REL_INJECTIONS["R002"]):  # blob in a corner region
        cx = (0.1, 0.9)[k % 2]
        cy = (0.15, 0.85, 0.5)[k % 3]
        inject("R002", k, _ellipse(H, W, cx, cy, 0.05, 1.0, 0))
    for k in range(REL_INJECTIONS["R003"]):
        m = np.zeros((H, W), np.uint8)
        if k < 3:  # C shape: ring with a wide gap, low solidity
            cv2.circle(m, (64, 48), 30, 1, 8)
            m[30:66, 64:] = 0
        else:  # thin bar: extreme elongation
            m[46 : 46 + 4, 20:110] = 1
        inject("R003", k, m)
    for k in range(REL_INJECTIONS["R004"]):  # six separate discs of about normal total area
        m = np.zeros((H, W), np.uint8)
        for j in range(6):
            cv2.circle(m, (14 + 20 * j, 30 + 24 * (j % 2)), 8, 1, -1)
        inject("R004", k, m)
    return gt
