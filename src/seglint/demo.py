"""`seglint demo`: a small synthetic dataset with planted defects, checked end to end.

The dataset is deterministic for a given seed, needs no download and no network, and is written
in layout A (``<out>/data/{train,val}/{images,masks}``). Every planted defect is recorded in an
answer key (``demo_answer_key.json``) together with the check expected to report it, so the
report can be verified against it. The report itself does not reveal the answer key.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIZE = 128  # image and mask side, px
N_TRAIN = 40
N_VAL = 16


@dataclass(frozen=True)
class PlantedDefect:
    """One defect put into the demo dataset on purpose."""

    sample_id: str  # as seglint names it: "<split>/<file stem>"
    defect: str
    expected_check: str
    files: tuple[str, ...]  # paths relative to the dataset root


def _texture(rng: np.random.Generator) -> np.ndarray:
    """A smooth random RGB image: unrelated images get unrelated perceptual hashes."""
    small = rng.integers(0, 256, size=(8, 8, 3)).astype(np.float32)
    img = cv2.resize(small, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    noise = rng.normal(0, 6, size=(SIZE, SIZE, 3))
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def _blob(rng: np.random.Generator, cx: float | None = None, cy: float | None = None) -> np.ndarray:
    """An ellipse near the centre (the dataset's 'normal' mask), values 0/1."""
    m = np.zeros((SIZE, SIZE), np.uint8)
    cx = SIZE / 2 + rng.uniform(-3, 3) if cx is None else cx
    cy = SIZE / 2 + rng.uniform(-3, 3) if cy is None else cy
    axes = (int(rng.uniform(22, 30)), int(rng.uniform(18, 26)))
    cv2.ellipse(m, (int(cx), int(cy)), axes, rng.uniform(0, 180), 0, 360, 1, -1)
    return m


def _save(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def build_dataset(root: Path, seed: int = 0) -> list[PlantedDefect]:
    """Write the demo dataset under `root` and return the planted defects.

    Args:
        root: Dataset root; ``train/`` and ``val/`` are created inside (existing content of
            those two folders is replaced).
        seed: Random seed; the same seed always gives the same files.

    Returns:
        The planted defects, one per affected sample.
    """
    rng = np.random.default_rng(seed)
    for split in ("train", "val"):
        shutil.rmtree(root / split, ignore_errors=True)
    names = [("train", f"img_{i:03d}") for i in range(N_TRAIN)]
    names += [("val", f"img_{i:03d}") for i in range(N_TRAIN, N_TRAIN + N_VAL)]
    images = {n: _texture(rng) for n in names}
    masks = {n: _blob(rng) for n in names}
    planted: list[PlantedDefect] = []

    def plant(split: str, stem: str, defect: str, check: str, *files: str) -> None:
        planted.append(PlantedDefect(f"{split}/{stem}", defect, check, tuple(files)))

    def mpath(split: str, stem: str) -> str:
        return f"{split}/masks/{stem}.png"

    # 1. empty mask
    masks[("train", "img_001")][:] = 0
    plant("train", "img_001", "empty mask", "T001", mpath("train", "img_001"))
    # 2. mask (almost) filling the image: >= 99% foreground
    m = np.ones((SIZE, SIZE), np.uint8)
    m[:6, :6] = 0
    masks[("train", "img_002")] = m
    plant("train", "img_002", "mask fills the image", "T006", mpath("train", "img_002"))
    # 3. small holes inside the mask (>= 0.2% of the class area; each hole <= 4 px)
    m = masks[("train", "img_003")]
    for dy, dx in ((-8, -8), (-8, 8), (8, -8), (8, 8), (0, 0)):
        y, x = SIZE // 2 + dy, SIZE // 2 + dx
        m[y : y + 2, x : x + 2] = 0
    plant("train", "img_003", "small holes", "G003", mpath("train", "img_003"))
    # 4. specks outside the mask (single pixels, far from the object)
    m = masks[("train", "img_004")]
    for y, x in ((6, 6), (6, 120), (120, 6), (120, 120), (6, 64)):
        m[y, x] = 1
    plant("train", "img_004", "speckles", "G002", mpath("train", "img_004"))
    # 5. mask broken into many pieces (12 squares of 5x5 px)
    m = np.zeros((SIZE, SIZE), np.uint8)
    for k in range(12):
        y, x = 30 + (k // 4) * 25, 20 + (k % 4) * 25
        m[y : y + 5, x : x + 5] = 1
    masks[("train", "img_005")] = m
    plant("train", "img_005", "fragmented mask", "G001", mpath("train", "img_005"))
    # 6. mask moved far from where this dataset puts its object
    masks[("train", "img_006")] = _blob(rng, cx=20, cy=20)
    plant("train", "img_006", "mask far from its usual position", "R002", mpath("train", "img_006"))
    # 7. mask with another size than its image
    masks[("train", "img_007")] = cv2.resize(
        masks[("train", "img_007")], (SIZE // 2, SIZE // 2), interpolation=cv2.INTER_NEAREST
    )
    plant("train", "img_007", "image/mask size mismatch", "S003", mpath("train", "img_007"))
    # 8. image without a mask
    del masks[("train", "img_008")]
    plant("train", "img_008", "image without a mask", "S001", "train/images/img_008.png")
    # 9. byte-identical image twice in the same split (and the same mask)
    images[("train", "img_010")] = images[("train", "img_009")]
    masks[("train", "img_010")] = masks[("train", "img_009")]
    plant("train", "img_009", "exact duplicate image (pair with train/img_010)", "L001",
          "train/images/img_009.png", "train/images/img_010.png")  # fmt: skip
    # 10. train/val leakage: a slightly brighter copy of a training image in val
    src = images[("train", "img_011")].astype(np.int16)
    images[("val", "img_050")] = np.clip(src + 12, 0, 255).astype(np.uint8)
    masks[("val", "img_050")] = masks[("train", "img_011")]
    plant("train", "img_011", "near-duplicate across train/val (pair with val/img_050)", "L003",
          "train/images/img_011.png", "val/images/img_050.png")  # fmt: skip

    for (split, stem), img in images.items():
        _save(root / split / "images" / f"{stem}.png", img)
    for (split, stem), m in masks.items():
        _save(root / split / "masks" / f"{stem}.png", m)
    return planted


def write_answer_key(path: Path, planted: list[PlantedDefect], seed: int) -> None:
    data = {"seed": seed, "planted": [asdict(p) for p in planted]}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def caught(planted: list[PlantedDefect], issues) -> dict[str, bool]:
    """sample id -> whether the expected check reported that sample (pairs: either member)."""
    seen = {(i.check_id, i.sample_id) for i in issues}
    for i in issues:
        for key in ("sample_a", "sample_b"):
            if i.data.get(key):
                seen.add((i.check_id, i.data[key]))
    return {p.sample_id: (p.expected_check, p.sample_id) in seen for p in planted}
