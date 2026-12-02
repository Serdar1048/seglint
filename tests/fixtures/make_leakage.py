"""Synthetic dataset for the leakage checks L001-L003, with exact ground truth.

Layout A (`root/{train,val,test}/{images,masks}`). Clean samples are unrelated images (a smooth
colour field plus a few random shapes). Injected samples are copies of a clean "original":
exact byte copies (L001) and lightly modified copies (resize, JPEG re-encode, brightness, small
crop, mild noise) placed in another split (L003) or in the same split (L002). Every original is
used at most once. Ground truth ids: both the copy and its original are expected to be flagged;
`clean` holds the samples that take no part in any pair.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SPLITS = ("train", "val", "test")
MODIFICATIONS = ("resize", "jpeg", "brightness", "crop", "noise")
# dihedral copies: mirrored, rotated, and mirrored + rotated (transpose)
DIHEDRAL_KINDS = ("flip", "rot90", "rot180", "mirror_rot")
# same image (exact bytes / brightness shift) but a different mask: L004
BAD_MASK_KINDS = ("exact_badmask", "brightness_badmask")
H, W = 96, 128


@dataclass
class LeakageTruth:
    root: Path
    by_check: dict[str, set[str]] = field(
        default_factory=lambda: {c: set() for c in ("L001", "L002", "L003", "L004")}
    )
    copies: dict[str, set[str]] = field(
        default_factory=lambda: {c: set() for c in ("L001", "L002", "L003", "L004")}
    )
    clean: set[str] = field(default_factory=set)
    # crop copies (3% off every side) and their originals are tracked apart: pHash is not
    # robust to a crop, so the recall on them is reported separately (docs/checks.md)
    crop: dict[str, set[str]] = field(
        default_factory=lambda: {c: set() for c in ("L002", "L003", "L004")}
    )
    kinds: dict[str, str] = field(default_factory=dict)  # copy id -> modification name
    # pairs whose masks legitimately differ in frame or resolution (crop: shifted frame; resize:
    # 0.75x of a tiny mask): L004 may report them, so they are neither expected nor false alarms
    l004_allowed: set[str] = field(default_factory=set)

    def to_json(self) -> dict:
        return {
            "by_check": {k: sorted(v) for k, v in sorted(self.by_check.items())},
            "copies": {k: sorted(v) for k, v in sorted(self.copies.items())},
            "clean": sorted(self.clean),
            "crop": {k: sorted(v) for k, v in sorted(self.crop.items())},
            "l004_allowed": sorted(self.l004_allowed),
            "kinds": dict(sorted(self.kinds.items())),
        }


def _image(rng: np.random.Generator, h: int = H, w: int = W) -> np.ndarray:
    base = cv2.resize(rng.integers(0, 256, (6, 8, 3), dtype=np.uint8), (w, h))
    for _ in range(int(rng.integers(3, 7))):
        x0, y0 = int(rng.integers(0, w - 20)), int(rng.integers(0, h - 20))
        x1, y1 = x0 + int(rng.integers(8, 40)), y0 + int(rng.integers(8, 30))
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        if rng.random() < 0.5:
            cv2.rectangle(base, (x0, y0), (min(x1, w - 1), min(y1, h - 1)), col, -1)
        else:
            cv2.circle(base, (x0 + 10, y0 + 10), int(rng.integers(5, 18)), col, -1)
    return base


def _mask(rng: np.random.Generator, h: int = H, w: int = W) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(
        m, (int(rng.integers(30, w - 30)), int(rng.integers(25, h - 25))),
        (int(rng.integers(8, 22)), int(rng.integers(8, 18))), float(rng.integers(0, 180)),
        0, 360, 1, -1,
    )  # fmt: skip
    return m


def modify(img: np.ndarray, mask: np.ndarray, kind: str, rng: np.random.Generator):
    """Lightly modified copy of (image, mask); returns (image, mask, file suffix)."""
    h, w = mask.shape
    if kind == "resize":  # smaller copy: the mask is resized with nearest neighbour
        nh, nw = int(h * 0.75), int(w * 0.75)
        return (
            cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA),
            cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST),
            ".png",
        )
    if kind == "jpeg":  # re-encoded: written as a JPEG at quality 65
        return img, mask, ".jpg"
    if kind == "brightness":
        shift = int(rng.choice([-18, -12, 12, 18]))
        return np.clip(img.astype(np.int16) + shift, 0, 255).astype(np.uint8), mask, ".png"
    if kind == "crop":  # 3% off every side, scaled back to the original size
        dy, dx = max(1, round(0.03 * h)), max(1, round(0.03 * w))
        return (
            cv2.resize(img[dy : h - dy, dx : w - dx], (w, h), interpolation=cv2.INTER_LINEAR),
            cv2.resize(mask[dy : h - dy, dx : w - dx], (w, h), interpolation=cv2.INTER_NEAREST),
            ".png",
        )
    if kind == "noise":
        noisy = img.astype(np.float32) + rng.normal(0, 3.0, img.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8), mask, ".png"
    if kind == "flip":
        return np.ascontiguousarray(img[:, ::-1]), np.ascontiguousarray(mask[:, ::-1]), ".png"
    if kind == "rot90":
        return np.ascontiguousarray(np.rot90(img)), np.ascontiguousarray(np.rot90(mask)), ".png"
    if kind == "rot180":
        return np.ascontiguousarray(img[::-1, ::-1]), np.ascontiguousarray(mask[::-1, ::-1]), ".png"
    if kind == "mirror_rot":  # transpose = mirrored + rotated
        return np.ascontiguousarray(img.transpose(1, 0, 2)), np.ascontiguousarray(mask.T), ".png"
    raise ValueError(kind)


def make_leakage_dataset(
    root: Path,
    seed: int = 0,
    n_clean: int = 150,
    n_exact: tuple[int, int] = (10, 5),
    n_per_kind: tuple[int, int] = (6, 3),
    n_bad_mask: tuple[int, int] = (4, 2),
) -> LeakageTruth:
    """`n_exact` and `n_per_kind` are (across splits, same split) counts of injected copies."""
    rng = np.random.default_rng(seed)
    gt = LeakageTruth(root)
    n_orig = (
        sum(n_exact)
        + sum(n_per_kind) * (len(MODIFICATIONS) + len(DIHEDRAL_KINDS))
        + sum(n_bad_mask) * len(BAD_MASK_KINDS)
    )
    n_total = n_clean + n_orig
    stems = []  # (split, stem)
    for k in range(n_total):
        split = SPLITS[0] if k % 2 == 0 else SPLITS[1 + (k // 2) % 2]  # 50% train, 25% val/test
        stems.append((split, f"s{k:05d}"))
    for split in SPLITS:
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "masks").mkdir(parents=True, exist_ok=True)
    originals = {}
    for split, stem in stems:
        img, m = _image(rng), _mask(rng)
        Image.fromarray(img).save(root / split / "images" / f"{stem}.png")
        Image.fromarray(m).save(root / split / "masks" / f"{stem}.png")
        originals[f"{split}/{stem}"] = (img, m)
    order = [stems[i] for i in rng.permutation(len(stems))]
    pool = iter(order)  # originals, each used once; the rest stay clean
    used = set()

    def copy_slot(orig_split: str, across: bool):
        """Split for the copy: another split (L003) or the original's own split (L002)."""
        if not across:
            return orig_split
        others = [s for s in SPLITS if s != orig_split]
        return others[int(rng.integers(len(others)))]

    def take():
        split, stem = next(pool)
        used.add(f"{split}/{stem}")
        return split, stem

    counter = 0
    for check, kind_name, across, n in (
        *[("L001", "exact", a, n_exact[0 if a else 1]) for a in (True, False)],
        *[
            ("L003" if a else "L002", kind, a, n_per_kind[0 if a else 1])
            for kind in (*MODIFICATIONS, *DIHEDRAL_KINDS)
            for a in (True, False)
        ],
        *[
            (
                "L001" if kind == "exact_badmask" else "L003" if a else "L002",
                kind,
                a,
                n_bad_mask[0 if a else 1],
            )
            for kind in BAD_MASK_KINDS
            for a in (True, False)
        ],
    ):
        for _ in range(n):
            osplit, ostem = take()
            csplit = copy_slot(osplit, across)
            cstem = f"copy{counter:04d}"
            counter += 1
            cid, oid = f"{csplit}/{cstem}", f"{osplit}/{ostem}"
            img, m = originals[oid]
            bad = kind_name.endswith("_badmask")
            kind = kind_name.removesuffix("_badmask")
            if bad:
                other = m
                while (other > 0).sum() == 0 or ((other > 0) & (m > 0)).sum() > 0.1 * (m > 0).sum():
                    other = _mask(rng)
            if kind == "exact":
                shutil.copyfile(root / osplit / "images" / f"{ostem}.png",
                                root / csplit / "images" / f"{cstem}.png")  # fmt: skip
                if bad:
                    Image.fromarray(other).save(root / csplit / "masks" / f"{cstem}.png")
                else:
                    shutil.copyfile(root / osplit / "masks" / f"{ostem}.png",
                                    root / csplit / "masks" / f"{cstem}.png")  # fmt: skip
            else:
                cimg, cm, suffix = modify(img, m, kind, rng)
                ip = root / csplit / "images" / f"{cstem}{suffix}"
                if suffix == ".jpg":
                    Image.fromarray(cimg).save(ip, quality=65)
                else:
                    Image.fromarray(cimg).save(ip)
                Image.fromarray(other if bad else cm).save(root / csplit / "masks" / f"{cstem}.png")
                gt.kinds[cid] = kind
            if bad:
                gt.by_check["L004"] |= {cid, oid}
                gt.copies["L004"].add(cid)
            if kind in ("crop", "resize"):
                gt.l004_allowed |= {cid, oid}
            if kind == "crop":
                gt.crop[check] |= {cid, oid}
            else:
                gt.by_check[check] |= {cid, oid}
                gt.copies[check].add(cid)
            used.add(cid)
            gt.kinds.setdefault(cid, kind)
    gt.clean = {f"{s}/{t}" for s, t in stems} - used
    (root / "ground_truth.json").write_text(json.dumps(gt.to_json(), indent=2), encoding="utf-8")
    return gt
