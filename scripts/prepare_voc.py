#!/usr/bin/env python
"""Arrange Pascal VOC 2012 segmentation data in the layout seglint reads (layout A).

VOC keeps all 17k photos in JPEGImages, the 2913 class masks in SegmentationClass and the split
lists in ImageSets/Segmentation/{train,val}.txt. seglint pairs images and masks by file name and
takes splits from folders, so this script builds

    <out>/train/images/<id>.jpg   <out>/train/masks/<id>.png
    <out>/val/images/<id>.jpg     <out>/val/masks/<id>.png
    <out>/classes.json            (the 21 VOC class names, ids 0..20)

with hard links (no copy, same drive) or, with --copy or when a link fails, copies. The source
folder is only read. Masks are palette PNGs whose pixel values are the class ids; 255 marks the
"void" border and difficult regions (seglint's default ignore_index).

    python scripts/prepare_voc.py C:/datasets/voc2012/VOCdevkit/VOC2012 C:/datasets/voc_prepared
    seglint check C:/datasets/voc_prepared --classes C:/datasets/voc_prepared/classes.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

VOC_CLASSES = (
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair",
    "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
)  # fmt: skip
SPLITS = ("train", "val")


class PrepareError(Exception):
    pass


def read_ids(voc: Path, split: str) -> list[str]:
    path = voc / "ImageSets" / "Segmentation" / f"{split}.txt"
    if not path.is_file():
        raise PrepareError(f"split list not found: {path}")
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(set(ids)) != len(ids):
        raise PrepareError(f"{path} lists an id more than once")
    return ids


def _place(src: Path, dst: Path, copy: bool) -> str:
    if not copy:
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def prepare(voc: Path, out: Path, copy: bool = False) -> dict:
    """Build the layout; returns counts per split and how the files were placed."""
    if out.exists() and any(out.iterdir()):
        raise PrepareError(f"{out} is not empty; choose a new folder")
    ids = {s: read_ids(voc, s) for s in SPLITS}
    both = set(ids["train"]) & set(ids["val"])
    if both:
        raise PrepareError(f"{len(both)} id(s) are in both train and val, e.g. {sorted(both)[0]}")
    missing = [
        p
        for s in SPLITS
        for i in ids[s]
        for p in (voc / "JPEGImages" / f"{i}.jpg", voc / "SegmentationClass" / f"{i}.png")
        if not p.is_file()
    ]
    if missing:
        raise PrepareError(f"{len(missing)} listed file(s) are missing, e.g. {missing[0]}")
    how: dict[str, int] = {"link": 0, "copy": 0}
    for s in SPLITS:
        (out / s / "images").mkdir(parents=True)
        (out / s / "masks").mkdir(parents=True)
        for i in ids[s]:
            how[_place(voc / "JPEGImages" / f"{i}.jpg", out / s / "images" / f"{i}.jpg", copy)] += 1
            how[
                _place(voc / "SegmentationClass" / f"{i}.png", out / s / "masks" / f"{i}.png", copy)
            ] += 1
    classes = {str(k): name for k, name in enumerate(VOC_CLASSES)}
    (out / "classes.json").write_text(json.dumps(classes, indent=1) + "\n", encoding="utf-8")
    return {"samples": {s: len(ids[s]) for s in SPLITS}, "files": how}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("voc", type=Path, help="the VOC2012 folder (holds JPEGImages, ...)")
    ap.add_argument("out", type=Path, help="new, empty output folder")
    ap.add_argument("--copy", action="store_true", help="copy files instead of hard links")
    args = ap.parse_args(argv)
    try:
        info = prepare(args.voc, args.out, args.copy)
    except PrepareError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    n = info["samples"]
    print(f"train {n['train']}, val {n['val']}, total {sum(n.values())} samples; "
          f"{info['files']['link']} hard links, {info['files']['copy']} copies")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
