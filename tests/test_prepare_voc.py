"""scripts/prepare_voc.py on a tiny synthetic VOC-like folder (no real VOC data)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import seglint

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "prepare_voc.py"
if not _PATH.exists():  # scripts/ is not in the source archive (sdist)
    pytest.skip("needs the repository's scripts/ folder", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("prepare_voc", _PATH)
pv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pv)


def _voc(root: Path, train=("2007_000001", "2007_000002"), val=("2008_000003",), extra=2):
    """VOC2012-like folder: JPEGImages (with photos that have no mask), palette PNG masks with a
    255 border, ImageSets/Segmentation lists."""
    voc = root / "VOC2012"
    for d in ("JPEGImages", "SegmentationClass", "ImageSets/Segmentation"):
        (voc / d).mkdir(parents=True)
    palette = [0] * 768
    palette[3:6] = [128, 0, 0]
    palette[765:768] = [224, 224, 192]
    for k, i in enumerate((*train, *val, *(f"2009_00000{n}" for n in range(extra)))):
        Image.fromarray(np.full((20, 24, 3), 40 * k, np.uint8)).save(
            voc / "JPEGImages" / f"{i}.jpg"
        )
        if i in train or i in val:
            m = np.zeros((20, 24), np.uint8)
            m[4:12, 5:15] = 255
            m[5:11, 6:14] = 1 + k % 2
            im = Image.fromarray(m, mode="P")
            im.putpalette(palette)
            im.save(voc / "SegmentationClass" / f"{i}.png")
    for name, ids in (("train", train), ("val", val)):
        (voc / "ImageSets" / "Segmentation" / f"{name}.txt").write_text("\n".join(ids) + "\n")
    return voc


def test_builds_layout_a_with_splits_and_classes(tmp_path, capsys):
    voc, out = _voc(tmp_path / "src"), tmp_path / "prepared"
    before = sorted(p.relative_to(voc) for p in voc.rglob("*"))
    assert pv.main([str(voc), str(out)]) == 0
    assert "train 2, val 1, total 3 samples" in capsys.readouterr().out
    assert sorted(p.name for p in (out / "train" / "images").iterdir()) == [
        "2007_000001.jpg",
        "2007_000002.jpg",
    ]
    assert [p.name for p in (out / "val" / "masks").iterdir()] == ["2008_000003.png"]
    classes = json.loads((out / "classes.json").read_text(encoding="utf-8"))
    assert len(classes) == 21 and classes["0"] == "background" and classes["20"] == "tvmonitor"
    assert sorted(p.relative_to(voc) for p in voc.rglob("*")) == before  # source untouched
    # seglint reads it: layout A, two splits, palette indices as classes, 255 ignored
    res = seglint.check(out, classes=out / "classes.json", select="S,T001")
    assert res.layout == "A" and res.n_samples == 3
    assert {r.split for r in res.records} == {"train", "val"}
    assert not [i for i in res.findings if i.check_id.startswith("S")]
    assert all(set(r.class_pixel_counts) <= {0, 1, 2} for r in res.records)


def test_copy_mode_and_refusals(tmp_path):
    voc = _voc(tmp_path / "src")
    info = pv.prepare(voc, tmp_path / "c", copy=True)
    assert info["files"] == {"link": 0, "copy": 6} and info["samples"] == {"train": 2, "val": 1}
    with pytest.raises(pv.PrepareError, match="not empty"):
        pv.prepare(voc, tmp_path / "c")
    (voc / "SegmentationClass" / "2008_000003.png").unlink()
    with pytest.raises(pv.PrepareError, match="missing"):
        pv.prepare(voc, tmp_path / "d")
    dup = _voc(tmp_path / "dup", train=("a",), val=("a",))
    with pytest.raises(pv.PrepareError, match="both train and val"):
        pv.prepare(dup, tmp_path / "e")
    assert pv.main([str(dup), str(tmp_path / "f")]) == 2
