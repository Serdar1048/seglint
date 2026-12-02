"""COCO loader: the same synthetic dataset as PNG masks and as COCO polygons gives identical
findings (S/T/G/L); category mapping, crowd regions, RLE and the optional pycocotools."""

import json
import sys

import cv2
import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from seglint.checks.base import get_checks
from seglint.cli import app
from seglint.config import Config
from seglint.loaders.base import DatasetNotFoundError
from seglint.loaders.coco import (
    CocoAnn,
    CocoError,
    CocoRef,
    decode_uncompressed_rle,
    discover_coco,
    rasterize,
)
from seglint.loaders.png_masks import discover
from seglint.pipeline import run_pipeline

runner = CliRunner()
CAT_IDS = (5, 9, 20)  # non-contiguous COCO category ids -> classes 1, 2, 3
H, W = 96, 128


def ellipse(cx, cy, rx, ry, n=40):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.round(np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], axis=1)).astype(int)


def make_both(root, seed=0, n_clean=24):
    """Write `root/images`, `root/masks` (PNG) and `root/coco.json` (polygons) for one dataset.

    Returns the list of sample names. Both forms rasterize the very same integer polygons.
    """
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    entries = {}  # name -> (h, w, [(class_index, polygon)])

    def image(h, w):
        return cv2.resize(rng.integers(0, 256, (6, 8, 3), dtype=np.uint8), (w, h))

    def add(name, shapes, h=H, w=W, img=None):
        entries[name] = (h, w, shapes)
        Image.fromarray(image(h, w) if img is None else img).save(root / "images" / f"{name}.png")

    for k in range(n_clean):
        c1, c2 = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        add(
            f"clean{k:02d}",
            [
                (c1, ellipse(30 + rng.integers(-3, 4), 45, 14 + rng.integers(0, 4), 18)),
                (c2, ellipse(90 + rng.integers(-3, 4), 45, 16, 14 + rng.integers(0, 4))),
            ],
        )
    add("empty", [])
    blob = (1, ellipse(64, 48, 22, 18))
    add("speck", [blob, (2, np.array([[10, 10], [11, 10], [11, 11], [10, 11]]))])
    add("border", [(1, ellipse(0, 48, 20, 22))])
    add("many", [(1, ellipse(12 + 17 * (i % 6), 20 + 40 * (i // 6), 4, 4)) for i in range(12)])
    add("sizemismatch", [(1, ellipse(40, 35, 15, 12))], h=80, w=100, img=image(H, W))
    # leakage: an exact copy of an image + a lightly changed copy (the masks need not match)
    base = image(H, W)
    add("orig", [(1, ellipse(60, 48, 25, 20))], img=base)
    add("copy_exact", [(2, ellipse(40, 40, 15, 15))], img=base.copy())
    add(
        "copy_bright",
        [(3, ellipse(70, 50, 12, 12))],
        img=np.clip(base.astype(int) + 14, 0, 255).astype(np.uint8),
    )

    images, anns = [], []
    for i, (name, (h, w, shapes)) in enumerate(sorted(entries.items())):
        m = np.zeros((h, w), np.uint8)
        for cls, poly in shapes:
            cv2.fillPoly(m, [poly.astype(np.int32)], cls)
            anns.append(
                {
                    "id": len(anns) + 1,
                    "image_id": i,
                    "category_id": CAT_IDS[cls - 1],
                    "iscrowd": 0,
                    "segmentation": [poly.astype(float).ravel().tolist()],
                    "area": float(cv2.contourArea(poly.astype(np.float32))),
                }
            )
        Image.fromarray(m).save(root / "masks" / f"{name}.png")
        images.append({"id": i, "file_name": f"{name}.png", "height": h, "width": w})
    cats = [{"id": c, "name": f"cat{c}"} for c in CAT_IDS]
    (root / "coco.json").write_text(
        json.dumps({"images": images, "annotations": anns, "categories": cats}), encoding="utf-8"
    )
    return sorted(entries)


def findings(res):
    return sorted((i.check_id, i.sample_id, i.severity.name, round(i.score, 6)) for i in res.issues)


def test_png_and_coco_polygons_give_identical_findings(tmp_path):
    make_both(tmp_path)
    cfg = Config(classes={0: "background", 1: "a", 2: "b", 3: "c"})
    png = run_pipeline(
        discover(None, images=tmp_path / "images", masks=tmp_path / "masks").samples,
        get_checks(include_profile=True),
        cfg,
    )
    found = discover_coco(tmp_path / "coco.json", tmp_path / "images")
    coco = run_pipeline(found.samples, get_checks(include_profile=True), cfg)
    assert len(png.records) == len(coco.records) == len(found.samples)
    for a, b in zip(sorted(png.records, key=lambda r: r.sample_id),
                    sorted(coco.records, key=lambda r: r.sample_id), strict=True):  # fmt: skip
        assert a.sample_id == b.sample_id and a.class_pixel_counts == b.class_pixel_counts
        assert a.sha256 == b.sha256 and (a.phash, a.dhash) == (b.phash, b.dhash)
    assert findings(png) == findings(coco)
    kinds = {i.check_id for i in coco.issues}
    # the comparison is not vacuous: structural, statistical, geometric and leakage findings
    assert {"S003", "T001", "G001", "G004", "L001", "L002", "R000"} <= kinds


def test_category_ids_map_to_contiguous_classes(tmp_path):
    make_both(tmp_path, n_clean=2)
    found = discover_coco(tmp_path / "coco.json", tmp_path / "images")
    assert found.classes == {0: "background", 1: "cat5", 2: "cat9", 3: "cat20"}
    assert found.layout == "COCO" and found.samples[0].mask_path is None
    m = rasterize(found.samples[0].ann_ref)
    assert set(np.unique(m)) <= {0, 1, 2, 3}


def test_crowd_regions_become_ignore_and_instances_win(tmp_path):
    big = [[0, 0, 40, 0, 40, 40, 0, 40]]
    small = [[10, 10, 20, 10, 20, 20, 10, 20]]
    ref = CocoRef(
        50, 50,
        (CocoAnn(small, 2, False, 100.0), CocoAnn(big, 1, True, 1600.0)),
    )  # fmt: skip
    m = rasterize(ref, ignore_index=255)
    assert m[5, 5] == 255 and m[15, 15] == 2 and m[45, 45] == 0


def encode_rle(mask):
    """Uncompressed COCO RLE of a binary mask (column-major, starting with a run of zeros)."""
    flat, runs, cur, n = mask.T.ravel(), [], 0, 0
    for v in flat:
        if v == cur:
            n += 1
        else:
            runs.append(n)
            cur, n = int(v), 1
    runs.append(n)
    return runs


def test_uncompressed_rle_roundtrip_without_pycocotools():
    rng = np.random.default_rng(0)
    m = (rng.random((7, 9)) > 0.5).astype(np.uint8)
    assert np.array_equal(decode_uncompressed_rle(encode_rle(m), 7, 9), m)
    top = np.zeros((7, 9), np.uint8)
    top[0, :] = 1  # a mask starting with a one: the first run is 0
    assert encode_rle(top)[0] == 0 and np.array_equal(
        decode_uncompressed_rle(encode_rle(top), 7, 9), top
    )
    ref = CocoRef(7, 9, (CocoAnn({"size": [7, 9], "counts": encode_rle(m)}, 3, False, 1.0),))
    assert np.array_equal(rasterize(ref) == 3, m.astype(bool))


def test_compressed_rle_with_pycocotools(tmp_path):
    mu = pytest.importorskip("pycocotools.mask")
    m = np.zeros((20, 30), np.uint8)
    m[3:12, 5:25] = 1
    rle = mu.encode(np.asfortranarray(m))
    rle["counts"] = rle["counts"].decode("ascii")  # as stored in a COCO json file
    ref = CocoRef(20, 30, (CocoAnn(rle, 2, False, 180.0),))
    assert np.array_equal(rasterize(ref) == 2, m.astype(bool))


def test_compressed_rle_without_pycocotools_gives_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pycocotools", None)  # makes `import pycocotools` fail
    monkeypatch.setitem(sys.modules, "pycocotools.mask", None)
    (tmp_path / "images").mkdir()
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(tmp_path / "images" / "a.png")
    coco = {
        "images": [{"id": 1, "file_name": "a.png", "height": 8, "width": 8}],
        "annotations": [{
            "id": 1, "image_id": 1, "category_id": 1, "iscrowd": 1,
            "segmentation": {"size": [8, 8], "counts": "abc"},
        }],
        "categories": [{"id": 1, "name": "x"}],
    }  # fmt: skip
    (tmp_path / "c.json").write_text(json.dumps(coco), encoding="utf-8")
    with pytest.raises(CocoError, match="pycocotools"):
        discover_coco(tmp_path / "c.json", tmp_path / "images")
    r = runner.invoke(app, ["check", "--format", "coco", "--coco-json", str(tmp_path / "c.json")])
    assert r.exit_code == 2 and "pycocotools" in r.output


def test_core_imports_without_pycocotools():
    import subprocess

    code = (
        "import sys; sys.modules['pycocotools'] = None; sys.modules['pycocotools.mask'] = None; "
        "import seglint.cli, seglint.loaders.coco, seglint.pipeline; print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_cli_coco_format_end_to_end(tmp_path):
    make_both(tmp_path, n_clean=3)
    out = tmp_path / "o.json"
    args = ["check", "--format", "coco", "--coco-json", str(tmp_path / "coco.json"),
            "--images", str(tmp_path / "images"), "--json", str(out), "-q"]  # fmt: skip
    r = runner.invoke(app, args)
    assert r.exit_code in (0, 1), r.output
    rep = json.loads(out.read_text())
    assert (
        rep["summary"]["n_samples"] == 3 + 8 and rep["layout"] == "COCO"
        if "layout" in rep
        else True
    )
    r = runner.invoke(
        app, ["stats", "--format", "coco", "--coco-json", str(tmp_path / "coco.json")]
    )
    assert r.exit_code == 0 and "cat5" in r.output


def test_cli_coco_errors(tmp_path):
    r = runner.invoke(app, ["check", "--format", "coco"])
    assert r.exit_code == 2
    r = runner.invoke(app, ["check", "--format", "coco", "--coco-json", str(tmp_path / "no.json")])
    assert r.exit_code == 2
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert (
        runner.invoke(
            app, ["check", "--format", "coco", "--coco-json", str(tmp_path / "bad.json")]
        ).exit_code
        == 2
    )
    assert issubclass(CocoError, DatasetNotFoundError)
    r = runner.invoke(app, ["check", str(tmp_path), "--format", "xml"])
    assert r.exit_code == 2
