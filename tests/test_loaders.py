import numpy as np
import pytest
from PIL import Image

from seglint.loaders.base import DatasetNotFoundError
from seglint.loaders.png_masks import (
    detect_layout,
    discover,
    inspect_mask,
    load_image,
    load_mask,
    read_exif_orientation,
)

from .conftest import write_pair


def ids(res):
    return sorted(s.id for s in res.samples)


def test_layout_a(tmp_path):
    for split in ("train", "val"):
        write_pair(tmp_path / split / "images", tmp_path / split / "masks", "a")
    assert detect_layout(tmp_path) == "A"
    res = discover(tmp_path)
    assert res.layout == "A"
    assert ids(res) == ["train/a", "val/a"]
    assert sorted(res.splits) == ["train", "val"]
    assert all(s.image_path and s.mask_path for s in res.samples)


def test_layout_b(tmp_path):
    for split in ("train", "test"):
        write_pair(tmp_path / "images" / split, tmp_path / "masks" / split, "x")
    assert detect_layout(tmp_path) == "B"
    res = discover(tmp_path)
    assert ids(res) == ["test/x", "train/x"]
    assert {s.split for s in res.samples} == {"train", "test"}


def test_layout_c_and_explicit_dirs(tmp_path):
    write_pair(tmp_path / "images", tmp_path / "masks", "x")
    assert detect_layout(tmp_path) == "C"
    assert discover(tmp_path).samples[0].split is None
    other = tmp_path / "elsewhere"
    write_pair(other / "i", other / "m", "y")
    res = discover(None, images=other / "i", masks=other / "m")
    assert ids(res) == ["y"] and res.layout == "C"


def test_forced_layout_and_errors(tmp_path):
    write_pair(tmp_path / "images", tmp_path / "masks", "x")
    assert discover(tmp_path, layout="c").layout == "C"
    assert discover(tmp_path, layout="B").samples == []  # forced, but no split dirs
    with pytest.raises(DatasetNotFoundError):
        discover(tmp_path, layout="Z")
    with pytest.raises(DatasetNotFoundError):
        discover(tmp_path / "nope")
    with pytest.raises(DatasetNotFoundError):
        discover(None, images=tmp_path / "images")
    with pytest.raises(DatasetNotFoundError):
        discover(None, images=tmp_path / "x", masks=tmp_path / "y")
    (tmp_path / "empty").mkdir()
    with pytest.raises(DatasetNotFoundError):
        discover(tmp_path / "empty")
    assert discover(tmp_path / "empty", layout="A").samples == []


def test_orphans_and_missing(tmp_path):
    img, msk = tmp_path / "images", tmp_path / "masks"
    write_pair(img, msk, "ok")
    write_pair(img, msk, "no_mask", mask=False)
    write_pair(img, msk, "orphan", image=False)
    by_id = {s.id: s for s in discover(tmp_path).samples}
    assert by_id["no_mask"].mask_path is None
    assert by_id["orphan"].image_path is None and by_id["orphan"].mask_path is not None
    assert by_id["ok"].image_path and by_id["ok"].mask_path


@pytest.mark.parametrize("suffix", ["_mask", "_segmentation", "_gt"])
def test_mask_suffix_matching(tmp_path, suffix):
    img, msk = tmp_path / "images", tmp_path / "masks"
    write_pair(img, msk, "pic1", mask_name=f"pic1{suffix}")
    for cfg_suffix in (suffix, ""):  # configured and auto-detected common suffixes
        res = discover(tmp_path, mask_suffix=cfg_suffix)
        assert ids(res) == ["pic1"] and res.samples[0].mask_path is not None


def test_case_and_extension_insensitive(tmp_path):
    img, msk = tmp_path / "images", tmp_path / "masks"
    img.mkdir()
    msk.mkdir()
    Image.new("RGB", (8, 8)).save(img / "Photo1.JPG")
    Image.new("L", (8, 8)).save(msk / "photo1.png")
    res = discover(tmp_path)
    assert len(res.samples) == 1
    s = res.samples[0]
    assert s.image_path and s.mask_path and s.id == "Photo1"


def test_nested_dirs_keep_relative_id(tmp_path):
    write_pair(tmp_path / "images" / "sub", tmp_path / "masks" / "sub", "n")
    assert ids(discover(tmp_path)) == ["sub/n"]


def test_load_mask_variants(tmp_path):
    arr = np.zeros((6, 6), np.uint8)
    arr[2:4, 2:4] = 255
    Image.fromarray(arr).save(tmp_path / "bin.png")
    assert load_mask(tmp_path / "bin.png").max() == 255
    assert load_mask(tmp_path / "bin.png", binary=True).max() == 1

    p = Image.fromarray(np.array([[0, 1], [2, 1]], np.uint8)).convert("P")
    p.save(tmp_path / "idx.png")
    assert load_mask(tmp_path / "idx.png").tolist() == [[0, 1], [2, 1]]
    assert inspect_mask(tmp_path / "idx.png").mode == "P"

    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[0, 0] = (255, 0, 0)
    rgb[1, 1] = (1, 2, 3)
    Image.fromarray(rgb).save(tmp_path / "rgb.png")
    assert load_mask(tmp_path / "rgb.png").shape == (2, 2, 3)
    mapped = load_mask(tmp_path / "rgb.png", palette={(255, 0, 0): 1, (0, 0, 0): 0})
    assert mapped.tolist() == [[1, 0], [0, 255]]


def test_load_image_exif_and_format(tmp_path):
    im = Image.new("RGB", (10, 4))
    exif = Image.Exif()
    exif[0x0112] = 6
    im.save(tmp_path / "e.jpg", exif=exif)
    assert read_exif_orientation(tmp_path / "e.jpg") == 6
    assert load_image(tmp_path / "e.jpg").shape == (4, 10, 3)  # raw, not transposed
    assert inspect_mask(tmp_path / "e.jpg").format == "JPEG"
    im.save(tmp_path / "n.png")
    assert read_exif_orientation(tmp_path / "n.png") == 1


def _junk_dataset(tmp_path):
    """Layout A with one real pair per split plus macOS/Windows junk in every folder."""
    for split in ("train", "val"):
        img, msk = tmp_path / split / "images", tmp_path / split / "masks"
        write_pair(img, msk, "a")
        (msk / "._a.png").write_bytes(b"\x00\x05\x16\x07 AppleDouble")  # not an image
        (img / ".DS_Store").write_bytes(b"junk")
        (img / "Thumbs.db").write_bytes(b"junk")
        (msk / "desktop.ini").write_text("[.ShellClassInfo]")
        mac = msk / "__MACOSX"
        mac.mkdir()
        (mac / "b.png").write_bytes(b"junk")
    (tmp_path / "__MACOSX" / "images").mkdir(parents=True)  # junk split dir: not a split
    (tmp_path / "__MACOSX" / "masks").mkdir()
    return tmp_path


def test_hidden_and_os_junk_files_are_skipped_and_counted(tmp_path):
    from seglint.loaders.png_masks import discover

    res = discover(_junk_dataset(tmp_path))
    assert res.splits == ["train", "val"]
    assert sorted(s.id for s in res.samples) == ["train/a", "val/a"]
    assert all(s.image_path and s.mask_path for s in res.samples)
    assert res.skipped_junk == 2 * 5


def test_junk_files_produce_no_findings_in_check(tmp_path):
    import json

    from typer.testing import CliRunner

    from seglint.cli import app

    root = _junk_dataset(tmp_path / "ds")
    out = tmp_path / "out.json"
    r = CliRunner().invoke(app, ["check", str(root), "--json", str(out), "--select", "S"])
    assert r.exit_code == 0, r.output
    assert "10 hidden/junk file(s) skipped" in r.output
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["summary"]["skipped_junk"] == 10
    assert not [i for i in data["issues"] if i["check_id"].startswith("S")]
