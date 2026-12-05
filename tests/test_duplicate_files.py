"""Unused same-name files are reported as a note, never as a finding.

Two cases: several mask files for one image (only one is read) and one image name with several
extensions (only one image is used). Which file is used does not change; the note only says so.
"""

import json
import shutil

import numpy as np
from PIL import Image
from typer.testing import CliRunner

import seglint
from seglint.cli import app
from seglint.loaders.png_masks import discover

runner = CliRunner()


def _dataset(root, n=8):
    rng = np.random.default_rng(3)
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(
            root / "images" / f"img{i}.jpg"
        )
        m = np.zeros((48, 64), np.uint8)
        m[10 + i : 30, 10 : 40 + i] = 1
        if i == 1:
            m[:] = 0  # one empty mask, so that there is a finding to compare
        Image.fromarray(m).save(root / "masks" / f"img{i}.png")
    return root


def _key(result):
    return sorted((f.check_id, f.severity.name, f.sample_id, f.message) for f in result.findings)


def _notes(result):
    return [w for w in result.warnings if w.get("kind") == "duplicate_files"]


def test_several_masks_for_one_image_give_a_note_and_change_nothing_else(tmp_path):
    plain = _dataset(tmp_path / "plain")
    extra = tmp_path / "extra"
    shutil.copytree(plain, extra)
    for i in (2, 3, 4, 5):  # a second mask for 4 images; the plain-named one sorts first
        shutil.copy(extra / "masks" / f"img{i}.png", extra / "masks" / f"img{i}_mask.png")
    base, dup = seglint.check(plain), seglint.check(extra)
    assert not _notes(base)
    (note,) = _notes(dup)
    assert note["files"] == "mask" and note["n"] == 4 and len(note["examples"]) == 3
    assert note["examples"][0] == {
        "kind": "mask", "sample": "img2", "used": "img2.png", "ignored": ["img2_mask.png"],
    }  # fmt: skip
    assert "4 image(s) have more than one mask file" in note["message"]
    assert "(and 1 more)" in note["message"]
    assert "only one mask per image is read; merge masks or use separate runs" in note["message"]
    # the same files are used as before, and findings, counts and budget are unchanged
    used = {s.id: s.mask_path.name for s in discover(extra).samples}
    assert used == {f"img{i}": f"img{i}.png" for i in range(8)}
    assert _key(dup) == _key(base) and _key(base)
    strip = lambda d: {k: v for k, v in d.items() if k != "warnings"}  # noqa: E731
    assert strip(dup.summary) == strip(base.summary)  # counts by check and severity, any-finding
    b1, b2 = seglint.check(plain, budget=3).budget, seglint.check(extra, budget=3).budget
    assert b1 == b2


def test_one_image_name_with_two_extensions_gives_a_note(tmp_path):
    root = _dataset(tmp_path / "d")
    shutil.copy(root / "images" / "img0.jpg", root / "images" / "img0.png")
    used = {s.id: s.image_path.name for s in discover(root).samples}
    assert used["img0"] == "img0.jpg"  # first in sorted order, as before
    (note,) = _notes(seglint.check(root))
    assert note["files"] == "image" and note["n"] == 1
    assert note["examples"][0]["used"] == "img0.jpg"
    assert note["examples"][0]["ignored"] == ["img0.png"]


def test_split_layout_names_the_split(tmp_path):
    root = tmp_path / "a"
    _dataset(root / "train")
    shutil.copy(root / "train" / "masks" / "img0.png", root / "train" / "masks" / "img0_gt.png")
    (note,) = _notes(seglint.check(root))
    assert note["examples"][0]["sample"] == "train/img0"
    assert note["examples"][0]["ignored"] == ["train/img0_gt.png"]


def test_terminal_note_report_box_json_and_quiet(tmp_path):
    root = _dataset(tmp_path / "d")
    shutil.copy(root / "masks" / "img2.png", root / "masks" / "img2_mask.png")
    r = runner.invoke(
        app, ["check", str(root), "--report", str(tmp_path / "r.html"), "--json",
              str(tmp_path / "r.json")],
    )  # fmt: skip
    assert r.exit_code in (0, 1), r.output
    assert "note: 1 image(s) have more than one mask file" in " ".join(r.output.split())
    html = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert 'id="duplicate-files-mask"' in html
    data = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert [w["files"] for w in data["warnings"] if w["kind"] == "duplicate_files"] == ["mask"]
    q = runner.invoke(app, ["check", str(root), "-q"])
    assert "more than one mask" not in q.output


def test_normal_folder_has_no_note(tmp_path):
    root = _dataset(tmp_path / "d")
    result = seglint.check(root)
    assert not _notes(result)
    r = runner.invoke(app, ["check", str(root), "--report", str(tmp_path / "r.html")])
    assert "more than one" not in r.output
    assert 'id="duplicate-files' not in (tmp_path / "r.html").read_text(encoding="utf-8")
