import numpy as np
import pytest
from PIL import Image

from seglint.checks.base import get_checks
from seglint.config import Config
from seglint.loaders.png_masks import discover
from seglint.pipeline import run_pipeline

from .conftest import write_pair
from .fixtures.make_dataset import CLASSES, INJECTIONS, make_dataset


def run(root, cfg=None, select=None):
    cfg = cfg or Config()
    res = run_pipeline(discover(root).samples, get_checks(select=select or ["S"]), cfg)
    return res.issues


def ids(issues, check):
    return {i.sample_id for i in issues if i.check_id == check}


# --- accuracy on the synthetic dataset ---------------------------------------------------


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    gt = make_dataset(root, seed=0)
    return gt, run(root, Config(classes=dict(CLASSES)))


def test_generator_is_deterministic(tmp_path):
    a = make_dataset(tmp_path / "a", seed=3)
    b = make_dataset(tmp_path / "b", seed=3)
    assert a.to_json() == b.to_json()
    name = "train/images/clean_0000.png"
    assert (a.root / name).read_bytes() == (b.root / name).read_bytes()


def test_generator_ground_truth_shape(synthetic):
    gt, _ = synthetic
    assert set(gt.by_check) == set(INJECTIONS)
    for check, (n, _desc) in INJECTIONS.items():
        assert len(gt.by_check[check]) == n
    assert len(gt.clean) == 62 and gt.n_samples == 62 + sum(n for n, _ in INJECTIONS.values())
    assert (gt.root / "ground_truth.json").is_file()


@pytest.mark.parametrize("check", sorted(INJECTIONS))
def test_recall_and_false_alarms_per_check(synthetic, check):
    gt, issues = synthetic
    found = ids(issues, check)
    expected = gt.by_check[check]
    recall = len(found & expected) / len(expected)
    false_alarms = found - expected  # flagged by this check but not injected with it
    print(f"{check}: recall={recall:.0%} ({len(found & expected)}/{len(expected)}) "
          f"false_alarms={len(false_alarms)}")  # fmt: skip
    assert recall == 1.0, f"{check} missed {sorted(expected - found)}"
    assert not false_alarms, f"{check} false alarms: {sorted(false_alarms)}"


def test_no_issue_on_clean_samples_and_no_wrong_check_ids(synthetic):
    gt, issues = synthetic
    assert not [i for i in issues if i.sample_id in gt.clean]
    injected = {}
    for check, sids in gt.by_check.items():
        for s in sids:
            injected[s] = check
    # every injected sample carries exactly its own check id and nothing else
    for i in issues:
        assert injected.get(i.sample_id) == i.check_id, (i.sample_id, i.check_id)
    assert len(issues) == len(injected)


def test_issue_wording_is_never_definitive(synthetic):
    _, issues = synthetic
    for i in issues:
        assert "wrong label" not in i.message.lower()
        assert 0.0 <= i.score <= 1.0


# --- per-check unit tests ------------------------------------------------------------------


def one(tmp_path, **kw):
    write_pair(tmp_path / "images", tmp_path / "masks", "a", **kw)
    return run(tmp_path)


def test_s001_missing_mask(tmp_path):
    issues = one(tmp_path, mask=False)
    assert [(i.check_id, i.sample_id) for i in issues] == [("S001", "a")]


def test_s002_orphan_mask(tmp_path):
    issues = one(tmp_path, image=False)
    assert [(i.check_id, i.sample_id) for i in issues] == [("S002", "a")]


def test_s003_size_mismatch_and_transposed_hint(tmp_path):
    write_pair(tmp_path / "images", tmp_path / "masks", "a", size=(16, 24))
    Image.fromarray(np.zeros((24, 16), np.uint8)).save(tmp_path / "masks" / "a.png")
    (i,) = run(tmp_path)
    assert i.check_id == "S003" and i.data["transposed"] is True
    Image.fromarray(np.zeros((5, 5), np.uint8)).save(tmp_path / "masks" / "a.png")
    (i,) = run(tmp_path)
    assert i.check_id == "S003" and "transposed" not in i.data


def test_s003_silent_when_sizes_match(tmp_path):
    assert one(tmp_path) == []


def test_s005_needs_class_list_and_respects_ignore_index(tmp_path):
    mask = np.zeros((16, 16), np.uint8)
    mask[0, :] = 255
    mask[5, 5] = 9
    write_pair(tmp_path / "images", tmp_path / "masks", "a", mask=mask)
    assert run(tmp_path) == []  # no class list configured -> nothing to compare against
    (i,) = run(tmp_path, Config(classes={0: "bg", 1: "fg"}))
    assert i.check_id == "S005" and i.data["values"] == [9]
    assert run(tmp_path, Config(classes={0: "bg", 9: "fg"})) == []  # 255 is ignore_index
    (i,) = run(tmp_path, Config(classes={0: "bg"}, ignore_index=9))  # now 255 is a real value
    assert i.data["values"] == [255]


def test_s005_skips_lossy_masks(tmp_path):
    write_pair(tmp_path / "images", tmp_path / "masks", "a", mask=False)
    noisy = np.random.default_rng(0).integers(0, 255, (16, 16), dtype=np.uint8)
    Image.fromarray(noisy).save(tmp_path / "masks" / "a.jpg")
    assert {i.check_id for i in run(tmp_path, Config(classes={0: "bg"}))} == {"S008"}


def test_s006_rgb_mask_flagged_unless_palette(tmp_path):
    rgb = np.zeros((16, 16, 3), np.uint8)
    rgb[4:8, 4:8] = (200, 30, 30)
    write_pair(tmp_path / "images", tmp_path / "masks", "a", mask=rgb)
    (i,) = run(tmp_path)
    assert i.check_id == "S006" and i.data["mode"] == "RGB"
    assert "palette" in i.message
    assert run(tmp_path, Config(palette={(200, 30, 30): 1, (0, 0, 0): 0})) == []


def test_s006_ignores_indexed_and_16bit_masks(tmp_path):
    write_pair(tmp_path / "images", tmp_path / "masks", "a", mask=np.ones((16, 16), np.uint16))
    assert run(tmp_path) == []


def _exif_jpg(path, size_hw, orientation):
    ex = Image.Exif()
    ex[0x0112] = orientation
    Image.fromarray(np.zeros((*size_hw, 3), np.uint8)).save(path, exif=ex)


@pytest.mark.parametrize(
    ("orientation", "square", "expected"),
    [(6, False, ["S007"]), (8, False, ["S007"]), (5, False, ["S007"]), (7, False, ["S007"]),
     (1, False, []), (3, False, []), (2, False, []), (4, False, []),
     (6, True, [])],
)  # fmt: skip
def test_s007_exif_orientation(tmp_path, orientation, square, expected):
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    hw = (16, 16) if square else (16, 24)
    _exif_jpg(tmp_path / "images" / "a.jpg", hw, orientation)
    Image.fromarray(np.zeros(hw, np.uint8)).save(tmp_path / "masks" / "a.png")
    assert [i.check_id for i in run(tmp_path)] == expected


def test_s007_not_raised_when_mask_is_rotated_instead(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    _exif_jpg(tmp_path / "images" / "a.jpg", (16, 24), 6)
    Image.fromarray(np.zeros((24, 16), np.uint8)).save(tmp_path / "masks" / "a.png")
    assert [i.check_id for i in run(tmp_path)] == ["S003"]  # reported once, as a size mismatch


def test_s008_jpeg_mask(tmp_path):
    write_pair(tmp_path / "images", tmp_path / "masks", "a", mask=False)
    Image.fromarray(np.zeros((16, 16), np.uint8)).save(tmp_path / "masks" / "a.jpg")
    (i,) = run(tmp_path)
    assert i.check_id == "S008" and i.data["format"] == "JPEG"


def test_s008_detects_by_content_not_extension(tmp_path):
    write_pair(tmp_path / "images", tmp_path / "masks", "a", mask=False)
    Image.fromarray(np.zeros((16, 16), np.uint8)).save(tmp_path / "masks" / "a.png", format="JPEG")
    assert [i.check_id for i in run(tmp_path)] == ["S008"]


def test_s004_comes_from_pipeline_and_blocks_other_checks(tmp_path):
    write_pair(tmp_path / "images", tmp_path / "masks", "a")
    (tmp_path / "masks" / "a.png").write_bytes(b"junk")
    assert [i.check_id for i in run(tmp_path)] == [
        "S004"
    ]  # no S003/S005... on the half-loaded pair
