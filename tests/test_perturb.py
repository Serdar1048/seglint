"""Unit tests for the perturbation functions of scripts/perturb_benchmark.py (synthetic only)."""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "perturb_benchmark.py"
if not _PATH.exists():  # scripts/ is not in the source archive (sdist)
    pytest.skip("needs the repository's scripts/ folder", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("perturb_benchmark", _PATH)
pb = importlib.util.module_from_spec(_spec)
sys.modules["perturb_benchmark"] = pb
_spec.loader.exec_module(pb)

H, W = 400, 400


def disc(cy=200, cx=200, r=80, shape=(H, W)) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, (cx, cy), r, 1, -1)
    return m > 0


def iou(a, b) -> float:
    return np.logical_and(a, b).sum() / np.logical_or(a, b).sum()


def n_components(m) -> int:
    return cv2.connectedComponents(m.astype(np.uint8))[0] - 1


def n_holes(m) -> int:
    _, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return 0 if hier is None else int((hier[0][:, 3] >= 0).sum())


def rng(seed=0):
    return np.random.default_rng(seed)


def test_lesion_size_is_long_side_of_bbox():
    m = np.zeros((50, 80), bool)
    m[10:20, 5:45] = True
    assert pb.lesion_size(m) == 40
    assert pb.lesion_size(np.zeros((5, 5), bool)) == 0


@pytest.mark.parametrize("level", [0, 1, 2])
def test_shift_moves_centroid_by_expected_distance(level):
    m = disc()
    out, valid, info = pb.perturb(m, "shift", level, rng(level))
    assert valid
    d = pb.PARAMS["shift"][level] * pb.lesion_size(m)
    c0 = np.argwhere(m).mean(0)
    c1 = np.argwhere(out).mean(0)
    assert abs(np.hypot(*(c1 - c0)) - d) <= 1.5
    assert abs(out.sum() - m.sum()) <= 0.01 * m.sum()  # fully inside: area kept
    # IoU of a disc of radius R shifted by d: decreases with d, still high for 2-10% of 2R
    assert 0.75 < iou(out, m) < 0.99


def test_dilate_and_erode_change_radius():
    m = disc(r=80)
    L = pb.lesion_size(m)
    for kind, sign in (("dilate", 1), ("erode", -1)):
        out, valid, info = pb.perturb(m, kind, 2, rng())
        r = 80 + sign * 0.10 * L
        assert valid
        assert abs(out.sum() - np.pi * r * r) / (np.pi * r * r) < 0.05


def test_erode_heavy_on_thin_mask_is_invalid():
    m = np.zeros((H, W), bool)
    m[100:104, 20:380] = True  # 4 px thick, 360 px long: 10% of L = 36 px erases it
    out, valid, _ = pb.perturb(m, "erode", 2, rng())
    assert not valid and not out.any()


def test_relocate_crops_at_border_and_flags_empty_as_invalid():
    m = disc(cy=200, cx=200, r=80)
    out, valid, info = pb.perturb(m, "relocate", 2, rng(3))  # shift by 100% of L = 161 px
    assert valid and 0 < info["kept_frac"] <= 1.0
    tiny = np.zeros((H, W), bool)
    tiny[0:3, 0:3] = True
    # moving a 3 px mask by 3 px in some direction near the corner can leave nothing
    results = [pb.perturb(tiny, "relocate", 2, rng(s))[1] for s in range(20)]
    assert not all(results)


@pytest.mark.parametrize(("level", "target"), [(0, 20), (1, 10), (2, 5)])
def test_simplify_reaches_vertex_target(level, target):
    m = disc(r=120)
    out, valid, _ = pb.perturb(m, "simplify", level, rng())
    assert valid
    cs, _ = cv2.findContours(out.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly = cv2.approxPolyDP(cs[0], 1.0, True)
    assert len(poly) <= target + 2  # rasterisation can add a corner or two
    # a 5-gon with vertices on the circle covers at most ~76% of it (regular pentagon)
    assert iou(out, m) > 0.55


@pytest.mark.parametrize(("level", "n"), [(0, 3), (1, 10), (2, 30)])
def test_holes_adds_interior_holes(level, n):
    m = disc(r=150)
    out, valid, _ = pb.perturb(m, "holes", level, rng(level))
    assert valid
    assert n_holes(m) == 0
    assert 1 <= n_holes(out) <= n  # overlapping discs can merge
    assert out.sum() < m.sum()
    # holes stay inside: the filled outer outline is the original disc
    assert np.array_equal(pb._fill(m.shape, pb._outer_contours(out)), m)


@pytest.mark.parametrize(("level", "n"), [(0, 3), (1, 10), (2, 30)])
def test_specks_add_separate_components_outside(level, n):
    m = disc(r=60)
    out, valid, _ = pb.perturb(m, "specks", level, rng(level))
    assert valid
    assert (out & m).sum() == m.sum()
    assert 2 <= n_components(out) <= n + 1


@pytest.mark.parametrize("level", [0, 1, 2])
def test_rough_boundary_keeps_shape_but_changes_outline(level):
    m = disc(r=120)
    out, valid, _ = pb.perturb(m, "rough_boundary", level, rng(level))
    assert valid
    assert out.sum() != m.sum()
    assert iou(out, m) > 0.9


def test_wrong_mask_takes_donor_resized_to_image():
    m = disc(shape=(300, 500))
    donor = np.zeros((100, 100), bool)
    donor[10:30, 60:90] = True
    out, valid, _ = pb.perturb(m, "wrong_mask", 0, rng(), donor=donor)
    assert valid and out.shape == m.shape
    assert out[30:90, 300:450].all()  # the donor's box, scaled by 5 x 3


def test_perturbation_is_deterministic_for_a_seed():
    m = disc()
    for kind in ("shift", "holes", "specks", "rough_boundary"):
        a = pb.perturb(m, kind, 1, np.random.default_rng([5678, 1, 2]))[0]
        b = pb.perturb(m, kind, 1, np.random.default_rng([5678, 1, 2]))[0]
        assert np.array_equal(a, b)


def test_auroc_and_budget_helpers():
    assert pb.auroc(np.array([1.0, 1.0]), np.array([0.0, 0.0])) == 1.0
    assert pb.auroc(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0.5
    assert pb.budget_fraction(np.array([1.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0]), 2) == 1.0
    # top 3 = two certain positives + one slot from a tie of 1 positive and 3 negatives
    assert pb.budget_fraction(np.array([1.0, 1.0, 0.0]), np.array([0.0] * 3), 3) == pytest.approx(
        (2 + 0.25) / 3
    )


def _roughness(m) -> float:
    """perimeter / sqrt(area) of the largest outer contour (the measure G005 uses)."""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    return cv2.arcLength(c, True) / np.sqrt(m.sum())


def _ellipse_with_hole() -> np.ndarray:
    m = np.zeros((600, 600), np.uint8)
    cv2.ellipse(m, (300, 300), (200, 140), 20, 0, 360, 1, -1)
    cv2.circle(m, (300, 300), 20, 0, -1)
    return m > 0


@pytest.mark.parametrize("seed", range(5))
def test_rough_boundary_v2_adds_no_holes_and_roughness_grows_with_level(seed):
    m = _ellipse_with_hole()
    assert n_holes(m) == 1
    values = [_roughness(m)]
    for level in range(3):
        out, valid, _ = pb.perturb(m, "rough_boundary", level, np.random.default_rng(seed))
        assert valid
        assert n_holes(out) <= n_holes(m)  # the old per-point jitter punched hundreds of holes
        assert n_components(out) == 1
        values.append(_roughness(out))
    assert values == sorted(values) and len(set(values)) == 4


# ---- final-benchmark kinds ------------------------------------------------------------------


def test_empty_is_empty_and_counts_as_valid():
    out, valid, _ = pb.perturb(disc(), "empty", 0, rng())
    assert valid and not out.any()


def test_full_fills_the_image():
    out, valid, _ = pb.perturb(disc(), "full", 0, rng())
    assert valid and out.all()


@pytest.mark.parametrize(("level", "target"), [(0, 5), (1, 15), (2, 40)])
def test_fragment_reaches_the_target_piece_count(level, target):
    m = disc(r=150)
    out, valid, info = pb.perturb(m, "fragment", level, rng(level))
    assert valid
    assert target <= info["pieces"] == pb.n_pieces(out) <= 2 * target + 5
    assert out.sum() < m.sum() and not (out & ~m).any()  # only cuts, nothing added
    assert out.sum() > 0.6 * m.sum()  # thin cuts: most of the mask survives


def test_fragment_cut_width_is_about_one_percent_of_lesion_size():
    m = np.zeros((600, 600), bool)
    m[100:500, 100:500] = True  # L = 400 -> cut width max(2, 4) = 4 px
    out, _, _ = pb.perturb(m, "fragment", 0, np.random.default_rng(3))
    removed = m.sum() - out.sum()
    assert removed > 0
    # each cut through a 400 px square removes about 400..570 px * width; width 4 -> < 3000/cut
    assert removed / max(pb.n_pieces(out) - 1, 1) < 3000


@pytest.mark.parametrize("level", [0, 1])
def test_dilate_heavy_grows_by_the_heavy_radius(level):
    m = disc(r=60, shape=(600, 600), cy=300, cx=300)
    L = pb.lesion_size(m)
    out, valid, info = pb.perturb(m, "dilate_heavy", level, rng())
    r = 60 + pb.PARAMS["dilate_heavy"][level] * L
    assert valid and abs(out.sum() - np.pi * r * r) / (np.pi * r * r) < 0.05


def test_erode_heavy_that_removes_the_mask_is_invalid():
    m = disc(r=60)  # L = 121; 50% of L = 60.5 px removes a disc of radius 60 entirely
    out, valid, _ = pb.perturb(m, "erode_heavy", 1, rng())
    assert not valid and not out.any()
    out, valid, _ = pb.perturb(m, "erode_heavy", 0, rng())  # 25%: radius 60 - 30 = 30 left
    assert valid and abs(out.sum() - np.pi * 30**2) / (np.pi * 30**2) < 0.1


def test_relocate_far_moves_by_one_and_a_half_lesion_sizes_and_crops():
    m = disc(cy=200, cx=200, r=80)
    out, valid, info = pb.perturb(m, "relocate_far", 0, rng(1))
    assert info["dist_px"] == round(1.5 * pb.lesion_size(m), 1)
    assert info["kept_frac"] < 1.0  # 241 px from the centre of a 400 px image: partly outside


def test_existing_kinds_keep_their_variant_index_and_names():
    names = [pb._variant_name(k, i) for k, i in pb._variants()]
    assert names[:25] == [
        *(f"{k}_{lv}" for k in ("shift", "dilate", "erode", "simplify", "relocate", "holes",
                                "specks", "rough_boundary") for lv in pb.LEVELS),
        "wrong_mask",
    ][:25]  # fmt: skip
    assert names[25:] == [
        "empty", "full", "fragment_light", "fragment_medium", "fragment_heavy",
        "dilate_heavy_25", "dilate_heavy_50", "erode_heavy_25", "erode_heavy_50", "relocate_far",
    ]  # fmt: skip


def test_final_verdict_thresholds_match_the_preregistration():
    assert pb._verdict(0.80) == "catches"
    assert pb._verdict(0.79) == "partly" and pb._verdict(0.60) == "partly"
    assert pb._verdict(0.59) == "does not catch"


def test_final_sample_scores_rank_severity_first_over_all_samples():
    def iss(cid, sid, sev, score):
        return {"check_id": cid, "severity": sev, "sample_id": sid, "message": "", "score": score}

    issues = [
        iss("G003", "a", "INFO", 0.9),
        iss("G003", "b", "INFO", 0.1),
        iss("T001", "c", "WARNING", 0.01),
        iss("L002", "d", "WARNING", 1.0),  # not scored: dataset hygiene
        iss("R000", "e", "INFO", 0.0),  # not scored: notice
    ]
    universe = ["a", "b", "c", "d", "e", "f", "g", "h"]
    sc = pb._sample_scores(issues, universe)
    assert set(sc) == {"a", "b", "c"}
    assert sc["c"][0] > sc["a"][0] > sc["b"][0]  # WARNING beats any INFO; then percentile
    assert sc["c"][1:] == (1, "T001") and sc["a"][1:] == (0, "G003")
    # percentile over all 8 samples: 'a' is the top G003 score -> (7 + 0.5) / 8
    assert abs(sc["a"][0] - (1 + 7.5 / 8)) < 1e-9
