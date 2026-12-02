import math

import cv2
import numpy as np
import pytest

from seglint.checks.base import CheckContext
from seglint.checks.geometric import G001, G002, G003, G004, G005
from seglint.config import Config
from seglint.models import ComponentStat, SampleRecord, Severity
from seglint.pipeline import build_record, downscale_mask, extract_components


def rect(h, w, y, x, rh, rw, cls=1):
    m = np.zeros((h, w), np.uint8)
    m[y : y + rh, x : x + rw] = cls
    return m


def record_from(mask, cfg=None, sid="s", split=None):
    cfg = cfg or Config()
    from seglint.models import Sample

    return build_record(Sample(sid, split, None, None), mask, cfg)


def run(check, mask, cfg=None):
    cfg = cfg or Config()
    return check.run_record(CheckContext(cfg), record_from(mask, cfg))


# --- perimeter via cv2.arcLength ------------------------------------------------------------


@pytest.mark.parametrize(("h", "w"), [(10, 6), (5, 5), (1, 9), (30, 2)], ids=lambda v: str(v))
def test_perimeter_of_filled_rectangle_is_arclength_of_closed_contour(h, w):
    comp = extract_components(rect(60, 60, 10, 12, h, w), 255)[1][0]
    # contour points are boundary pixel centres: 2 * ((w-1) + (h-1)) for a filled rectangle
    assert comp.perimeter == pytest.approx(2 * ((w - 1) + (h - 1)))
    assert comp.area == h * w and comp.bbox == (12, 10, w, h)


def test_perimeter_matches_cv2_arclength_for_a_disk():
    m = np.zeros((80, 80), np.uint8)
    cv2.circle(m, (40, 40), 25, 1, -1)
    comp = extract_components(m, 255)[1][0]
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    assert comp.perimeter == pytest.approx(cv2.arcLength(contours[0], True))
    assert comp.perimeter == pytest.approx(2 * math.pi * 25, rel=0.15)  # sanity: close to 2*pi*r


def test_single_pixel_component_has_zero_perimeter():
    comp = extract_components(rect(10, 10, 4, 4, 1, 1), 255)[1][0]
    assert comp.area == 1 and comp.perimeter == 0.0


def test_hole_areas_are_exact_and_border_gaps_are_not_holes():
    m = rect(40, 40, 5, 5, 30, 30)
    m[10:13, 10:13] = 0  # 3x3 hole
    m[20, 20] = 0  # 1 px hole
    m[5, 15:18] = 0  # notch open to the outside: background, not a hole
    comp = extract_components(m, 255)[1][0]
    assert sorted(comp.hole_areas) == [1, 9] and comp.n_holes == 2


def test_classes_ignore_index_and_skip():
    m = rect(20, 20, 2, 2, 5, 5, 1)
    m[10:14, 10:14] = 2
    m[0, 0] = 255
    comps = extract_components(m, 255, skip={0})
    assert set(comps) == {1, 2}
    assert set(extract_components(m, 255)) == {0, 1, 2}


# --- analysis grid ----------------------------------------------------------------------------


def test_downscale_mask_nearest_and_dtype():
    m = np.zeros((400, 800), np.uint8)
    m[:, 400:] = 7
    d = downscale_mask(m, 100)
    assert d.shape == (50, 100) and set(np.unique(d)) == {0, 7}  # no interpolated values
    assert downscale_mask(m, 0) is m and downscale_mask(m, 800) is m
    assert downscale_mask(m.astype(np.int64), 100).dtype == np.int32


def test_record_uses_true_size_counts_and_relative_grid():
    m = rect(400, 800, 100, 200, 200, 400)
    cfg = Config(analysis_max_side=100)
    r = record_from(m, cfg)
    assert (r.height, r.width) == (400, 800) and (r.comp_height, r.comp_width) == (50, 100)
    assert r.class_pixel_counts[1] == 200 * 400  # counted at true size
    assert r.grid_area == 5000
    comp = r.components[1][0]
    assert comp.area / r.grid_area == pytest.approx(80000 / 320000, rel=0.05)
    assert 0 not in r.components  # background has no components


def test_multichannel_mask_gives_invalid_record_and_no_geometric_findings():
    rgb = np.zeros((20, 20, 3), np.uint8)
    rgb[5:9, 5:9] = 7
    r = record_from(rgb)
    assert not r.valid_labels and r.components == {}


# --- G001 --------------------------------------------------------------------------------------


def blobs(k, size=8, h=120, w=160):
    m = np.zeros((h, w), np.uint8)
    for i in range(k):
        y, x = 5 + (i // 10) * 20, 5 + (i % 10) * 15
        m[y : y + size, x : x + size] = 1
    return m


def test_g001_fires_above_limit_only():
    assert not run(G001(), blobs(10))
    (issue,) = run(G001(), blobs(11))
    assert issue.data["n_components"] == 11 and issue.data["cls"] == 1


def test_g001_class_override_and_speckles_not_counted():
    cfg = Config()
    cfg.thresholds.per_class = {1: {"max_components_per_class": 3}}
    assert run(G001(), blobs(4), cfg)
    m = blobs(3)
    m[100, 100] = m[110, 120] = m[90, 20] = m[95, 40] = 1  # 4 single-pixel specks
    assert not run(G001(), m, cfg)


# --- G002 --------------------------------------------------------------------------------------


def test_g002_absolute_floor_and_relative_limit():
    big = rect(300, 300, 50, 50, 100, 100)
    m = big.copy()
    m[5:7, 5:7] = 1  # 4 px: at the floor
    assert run(G002(), m)
    m = big.copy()
    m[5:8, 5:8] = 1  # 9 px: above the floor (limit = max(4, 1e-4 * 90000) = 9)
    assert run(G002(), m)  # 9 <= 9
    m = big.copy()
    m[5:9, 5:9] = 1  # 16 px
    assert not run(G002(), m)
    cfg = Config()
    cfg.thresholds.speckle_max_area_frac = 0.001  # limit 90 px
    assert run(G002(), m, cfg)


def test_g002_reports_counts_and_areas():
    m = rect(200, 200, 50, 50, 80, 80)
    m[2, 2] = 1
    m[2, 10] = 1
    (issue,) = run(G002(), m)
    assert issue.data["n_specks"] == 2 and issue.data["areas"] == [1, 1]


def specks(n, size=300):
    m = rect(size, size, 100, 100, 100, 100)
    for k in range(n):
        m[5, 5 + 4 * k] = 1
    return m


def test_g002_severity_tiers_by_speck_count():
    assert Config().thresholds.speckle_warn_count == 3
    assert [run(G002(), specks(n))[0].severity for n in (1, 2, 3, 6)] == [
        Severity.INFO, Severity.INFO, Severity.WARNING, Severity.WARNING,
    ]  # fmt: skip
    cfg = Config()
    cfg.thresholds.per_class = {1: {"speckle_warn_count": 1}}
    assert run(G002(), specks(1), cfg)[0].severity == Severity.WARNING


def holes(n):
    m = rect(300, 300, 20, 20, 250, 250)
    for k in range(n):
        m[40 + 4 * (k // 50), 40 + 4 * (k % 50)] = 0
    return m


def test_g003_severity_tiers_by_hole_area_fraction():
    cfg = Config()
    assert cfg.thresholds.small_hole_warn_area_frac == 0.002
    cfg.thresholds.small_hole_warn_area_frac = 3.5 / 62500  # 3.5 one-pixel holes in a 250x250 blob
    got = [run(G003(), holes(n), cfg)[0] for n in (1, 3, 4, 9)]
    assert [i.severity for i in got] == [Severity.INFO] * 2 + [Severity.WARNING] * 2
    assert [i.data["n_holes"] for i in got] == [1, 3, 4, 9]
    assert run(G003(), holes(2))[0].severity == Severity.INFO  # default tier is high
    assert run(G003(), holes(130))[0].severity == Severity.WARNING  # 130/62370 > 0.002


def test_g003_measure_is_resolution_independent_and_raw_values_are_kept():
    coarse = holes(130)  # 130 one-pixel holes
    fine = cv2.resize(coarse, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)  # 4 px each
    a, b = run(G003(), coarse)[0], run(G003(), fine)[0]
    assert a.severity == b.severity == Severity.WARNING
    assert a.data["n_holes"] == b.data["n_holes"] == 130  # the count does not move with scale
    assert a.data["hole_area_frac"] == pytest.approx(b.data["hole_area_frac"])
    assert b.data["hole_area_px"] == 4 * a.data["hole_area_px"]
    assert b.data["megapixels"] == pytest.approx(4 * a.data["megapixels"])
    assert b.data["holes_per_mpx"] == pytest.approx(a.data["holes_per_mpx"] / 4)  # scale dependent
    assert {"class_area_px", "hole_area_frac", "hole_area_px", "megapixels"} <= set(a.data)


def tentacle_mask():
    """Disk with a 1 px wide wavy tentacle: one connected component at true size, but the
    nearest-neighbour downscale to 1024 px cuts the tentacle into tiny fragments."""
    m = np.zeros((2000, 2000), np.uint8)
    cv2.circle(m, (1000, 1000), 500, 1, -1)
    pts = np.array([[1500 + x, 1000 + int(40 * np.sin(x / 30))] for x in range(400)], np.int32)
    cv2.polylines(m, [pts.reshape(-1, 1, 2)], False, 1, 1)
    return m


def test_downscale_fragments_are_not_reported_as_specks():
    m = tentacle_mask()
    assert len(extract_components(m, 255)[1]) == 1  # true resolution: one component
    rec = record_from(m)
    assert rec.comp_height == 1024 and len(rec.components[1]) > 10  # the grid shows fragments
    assert rec.fine_components is not None and len(rec.fine_components[1]) == 1
    assert not G002().run_record(CheckContext(Config()), rec)
    # without the confirmation the fragments would be flagged
    rec.fine_components = None
    assert G002().run_record(CheckContext(Config()), rec)


def test_real_specks_survive_the_true_resolution_confirmation():
    m = rect(2000, 2000, 500, 500, 800, 800)
    for k in range(5):
        m[20:23, 20 + 10 * k : 23 + 10 * k] = 1  # 3x3 specks survive the stride-2 downscale
    (issue,) = run(G002(), m)
    assert issue.data["n_specks"] == 5 and issue.severity == Severity.WARNING
    assert record_from(m).fine_components is not None


def test_no_confirmation_when_the_mask_is_not_downscaled():
    assert record_from(specks(4)).fine_components is None


# --- G003 --------------------------------------------------------------------------------------


def test_g003_small_vs_large_holes():
    m = rect(200, 200, 20, 20, 150, 150)
    assert not run(G003(), m)
    m[50:52, 50:52] = 0  # 4 px hole (limit 5e-4 * 40000 = 20)
    (issue,) = run(G003(), m)
    assert issue.data["areas"] == [4]
    big = rect(200, 200, 20, 20, 150, 150)
    big[50:70, 50:70] = 0  # 400 px hole: not "small"
    assert not run(G003(), big)


# --- G004 --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("y", "x"), [(0, 50), (100, 50), (50, 0), (50, 100)], ids=["top", "bottom", "left", "right"]
)
def test_g004_touching_each_edge(y, x):
    (issue,) = run(G004(), rect(150, 150, y, x, 50, 50))
    assert issue.data["classes"] == [1]


def test_g004_interior_object_is_fine_and_speckle_on_border_ignored():
    m = rect(150, 150, 40, 40, 50, 50)
    assert not run(G004(), m)
    m[0, 0] = 1  # a border speck alone does not count as a cropped object
    assert not run(G004(), m)
    m = rect(150, 150, 0, 40, 50, 50)
    (issue,) = run(G004(), m)
    assert issue.data["classes"] == [1]
    assert issue.score == pytest.approx(49 / 196)  # see the exact-fraction tests below


def test_border_perimeter_is_exact_for_known_shapes():
    def frac(m):
        c = extract_components(m, 255)[1][0]
        return c.border_perimeter / c.perimeter

    assert frac(rect(150, 150, 0, 50, 50, 50)) == pytest.approx(49 / 196)  # one side of a square
    assert frac(rect(150, 150, 0, 0, 50, 50)) == pytest.approx(98 / 196)  # corner: two sides
    assert frac(rect(150, 150, 0, 0, 150, 150)) == pytest.approx(1.0)  # fills the frame
    assert frac(rect(150, 150, 40, 40, 50, 50)) == 0.0  # interior object


def test_g004_score_is_the_cut_share_of_the_outline():
    scores = [
        run(G004(), rect(150, 150, y, x, 50, 50))[0].score
        for y, x in ((0, 50), (0, 0), (100, 100), (50, 100))
    ]
    assert scores == [pytest.approx(0.25), pytest.approx(0.5), pytest.approx(0.5), 0.25]
    assert scores[1] > scores[0]  # more of the outline cut -> ranked higher
    full = run(G004(), rect(150, 150, 0, 0, 150, 150))[0].score
    assert full == pytest.approx(1.0)


# --- G005 --------------------------------------------------------------------------------------


def comb(h=80, w=80):
    """A comb: long perimeter for its area."""
    m = np.zeros((h, w), np.uint8)
    m[10:70:2, 10:70] = 1
    m[10:70, 10:12] = 1
    return m


def dataset_records(extra=None, n=30):
    rng = np.random.default_rng(0)
    recs = []
    for i in range(n):
        s = int(rng.integers(20, 40))
        recs.append(
            record_from(rect(100, 100, 10, 10, s, s + int(rng.integers(0, 8))), sid=f"r{i}")
        )
    if extra is not None:
        recs.append(record_from(extra, sid="jagged"))
    return recs


def test_g005_flags_jagged_using_arclength_ratio():
    recs = dataset_records(comb())
    issues = G005().run_dataset(CheckContext(Config()), recs)
    assert [i.sample_id for i in issues] == ["jagged"]
    contours, _ = cv2.findContours(comb(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    area = int((comb() == 1).sum())
    expected = cv2.arcLength(contours[0], True) / math.sqrt(area)
    assert issues[0].data["ratio"] == pytest.approx(expected)
    assert issues[0].data["robust_z"] > Config().thresholds.jagged_mad_z


def test_g005_judges_the_largest_component_only():
    # a clean big blob plus ragged fragments just above the speckle limit: not a ragged outline
    base = rect(100, 100, 10, 10, 30, 30)
    frag = np.zeros((100, 100), np.uint8)
    frag[60:80:2, 60:80] = 1
    frag[60:80, 60:62] = 1  # comb fragment, 20 x 20
    assert not G005().run_dataset(CheckContext(Config()), dataset_records(base | frag))
    # the same comb as the largest component is still found
    assert G005().run_dataset(CheckContext(Config()), dataset_records(comb()))


def test_g005_needs_enough_components_and_clean_set_is_quiet():
    assert not G005().run_dataset(CheckContext(Config()), dataset_records(comb(), n=10))
    assert not G005().run_dataset(CheckContext(Config()), dataset_records())


def test_g005_threshold_is_per_class_configurable():
    recs = dataset_records(comb())
    cfg = Config()
    cfg.thresholds.per_class = {1: {"jagged_mad_z": 1e6}}
    assert not G005().run_dataset(CheckContext(cfg), recs)


def test_background_index_minus_one_examines_every_class():
    m = rect(40, 40, 10, 10, 10, 10)
    assert 0 not in record_from(m).components
    r = record_from(m, Config(background_index=-1))
    assert 0 in r.components and isinstance(r.components[0][0], ComponentStat)
    assert isinstance(r, SampleRecord)


def test_g003_hole_score_is_monotone_log_scale_without_saturation():
    from seglint.checks.geometric import hole_score

    assert hole_score(1e-6) == 0.0 and hole_score(1.0) == 1.0
    vals = [hole_score(f) for f in (3e-5, 1e-4, 1e-3, 2e-3, 1e-2, 3e-2)]
    assert vals == sorted(vals) and len(set(vals)) == len(vals)
    assert hole_score(1e-3) == pytest.approx(0.5, abs=1e-9)
    assert vals[-1] < 1.0  # the largest ISIC fraction is still below the cap
