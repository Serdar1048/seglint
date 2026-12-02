"""Mask-only features, absolute checks T005/T006 and relative checks R001-R004."""

import cv2
import numpy as np
import pytest

from seglint.checks.base import CheckContext, get_checks
from seglint.checks.geometric import G005
from seglint.checks.relative import R001, R002, R003, R004
from seglint.checks.statistical import T005, T006
from seglint.config import Config, ConfigError, config_from_dict
from seglint.loaders.png_masks import discover
from seglint.models import ClassFeatures, Sample, SampleRecord, Severity
from seglint.pipeline import build_record, run_pipeline
from seglint.relative import (
    MEASURES,
    dataset_stats,
    deviation,
    measure_stats,
    normal_range,
    robust_stats,
)

from .fixtures.make_relative import make_relative_dataset


def feats(mask, cfg=None, cls=1):
    r = build_record(Sample("s", None, None, None), mask, cfg or Config())
    return r.class_features.get(cls)


def disc(h, w, cx, cy, r, m=None):
    m = np.zeros((h, w), np.uint8) if m is None else m
    cv2.circle(m, (cx, cy), r, 1, -1)
    return m


# --- features of known shapes ---------------------------------------------------------------


def test_square_features_are_exact():
    m = np.zeros((200, 200), np.uint8)
    m[50:150, 50:150] = 1
    f = feats(m)
    assert f.area_frac == 0.25 and f.n_objects == 1
    assert (f.cx, f.cy) == (0.5, 0.5)
    assert f.solidity == 1.0 and f.elongation == pytest.approx(1.0)
    assert 0.75 < f.circularity < 0.85  # pi/4 for an ideal square


def test_disc_is_compact_and_round():
    f = feats(disc(200, 200, 100, 100, 50))
    assert f.area_frac == pytest.approx(np.pi * 50**2 / 200**2, rel=0.02)
    assert f.solidity > 0.97 and f.elongation < 1.02
    assert 0.85 < f.circularity <= 1.0


@pytest.mark.parametrize(("a", "b"), [(100, 50), (120, 30)])
def test_ellipse_elongation_is_axis_ratio(a, b):
    m = np.zeros((300, 300), np.uint8)
    cv2.ellipse(m, (150, 150), (a, b), 0, 0, 360, 1, -1)
    f = feats(m)
    assert f.elongation == pytest.approx(a / b, rel=0.03)
    assert f.solidity > 0.97
    rot = np.zeros((300, 300), np.uint8)
    cv2.ellipse(rot, (150, 150), (a, b), 30, 0, 360, 1, -1)
    assert feats(rot).elongation == pytest.approx(a / b, rel=0.03)  # rotation invariant


def test_two_discs_count_objects_and_centroid_of_whole_class():
    m = disc(200, 200, 50, 100, 30)
    disc(200, 200, 150, 100, 30, m)
    f = feats(m)
    assert f.n_objects == 2
    assert f.cx == pytest.approx(0.5, abs=0.01) and f.cy == pytest.approx(0.5, abs=0.01)
    assert f.solidity > 0.97  # shape = largest component, not the hull of both


def test_concave_shape_has_low_solidity_and_bar_is_elongated():
    c = np.zeros((200, 200), np.uint8)
    cv2.circle(c, (100, 100), 60, 1, 12)
    c[:, 100:] = 0  # half ring
    assert feats(c).solidity < 0.5
    bar = np.zeros((200, 200), np.uint8)
    bar[50:54, 20:180] = 1
    assert feats(bar).elongation == pytest.approx(40, rel=0.05)


def test_centroid_is_normalised_and_class_specific():
    m = np.zeros((100, 200), np.uint8)
    m[10:30, 20:60] = 1
    m[60:90, 150:190] = 2
    f1, f2 = feats(m, cls=1), feats(m, cls=2)
    assert (f1.cx, f1.cy) == (pytest.approx(0.2), pytest.approx(0.2))
    assert (f2.cx, f2.cy) == (pytest.approx(0.85), pytest.approx(0.75))
    assert feats(m, cls=0) is None  # background has no features


def test_features_ignore_index_and_speckles_are_not_objects():
    m = np.zeros((100, 100), np.uint8)
    m[20:60, 20:60] = 1
    m[90, 90] = 1  # speckle (<= 4 px floor)
    m[:, 98:] = 255
    f = feats(m)
    assert f.n_objects == 1
    only_speck = np.zeros((100, 100), np.uint8)
    only_speck[5, 5] = 1
    g = feats(only_speck)
    assert g.n_objects == 0 and g.solidity is None and g.area_frac == 1 / 10000


def test_area_fraction_and_shape_are_resolution_independent():
    small = disc(200, 300, 150, 100, 60)
    big = disc(1800, 2700, 1350, 900, 540)  # same disc at 9x, analysed on a 1024 px grid
    a, b = feats(small), feats(big)
    assert b.area_frac == pytest.approx(a.area_frac, rel=0.01)  # true-size pixel counts
    assert b.cx == pytest.approx(a.cx, abs=0.01) and b.cy == pytest.approx(a.cy, abs=0.01)
    assert b.solidity == pytest.approx(a.solidity, abs=0.02)
    assert b.elongation == pytest.approx(a.elongation, abs=0.02)
    # without downscaling the same mask gives the same area fraction exactly
    assert feats(big, Config(analysis_max_side=0)).area_frac == b.area_frac


def test_multichannel_mask_has_no_features():
    r = build_record(Sample("s", None, None, None), np.zeros((8, 8, 3), np.uint8), Config())
    assert r.class_features == {} and not r.valid_labels


# --- robust statistics ----------------------------------------------------------------------


def test_robust_stats_basic_and_percentiles():
    x = np.arange(1, 101, dtype=float)
    s = robust_stats(x)
    assert s.n == 100 and s.median == pytest.approx(50.5)
    assert s.scaled_mad == pytest.approx(1.4826 * 25, rel=0.02)
    assert s.scale_rule == "mad" and set(s.percentiles) == {1, 5, 25, 50, 75, 95, 99}
    lo, hi = normal_range(s, 2.0)
    assert lo == pytest.approx(s.median - 2 * s.scale) and hi == pytest.approx(
        s.median + 2 * s.scale
    )
    assert deviation(s, s.median + 3 * s.scale) == pytest.approx(3.0)
    assert robust_stats([]) is None


def test_log_transform_range_is_multiplicative():
    s = robust_stats([0.1, 0.12, 0.15, 0.2, 0.25], "log")
    lo, hi = normal_range(s, 3.0)
    assert lo > 0 and hi > s.median > lo
    assert hi / s.median == pytest.approx(s.median / lo)


def test_mad_zero_falls_back_to_mean_deviation_then_floor():
    s = robust_stats([5.0] * 98 + [9.0, 9.0])  # MAD == 0, a few odd values
    assert s.scaled_mad == 0 and s.scale_rule == "mean_ad" and s.scale > 0
    assert deviation(s, 9.0) > 3
    c = robust_stats([1.0] * 40, "log", min_scale=0.2)  # no variation at all: floor decides
    assert c.scale_rule == "floor" and c.scale == 0.2
    lo, hi = normal_range(c, 3.5)
    assert lo < 1.0 < hi and np.isfinite([lo, hi]).all()
    assert robust_stats([3.0] * 10).scale > 0  # never zero, even without a floor


# --- per-class statistics, fallback and the checks ------------------------------------------


def frec(sid, cls_feats):
    return SampleRecord(sid, None, 100, 100, {0: 5000, **{c: 100 for c in cls_feats}}, {}, "",
                        class_features=cls_feats)  # fmt: skip


def cf(area=0.15, cx=0.5, cy=0.5, n=1, sol=0.97, el=1.3):
    return ClassFeatures(area, cx, cy, n, sol, el, 0.8)


def jitter(i, n=60):
    return (i % 10 - 4.5) / 100  # deterministic spread


def test_stats_per_class_with_global_fallback():
    recs = []
    for i in range(60):  # class 1: 60 samples, area ~ 0.15
        recs.append(frec(f"a{i}", {1: cf(area=0.15 + 0.01 * (i % 5))}))
    for i in range(10):  # class 2: only 10 samples, area ~ 0.5 (below min_class_samples)
        recs.append(frec(f"b{i}", {2: cf(area=0.5 + 0.01 * (i % 5))}))
    st = measure_stats(recs, Config(), "area_frac")
    assert st[1].source == "class" and st[1].n == 60
    assert st[2].source == "global_fallback" and st[2].n == 70 and st[None].source == "global"
    assert st[1].median == pytest.approx(0.17, abs=0.02)
    assert set(dataset_stats(recs, Config())) == set(MEASURES)
    # a class with enough samples is judged against its own statistics
    cfg = Config()
    cfg.thresholds.min_class_samples = 10
    assert measure_stats(recs, cfg, "area_frac")[2].source == "class"
    # too few values overall: nothing to judge
    assert measure_stats(recs[:5], Config(), "area_frac") == {}


def test_relative_issue_data_and_wording():
    recs = [frec(f"s{i}", {1: cf(cx=0.5 + jitter(i), cy=0.5 - jitter(i))}) for i in range(70)]
    recs.append(frec("odd", {1: cf(cx=0.95)}))
    ctx = CheckContext(Config())
    iss = R002().run_dataset(ctx, recs)
    assert [i.sample_id for i in iss] == ["odd"]
    i = iss[0]
    d = i.data
    for key in ("measure", "value", "median", "scaled_mad", "normal_range", "k", "stats_source",
                "class"):  # fmt: skip
        assert key in d
    assert d["measure"] == "centroid_x" and d["class"] == 1 and d["stats_source"] == "class"
    lo, hi = d["normal_range"]
    assert lo < d["median"] < hi < d["value"] and d["k"] == 3.5
    assert (
        "extreme relative to this dataset" in i.message and "unusual for this dataset" in i.message
    )
    assert "error" not in i.message.lower() and "wrong" not in i.message.lower()
    assert i.severity in (Severity.INFO, Severity.WARNING) and 0 < i.score <= 1


def test_fallback_is_recorded_in_issue_data():
    recs = [frec(f"s{i}", {1: cf(n=1)}) for i in range(60)]
    recs += [frec(f"t{i}", {2: cf(n=1)}) for i in range(9)]
    recs.append(frec("many", {2: cf(n=7)}))
    iss = R004().run_dataset(CheckContext(Config()), recs)
    assert [i.sample_id for i in iss] == ["many"]
    assert iss[0].data["stats_source"] == "global_fallback" and iss[0].data["class"] == 2
    assert iss[0].data["value"] == 7 and iss[0].data["normal_range"][1] < 7


def test_k_global_and_per_check_override_and_severity_tier():
    recs = [frec(f"s{i}", {1: cf(area=0.15 + 0.01 * (i % 5))}) for i in range(80)]
    recs.append(frec("big", {1: cf(area=0.9)}))
    cfg = Config()
    assert [i.sample_id for i in R001().run_dataset(CheckContext(cfg), recs)] == ["big"]
    cfg.thresholds.relative_k = 20.0
    assert R001().run_dataset(CheckContext(cfg), recs) == []
    cfg.thresholds.relative_k_area_frac = 3.5  # per-check override wins over relative_k
    iss = R001().run_dataset(CheckContext(cfg), recs)
    assert iss and iss[0].data["k"] == 3.5
    cfg.thresholds.per_class = {1: {"relative_k_area_frac": 1000.0}}  # per class
    assert R001().run_dataset(CheckContext(cfg), recs) == []
    tight = Config()
    tight.thresholds.relative_warn_factor = 1.0
    assert R001().run_dataset(CheckContext(tight), recs)[0].severity == Severity.WARNING


def test_mad_zero_dataset_does_not_crash_or_flood():
    recs = [frec(f"s{i}", {1: cf(n=1, sol=0.97, el=1.3)}) for i in range(80)]
    recs.append(frec("odd", {1: cf(n=6, sol=0.5, el=9.0)}))
    ctx = CheckContext(Config())
    assert [i.sample_id for i in R004().run_dataset(ctx, recs)] == ["odd"]
    iss = R003().run_dataset(ctx, recs)
    assert [i.sample_id for i in iss] == ["odd"]
    assert iss[0].data["scale_rule"] in ("mean_ad", "floor")
    assert R001().run_dataset(ctx, recs) == [] and R002().run_dataset(ctx, recs) == []


def test_small_dataset_skips_with_one_notice_and_no_crash():
    recs = [frec(f"s{i}", {1: cf()}) for i in range(49)]
    ctx = CheckContext(Config())
    first = R001().run_dataset(ctx, recs)
    assert len(first) == 1 and first[0].check_id == "R000"
    assert "49" in first[0].message and "min_relative_samples" in first[0].message
    assert first[0].severity == Severity.INFO
    for chk in (R002(), R003(), R004()):  # the notice is emitted once per run
        assert chk.run_dataset(ctx, recs) == []
    recs.append(frec("s49", {1: cf(area=0.99)}))  # 50 samples: relative checks run
    assert all(i.check_id != "R000" for i in R001().run_dataset(CheckContext(Config()), recs))


def test_empty_and_invalid_records_are_ignored():
    recs = [frec(f"s{i}", {1: cf()}) for i in range(60)]
    recs.append(frec("empty", {}))
    bad = frec("multi", {1: cf(area=0.99)})
    bad.valid_labels = False
    recs.append(bad)
    assert R001().run_dataset(CheckContext(Config()), recs) == []


# --- absolute checks ------------------------------------------------------------------------


def bg_rec(fg_px, h=100, w=100, extra=None):
    counts = {0: h * w - fg_px, 1: fg_px, **(extra or {})}
    return SampleRecord("s", None, h, w, {k: v for k, v in counts.items() if v}, {}, "")


@pytest.mark.parametrize(
    ("fg", "expected"),
    [(0, None), (1, Severity.WARNING), (3, Severity.WARNING), (4, Severity.INFO),
     (39, Severity.INFO), (40, None), (12000, None)],
)  # fmt: skip
def test_t005_tiers_on_40000_px(fg, expected):
    out = T005().run_record(CheckContext(Config()), bg_rec(fg, 200, 200))
    assert (out[0].severity if out else None) == expected


@pytest.mark.parametrize(
    ("fg", "expected"),
    [(9400, None), (9500, Severity.INFO), (9899, Severity.INFO), (9900, Severity.WARNING),
     (10000, Severity.WARNING)],
)  # fmt: skip
def test_t006_tiers(fg, expected):
    rec = SampleRecord(
        "s", None, 100, 100, {0: 10000 - fg, 1: fg} if fg < 10000 else {1: fg}, {}, ""
    )
    out = T006().run_record(CheckContext(Config()), rec)
    assert (out[0].severity if out else None) == expected


def test_absolute_checks_skip_dense_labelling_and_respect_config():
    rec = SampleRecord("s", None, 100, 100, {1: 6000, 2: 4000}, {}, "")
    assert T006().run_record(CheckContext(Config(background_index=-1)), rec) == []
    assert T006().run_record(CheckContext(Config()), rec)  # background 0 absent: 100% foreground
    assert T005().run_record(CheckContext(Config(background_index=-1)), bg_rec(1)) == []
    cfg = Config()
    cfg.thresholds.near_empty_info_frac = 0.01
    assert T005().run_record(CheckContext(cfg), bg_rec(50))  # 0.5% < 1%
    cfg.thresholds.full_mask_info_frac = 0.5
    assert T006().run_record(CheckContext(cfg), bg_rec(6000))


def test_t001_is_not_duplicated_by_t005():
    empty = SampleRecord("s", None, 100, 100, {0: 10000}, {}, "")
    assert T005().run_record(CheckContext(Config()), empty) == []
    assert T006().run_record(CheckContext(Config()), empty) == []


# --- config ---------------------------------------------------------------------------------


def test_config_keys_defaults_and_validation():
    th = Config().thresholds
    assert (th.relative_k, th.min_class_samples, th.min_relative_samples) == (3.5, 30, 50)
    assert th.relative_k_area_frac == th.relative_k_position == 0.0
    cfg = config_from_dict({"thresholds": {"relative_k": 5, "min_relative_samples": 20}})
    assert cfg.thresholds.relative_k == 5.0 and cfg.thresholds.min_relative_samples == 20
    with pytest.raises(ConfigError):
        config_from_dict({"thresholds": {"relative_kk": 5}})


# --- recall / precision on the synthetic dataset --------------------------------------------

MIN_RECALL = 1.0  # every injected case is far outside the clean distribution
MAX_CLEAN_FALSE_ALARM = 0.01


@pytest.fixture(scope="module", params=(0, 1))
def synthetic(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"rel{request.param}")
    gt = make_relative_dataset(root, seed=request.param)
    found = discover(None, None, root / "images", root / "masks")
    res = run_pipeline(found.samples, get_checks(select=["T005", "T006", "R"]), Config())
    return gt, res


@pytest.mark.parametrize("check", ["T005", "T006", "R001", "R002", "R003", "R004"])
@pytest.mark.slow
def test_recall_and_clean_false_alarms(synthetic, check):
    gt, res = synthetic
    found = {i.sample_id for i in res.issues if i.check_id == check}
    expected = gt.by_check[check]
    recall = len(found & expected) / len(expected)
    clean_fa = len(found & gt.clean)
    print(
        f"{check}: recall={recall:.0%} ({len(found & expected)}/{len(expected)}) "
        f"clean false alarms={clean_fa}/{len(gt.clean)}"
    )
    assert recall >= MIN_RECALL, f"{check} missed {sorted(expected - found)}"
    assert clean_fa / len(gt.clean) <= MAX_CLEAN_FALSE_ALARM


@pytest.mark.slow
def test_no_notice_and_wording_on_full_dataset(synthetic):
    _, res = synthetic
    assert not [i for i in res.issues if i.check_id == "R000"]
    for i in res.issues:
        if i.check_id.startswith("R"):
            assert "unusual for this dataset" in i.message


def test_g005_issue_carries_the_common_fields():
    ratios = [4.0 + 0.1 * (i % 7) for i in range(40)] + [40.0]
    cfg = Config()
    recs = []
    from seglint.models import ComponentStat

    for i, r in enumerate(ratios):
        area = 2500
        perim = r * area**0.5
        recs.append(
            SampleRecord(
                f"s{i}",
                None,
                100,
                100,
                {1: area},
                {1: [ComponentStat(area, (0, 0, 50, 50), perim)]},
                "",
            )  # fmt: skip
        )
    iss = G005().run_dataset(CheckContext(cfg), recs)
    assert [i.sample_id for i in iss] == ["s40"]
    d = iss[0].data
    assert d["measure"] == "roughness" and d["value"] == 40.0 and d["k"] == 10.0
    assert d["stats_source"] == "class"


# --- relative tier of G002 / G003 ------------------------------------------------------------

from seglint.checks.geometric import G002, G003  # noqa: E402
from seglint.models import ComponentStat  # noqa: E402


def small_rec(sid, hole_px=0, n_specks=0, cls=1):
    """Record on a 300x300 grid: one 40000 px object, optional hole / specks (1 px each)."""
    holes = (hole_px,) if hole_px else ()
    comps = [ComponentStat(40000, (50, 50, 200, 200), 800.0, len(holes), holes)]
    comps += [ComponentStat(1, (5 + 4 * k, 5, 1, 1), 0.0) for k in range(n_specks)]
    return SampleRecord(sid, None, 300, 300, {0: 50000, cls: 40000}, {cls: comps}, "")


def issues_of(check, recs, cfg=None):
    out = check.run_dataset(CheckContext(cfg or Config()), recs)
    return {i.sample_id: i for i in out if i.check_id != "R000"}


def test_g003_rare_hole_is_extreme_but_routine_holes_are_nothing():
    rare = [small_rec(f"r{i}") for i in range(79)] + [small_rec("odd", hole_px=3)]
    got = issues_of(G003(), rare)
    assert list(got) == ["odd"] and got["odd"].severity == Severity.INFO
    d = got["odd"].data
    assert d["tier"] == "relative" and d["measure"] == "hole_share" and d["stats_source"] == "class"
    assert d["class"] == 1 and d["k"] == 3.5 and d["normal_range"][1] < d["value"]
    assert "extreme relative to this dataset" in got["odd"].message
    # the same small holes are routine in a dataset where most masks have them: nothing
    routine = [small_rec(f"h{i}", hole_px=1 + i % 3) for i in range(70)]
    routine += [small_rec(f"n{i}") for i in range(10)]
    assert issues_of(G003(), routine) == {}
    # a hole share that is extreme even there is found
    routine.append(small_rec("big", hole_px=45))
    assert list(issues_of(G003(), routine)) == ["big"]


def test_g003_absolute_warning_floor_stays_whatever_the_dataset_looks_like():
    # 0.2% of the class area is the fixed WARNING floor: 80 px of 40000 (limit is 45 px, so use
    # two 40 px holes); routine in this dataset, still WARNING
    def rec(sid):
        r = small_rec(sid)
        r.components[1][0] = ComponentStat(40000, (50, 50, 200, 200), 800.0, 2, (40, 40))
        return r

    got = issues_of(G003(), [rec(f"w{i}") for i in range(80)])
    assert len(got) == 80 and all(i.severity == Severity.WARNING for i in got.values())
    assert all("tier" not in i.data for i in got.values())


def test_g002_speck_floor_and_relative_tier():
    mostly_clean = [small_rec(f"c{i}") for i in range(79)] + [small_rec("odd", n_specks=2)]
    got = issues_of(G002(), mostly_clean)
    assert list(got) == ["odd"] and got["odd"].severity == Severity.INFO
    assert got["odd"].data["measure"] == "speck_count" and got["odd"].data["tier"] == "relative"
    routine = [small_rec(f"s{i}", n_specks=2) for i in range(80)]
    assert issues_of(G002(), routine) == {}  # 2 specks everywhere: normal for this dataset
    floor = [small_rec(f"f{i}", n_specks=3) for i in range(80)]  # >= speckle_warn_count
    got = issues_of(G002(), floor)
    assert len(got) == 80 and all(i.severity == Severity.WARNING for i in got.values())


def test_g002_g003_relative_k_override_keys_and_small_dataset_notice():
    recs = [small_rec(f"r{i}") for i in range(79)] + [small_rec("odd", n_specks=2, hole_px=3)]
    cfg = Config()
    cfg.thresholds.relative_k_speckles = 1000.0
    cfg.thresholds.relative_k_holes = 1000.0
    assert issues_of(G002(), recs, cfg) == {} and issues_of(G003(), recs, cfg) == {}
    assert Config().thresholds.relative_k_holes == Config().thresholds.relative_k_speckles == 0.0
    few = recs[:20] + [small_rec("odd", n_specks=2, hole_px=3)]
    ctx = CheckContext(Config())
    out = G002().run_dataset(ctx, few)
    assert [i.check_id for i in out] == ["R000"]  # INFO candidates need dataset statistics
    out = G003().run_dataset(ctx, few)
    assert out == []  # notice already emitted once in this run
    assert all(
        i.severity != Severity.INFO
        for i in G002().run_dataset(CheckContext(Config()), few)
        if i.check_id != "R000"
    )


def test_log1p_stats_roundtrip():
    s = robust_stats([0, 0, 1, 2, 3, 0, 1, 0], "log1p", 0.2)
    lo, hi = normal_range(s, 3.5)
    assert s.median == pytest.approx(0.5, abs=0.6) and lo < s.median < hi and hi > 3
    assert deviation(s, 10) > 3.5
