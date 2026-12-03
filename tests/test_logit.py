"""R001 area fraction on a logit scale (v0.1.1): finite near 0 and 1, range inside [0, 1]."""

import math

import numpy as np

from seglint.relative import (
    LOGIT_EPS,
    MEASURES,
    _fwd,
    _inv,
    deviation,
    normal_range,
    robust_stats,
)


def test_area_fraction_uses_logit():
    assert MEASURES["area_frac"].transform == "logit"


def test_logit_is_finite_at_and_near_zero_and_one():
    x = np.array([0.0, 1e-12, LOGIT_EPS / 2, 0.5, 1 - 1e-12, 1.0])
    t = _fwd(x, "logit")
    assert np.all(np.isfinite(t))
    assert t[0] == t[1] == t[2]  # clipped to LOGIT_EPS
    assert t[-1] == t[-2] and abs(t[-1] + t[0]) < 1e-9  # clipped to 1 - LOGIT_EPS, symmetric
    assert t[3] == 0.0
    for v in (-1e6, -50.0, 0.0, 50.0, 1e6):
        y = _inv(v, "logit")
        assert 0.0 <= y <= 1.0 and math.isfinite(y)


def test_logit_round_trip():
    for p in (0.001, 0.1, 0.5, 0.9, 0.999):
        assert abs(_inv(float(_fwd(np.array([p]), "logit")[0]), "logit") - p) < 1e-12


def test_constant_extreme_shares_give_finite_statistics():
    for v in (0.0, 1.0):
        st = robust_stats([v] * 40, "logit", min_scale=0.2)
        lo, hi = normal_range(st, 3.5)
        assert all(math.isfinite(z) for z in (st.median, st.scale, lo, hi))
        assert 0.0 <= lo <= hi <= 1.0


def test_normal_range_stays_inside_zero_one_and_the_high_side_can_fire():
    # ISIC-like wide spread of lesion areas (0.7% .. 77%): on the old log scale the upper limit
    # passed 100% (unreachable); on the logit scale it stays below 1 and a huge mask is extreme
    rng = np.random.default_rng(0)
    areas = np.exp(rng.uniform(np.log(0.007), np.log(0.77), size=300))
    st = robust_stats(areas, "logit", min_scale=0.2)
    lo, hi = normal_range(st, 3.5)
    assert 0.0 < lo < hi < 1.0
    assert deviation(st, 0.9999) > 3.5  # a mask filling (almost) the whole image is extreme
    old = robust_stats(areas, "log", min_scale=0.2)
    assert normal_range(old, 3.5)[1] > 1.0  # the log-scale upper limit was impossible
