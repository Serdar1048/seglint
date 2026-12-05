"""Dataset-relative statistics for the R checks (reusable, e.g. by `seglint calibrate`).

A measure is judged against the robust distribution of the same measure over the dataset:
median and scaled MAD (1.4826 * MAD) of the (optionally log-transformed) values. The normal range
is `median +- k * scale` in the transformed space, mapped back to the measure's own unit.

Scale rule (never divides by zero):
1. scaled MAD when it is > 0;
2. else (more than half of the values equal the median) 1.2533 * mean absolute deviation, so a few
   odd values in an otherwise constant set still stand out;
3. the result is never below `min_scale` (an effect-size floor per transform, from the config):
   values within a factor ~exp(k * min_scale) of the median are never "extreme", however tight the
   rest of the dataset is. When all values are identical, the floor alone defines the range.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from seglint.checks._limits import hole_limit, small_view, speckle_limit
from seglint.checks._robust import MAD_TO_SIGMA, MEAN_AD_TO_SIGMA
from seglint.models import SampleRecord

PERCENTILES = (1, 5, 25, 50, 75, 95, 99)


@dataclass(frozen=True)
class MeasureSpec:
    name: str  # key in stats / Issue.data["measure"]
    group: str  # check family: area_frac | position | shape | object_count
    attr: str  # ClassFeatures attribute
    transform: str  # "identity" | "log" | "log1p" | "logit"
    side: str  # which tail is "extreme": "both" | "low" | "high"
    label: str  # human readable
    # optional (record, cfg) -> {class id: value}; replaces the ClassFeatures lookup (G002/G003)
    getter: Callable | None = None


HOLE_FLOOR = 1e-6  # hole share of a class without small holes (zero cannot be log-transformed);
# about 3x below the smallest hole share seen on ISIC (docs/checks.md, G003 score)


def _hole_shares(r: SampleRecord, cfg) -> dict[int, float]:
    """class -> small-hole area / class area for every foreground class present (G003 rule)."""
    comps_by_cls, area, _, _ = small_view(r)
    out = {}
    for cls, comps in comps_by_cls.items():
        if cls == cfg.background_index or not comps:
            continue
        lim = hole_limit(cfg, cls, area)
        small = sum(a for c in comps for a in c.hole_areas if a <= lim)
        class_area = sum(c.area for c in comps)
        out[cls] = max(HOLE_FLOOR, small / class_area) if class_area else HOLE_FLOOR
    return out


def _speck_counts(r: SampleRecord, cfg) -> dict[int, float]:
    """class -> number of speckle components for every foreground class present (G002 rule)."""
    comps_by_cls, area, _, _ = small_view(r)

    def specks(cls, comps):
        lim = speckle_limit(cfg, cls, area)
        return float(sum(1 for c in comps if c.area <= lim and not c.touches_ignore))

    return {
        cls: specks(cls, comps)
        for cls, comps in comps_by_cls.items()
        if cls != cfg.background_index and comps
    }


MEASURES: dict[str, MeasureSpec] = {
    m.name: m
    for m in (
        MeasureSpec("area_frac", "area_frac", "area_frac", "logit", "both", "area fraction"),
        MeasureSpec("centroid_x", "position", "cx", "identity", "both", "centroid x"),
        MeasureSpec("centroid_y", "position", "cy", "identity", "both", "centroid y"),
        MeasureSpec("solidity", "shape", "solidity", "identity", "low", "solidity"),
        MeasureSpec("elongation", "shape", "elongation", "log", "both", "elongation"),
        MeasureSpec("object_count", "object_count", "n_objects", "log", "both", "object count"),
        MeasureSpec("hole_share", "holes", "", "log", "high", "small-hole share", _hole_shares),
        MeasureSpec("speck_count", "speckles", "", "log1p", "high", "speckle count", _speck_counts),
    )
}


@dataclass(frozen=True)
class RobustStats:
    """Robust summary of one measure. `median` and `percentiles` are in the measure's own unit;
    `scaled_mad` (raw 1.4826 * MAD, may be 0) and `scale` (effective, after the rule above) are in
    the transformed space."""

    n: int
    median: float
    scaled_mad: float
    scale: float
    scale_rule: str  # "mad" | "mean_ad" | "floor"
    transform: str
    percentiles: dict[int, float] = field(default_factory=dict)  # p1..p99, own unit
    source: str = "class"  # "class" | "global" | "global_fallback"

    def center(self) -> float:
        """Median in the transformed space."""
        return float(_fwd(np.array([self.median]), self.transform)[0])


# logit: shares in [0, 1] are clipped to [LOGIT_EPS, 1 - LOGIT_EPS] before log(p / (1 - p)), so
# 0 and 1 stay finite; the inverse maps any value back into (0, 1).
LOGIT_EPS = 1e-4


def _fwd(x: np.ndarray, transform: str) -> np.ndarray:
    if transform == "log1p":
        return np.log1p(np.maximum(x, 0.0))
    if transform == "logit":
        p = np.clip(x, LOGIT_EPS, 1.0 - LOGIT_EPS)
        return np.log(p / (1.0 - p))
    return np.log(np.maximum(x, 1e-12)) if transform == "log" else x


def _inv(t: float, transform: str) -> float:
    if transform == "log1p":
        return math.expm1(t)
    if transform == "logit":  # numerically stable sigmoid
        if t >= 0:
            return 1.0 / (1.0 + math.exp(-t))
        e = math.exp(t)
        return e / (1.0 + e)
    return math.exp(t) if transform == "log" else t


def robust_stats(
    values: Sequence[float] | np.ndarray,
    transform: str = "identity",
    min_scale: float = 0.0,
    source: str = "class",
) -> RobustStats | None:
    """Median / scaled MAD / percentiles of `values`; None for an empty input. `transform` is
    "identity", "log", "log1p" or "logit"."""
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return None
    t = _fwd(x, transform)
    med_t = float(np.median(t))
    dev = np.abs(t - med_t)
    smad = MAD_TO_SIGMA * float(np.median(dev))
    if smad > 0:
        scale, rule = smad, "mad"
    else:
        scale, rule = MEAN_AD_TO_SIGMA * float(np.mean(dev)), "mean_ad"
    if scale < min_scale or scale <= 0:
        scale, rule = max(min_scale, 1e-12), "floor"
    pct = {p: float(np.percentile(x, p)) for p in PERCENTILES}
    median = _inv(med_t, transform)
    return RobustStats(int(x.size), median, smad, scale, rule, transform, pct, source)


def normal_range(stats: RobustStats, k: float) -> tuple[float, float]:
    """[lo, hi] in the measure's own unit: median +- k * scale in the transformed space."""
    c = stats.center()
    lo, hi = c - k * stats.scale, c + k * stats.scale
    return _inv(lo, stats.transform), _inv(hi, stats.transform)


def deviation(stats: RobustStats, value: float) -> float:
    """Signed distance of `value` from the median in units of `scale` (transformed space)."""
    v = float(_fwd(np.array([value]), stats.transform)[0])
    return (v - stats.center()) / stats.scale


def min_scale_for(cfg, spec: MeasureSpec) -> float:
    th = cfg.thresholds
    # logit behaves like log for small shares, so it shares the log floor
    log_like = spec.transform in ("log", "log1p", "logit")
    return th.relative_min_scale_log if log_like else th.relative_min_scale_unit


def k_for(cfg, spec: MeasureSpec, cls: int | None = None) -> float:
    """k of a measure: per-check override (`relative_k_<group>`), else `relative_k`; both can be
    overridden per class through `thresholds.per_class`."""
    th = cfg.thresholds
    name = f"relative_k_{spec.group}"
    own = th.for_class(cls, name) if cls is not None else getattr(th, name)
    if own:
        return float(own)
    return float(th.for_class(cls, "relative_k") if cls is not None else th.relative_k)


def collect_values(
    records: Sequence[SampleRecord], measure: str, cfg=None
) -> dict[int, list[tuple[SampleRecord, float]]]:
    """class id -> [(record, value)] of a measure over foreground classes with a value.
    `cfg` is needed for the measures that have a getter (hole_share, speck_count)."""
    spec = MEASURES[measure]
    out: dict[int, list[tuple[SampleRecord, float]]] = {}
    for r in records:
        if not r.valid_labels:
            continue
        if spec.getter is not None:
            for cls, v in spec.getter(r, cfg).items():
                out.setdefault(cls, []).append((r, float(v)))
            continue
        for cls, f in r.class_features.items():
            v = getattr(f, spec.attr)
            if v is not None and (spec.attr != "n_objects" or v > 0):
                out.setdefault(cls, []).append((r, float(v)))
    return out


def measure_stats(
    records: Sequence[SampleRecord], cfg, measure: str
) -> dict[int | None, RobustStats]:
    """Statistics a check uses for one measure: {class id: stats, None: global}.

    A class with fewer than `min_class_samples` values gets the global (all-class) statistics with
    source "global_fallback"; the global entry (key None) exists when it has at least
    `min_class_samples` values (otherwise the dict is empty: not enough data to judge).
    """
    spec = MEASURES[measure]
    th = cfg.thresholds
    ms = min_scale_for(cfg, spec)
    by_cls = collect_values(records, measure, cfg)
    ref = getattr(cfg, "reference", None)
    if ref is not None:  # frozen statistics of a calibration run replace the scanned dataset's
        rs = ref.stats.get(measure, {})
        if None not in rs:
            return {}
        out_ref: dict[int | None, RobustStats] = {None: rs[None]}
        fb = replace(rs[None], source="global_fallback")
        for cls in by_cls:
            out_ref[cls] = rs.get(cls, fb)
        return out_ref
    pooled = [v for items in by_cls.values() for _, v in items]
    glob = robust_stats(pooled, spec.transform, ms, "global")
    if glob is None or glob.n < th.min_class_samples:
        return {}
    out: dict[int | None, RobustStats] = {None: glob}
    fallback = robust_stats(pooled, spec.transform, ms, "global_fallback")
    for cls, items in by_cls.items():
        if len(items) >= th.min_class_samples:
            out[cls] = robust_stats([v for _, v in items], spec.transform, ms, "class")
        else:
            out[cls] = fallback
    return out


def skip_reason(cfg, n_valid: int) -> str | None:
    """Why relative checks cannot run (None: they can). With a calibrated reference the size of
    the reference set counts, not the size of the scanned batch."""
    need = cfg.thresholds.min_relative_samples
    ref = getattr(cfg, "reference", None)
    if ref is not None:
        if ref.n_samples < need:
            return (
                f"the calibrated reference has only {ref.n_samples} samples with usable masks, "
                f"at least {need} are needed for dataset statistics (min_relative_samples); "
                "re-run `seglint calibrate` on a larger dataset"
            )
        return None
    if n_valid < need:
        return (
            f"{n_valid} samples with usable masks, at least {need} are needed for dataset "
            "statistics (min_relative_samples)"
        )
    return None


def dataset_stats(records: Sequence[SampleRecord], cfg) -> dict[str, dict[int | None, RobustStats]]:
    """measure name -> measure_stats(...) for every measure (what `seglint calibrate` needs)."""
    return {m: measure_stats(records, cfg, m) for m in MEASURES}
