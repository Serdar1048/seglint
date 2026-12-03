"""Relative checks R001-R004: is a mask extreme relative to the rest of THIS dataset?

Image independent and dataset scope (pass 2, SampleRecords only). Each check judges one family of
mask-only measures (see seglint.relative) against median +- k * scaled MAD of the same class (or
of all classes when the class has fewer than `min_class_samples` samples). A finding means
"unusual for this dataset", never "wrong": a rare but correct mask is exactly what these flag.
Datasets below `min_relative_samples` samples are skipped with one R000 notice.
"""

from __future__ import annotations

from seglint.checks.base import BaseCheck, register
from seglint.models import Issue, Severity
from seglint.relative import (
    MEASURES,
    collect_values,
    deviation,
    k_for,
    measure_stats,
    normal_range,
    skip_reason,
)

SKIP_KEY = "relative_skip_notice"
BOUNDED = {"area_frac", "centroid_x", "centroid_y", "solidity"}  # displayed range stays in [0, 1]


def _fmt(measure: str, v: float) -> str:
    if measure == "area_frac":
        return f"{v:.1%}" if v >= 0.001 else f"{v:.3%}"
    if measure in ("object_count", "speck_count"):
        return f"{v:.0f}"
    if measure == "hole_share":
        return f"{v:.4%}"
    return f"{v:.2f}"


def skip_notice(ctx, n_valid: int) -> list[Issue]:
    """The single R000 notice for a dataset below `min_relative_samples` (once per run)."""
    reason = skip_reason(ctx.config, n_valid)
    if ctx.cache.get(SKIP_KEY) or reason is None:
        return []
    ctx.cache[SKIP_KEY] = True
    return [
        Issue(
            "R000",
            Severity.INFO,
            "dataset",
            None,
            f"relative checks (R001-R004, relative tiers of G002/G003) skipped: {reason}",
            1.0,
            {
                "n_samples": n_valid,
                "min_relative_samples": ctx.config.thresholds.min_relative_samples,
                "reference": ctx.config.reference is not None,
            },
        )
    ]


def shown_range(measure: str, stats, k: float) -> tuple[float, float]:
    """normal_range clipped to what the measure can take (shares/positions stay in [0, 1],
    counts at their minimum)."""
    lo, hi = normal_range(stats, k)
    if measure in BOUNDED:
        return max(0.0, lo), min(1.0, hi)
    if measure in ("object_count", "speck_count"):
        return max(1.0 if measure == "object_count" else 0.0, lo), hi
    return lo, hi


def relative_findings(cfg, valid, group: str) -> dict[tuple[str, int], tuple[object, list[dict]]]:
    """(sample id, class) -> (record, extreme measures sorted by |z| / k) for one measure group.
    Each entry carries the R-check data keys (measure, value, median, scaled_mad, normal_range,
    k, stats_source, class, ...) plus the private `_warn_at` (|z| of the WARNING boundary)."""
    th = cfg.thresholds
    found: dict[tuple[str, int], tuple[object, list[dict]]] = {}
    for name, spec in MEASURES.items():
        if spec.group != group:
            continue
        stats = measure_stats(valid, cfg, name)
        if not stats:
            continue
        for cls, items in collect_values(valid, name, cfg).items():
            st = stats[cls]
            k = k_for(cfg, spec, cls)
            lo, hi = shown_range(name, st, k)
            for rec, v in items:
                z = deviation(st, v)
                low = z < -k and spec.side in ("both", "low")
                high = z > k and spec.side in ("both", "high")
                if not (low or high):
                    continue
                entry = {
                    "measure": name,
                    "value": v,
                    "median": st.median,
                    "scaled_mad": st.scaled_mad,
                    "scale": st.scale,
                    "scale_rule": st.scale_rule,
                    "normal_range": [lo, hi],
                    "k": k,
                    "z": z,
                    "direction": "low" if low else "high",
                    "stats_source": st.source,
                    "n_stats": st.n,
                    "class": cls,
                    "_warn_at": k * th.for_class(cls, "relative_warn_factor"),
                }
                found.setdefault((rec.sample_id, cls), (rec, []))[1].append(entry)
    for _, entries in found.values():
        entries.sort(key=lambda e: -abs(e["z"]) / e["k"])
    return found


def describe(entry: dict, cls: int) -> str:
    """ "class 1 area fraction 91.0% is extreme relative to this dataset (...)"."""
    m, (lo, hi) = entry["measure"], entry["normal_range"]
    where = "this class" if entry["stats_source"] == "class" else "all classes"
    return (
        f"class {cls} {MEASURES[m].label} {_fmt(m, entry['value'])} is extreme relative to this "
        f"dataset (median {_fmt(m, entry['median'])} in {where}, normal range "
        f"{_fmt(m, lo)}-{_fmt(m, hi)}) (unusual for this dataset)"
    )


class _Relative(BaseCheck):
    scope = "dataset"
    default_severity = Severity.INFO
    group = ""

    def run_dataset(self, ctx, records):
        cfg = ctx.config
        valid = [r for r in records if r.valid_labels]
        if skip_reason(cfg, len(valid)):
            return skip_notice(ctx, len(valid))
        found = relative_findings(cfg, valid, self.group)
        out = []
        for (_sid, cls), (rec, entries) in sorted(found.items(), key=lambda kv: kv[0]):
            top = dict(entries[0])
            warn_at = top.pop("_warn_at")
            others = [{k: v for k, v in e.items() if k != "_warn_at"} for e in entries[1:]]
            out.append(
                self.issue(
                    rec,
                    describe(top, cls),
                    abs(top["z"]) / warn_at,  # 1.0 at the WARNING boundary
                    severity=Severity.WARNING if abs(top["z"]) >= warn_at else Severity.INFO,
                    **top,
                    others=others,
                )
            )
        return out


@register
class R001(_Relative):
    """Area fraction of a class is extreme relative to the dataset (logit scale, both tails)."""

    id = "R001"
    group = "area_frac"


@register
class R002(_Relative):
    """Centroid position (x or y, normalised) is extreme relative to the dataset."""

    id = "R002"
    group = "position"


@register
class R003(_Relative):
    """Shape of the largest component is extreme: low solidity, or elongation (log, both tails)."""

    id = "R003"
    group = "shape"


@register
class R004(_Relative):
    """Number of objects (components above the speckle limit) is extreme (log scale)."""

    id = "R004"
    group = "object_count"
