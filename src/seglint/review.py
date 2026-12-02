"""Review helpers: the "dataset normal" summary and the per-sample suspicion ranking (--budget).

Suspicion of a sample (higher = look first), as a sort key `(absolute, severity, ratio, score)`:

* `absolute`: 1 when the sample has a finding of an absolute check (S*, T*, G001, the absolute
  floors of G002/G003, L*), else 0 -- absolute findings come first;
* `severity`: highest severity among those absolute findings;
* `ratio`: max over the sample's classes and measures of |z| / k (only the extreme tail counts for
  one-sided measures): 1.0 is exactly the threshold, so it exists for every sample, finding or not;
* `score`: highest finding score, tie-break.

A row is `below_threshold` when the sample has no finding at all.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from seglint.checks.base import profile_check_ids
from seglint.checks.relative import shown_range
from seglint.models import Issue, Severity
from seglint.pipeline import PipelineResult
from seglint.profile import dataset_profile
from seglint.relative import (
    MEASURES,
    RobustStats,
    collect_values,
    dataset_stats,
    deviation,
    k_for,
    skip_reason,
)

RELATIVE_IDS = {"R000", "R001", "R002", "R003", "R004", "G005"}


def is_relative(issue: Issue) -> bool:
    return issue.check_id in RELATIVE_IDS or issue.data.get("tier") == "relative"


def stats_for(result: PipelineResult, cfg) -> tuple[dict[str, dict[int | None, RobustStats]], str]:
    """(statistics of every measure as the checks use them, skip reason or "")."""
    valid = [r for r in result.records if r.valid_labels]
    reason = skip_reason(cfg, len(valid))
    if reason:
        return {}, reason
    return dataset_stats(valid, cfg), ""


def _entry(measure: str, cls: int, value: float, st: RobustStats, k: float) -> dict[str, Any]:
    lo, hi = shown_range(measure, st, k)
    return {
        "class": cls, "measure": measure, "label": MEASURES[measure].label, "value": value,
        "median": st.median, "normal_range": [lo, hi], "k": k, "stats_source": st.source,
    }  # fmt: skip


def sample_ratios(result: PipelineResult, cfg, stats) -> dict[str, dict[str, Any]]:
    """sample id -> its most extreme (class, measure) entry with `ratio` = |z| / k."""
    best: dict[str, dict[str, Any]] = {}
    valid = [r for r in result.records if r.valid_labels]
    for name, spec in MEASURES.items():
        st_map = stats.get(name)
        if not st_map:
            continue
        for cls, items in collect_values(valid, name, cfg).items():
            st, k = st_map[cls], k_for(cfg, spec, cls)
            for rec, v in items:
                z = deviation(st, v)
                if spec.side == "low":
                    z = min(z, 0.0)
                elif spec.side == "high":
                    z = max(z, 0.0)
                ratio = abs(z) / k
                if ratio > best.get(rec.sample_id, {"ratio": -1.0})["ratio"]:
                    best[rec.sample_id] = {**_entry(name, cls, v, st, k), "ratio": ratio}
    return best


def rank_samples(result: PipelineResult, cfg, stats) -> list[dict[str, Any]]:
    """Every sample as a review row, most suspicious first (see the module docstring)."""
    by_sample: dict[str, list[Issue]] = defaultdict(list)
    skip = profile_check_ids()  # dataset facts, not mask quality: never ranked
    for i in result.issues:
        if i.check_id not in skip:
            by_sample[i.sample_id].append(i)
    ratios = sample_ratios(result, cfg, stats)
    rows = []
    for s in result.samples:
        iss = by_sample.get(s.id, [])
        abs_iss = [i for i in iss if not is_relative(i)]
        why = ratios.get(s.id)
        ratio = why["ratio"] if why else 0.0
        top = max(iss, key=lambda i: (int(i.severity), i.score), default=None)
        key = (
            1 if abs_iss else 0,
            max((int(i.severity) for i in abs_iss), default=-1),
            ratio,
            max((i.score for i in iss), default=0.0),
        )
        rows.append(
            {
                "sample_id": s.id,
                "split": s.split,
                "tier": "absolute" if abs_iss else ("relative" if iss else "below_threshold"),
                "below_threshold": not iss,
                "max_severity": Severity(max(int(i.severity) for i in iss)).name if iss else None,
                "checks": sorted({i.check_id for i in iss}),
                "ratio": round(ratio, 4),
                "message": top.message if top else None,
                "why": {k: v for k, v in why.items() if k != "ratio"} if why else None,
                "_key": key,
            }
        )
    rows.sort(key=lambda r: (tuple(-x for x in r["_key"]), r["sample_id"]))
    for n, r in enumerate(rows, 1):
        r["rank"] = n
        del r["_key"]
    return rows


def budget_summary(rows: list[dict[str, Any]], budget: int, sensitivity_ignored: str | None):
    """The `--budget` block of the JSON output: exactly min(budget, n_samples) rows."""
    top = rows[:budget]
    return {
        "budget": budget,
        "returned": len(top),
        "n_below_threshold": sum(1 for r in top if r["below_threshold"]),
        "overrides_sensitivity": sensitivity_ignored,
        "rows": top,
    }


def dataset_normal(
    result: PipelineResult,
    cfg,
    stats,
    skipped: str,
    sensitivity: str | None,
    budget: int | None,
) -> dict[str, Any]:
    """What is normal in this dataset (or in the calibrated reference), for the report."""
    th = cfg.thresholds
    measures: dict[str, Any] = {}
    for name, per in stats.items():
        spec = MEASURES[name]
        classes = {}
        for cls, st in per.items():
            k = k_for(cfg, spec, cls)
            lo, hi = shown_range(name, st, k)
            classes["all" if cls is None else str(cls)] = {
                "n": st.n, "median": st.median, "scaled_mad": st.scaled_mad,
                "normal_range": [lo, hi], "k": k, "source": st.source,
                "percentiles": {f"p{p}": v for p, v in st.percentiles.items()},
            }  # fmt: skip
        measures[name] = {"label": spec.label, "group": spec.group, "classes": classes}
    ref = cfg.reference
    return {
        "k": th.relative_k,
        "k_source": cfg.sources.get("thresholds.relative_k", "default"),
        "sensitivity": sensitivity,
        "budget": budget,
        "min_relative_samples": th.min_relative_samples,
        "min_class_samples": th.min_class_samples,
        "n_valid_samples": sum(1 for r in result.records if r.valid_labels),
        "reference": {"n_samples": ref.n_samples} if ref else None,
        "relative_skipped": skipped or None,
        "measures": measures,
        "profile": dataset_profile(result.records, cfg),
    }
