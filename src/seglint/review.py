"""Review helpers: the "dataset normal" summary and the per-sample suspicion ranking (--budget).

Ranking (most suspicious first), as a sort key `(severity, suspicion, ratio)`:

* `severity`: the highest severity among the sample's ranked findings (ERROR > WARNING > INFO),
  so structural ERRORs (S001-S008) always come first;
* `suspicion` (0-1): the common suspicion score. Raw finding scores are not on one scale (a G004
  score of 0.3 and a relative G003 score of 2.0 mean different things), so each check's score is
  converted to its **percentile rank in this dataset**: among all scanned samples, with 0 for a
  sample the check did not flag, the share of samples with a lower score (ties count half).
  A sample's suspicion is the maximum over its checks. A finding of a check that fires on few
  samples therefore ranks high, a finding of a check that fires on many ranks lower;
* `ratio`: max over the sample's classes and measures of |z| / k (1.0 = exactly the threshold); it
  exists for every sample and orders the below-threshold fill.

Not ranked: dataset-profile checks (G004, T003), the R000 notice, and the leakage checks
L001-L003 (duplicates are dataset hygiene, not mask quality). L004 (duplicate pair whose masks
disagree) is ranked. A row is `below_threshold` when the sample has no ranked finding.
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

# Absolute = an objective, definite defect that is not open to interpretation: file/structure
# errors (S001-S008), an empty mask (T001), a near-empty mask (T005), a mask filling the image
# (T006). A sample with such a finding is never cut by `--budget`.
# Everything else is "uncertain" and limited by the budget, including checks with a fixed but
# heuristic threshold (changed after the final benchmark): G001 (more than 10 parts), the fixed
# WARNING floors of G002 (3 specks) and G003 (0.2% hole share; chosen on ISIC, where ~12% of masks
# get G003). Their severity and the exit code are unchanged; only the budget group differs.
# T002/T004 report per split (pseudo ids), so they never appear as sample rows. L004 (duplicate
# pair, dataset hygiene) is ranked with the uncertain rest.
ABSOLUTE_IDS = {"S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008",
                "T001", "T005", "T006"}  # fmt: skip
ABSOLUTE_LABELS = {
    "S001": "image without mask", "S002": "mask without image", "S003": "size mismatch",
    "S004": "unreadable file", "S005": "unknown class value", "S006": "unexpected mask mode",
    "S007": "EXIF orientation mismatch", "S008": "lossy mask format", "T001": "empty mask",
    "T005": "near-empty mask", "T006": "mask fills the image",
}  # fmt: skip


# T005/T006 (changed after the final benchmark): only their WARNING tier (below 0.01% / from 99%
# of the image) is a near-certain defect and absolute; their INFO tier (below 0.1% / from 95%)
# is uncertain.
WARNING_ONLY_ABSOLUTE = {"T005", "T006"}


def is_absolute(issue: Issue) -> bool:
    """A definite (S001-S008, T001) or near-certain (T005/T006 WARNING) defect: never cut by
    --budget."""
    if issue.check_id not in ABSOLUTE_IDS or issue.data.get("tier") == "relative":
        return False
    if issue.check_id in WARNING_ONLY_ABSOLUTE:
        return issue.severity >= Severity.WARNING
    return True


RELATIVE_CHECK_IDS = ("R001", "R002", "R003", "R004", "G005")


def majority_warnings(result: PipelineResult, cfg) -> list[dict[str, Any]]:
    """Notices for relative checks that flag more than `majority_warn_fraction` of the samples.

    Notice only: findings and exit code are unchanged. Not emitted when the relative checks were
    skipped (too few samples, see R000). Relative tiers of G002/G003 are counted per check."""
    valid = [r for r in result.records if r.valid_labels]
    if skip_reason(cfg, len(valid)):
        return []
    limit = cfg.thresholds.majority_warn_fraction
    flagged: dict[str, set[str]] = {}
    for i in result.issues:
        if i.check_id in RELATIVE_CHECK_IDS:
            name = i.check_id
        elif i.check_id in ("G002", "G003") and i.data.get("tier") == "relative":
            name = f"{i.check_id} (relative tier)"
        else:
            continue
        flagged.setdefault(name, set()).add(i.sample_id)
    out = []
    for name in sorted(flagged):
        frac = len(flagged[name]) / len(valid)
        if frac > limit:
            out.append({
                "kind": "majority",
                "check": name,
                "n_flagged": len(flagged[name]),
                "n_samples": len(valid),
                "fraction": frac,
                "threshold": limit,
                "message": f"{name} flagged {100 * frac:.0f}% of the samples. Relative checks "
                "assume that most samples are normal; this dataset's 'normal' may be different, "
                "or a defect may be in the majority. Check the 'What is normal in this dataset' "
                "panel.",
            })  # fmt: skip
    return out


BINARY_HINT = (
    "All sampled masks contain only 0 and 255. 255 is treated as 'ignore' by default; if 255 "
    "means foreground, run with --binary."
)


def binary_hint(result: PipelineResult, cfg) -> list[dict[str, Any]]:
    """Information note (not a finding) for masks that hold only the values 0 and 255 while
    --binary is off and the ignore index was left at its default 255: such masks are usually
    binary masks saved as 0/255, which seglint would read as background plus 'ignore'.

    Raised when every readable single-channel mask has no class other than 0 and at least one
    mask has 255-valued pixels (class pixel counts leave the ignore index out, so the pixels
    they miss are the 255 pixels). Not raised when the user set ignore_index, classes or a
    palette, or turned on --binary."""
    if cfg.binary or cfg.ignore_index != 255 or cfg.palette or 255 in cfg.classes:
        return []
    if "ignore_index" in cfg.sources or "binary" in cfg.sources:
        return []
    records = [r for r in result.records if r.valid_labels]
    if not records:
        return []
    with_255 = 0
    for r in records:
        if set(r.class_pixel_counts) - {0}:
            return []
        if r.height * r.width > sum(r.class_pixel_counts.values()):
            with_255 += 1
    if not with_255:
        return []
    return [{"kind": "binary_hint", "n_masks": len(records), "n_with_255": with_255,
             "message": BINARY_HINT}]  # fmt: skip


NOTE_KINDS = ("binary_hint", "duplicate_files")  # information notes, never findings
DUPLICATE_HINTS = {
    "mask": "only one mask per image is read; merge masks or use separate runs",
    "image": "only one image per name is used; rename or remove the other files",
}
DUPLICATE_WHAT = {
    "mask": "{n} image(s) have more than one mask file",
    "image": "{n} image name(s) exist as more than one file (different extensions)",
}


def duplicate_notes(duplicates: list[dict]) -> list[dict[str, Any]]:
    """Information notes (not findings) for files that discovery did not use because another
    file had the same pairing name: several masks for one image, or one image name with several
    extensions. One note per kind, with the count and the first 3 examples."""
    out = []
    for kind in ("mask", "image"):
        items = [d for d in duplicates if d["kind"] == kind]
        if not items:
            continue
        examples = "; ".join(
            f"{d['sample']}: used {d['used']}, not used {', '.join(d['ignored'])}"
            for d in items[:3]
        )
        more = f" (and {len(items) - 3} more)" if len(items) > 3 else ""
        what = DUPLICATE_WHAT[kind].format(n=len(items))
        message = f"{what}: {examples}{more}. Hint: {DUPLICATE_HINTS[kind]}."
        out.append({"kind": "duplicate_files", "files": kind, "n": len(items),
                    "examples": items[:3], "message": message})  # fmt: skip
    return out


def absolute_counts(issues) -> list[dict[str, Any]]:
    """Per absolute check: how many samples it flagged, most frequent first."""
    seen: dict[str, set[str]] = {}
    for i in issues:
        if is_absolute(i):
            seen.setdefault(i.check_id, set()).add(i.sample_id)
    return [
        {"check": c, "label": ABSOLUTE_LABELS.get(c, c), "samples": len(seen[c])}
        for c in sorted(seen, key=lambda c: (-len(seen[c]), c))
    ]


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


NOT_RANKED_IDS = {"R000", "L001", "L002", "L003"}


def _percentile_ranks(scores: list[float]) -> dict[float, float]:
    """score -> share of scores below it (ties count half), over all scanned samples."""
    n = len(scores)
    ordered = sorted(scores)
    out: dict[float, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ordered[j + 1] == ordered[i]:
            j += 1
        out[ordered[i]] = (i + (j - i + 1) / 2) / n
        i = j + 1
    return out


def suspicion_scores(sample_ids: list[str], issues: list[Issue]) -> dict[str, dict[str, float]]:
    """sample id -> {check id: percentile rank of its score for that check in this dataset}."""
    per_check: dict[str, dict[str, float]] = defaultdict(dict)
    for i in issues:
        cur = per_check[i.check_id].get(i.sample_id, 0.0)
        per_check[i.check_id][i.sample_id] = max(cur, float(i.score))
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for cid, by_sample in per_check.items():
        # some findings carry ids that are not scanned samples (e.g. T002 split/class groups)
        universe = list(dict.fromkeys([*sample_ids, *by_sample]))
        ranks = _percentile_ranks([by_sample.get(s, 0.0) for s in universe])
        for sid, sc in by_sample.items():
            out[sid][cid] = ranks[sc]
    return out


def rank_samples(result: PipelineResult, cfg, stats) -> list[dict[str, Any]]:
    """Every sample as a review row, most suspicious first (see the module docstring)."""
    skip = profile_check_ids() | NOT_RANKED_IDS
    ranked = [i for i in result.issues if i.check_id not in skip]
    by_sample: dict[str, list[Issue]] = defaultdict(list)
    for i in ranked:
        by_sample[i.sample_id].append(i)
    sample_ids = [s.id for s in result.samples]
    pct = suspicion_scores(sample_ids, ranked)
    ratios = sample_ratios(result, cfg, stats)
    rows = []
    for s in result.samples:
        iss = by_sample.get(s.id, [])
        why = ratios.get(s.id)
        ratio = why["ratio"] if why else 0.0
        sev = max((int(i.severity) for i in iss), default=-1)
        suspicion = max(pct.get(s.id, {}).values(), default=0.0)
        top = max(iss, key=lambda i: (int(i.severity), pct[s.id][i.check_id]), default=None)
        abs_iss = [i for i in iss if is_absolute(i)]
        rows.append(
            {
                "sample_id": s.id,
                "split": s.split,
                "tier": "absolute" if abs_iss else ("relative" if iss else "below_threshold"),
                "below_threshold": not iss,
                "max_severity": Severity(sev).name if iss else None,
                "checks": sorted({i.check_id for i in iss}),
                "absolute_checks": sorted({i.check_id for i in abs_iss}),
                "suspicion": round(suspicion, 4),
                "ratio": round(ratio, 4),
                "message": top.message if top else None,
                "why": {k: v for k, v in why.items() if k != "ratio"} if why else None,
                "_key": (sev, suspicion, ratio),
            }
        )
    rows.sort(key=lambda r: (tuple(-x for x in r["_key"]), r["sample_id"]))
    for n, r in enumerate(rows, 1):
        r["rank"] = n
        del r["_key"]
    return rows


def budget_summary(rows: list[dict[str, Any]], budget: int, sensitivity_ignored: str | None):
    """The `--budget` block of the JSON output.

    Rule: every sample with an absolute finding (`absolute_rows`, never cut) + the `budget` most
    suspicious of the remaining samples (`rows`: samples with uncertain findings first, then
    below-threshold fill). `rows` holds exactly min(budget, remaining samples) entries. Both lists
    keep the ranking order; `rank` restarts at 1 in each list."""
    absolute = [dict(r) for r in rows if r["tier"] == "absolute"]
    top = [dict(r) for r in rows if r["tier"] != "absolute"][:budget]
    for lst in (absolute, top):
        for n, r in enumerate(lst, 1):
            r["rank"] = n
    counts: dict[str, int] = {}
    for r in absolute:
        for c in r["absolute_checks"]:
            counts[c] = counts.get(c, 0) + 1
    by_check = [
        {"check": c, "label": ABSOLUTE_LABELS.get(c, c), "samples": counts[c]}
        for c in sorted(counts, key=lambda c: (-counts[c], c))
    ]
    return {
        "budget": budget,
        "rule": "all absolute findings + the `budget` most suspicious uncertain samples",
        "summary": f"{len(absolute)} samples with absolute findings + the {len(top)} most "
        "suspicious uncertain samples",
        "n_absolute": len(absolute),
        "absolute_by_check": by_check,
        "absolute_rows": absolute,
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
