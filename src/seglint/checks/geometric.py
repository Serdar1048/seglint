"""Geometric checks G001-G005, computed from SampleRecord.components (no disk access).

Components are measured on the analysis grid (see Config.analysis_max_side), so every area limit
is relative to the grid area; the absolute floor of 4 px is in grid pixels. The background class
(Config.background_index) has no components and is not examined. Speckles (<= the G002 limit)
are excluded from G001, G004 and G005 so each check reports one phenomenon.
"""

from __future__ import annotations

import math

import numpy as np

from seglint.checks._limits import SPECKLE_MIN_AREA, hole_limit, small_view
from seglint.checks._limits import speckle_limit as _speckle_limit
from seglint.checks._robust import robust_z
from seglint.checks.base import BaseCheck, register
from seglint.checks.relative import describe, relative_findings, skip_notice
from seglint.models import Severity
from seglint.relative import skip_reason

__all__ = ["SPECKLE_MIN_AREA", "speckle_limit"]


def speckle_limit(cfg, record, cls: int) -> float:
    """G002 limit on the record's analysis grid."""
    return _speckle_limit(cfg, cls, record.grid_area)


_small_view = small_view


def _fg_components(cfg, record):
    """(class, [components]) for non-background classes."""
    for cls, comps in sorted(record.components.items()):
        if cls != cfg.background_index:
            yield cls, comps


class _RelativeTier:
    """G002/G003: absolute floor plus a dataset-relative tier (scope: dataset).

    `run_record` yields the candidates of the absolute rule (all tiers). `run_dataset` keeps the
    WARNING candidates (the fixed floor: they stay WARNING whatever the dataset looks like) and
    turns an INFO candidate into a finding only when its measure is extreme relative to this
    dataset (median +- k * scaled MAD, shared mechanism of the R checks); otherwise it is dropped.
    """

    group = ""
    scope = "dataset"

    def run_dataset(self, ctx, records):
        valid = [r for r in records if r.valid_labels]
        if skip_reason(ctx.config, len(valid)):
            out = skip_notice(ctx, len(valid))
            relative = {}
        else:
            out, relative = [], relative_findings(ctx.config, valid, self.group)
        for r in valid:
            for issue in self.run_record(ctx, r):
                if issue.severity >= Severity.WARNING:
                    out.append(issue)
                    continue
                hit = relative.get((r.sample_id, issue.data["cls"]))
                if hit is None:
                    continue
                top = {k: v for k, v in hit[1][0].items() if k != "_warn_at"}
                issue.message = describe(top, issue.data["cls"])
                issue.data = {**issue.data, **top, "tier": "relative"}
                out.append(issue)
        return out


@register
class G001(BaseCheck):
    id = "G001"
    default_severity = Severity.WARNING

    def run_record(self, ctx, record):
        cfg, out = ctx.config, []
        for cls, comps in _fg_components(cfg, record):
            lim = speckle_limit(cfg, record, cls)
            n = sum(1 for c in comps if c.area > lim)
            cap = cfg.thresholds.for_class(cls, "max_components_per_class")
            if n > cap:
                out.append(
                    self.issue(
                        record,
                        f"class {cls} is split into {n} components (limit {cap}); "
                        "fragmented mask (suspicious)",
                        n / (2 * cap),
                        cls=cls,
                        n_components=n,
                        limit=cap,
                        threshold=cap,
                    )
                )
        return out


@register
class G002(_RelativeTier, BaseCheck):
    """Absolute floor: WARNING from `speckle_warn_count` specks in a class. Below it a finding
    (INFO) only when the speck count is extreme relative to this dataset (log1p scale,
    `relative_k_speckles`)."""

    group = "speckles"
    id = "G002"
    default_severity = Severity.WARNING

    def run_record(self, ctx, record):
        cfg, out = ctx.config, []
        comps_by_cls, area, h, w = _small_view(record)
        for cls, comps in sorted(comps_by_cls.items()):
            if cls == cfg.background_index:
                continue
            lim = _speckle_limit(cfg, cls, area)
            # a piece next to ignore pixels was cut off by the ignore band: not a speck
            areas = sorted(c.area for c in comps if c.area <= lim and not c.touches_ignore)
            if areas:
                warn = cfg.thresholds.for_class(cls, "speckle_warn_count")
                out.append(
                    self.issue(
                        record,
                        f"class {cls} has {len(areas)} tiny component(s) (<= {lim:.0f} px on the "
                        f"{w}x{h} grid); possible speckle noise (suspicious)",
                        len(areas) / (len(areas) + 3),
                        severity=Severity.WARNING if len(areas) >= warn else Severity.INFO,
                        cls=cls,
                        n_specks=len(areas),
                        areas=areas[:20],
                        limit=lim,
                        threshold=lim,  # speck size limit (grid px)
                        warn_threshold=warn,  # specks per class for WARNING
                    )
                )
        return out


HOLE_SCORE_LO = 1e-5  # hole_area_frac mapped to score 0 (about 3x below the smallest ISIC value)
HOLE_SCORE_HI = 1e-1  # ... to score 1 (3x above the largest ISIC value: not a small gap any more)


def hole_score(frac: float) -> float:
    """G003 suspicion score: log10 of the small-hole area share, scaled to 0..1 over
    [HOLE_SCORE_LO, HOLE_SCORE_HI]. Replaces n / (n + 3), which saturated at ~1.00 for any mask
    with a few hundred ragged-boundary pockets."""
    if frac <= HOLE_SCORE_LO:
        return 0.0
    return min(1.0, math.log10(frac / HOLE_SCORE_LO) / math.log10(HOLE_SCORE_HI / HOLE_SCORE_LO))


@register
class G003(_RelativeTier, BaseCheck):
    """Absolute floor: WARNING when the small holes cover at least `small_hole_warn_area_frac` of
    the class area (resolution independent). Below it a finding (INFO) only when the hole share
    is extreme relative to this dataset (log scale, `relative_k_holes`). Raw measures stay in
    `data`."""

    group = "holes"
    id = "G003"
    default_severity = Severity.INFO

    def run_record(self, ctx, record):
        cfg, out = ctx.config, []
        comps_by_cls, area, _, _ = _small_view(record)
        for cls, comps in sorted(comps_by_cls.items()):
            if cls == cfg.background_index:
                continue
            lim = hole_limit(cfg, cls, area)
            small = sorted(a for c in comps for a in c.hole_areas if a <= lim)
            if small:
                warn = cfg.thresholds.for_class(cls, "small_hole_warn_area_frac")
                class_area = sum(c.area for c in comps)
                hole_area = sum(small)
                frac = hole_area / class_area if class_area else 0.0
                mpx = record.height * record.width / 1e6
                out.append(
                    self.issue(
                        record,
                        f"class {cls} has {len(small)} small hole(s) (<= {lim:.0f} px); "
                        "possible annotation gaps (suspicious)",
                        hole_score(frac),
                        severity=Severity.WARNING if frac >= warn else Severity.INFO,
                        cls=cls,
                        n_holes=len(small),
                        hole_area_px=hole_area,
                        class_area_px=class_area,
                        hole_area_frac=frac,  # the tier measure: small-hole area / class area
                        megapixels=mpx,
                        holes_per_mpx=len(small) / mpx if mpx else 0.0,
                        areas=small[:20],
                        limit=lim,
                        threshold=lim,  # hole size limit (grid px)
                        warn_threshold=warn,  # hole share of the class for WARNING
                    )
                )
        return out


def border_touch(cfg, record) -> tuple[dict[int, int], float]:
    """Per class, how many non-speckle components touch the image border, and the largest share
    of a touching component's outline that lies on the border (0..1)."""
    gw, gh = record.comp_width or record.width, record.comp_height or record.height
    touching: dict[int, int] = {}
    worst = 0.0
    for cls, comps in _fg_components(cfg, record):
        lim = speckle_limit(cfg, record, cls)
        for c in comps:
            if c.area <= lim:
                continue
            x, y, w, h = c.bbox
            if x == 0 or y == 0 or x + w >= gw or y + h >= gh:
                touching[cls] = touching.get(cls, 0) + 1
                if c.perimeter > 0:
                    worst = max(worst, c.border_perimeter / c.perimeter)
    return touching, worst


@register
class G004(BaseCheck):
    """Border contact. A PROFILE check: off by default (see docs/checks.md, "Dataset profile");
    border contact is reported as a dataset-profile fact instead."""

    id = "G004"
    default_severity = Severity.INFO
    profile = True

    def run_record(self, ctx, record):
        touching, worst = border_touch(ctx.config, record)
        if not touching:
            return []
        return [
            self.issue(
                record,
                f"mask touches the image border (classes {sorted(touching)}); the object may be "
                "cropped (suspicious, often harmless)",
                worst,
                classes=sorted(touching),
                n_components=sum(touching.values()),
            )
        ]


@register
class G005(BaseCheck):
    """Jagged boundary. EXPERIMENTAL, off by default: in the controlled perturbation benchmark
    (smooth, hole-free boundary roughening) it scored at chance level: AUROC 0.49-0.53 in the
    "rough boundary v2" run and 0.48-0.52 in the final benchmark with G005 on (docs/benchmarks.md,
    "Which run each G005 AUROC range comes from")."""

    id = "G005"
    default_severity = Severity.WARNING
    scope = "dataset"
    experimental = True

    def run_dataset(self, ctx, records):
        cfg = ctx.config
        per_class: dict[int, list[tuple[object, float]]] = {}
        for r in records:
            if not r.valid_labels:
                continue
            for cls, comps in _fg_components(cfg, r):
                if not comps:
                    continue
                # only the largest component per class: a fragment's perimeter/sqrt(area) says
                # "fragmented" (G001/G002), not "ragged outline"
                c = max(comps, key=lambda k: k.area)
                if c.area > speckle_limit(cfg, r, cls) and c.perimeter > 0:
                    per_class.setdefault(cls, []).append((r, c.perimeter / math.sqrt(c.area)))
        out = []
        for cls, items in sorted(per_class.items()):
            if len(items) < MIN_COMPONENTS:
                continue
            ratios = np.array([v for _, v in items])
            z = robust_z(ratios)
            thr = cfg.thresholds.for_class(cls, "jagged_mad_z")
            med = float(np.median(ratios))
            worst: dict[str, int] = {}
            for i in np.flatnonzero(z > thr):
                sid = items[int(i)][0].sample_id
                if sid not in worst or z[i] > z[worst[sid]]:
                    worst[sid] = int(i)
            for i in (worst[k] for k in sorted(worst)):
                rec = items[i][0]
                out.append(
                    self.issue(
                        rec,
                        f"class {cls} boundary is extreme relative to this dataset (jagged): "
                        f"perimeter/sqrt(area) = {ratios[i]:.2f} vs class median {med:.2f} "
                        f"(robust z {z[i]:.1f}) (unusual for this dataset)",
                        float(z[i]) / (2 * thr),
                        cls=cls,
                        ratio=float(ratios[i]),
                        class_median=med,
                        robust_z=float(z[i]),
                        # same fields as the R checks (the threshold here is robust z > k)
                        measure="roughness",
                        value=float(ratios[i]),
                        median=med,
                        k=thr,
                        stats_source="class",
                    )
                )
        return out


MIN_COMPONENTS = 20  # fewer components per class: the median/MAD estimate is not meaningful
