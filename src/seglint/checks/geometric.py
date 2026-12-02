"""Geometric checks G001-G005, computed from SampleRecord.components (no disk access).

Components are measured on the analysis grid (see Config.analysis_max_side), so every area limit
is relative to the grid area; the absolute floor of 4 px is in grid pixels. The background class
(Config.background_index) has no components and is not examined. Speckles (<= the G002 limit)
are excluded from G001, G004 and G005 so each check reports one phenomenon.
"""

from __future__ import annotations

import math

import numpy as np

from seglint.checks._robust import robust_z
from seglint.checks.base import BaseCheck, register
from seglint.models import Severity

SPECKLE_MIN_AREA = 4  # px floor of the G002 limit (spec 5.3)


def speckle_limit(cfg, record, cls: int) -> float:
    return max(
        SPECKLE_MIN_AREA, cfg.thresholds.for_class(cls, "speckle_max_area_frac") * record.grid_area
    )


def _fg_components(cfg, record):
    """(class, [components]) for non-background classes."""
    for cls, comps in sorted(record.components.items()):
        if cls != cfg.background_index:
            yield cls, comps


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
                    )
                )
        return out


@register
class G002(BaseCheck):
    id = "G002"
    default_severity = Severity.WARNING

    def run_record(self, ctx, record):
        cfg, out = ctx.config, []
        for cls, comps in _fg_components(cfg, record):
            lim = speckle_limit(cfg, record, cls)
            areas = sorted(c.area for c in comps if c.area <= lim)
            if areas:
                out.append(
                    self.issue(
                        record,
                        f"class {cls} has {len(areas)} tiny component(s) (<= {lim:.0f} px on the "
                        f"{record.comp_width or record.width}x{record.comp_height or record.height}"
                        " analysis grid); possible speckle noise (suspicious)",
                        len(areas) / (len(areas) + 3),
                        cls=cls,
                        n_specks=len(areas),
                        areas=areas[:20],
                        limit=lim,
                    )
                )
        return out


@register
class G003(BaseCheck):
    id = "G003"
    default_severity = Severity.INFO

    def run_record(self, ctx, record):
        cfg, out = ctx.config, []
        for cls, comps in _fg_components(cfg, record):
            lim = max(
                1.0, cfg.thresholds.for_class(cls, "small_hole_max_area_frac") * record.grid_area
            )
            small = sorted(a for c in comps for a in c.hole_areas if a <= lim)
            if small:
                out.append(
                    self.issue(
                        record,
                        f"class {cls} has {len(small)} small hole(s) (<= {lim:.0f} px); "
                        "possible annotation gaps (suspicious)",
                        len(small) / (len(small) + 3),
                        cls=cls,
                        n_holes=len(small),
                        areas=small[:20],
                        limit=lim,
                    )
                )
        return out


@register
class G004(BaseCheck):
    id = "G004"
    default_severity = Severity.INFO

    def run_record(self, ctx, record):
        cfg = ctx.config
        gw, gh = record.comp_width or record.width, record.comp_height or record.height
        touching: dict[int, int] = {}
        total = cut = 0
        for cls, comps in _fg_components(cfg, record):
            lim = speckle_limit(cfg, record, cls)
            for c in comps:
                if c.area <= lim:
                    continue
                total += c.area
                x, y, w, h = c.bbox
                if x == 0 or y == 0 or x + w >= gw or y + h >= gh:
                    touching[cls] = touching.get(cls, 0) + 1
                    cut += c.area
        if not touching:
            return []
        return [
            self.issue(
                record,
                f"mask touches the image border (classes {sorted(touching)}); the object may be "
                "cropped (suspicious, often harmless)",
                cut / total if total else 0.0,
                classes=sorted(touching),
                n_components=sum(touching.values()),
            )
        ]


@register
class G005(BaseCheck):
    id = "G005"
    default_severity = Severity.WARNING
    scope = "dataset"

    def run_dataset(self, ctx, records):
        cfg = ctx.config
        per_class: dict[int, list[tuple[object, float]]] = {}
        for r in records:
            if not r.valid_labels:
                continue
            for cls, comps in _fg_components(cfg, r):
                lim = speckle_limit(cfg, r, cls)
                for c in comps:
                    if c.area > lim and c.perimeter > 0:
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
                        f"class {cls} boundary is unusually jagged: perimeter/sqrt(area) = "
                        f"{ratios[i]:.2f} vs class median {med:.2f} (robust z {z[i]:.1f}) "
                        "(suspicious)",
                        float(z[i]) / (2 * thr),
                        cls=cls,
                        ratio=float(ratios[i]),
                        class_median=med,
                        robust_z=float(z[i]),
                    )
                )
        return out


MIN_COMPONENTS = 20  # fewer components per class: the median/MAD estimate is not meaningful
