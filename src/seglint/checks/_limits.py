"""Area limits shared by the geometric checks and the pipeline's true-resolution confirmation."""

from __future__ import annotations

SPECKLE_MIN_AREA = 4  # px floor of the G002 limit (spec 5.3)


def speckle_limit(cfg, cls: int, area: float) -> float:
    """Largest component area (px) of class `cls` counted as a speckle on a grid of `area` px."""
    return max(SPECKLE_MIN_AREA, cfg.thresholds.for_class(cls, "speckle_max_area_frac") * area)


def hole_limit(cfg, cls: int, area: float) -> float:
    """Largest hole area (px) that counts as a small hole on a grid of `area` px."""
    return max(1.0, cfg.thresholds.for_class(cls, "small_hole_max_area_frac") * area)


def has_small_features(cfg, components, area: float) -> bool:
    """True when any class has a speckle-sized component or a small hole (G002/G003 candidate)."""
    for cls, comps in components.items():
        if cls == cfg.background_index:
            continue
        s, h = speckle_limit(cfg, cls, area), hole_limit(cfg, cls, area)
        for c in comps:
            if c.area <= s or any(a <= h for a in c.hole_areas):
                return True
    return False


def small_view(record):
    """(components, area, height, width) used for the speckle/hole checks G002 and G003 and their
    relative measures: the true-resolution confirmation when the pipeline made one, else the
    analysis grid."""
    if record.fine_components is not None:
        return record.fine_components, record.fine_area, record.height, record.width
    return (
        record.components,
        record.grid_area,
        record.comp_height or record.height,
        record.comp_width or record.width,
    )
