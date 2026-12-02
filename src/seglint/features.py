"""Mask-only per-class features (pass 1): area fraction, centroid, object count, shape.

Everything is measured on the analysis grid except the area fraction, which uses the true-size
class pixel counts. All outputs are dimensionless, so they are comparable across resolutions.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from seglint.checks._limits import speckle_limit
from seglint.models import ClassFeatures, ComponentStat

PIXEL_VARIANCE = 1 / 12  # variance of a unit pixel; keeps the PCA axis ratio finite for 1-px lines


def shape_features(binm: np.ndarray) -> tuple[float, float, float] | None:
    """(solidity, elongation, circularity) of the largest 8-connected component of `binm`.

    - solidity = component pixels / pixels of the rasterised convex hull (<= 1; a filled
      rectangle is exactly 1, holes and concavities lower it).
    - elongation = sqrt(l1 / l2) of the covariance of the pixel coordinates (PCA axis ratio),
      with 1/12 added to both eigenvalues (pixel variance): disc/square ~1, an a:b ellipse a/b.
      PCA was chosen over the min-area rectangle because it is smooth in the shape (no rotation
      jumps) and uses every pixel instead of the hull vertices only.
    - circularity = 4*pi*A/P^2 with P = cv2.arcLength of the outer contour (through pixel
      centres), clipped to 1 (the discrete contour can be shorter than the ideal circle).
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    if n < 2:
        return None
    lab = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (labels == lab).astype(np.uint8)
    area = float(stats[lab, cv2.CC_STAT_AREA])
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=len)
    perim = float(cv2.arcLength(contour, True))
    hull = np.zeros_like(comp)
    cv2.fillConvexPoly(hull, cv2.convexHull(contour), 1)
    solidity = min(1.0, area / max(1, int(hull.sum())))
    ys, xs = np.nonzero(comp)
    cov = (
        np.cov(np.vstack([xs, ys]).astype(np.float64), bias=True) if area > 1 else np.zeros((2, 2))
    )
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1] + PIXEL_VARIANCE
    elong = math.sqrt(ev[0] / ev[1])
    circ = min(1.0, 4 * math.pi * area / (perim * perim)) if perim > 0 else 1.0
    return solidity, elong, circ


def extract_class_features(
    grid: np.ndarray,
    comps: dict[int, list[ComponentStat]],
    cfg,
    true_counts: dict[int, int],
    true_area: int,
) -> dict[int, ClassFeatures]:
    """Features of every foreground class in `comps` (the grid's components, background and
    ignore already excluded)."""
    gh, gw = grid.shape
    lim_area = gh * gw
    out: dict[int, ClassFeatures] = {}
    for cls, cs in comps.items():
        if not cs or true_counts.get(cls, 0) == 0:
            continue
        x0 = min(c.bbox[0] for c in cs)
        y0 = min(c.bbox[1] for c in cs)
        x1 = max(c.bbox[0] + c.bbox[2] for c in cs)
        y1 = max(c.bbox[1] + c.bbox[3] for c in cs)
        ys, xs = np.nonzero(grid[y0:y1, x0:x1] == cls)
        cx = (float(xs.mean()) + x0 + 0.5) / gw
        cy = (float(ys.mean()) + y0 + 0.5) / gh
        lim = speckle_limit(cfg, cls, lim_area)
        objects = [c for c in cs if c.area > lim]
        shape = None
        if objects:
            big = max(objects, key=lambda c: c.area)
            x, y, w, h = big.bbox
            shape = shape_features((grid[y : y + h, x : x + w] == cls).astype(np.uint8))
        out[cls] = ClassFeatures(
            true_counts[cls] / true_area, cx, cy, len(objects), *(shape or (None, None, None))
        )
    return out
