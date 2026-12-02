"""Robust statistics shared by the dataset-scope checks (median/MAD based)."""

from __future__ import annotations

import numpy as np

MAD_TO_SIGMA = 1.4826  # MAD -> standard deviation for normal data
MEAN_AD_TO_SIGMA = 1.2533  # mean absolute deviation -> standard deviation for normal data


def robust_z(values: np.ndarray) -> np.ndarray:
    """Signed robust z-scores: (x - median) / (1.4826 * MAD).

    When more than half of the values equal the median, MAD is 0. The scale then falls back to
    the mean absolute deviation (so a handful of odd values in an otherwise constant set still
    stand out, while a 40% minority does not). All zeros if the values do not vary at all.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return x
    dev = x - np.median(x)
    mad = float(np.median(np.abs(dev)))
    if mad > 0:
        scale = MAD_TO_SIGMA * mad
    else:
        mean_ad = float(np.mean(np.abs(dev)))
        if mean_ad == 0:
            return np.zeros_like(x)
        scale = MEAN_AD_TO_SIGMA * mean_ad
    return dev / scale
