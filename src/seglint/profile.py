"""Dataset profile: facts about the dataset that are not mask-quality judgements.

Border contact (formerly the G004 finding) and the image-resolution spread (formerly T003) are
reported here as information. On Oxford-IIIT Pet G004 flagged 69.6% of the masks (pets are often
cropped by the frame), which is normal for that dataset and says nothing about the masks.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from seglint.checks.geometric import border_touch
from seglint.checks.statistical import resolution_outliers

BORDER_NOTE_FRAC = 0.5


def dataset_profile(records, cfg) -> dict[str, Any]:
    recs = [r for r in records if r.valid_labels]
    n = len(recs)
    touching = sum(1 for r in recs if border_touch(cfg, r)[0])
    frac = touching / n if n else 0.0
    sizes = Counter((r.width, r.height) for r in records)
    mp = np.array([r.width * r.height / 1e6 for r in records]) if records else np.array([0.0])
    flagged, _, med = resolution_outliers(records, cfg.thresholds)
    notes = []
    if n and frac > BORDER_NOTE_FRAC:
        notes.append(
            f"{100 * frac:.0f}% of the masks touch the image border: objects may be cropped by "
            "the frame; this can be normal for this dataset."
        )
    return {
        "border_touch": {"n_samples": n, "n_touching": touching, "fraction": frac},
        "resolution": {
            "n_images": len(records),
            "n_distinct_sizes": len(sizes),
            "most_common": [[w, h, c] for (w, h), c in sizes.most_common(5)],
            "median_size": list(med),
            "megapixels": {
                "min": float(mp.min()),
                "median": float(np.median(mp)),
                "max": float(mp.max()),
            },  # fmt: skip
            "n_outliers": len(flagged),
        },
        "notes": notes,
    }


def profile_lines(profile: dict[str, Any]) -> list[str]:
    """Plain-language lines for the CLI and the report."""
    bt, res = profile["border_touch"], profile["resolution"]
    lines = [
        f"{100 * bt['fraction']:.1f}% of the masks touch the image border "
        f"({bt['n_touching']} of {bt['n_samples']}).",
        f"Resolution: {res['n_distinct_sizes']} distinct size(s) over {res['n_images']} images; "
        f"median {res['median_size'][0]}x{res['median_size'][1]}, "
        f"{res['megapixels']['min']:.2f}-{res['megapixels']['max']:.2f} MP; "
        f"{res['n_outliers']} size outlier(s).",
    ]
    return lines + list(profile.get("notes", []))
