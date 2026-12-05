"""scripts/diagnose_small_masks.py: equal-count area bins, per-bin flag rates and the hole what-if
on synthetic masks (analysis only; nothing in seglint changes)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import seglint

from .conftest import write_pair

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "diagnose_small_masks.py"
if not _PATH.exists():  # scripts/ is not in the source archive (sdist)
    pytest.skip("needs the repository's scripts/ folder", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("diagnose_small_masks", _PATH)
dm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dm)


def test_equal_count_bins():
    vals = [5.0, 1.0, 4.0, 2.0, 3.0, 9.0, 8.0, 7.0, 6.0, 0.5]
    bins = dm.equal_count_bins(vals, 5)
    assert [bins.count(b) for b in range(5)] == [2] * 5
    assert bins[vals.index(0.5)] == 0 and bins[vals.index(1.0)] == 0 and bins[vals.index(9.0)] == 4
    assert [dm.equal_count_bins(list(range(7)), 5).count(b) for b in range(5)] == [2, 2, 1, 1, 1]


def _dataset(root):
    """20 masks of growing size on 128x128 (small-hole limit 8 px); the 4 smallest have one 1-px
    and one 4-px hole."""
    for k in range(20):
        side = 8 + 2 * k
        m = np.zeros((128, 128), np.uint8)
        m[2 : 2 + side, 2 : 2 + side] = 1
        if k < 4:
            m[4, 4] = 0  # 1-px hole
            m[6:8, 6:8] = 0  # 4-px hole
        write_pair(root / "images", root / "masks", f"s{k:02d}", mask=m, size=(128, 128))
    return root


def test_bins_rates_and_what_if(tmp_path):
    res = seglint.check(_dataset(tmp_path / "d"), select="G003")
    d = dm.diagnose(res, 5)
    assert d["n"] == 20 and [b["n"] for b in d["bins"]] == [4] * 5
    small, rest = d["bins"][0], d["bins"][1:]
    assert small["share_hi"] < rest[0]["share_lo"]  # bin 1 holds the smallest masks
    assert small["holes_samples"] == 4 and sorted(small["hole_sizes"]) == [1, 1, 1, 1, 4, 4, 4, 4]
    assert small["g003"] == 4 and all(b["g003"] == 0 for b in rest)
    assert small["rates"][("G003", "WARNING")] + small["rates"][("G003", "INFO")] == 4
    assert small["what_if"][3] == [4, small["what_if"][3][1]]  # the 4-px hole stays
    assert small["what_if"][5][0] == 0 and small["what_if"][10][0] == 0
    md = dm.to_markdown("synthetic", d)
    assert md.startswith("## synthetic: 20 samples in 5 equal-count bins by foreground share")
    assert "| 1 | 4 | 8 | 2 / 4 / 4 |" in md and "holes >= 10 px" in md
