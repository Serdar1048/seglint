"""Ignore pixels (255) are not annotation gaps: pieces cut off by an ignore band are not specks
(G002) and void regions inside a class are not holes (G003). Real specks and holes still count."""

import numpy as np

import seglint
from seglint.pipeline import extract_components

from .conftest import write_pair

IGN = 255


def _base():
    m = np.zeros((120, 160), np.uint8)
    m[20:100, 20:80] = 1  # class 1 object
    m[30:90, 100:140] = 2  # class 2 object
    return m


def _band_specks(m):
    """An ignore band along the class-1 edge with 1-2 px class-1 islands inside it."""
    m[18:20, 18:82] = IGN
    for x in (25, 35, 45, 55):
        m[18, x] = 1  # island of class 1 inside the band: touches ignore
    return m


def _real_specks(m):
    for x in (100, 110, 120):
        m[5, x] = 1  # isolated class-1 pixels far from any ignore pixel
    return m


def test_components_next_to_ignore_are_marked():
    comps = extract_components(_real_specks(_band_specks(_base())), IGN)[1]
    small = [c for c in comps if c.area <= 2]
    assert sum(c.touches_ignore for c in small) == 4  # the 4 band islands
    assert sum(not c.touches_ignore for c in small) == 3  # the 3 real specks
    big = max(comps, key=lambda c: c.area)
    assert big.touches_ignore  # the object itself borders the band (not a speck: too large)


def test_void_regions_are_not_holes_but_real_holes_are():
    m = _base()
    m[40:46, 40:46] = IGN  # void island inside class 1: not a hole
    m[60:63, 40:43] = 0  # real 9-px background hole
    m[70:76, 60:66] = 0
    m[71:75, 61:65] = IGN  # background ring around a void core: the region holds ignore
    (c1,) = extract_components(m, IGN)[1]
    assert c1.hole_areas == (9,) and c1.n_holes == 1
    no_ignore = m.copy()
    no_ignore[no_ignore == IGN] = 0
    (c1,) = extract_components(no_ignore, IGN)[1]
    assert sorted(c1.hole_areas) == [9, 36, 36]  # the same regions count when they are background


def _of(result, cid):
    return [i for i in result.findings if i.check_id == cid]


def _dataset(root, masks):
    for k, m in enumerate(masks):
        write_pair(root / "images", root / "masks", f"s{k}", mask=m, size=m.shape)
    return root


def test_g002_ignores_band_islands_and_keeps_real_specks(tmp_path):
    band = _dataset(tmp_path / "band", [_band_specks(_base()) for _ in range(3)])
    assert not _of(seglint.check(band, select="G002"), "G002")
    real = _dataset(tmp_path / "real", [_real_specks(_band_specks(_base())) for _ in range(3)])
    found = _of(seglint.check(real, select="G002"), "G002")
    assert len(found) == 3 and all(i.data["n_specks"] == 3 for i in found)
    assert all(i.severity.name == "WARNING" for i in found)


def _small_object():
    m = np.zeros((120, 160), np.uint8)
    m[20:60, 20:60] = 1  # 1600 px: a 9-px hole is a 0.0056 share, above the WARNING floor
    return m


def test_g003_ignores_void_holes_and_keeps_real_holes(tmp_path):
    void = _small_object()
    void[40:43, 40:43] = IGN  # 9 px, below the small-hole limit (9.6 px here)
    root = _dataset(tmp_path / "void", [void] * 3)
    assert not _of(seglint.check(root, select="G003"), "G003")
    real = _small_object()
    real[40:43, 40:43] = 0  # same region, background instead of ignore: a real hole
    root = _dataset(tmp_path / "real", [real] * 3)
    found = _of(seglint.check(root, select="G003"), "G003")
    assert len(found) == 3 and all(i.data["n_holes"] == 1 for i in found)
    assert all(i.severity.name == "WARNING" for i in found)
