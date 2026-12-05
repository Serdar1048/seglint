"""The mask panel shows the mask as it looks in the dataset: one class white on black, several
classes in their palette (or fixed per-class colours), the ignore index in light gray. The overlay
and the duplicate-pair difference panel keep their own colours."""

import base64
import io
import re
from itertools import combinations

import numpy as np
from PIL import Image

from seglint.config import Config
from seglint.models import Issue, Sample, SampleRecord, Severity
from seglint.pipeline import PipelineResult
from seglint.report.html import (
    MASK_BACKGROUND,
    MASK_FOREGROUND,
    MASK_IGNORE,
    build_pair_panels,
    build_panels,
    mask_class_color,
    mask_style,
    render_report,
)


def _write(tmp_path, name, mask, palette=None, size=(64, 64)):
    h, w = size
    img = tmp_path / f"{name}.png"
    msk = tmp_path / f"{name}_mask.png"
    Image.fromarray(np.full((h, w, 3), 100, np.uint8)).save(img)
    m = Image.fromarray(mask.astype(np.uint8), mode="L")
    if palette is not None:
        m = m.convert("P")
        m.putpalette(palette)
    m.save(msk)
    return Sample(name, None, img, msk)


def _record(sample_id, classes):
    return SampleRecord(sample_id, None, 64, 64, {c: 10 for c in classes}, {}, "")


def _colours(a):
    return {tuple(int(v) for v in c) for c in a.reshape(-1, 3)}


def _dist(a, b):
    return sum((int(x) - int(y)) ** 2 for x, y in zip(a, b, strict=True)) ** 0.5


def test_one_class_mask_is_white_on_black_and_overlay_keeps_its_colour(tmp_path):
    m = np.zeros((64, 64), np.uint8)
    m[10:40, 10:40] = 255  # ISIC-style 0/255 mask, read with --binary
    s = _write(tmp_path, "a", m)
    cfg = Config(binary=True)
    p = build_panels(s, cfg, side=64, style=mask_style(cfg))
    fg = m == 255
    assert (p.mask[fg] == MASK_FOREGROUND).all() and (p.mask[~fg] == MASK_BACKGROUND).all()
    assert _colours(p.mask) == {MASK_FOREGROUND, MASK_BACKGROUND}
    over = p.overlay[fg]
    assert not (over[:, 0] == over[:, 1]).all()  # coloured, not a white wash over the image


def test_one_class_is_detected_from_the_dataset_without_binary_flag(tmp_path):
    m = np.zeros((64, 64), np.uint8)
    m[5:20, 5:20] = 1
    s = _write(tmp_path, "a", m)
    style = mask_style(Config(), [_record("a", [0, 1]), _record("b", [0, 1])])
    assert style.binary and style.fg_class == 1
    p = build_panels(s, Config(), side=64, style=style)
    assert _colours(p.mask) == {MASK_FOREGROUND, MASK_BACKGROUND}


def test_multi_class_mask_gets_distinct_colours_and_a_separate_ignore_colour(tmp_path):
    m = np.zeros((64, 64), np.uint8)
    m[0:16, :] = 1
    m[16:32, :] = 2
    m[32:48, :] = 3
    m[48:56, :] = 255  # ignore
    s = _write(tmp_path, "a", m)
    style = mask_style(Config(), [_record("a", [0, 1, 2, 3])])
    assert not style.binary
    p = build_panels(s, Config(), side=64, style=style)
    c1, c2, c3 = (tuple(int(v) for v in p.mask[y, 5]) for y in (5, 20, 40))
    ign = tuple(int(v) for v in p.mask[50, 5])
    bg = tuple(int(v) for v in p.mask[60, 5])
    assert len({c1, c2, c3}) == 3
    assert ign == MASK_IGNORE and bg == MASK_BACKGROUND
    assert ign not in {c1, c2, c3} and MASK_FOREGROUND not in {c1, c2, c3}
    assert [k for k, _ in p.legend] == [1, 2, 3, 255]


def test_class_colours_are_fixed_and_never_look_like_background_or_ignore():
    colours = [mask_class_color(k) for k in range(1, 255)]
    assert colours == [mask_class_color(k) for k in range(1, 255)]  # deterministic
    for c in colours:
        assert _dist(c, MASK_IGNORE) > 60 and _dist(c, MASK_BACKGROUND) > 60
        assert _dist(c, MASK_FOREGROUND) > 60
    first = colours[:20]
    assert min(_dist(a, b) for a, b in combinations(first, 2)) > 40


def test_palette_png_keeps_its_own_colours_but_ignore_stays_gray(tmp_path):
    pal = [0, 0, 0, 128, 0, 0, 0, 128, 0] + [0, 0, 0] * 252 + [224, 224, 192]  # VOC-like
    m = np.zeros((64, 64), np.uint8)
    m[0:20, :] = 1
    m[20:40, :] = 2
    m[40:50, :] = 255
    s = _write(tmp_path, "a", m, palette=pal)
    style = mask_style(Config(), [_record("a", [0, 1, 2])])
    p = build_panels(s, Config(), side=64, style=style)
    assert tuple(int(v) for v in p.mask[5, 5]) == (128, 0, 0)
    assert tuple(int(v) for v in p.mask[25, 5]) == (0, 128, 0)
    assert tuple(int(v) for v in p.mask[45, 5]) == MASK_IGNORE
    assert tuple(int(v) for v in p.mask[60, 5]) == MASK_BACKGROUND


def test_pair_difference_panel_keeps_its_red_blue_gray_colours(tmp_path):
    a = np.zeros((64, 64), np.uint8)
    a[0:32, :] = 1
    b = np.zeros((64, 64), np.uint8)
    b[16:48, :] = 1
    sa, sb = _write(tmp_path, "a", a), _write(tmp_path, "b", b)
    cfg = Config(binary=False)
    pp = build_pair_panels(sa, sb, 0, cfg, side=64, style=mask_style(cfg, [_record("a", [0, 1])]))
    assert tuple(int(v) for v in pp.diff[5, 5]) == (220, 40, 40)  # only A
    assert tuple(int(v) for v in pp.diff[40, 5]) == (40, 80, 220)  # only B
    assert tuple(int(v) for v in pp.diff[20, 5]) == (150, 150, 150)  # both
    assert _colours(pp.mask_a) == {MASK_FOREGROUND, MASK_BACKGROUND}


def _report_masks(html):
    return [
        Image.open(io.BytesIO(base64.b64decode(u)))
        for u in re.findall(r'<img src="data:image/png;base64,([^"]+)" alt="mask', html)
    ]


def test_report_captions_say_what_the_mask_shows(tmp_path):
    m = np.zeros((64, 64), np.uint8)
    m[10:40, 10:40] = 1
    s = _write(tmp_path, "a", m)
    res = PipelineResult(
        [s], [_record("a", [0, 1])], [Issue("G001", Severity.WARNING, "a", None, "x", 0.5)]
    )
    html, _ = render_report(res, Config(), "ds")
    assert "mask (white = class 1)" in html
    masks = _report_masks(html)
    assert masks and _colours(np.asarray(masks[0].convert("RGB"))) == {
        MASK_FOREGROUND, MASK_BACKGROUND,
    }  # fmt: skip

    m3 = np.zeros((64, 64), np.uint8)
    m3[0:20, :], m3[20:30, :], m3[40:50, :] = 2, 5, 255
    s3 = _write(tmp_path, "b", m3)
    cfg = Config(classes={1: "road", 2: "car", 5: "tree", 9: "sky"})
    res3 = PipelineResult([s3], [], [Issue("G001", Severity.WARNING, "b", None, "x", 0.5)])
    html3, _ = render_report(res3, cfg, "ds")
    keys = re.findall(r'<span class="mkey">.*?</span>([^<]+)</span>', html3)
    assert keys == ["car (2)", "tree (5)", "ignore (255)"]  # only the classes in this mask


def test_mask_panels_stay_small(tmp_path):
    m = np.zeros((512, 512), np.uint8)
    yy, xx = np.mgrid[:512, :512]
    m[(yy - 256) ** 2 + (xx - 230) ** 2 < 150**2] = 1
    s = _write(tmp_path, "a", m, size=(512, 512))
    res = PipelineResult(
        [s], [_record("a", [0, 1])], [Issue("G001", Severity.WARNING, "a", None, "x", 0.5)]
    )
    html, _ = render_report(res, Config(), "ds")
    blobs = re.findall(r'<img src="data:image/png;base64,([^"]+)" alt="mask', html)
    assert blobs and max(len(b) for b in blobs) < 4000  # a 256 px two-colour PNG, base64


def test_empty_multi_class_mask_says_background_only(tmp_path):
    s = _write(tmp_path, "e", np.zeros((64, 64), np.uint8))
    res = PipelineResult(
        [s],
        [_record("x", [0, 1, 2])],
        [Issue("T001", Severity.ERROR, "e", None, "empty", 1.0)],
    )
    html, _ = render_report(res, Config(), "ds")
    assert "<figcaption>mask (background only)</figcaption>" in html
