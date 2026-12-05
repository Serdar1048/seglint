"""Self-contained HTML report (one file, no external resources) and PNG example export.

Every suspicious example gets three panels: image | mask | semi-transparent overlay.
The mask panel shows the mask as it looks in the dataset (MaskStyle): a one-class mask in
white on black, a multi-class mask in its own palette (palette PNG or --palette) or in fixed
per-class colours, the ignore index in light gray. The overlay keeps its bright class colours.
Thumbnails are base64-embedded (JPEG for image/overlay, PNG for the mask).
"""

from __future__ import annotations

import base64
import colorsys
import datetime as _dt
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image

from seglint import __version__
from seglint.checks.base import profile_check_ids
from seglint.checks.catalog import CHECK_INFO, KIND_LABELS, check_name
from seglint.checks.relative import _fmt as fmt_measure
from seglint.config import SENSITIVITY_K, Config, effective_values
from seglint.hashing import apply_dihedral
from seglint.loaders.coco import rasterize
from seglint.loaders.png_masks import load_mask
from seglint.models import Issue, Sample, SampleRecord, Severity
from seglint.pipeline import PipelineResult
from seglint.profile import profile_lines
from seglint.relative import MEASURES
from seglint.report.text import MEASURE_MEANING, TEXT, source_label
from seglint.review import NOTE_KINDS, absolute_counts, is_absolute, suspicion_scores

THUMB = 256  # long side, pixels
JPEG_QUALITY = 80
OVERLAY_ALPHA = 0.45
DEFAULT_MAX_BYTES = 20 * 1024 * 1024  # embedded-image budget; examples beyond it are omitted
_TEMPLATES = Path(__file__).parent / "templates"
_BASE_COLORS = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0),
    (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128),
]  # fmt: skip


# --- panels --------------------------------------------------------------------------------


Legend = tuple[tuple[int, tuple[int, int, int]], ...]  # (class id, RGB) shown in a mask


@dataclass
class Panels:
    """Three equally sized RGB uint8 arrays; None when the source file is missing/unreadable."""

    image: np.ndarray | None
    mask: np.ndarray | None
    overlay: np.ndarray | None
    size: tuple[int, int]  # (width, height) of each panel
    legend: Legend = ()  # class ids in the mask (background excluded) and their mask colour


def _lut(cfg: Config) -> np.ndarray:
    """Bright class colours of the overlay."""
    lut = np.zeros((256, 3), np.uint8)
    for k in range(1, 256):
        lut[k] = _BASE_COLORS[(k - 1) % len(_BASE_COLORS)]
    for color, cls in cfg.palette.items():
        lut[cls % 256] = color
    lut[cfg.ignore_index % 256] = (128, 128, 128)
    return lut


# Mask panel colours. Class colours are saturated, so none of them looks like the black
# background, the white one-class foreground or the light-gray ignore index.
MASK_BACKGROUND = (0, 0, 0)
MASK_FOREGROUND = (255, 255, 255)  # one-class masks
MASK_IGNORE = (190, 190, 190)
_MASK_COLORS = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (0, 128, 128),
    (170, 110, 40), (128, 0, 0), (128, 128, 0), (0, 0, 128),
]  # fmt: skip


def mask_class_color(cls: int) -> tuple[int, int, int]:
    """Fixed colour of a class id in the mask panel: a short list of distinct colours, then
    saturated hues spaced by the golden angle (same id -> same colour in every report)."""
    if 1 <= cls <= len(_MASK_COLORS):
        return _MASK_COLORS[cls - 1]
    h = (cls * 0.6180339887) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.9, 0.9)
    return round(r * 255), round(g * 255), round(b * 255)


@dataclass(frozen=True)
class MaskStyle:
    """How the mask panel is coloured for a whole report."""

    binary: bool  # one foreground class: white on black
    fg_class: int | None  # the one foreground class (binary only; None if unknown)
    lut: np.ndarray  # class id -> RGB for the mask panel
    file_palette: bool  # multi-class without --palette: use a palette PNG's own colours


def _foreground_classes(cfg: Config, records: Sequence[SampleRecord]) -> set[int]:
    special = {cfg.ignore_index, cfg.background_index}
    if cfg.classes:
        return {c for c in cfg.classes if c not in special}
    return {c for r in records for c in r.class_pixel_counts if c not in special}


def mask_style(cfg: Config, records: Sequence[SampleRecord] = ()) -> MaskStyle:
    """One-class (binary) when --binary is set, or when the declared classes / the classes found
    in the dataset have a single foreground class; otherwise multi-class."""
    fg = _foreground_classes(cfg, records)
    binary = cfg.binary or len(fg) <= 1
    lut = np.zeros((256, 3), np.uint8)
    for k in range(1, 256):
        lut[k] = MASK_FOREGROUND if binary else mask_class_color(k)
    if not binary:
        for color, cls in cfg.palette.items():
            lut[cls % 256] = color
    lut[cfg.ignore_index % 256] = MASK_IGNORE
    if cfg.background_index >= 0:
        lut[cfg.background_index % 256] = MASK_BACKGROUND
    fg_class = (1 if cfg.binary else next(iter(fg), None)) if binary and len(fg) <= 1 else None
    return MaskStyle(binary, fg_class, lut, file_palette=not binary and not cfg.palette)


def _sample_mask_lut(style: MaskStyle, s: Sample, cfg: Config) -> np.ndarray:
    """The style's LUT, with the class colours of the sample's palette PNG when it has one
    (for example a VOC mask). Background and ignore keep their fixed colours."""
    if not style.file_palette or s.mask_path is None:
        return style.lut
    try:
        with Image.open(s.mask_path) as im:
            pal = im.getpalette() if im.mode == "P" else None
    except Exception:
        return style.lut
    if not pal:
        return style.lut
    colors = np.asarray(pal[: 256 * 3], np.uint8).reshape(-1, 3)
    lut = style.lut.copy()
    keep = {cfg.ignore_index % 256}
    if cfg.background_index >= 0:
        keep.add(cfg.background_index % 256)
    for k in range(len(colors)):
        if k not in keep:
            lut[k] = colors[k]
    return lut


def _thumb_size(w: int, h: int, side: int = THUMB) -> tuple[int, int]:
    f = side / max(w, h)
    return max(1, round(w * f)), max(1, round(h * f))


def _read_image(path: Path, side: int) -> np.ndarray:
    with Image.open(path) as im:
        if im.format == "JPEG":
            im.draft("RGB", (side * 2, side * 2))  # decode at reduced scale (still >= 2x side)
        return np.asarray(im.convert("RGB"))


def _read_mask(s: Sample, cfg: Config) -> np.ndarray | None:
    try:
        if s.mask_path is not None:
            return load_mask(s.mask_path, cfg.binary, cfg.palette or None, cfg.ignore_index)
        if s.ann_ref is not None:
            return rasterize(s.ann_ref, cfg.ignore_index)
    except Exception:  # unreadable files are reported by S004, the report just shows no panel
        return None
    return None


def _load(s: Sample, cfg: Config, side: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    img = None
    if s.image_path is not None:
        try:
            img = _read_image(s.image_path, side)
        except Exception:
            img = None
    return img, _read_mask(s, cfg)


def _render(
    img: np.ndarray | None,
    mask: np.ndarray | None,
    size: tuple[int, int],
    cfg: Config,
    lut: np.ndarray,
    mask_lut: np.ndarray | None = None,
) -> tuple[Panels, np.ndarray | None]:
    """Panels of one (image, mask) at `size`; also the thumbnail class ids (None: no/RGB mask).
    `lut` colours the overlay, `mask_lut` the mask panel (default: `lut`)."""
    mask_lut = lut if mask_lut is None else mask_lut
    tw, th = size
    img_t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA) if img is not None else None
    mask_rgb = over_rgb = fg = m8 = None
    legend: Legend = ()
    if mask is not None:
        if mask.ndim == 3:  # multichannel mask without palette: show it as is
            rgb = np.ascontiguousarray(mask[..., :3]).astype(np.uint8)
            if rgb.shape[2] < 3:
                rgb = np.repeat(rgb[..., :1], 3, axis=2)
            mask_rgb = over_rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_NEAREST)
            fg = mask_rgb.any(axis=2)
        else:
            full8 = (mask.astype(np.int64) % 256).astype(np.uint8)
            m8 = cv2.resize(full8, (tw, th), interpolation=cv2.INTER_NEAREST)
            mask_rgb = mask_lut[m8]
            over_rgb = lut[m8]
            fg = m8 != (cfg.background_index % 256) if cfg.background_index >= 0 else m8 >= 0
            bg = cfg.background_index % 256 if cfg.background_index >= 0 else -1
            present = np.flatnonzero(np.bincount(full8.ravel(), minlength=256))
            legend = tuple(
                (int(k), tuple(int(c) for c in mask_lut[k])) for k in present if int(k) != bg
            )
    overlay = None
    if img_t is not None and over_rgb is not None:
        blend = img_t * (1 - OVERLAY_ALPHA) + over_rgb * OVERLAY_ALPHA
        overlay = np.where(fg[..., None], blend, img_t).astype(np.uint8)
    return Panels(img_t, mask_rgb, overlay, (tw, th), legend), m8


def _size_of(img: np.ndarray | None, mask: np.ndarray | None, side: int) -> tuple[int, int] | None:
    ref = img if img is not None else mask
    return None if ref is None else _thumb_size(ref.shape[1], ref.shape[0], side)


def build_panels(
    s: Sample,
    cfg: Config,
    side: int = THUMB,
    lut: np.ndarray | None = None,
    style: MaskStyle | None = None,
) -> Panels:
    """Render the image / mask / overlay panels of one sample."""
    lut = _lut(cfg) if lut is None else lut
    style = mask_style(cfg) if style is None else style
    img, mask = _load(s, cfg, side)
    size = _size_of(img, mask, side)
    if size is None:
        return Panels(None, None, None, (side, side))
    return _render(img, mask, size, cfg, lut, _sample_mask_lut(style, s, cfg))[0]


@dataclass
class PairPanels:
    """image A | image B | mask A | mask B | mask difference (B aligned to A)."""

    image_a: np.ndarray | None
    image_b: np.ndarray | None
    mask_a: np.ndarray | None
    mask_b: np.ndarray | None
    diff: np.ndarray | None
    size: tuple[int, int]
    legend_a: Legend = ()
    legend_b: Legend = ()


def build_pair_panels(
    a: Sample,
    b: Sample,
    transform: int,
    cfg: Config,
    side: int = THUMB,
    lut: np.ndarray | None = None,
    style: MaskStyle | None = None,
) -> PairPanels:
    """Five panels of a duplicate pair. Image and mask of B are aligned with A by `transform`
    (the dihedral id stored by L002-L004). Difference: red = only A, blue = only B, gray = both
    agree on a foreground class, black = both background."""
    lut = _lut(cfg) if lut is None else lut
    style = mask_style(cfg) if style is None else style
    img_a, m_a = _load(a, cfg, side)
    img_b, m_b = _load(b, cfg, side)
    if img_b is not None:
        img_b = np.ascontiguousarray(apply_dihedral(img_b, transform))
    if m_b is not None:
        m_b = np.ascontiguousarray(apply_dihedral(m_b, transform))
    size = _size_of(img_a, m_a, side) or _size_of(img_b, m_b, side)
    if size is None:
        return PairPanels(None, None, None, None, None, (side, side))
    pa, ma8 = _render(img_a, m_a, size, cfg, lut, _sample_mask_lut(style, a, cfg))
    pb, mb8 = _render(img_b, m_b, size, cfg, lut, _sample_mask_lut(style, b, cfg))
    diff = None
    if ma8 is not None and mb8 is not None:
        bg = cfg.background_index % 256 if cfg.background_index >= 0 else -1
        fa, fb = ma8 != bg, mb8 != bg
        diff = np.zeros((*ma8.shape, 3), np.uint8)
        diff[fa & fb & (ma8 == mb8)] = (150, 150, 150)
        diff[fa & ~(fb & (ma8 == mb8))] = (220, 40, 40)
        diff[fb & ~(fa & (ma8 == mb8))] = (40, 80, 220)
        diff[fa & fb & (ma8 != mb8)] = (200, 40, 200)  # both foreground but different classes
    return PairPanels(pa.image, pb.image, pa.mask, pb.mask, diff, size, pa.legend, pb.legend)


def compose_arrays(arrays: Sequence[np.ndarray | None], size: tuple[int, int], gap: int = 4):
    """Panels side by side in one RGB array (missing panels become gray)."""
    w, h = size
    blank = np.full((h, w, 3), 200, np.uint8)
    parts: list[np.ndarray] = []
    for k, a in enumerate(arrays):
        if k:
            parts.append(np.full((h, gap, 3), 255, np.uint8))
        parts.append(blank if a is None else a)
    return np.hstack(parts)


def compose(p: Panels | PairPanels, gap: int = 4) -> np.ndarray:
    """The panels of a sample (3) or a pair (5) side by side."""
    if isinstance(p, PairPanels):
        arrays = (p.image_a, p.image_b, p.mask_a, p.mask_b, p.diff)
    else:
        arrays = (p.image, p.mask, p.overlay)
    return compose_arrays(arrays, p.size, gap)


def is_pair(i: Issue) -> bool:
    return "sample_b" in i.data and "transform_id" in i.data


def dataset_label(path: str | Path | None, images: Path | None, full: bool = False) -> str:
    """Header text for the dataset: its last folder name, or the full path when `full`."""
    if path is not None:
        p = Path(path)
    elif images is not None:
        p = images.parent
    else:
        return "dataset"
    if full:
        return str(p)
    return p.resolve().name or str(p)


def _b64(im: np.ndarray, fmt: str) -> str:
    buf = io.BytesIO()
    pil = Image.fromarray(im)
    if fmt == "JPEG":
        pil.save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True)
    else:
        pil.save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _uri(a: np.ndarray | None, fmt: str) -> tuple[str | None, int]:
    if a is None:
        return None, 0
    data = _b64(a, fmt)
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64,{data}", len(data)


# --- selection -----------------------------------------------------------------------------


def select_examples(issues: Sequence[Issue], max_examples: int) -> dict[str, list[Issue]]:
    """Per check id: the `max_examples` highest-scoring issues (ties: sample id)."""
    by_check: dict[str, list[Issue]] = defaultdict(list)
    for i in issues:
        by_check[i.check_id].append(i)
    return {
        cid: sorted(v, key=lambda i: (-i.score, i.sample_id))[: max(0, max_examples)]
        for cid, v in sorted(by_check.items())
    }


TIER_LABELS = {"near_identical": "near-identical", "similar": "similar", "exact": "byte-identical"}


def tier_label(i: Issue) -> str:
    return TIER_LABELS.get(str(i.data.get("tier", "")), "")


@dataclass
class PairGroup:
    """All findings (L002/L003/L004) about one unordered pair of samples: one card."""

    a: str
    b: str
    issues: list[Issue]

    @property
    def primary(self) -> Issue:
        return max(self.issues, key=lambda i: (int(i.severity), i.score))

    @property
    def max_score(self) -> float:
        return max(i.score for i in self.issues)

    @property
    def severity(self) -> Severity:
        return max(i.severity for i in self.issues)

    @property
    def checks(self) -> list[str]:
        return sorted({i.check_id for i in self.issues})

    @property
    def transform_id(self) -> int:
        return int(self.issues[0].data["transform_id"])

    @property
    def data(self) -> dict:
        return self.issues[0].data

    @property
    def iou_issue(self) -> Issue | None:
        return next((i for i in self.issues if "iou" in i.data), None)

    @property
    def badges(self) -> str:
        """Filter tokens `CHECK:SEVERITY`, one per related finding."""
        return " ".join(f"{i.check_id}:{i.severity.name}" for i in self.issues)


def pair_key(i: Issue) -> tuple[str, str]:
    return str(i.data.get("sample_a", i.sample_id)), str(i.data["sample_b"])


def select_cards(
    issues: Sequence[Issue], max_examples: int
) -> tuple[dict[str, list[Issue]], list[PairGroup]]:
    """Sample findings per check (top `max_examples` by score) and pair findings merged into one
    group per unordered pair. A pair is shown when it is in the top `max_examples` of any of its
    checks; the group then carries every pair finding of that pair (all its badges)."""
    sample_issues = [i for i in issues if not is_pair(i)]
    pair_issues = [i for i in issues if is_pair(i)]
    chosen = {
        pair_key(i) for items in select_examples(pair_issues, max_examples).values() for i in items
    }
    groups: dict[tuple[str, str], list[Issue]] = defaultdict(list)
    for i in sorted(pair_issues, key=lambda i: i.check_id):
        if pair_key(i) in chosen:
            groups[pair_key(i)].append(i)
    out = [PairGroup(a, b, v) for (a, b), v in groups.items()]
    out.sort(key=lambda g: (-int(g.severity), -g.max_score, g.a, g.b))
    return select_examples(sample_issues, max_examples), out


@dataclass
class ReviewRow:
    sample_id: str
    split: str | None
    checks: list[str]
    severity: Severity
    max_score: float
    messages: list[str]


def build_review_list(issues: Sequence[Issue], review_checks: Collection[str]) -> list[ReviewRow]:
    """One row per unique sample flagged by any of `review_checks`.

    Order: highest severity first, then highest score, then sample id.
    """
    wanted = {c.strip().upper() for c in review_checks if c.strip()}
    rows: dict[str, list[Issue]] = defaultdict(list)
    for i in issues:
        if i.check_id.upper() in wanted:
            rows[i.sample_id].append(i)
    out = [
        ReviewRow(
            sid,
            v[0].split,
            sorted({i.check_id for i in v}),
            max(i.severity for i in v),
            max(i.score for i in v),
            [f"{i.check_id}: {i.message}" for i in sorted(v, key=lambda i: -i.score)],
        )
        for sid, v in rows.items()
    ]
    out.sort(key=lambda r: (-int(r.severity), -r.max_score, r.sample_id))
    return out


def _pct(x: float) -> str:
    """Share as a percentage with 3 significant digits (0.0001 -> 0.01%, 0.994 -> 99.4%)."""
    return f"{x * 100:.3g}%"


def _label(measure: str) -> str:
    return (
        MEASURES[measure].label
        if measure in MEASURES
        else ("boundary roughness" if measure == "roughness" else measure)
    )


def _range_text(measure: str, lo: float, hi: float) -> str:
    return f"{fmt_measure(measure, lo)}\u2013{fmt_measure(measure, hi)}"


def why_from_entry(e: dict, ratio: float | None = None) -> str:
    """One sentence for a relative measure entry (value, median, normal_range, k, class)."""
    m = e["measure"]
    head = f"class {e['class']} " if e.get("class") is not None else ""
    where = {"class": "this class", "global": "all classes", "global_fallback": "all classes"}.get(
        e.get("stats_source", ""), ""
    )
    txt = (
        f"{head}{_label(m)} {fmt_measure(m, e['value'])}; "
        f"dataset median {fmt_measure(m, e['median'])}"
    )
    if "normal_range" in e:
        lo, hi = e["normal_range"]
        txt += f", normal range {_range_text(m, lo, hi)}"
    if where:
        txt += f" (of {where})"
    if ratio is not None:
        txt += f"; {ratio:.2f}x the distance that counts as extreme (k = {e['k']:g})"
    return txt


def finding_ratio(i: Issue) -> float | None:
    """|z| / k of a relative finding (1.0 = exactly at the threshold), None for absolute ones."""
    d = i.data
    k = d.get("k")
    if not k:
        return None
    if "z" in d and "normal_range" in d:
        return abs(float(d["z"])) / float(k)
    if "robust_z" in d:
        return abs(float(d["robust_z"])) / float(k)
    return None


def why_sentence(i: Issue) -> str | None:
    """Why a finding was raised, built from its data (None when there is nothing to add)."""
    d, cid = i.data, i.check_id
    if "median" in d and "value" in d and "measure" in d and "k" in d:
        entry = {**d, "class": d.get("class", d.get("cls"))}
        return why_from_entry(entry) + " \u2013 extreme relative to this dataset"
    if cid == "T006" and "foreground_frac" in d:
        return (
            f"covers {_pct(d['foreground_frac'])} of the image (threshold {_pct(d['threshold'])}, "
            f"WARNING from {_pct(d['warn_threshold'])})"
        )
    if cid == "T005" and "foreground_frac" in d:
        return (
            f"covers {_pct(d['foreground_frac'])} of the image (threshold {_pct(d['threshold'])}, "
            f"WARNING below {_pct(d['warn_threshold'])})"
        )
    if cid == "G003" and "hole_area_frac" in d:
        return (
            f"small holes cover {_pct(d['hole_area_frac'])} of class {d.get('cls')} "
            f"({d.get('n_holes')} holes; WARNING from {_pct(d['warn_threshold'])})"
        )
    if cid == "G002" and "n_specks" in d:
        return (
            f"{d['n_specks']} tiny components in class {d.get('cls')} "
            f"(WARNING from {d['warn_threshold']:g}, size limit {d['limit']:.0f} px)"
        )
    if cid == "G001" and "n_components" in d:
        return f"{d['n_components']} components in class {d.get('cls')} (limit {d['limit']})"
    return None


def normal_view(dn: dict | None) -> dict | None:
    """Rows for the "What is normal in this dataset" panel."""
    if not dn:
        return None
    rows = []
    for name, m in dn.get("measures", {}).items():
        classes = m["classes"]
        keys = [c for c in classes if c != "all"] or list(classes)
        for c in keys:
            st = classes[c]
            lo, hi = st["normal_range"]
            rows.append(
                {
                    "label": m["label"],
                    "meaning": MEASURE_MEANING.get(name, ""),
                    "class": c,
                    "n": st["n"],
                    "median": fmt_measure(name, st["median"]),
                    "range": _range_text(name, lo, hi),
                    "source": {"class": "class", "global": "all classes"}.get(
                        st["source"], "all classes"
                    ),
                }
            )
    k = dn.get("k")
    preset = {2.5: "strict", 3.5: "balanced", 5.0: "relaxed"}.get(k)
    ref = dn.get("reference")
    return {
        "k": k,
        "k_source": dn.get("k_source", "default"),
        "preset": dn.get("sensitivity") or preset,
        "budget": dn.get("budget"),
        "n_valid": dn.get("n_valid_samples"),
        "frozen": ref["n_samples"] if ref else None,
        "skipped": dn.get("relative_skipped"),
        "rows": rows,
        "profile": profile_lines(dn["profile"]) if dn.get("profile") else [],
    }


def safe_name(text: str, limit: int = 80) -> str:
    """File-name-safe version of a sample id (path separators and reserved characters removed)."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._") or "sample"
    return s[:limit]


def export_examples(
    result: PipelineResult, cfg: Config, out_dir: Path, max_examples: int = 50
) -> list[Path]:
    """Write one PNG per selected sample finding (`<check>__<sample>.png`) and one per pair.

    Sample findings get image | mask | overlay. A pair (L002-L004 findings merged) gets image A |
    image B | mask A | mask B | mask difference, named `<checks>__<A>__<B>.png`
    (e.g. `L002-L004__a__b.png`).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = {s.id: s for s in result.samples}
    lut = _lut(cfg)
    style = mask_style(cfg, result.records)
    written: list[Path] = []
    used: set[str] = set()
    cache: dict[str, np.ndarray] = {}

    def save(name: str, key: object, img: np.ndarray) -> None:
        if name.lower() in used:  # different ids can collapse to one name
            name += "_" + hashlib.sha1(repr(key).encode()).hexdigest()[:6]
        used.add(name.lower())
        path = out_dir / f"{name}.png"
        Image.fromarray(img).save(path, optimize=True)
        written.append(path)

    per_check, groups = select_cards(result.issues, max_examples)
    for cid, items in per_check.items():
        for i in items:
            s = samples.get(i.sample_id)
            if s is None:
                continue
            if i.sample_id not in cache:
                cache = {i.sample_id: compose(build_panels(s, cfg, lut=lut, style=style))}
            save(
                f"{safe_name(cid, 16)}__{safe_name(i.sample_id)}",
                (cid, i.sample_id),
                cache[i.sample_id],
            )
    for g in groups:
        sa, sb = samples.get(g.a), samples.get(g.b)
        if sa is None or sb is None:
            continue
        img = compose(build_pair_panels(sa, sb, g.transform_id, cfg, lut=lut, style=style))
        names = "-".join(safe_name(c, 16) for c in g.checks)
        save(f"{names}__{safe_name(g.a)}__{safe_name(g.b)}", (g.checks, g.a, g.b), img)
    return written


# --- overview views (presentation only: counts are taken from the findings as they are) -----

HYGIENE_IDS = {"L001", "L002", "L003"}  # duplicates: dataset hygiene, shown in their own section
SEVERITY_ICON = {"ERROR": "✖", "WARNING": "▲", "INFO": "●", "CLEAN": "✔"}


def issue_class(i: Issue) -> str | None:
    c = i.data.get("cls", i.data.get("class"))
    return None if c is None else str(c)


def issue_sample_ids(i: Issue) -> list[str]:
    """The sample(s) a finding is about: one, or both samples of a duplicate pair."""
    return [i.sample_id, str(i.data["sample_b"])] if is_pair(i) else [i.sample_id]


def _pct_of(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "0%"


def overview_view(result: PipelineResult) -> dict:
    """Samples by their most severe finding. Findings about a split or the whole dataset (T002,
    T004, R000: ids that are not scanned samples) are counted apart."""
    ids = {s.id for s in result.samples}
    worst: dict[str, int] = {}
    dataset_level = 0
    for i in result.issues:
        hit = [s for s in issue_sample_ids(i) if s in ids]
        if not hit:
            dataset_level += 1
        for s in hit:
            worst[s] = max(worst.get(s, -1), int(i.severity))
    n = len(ids)
    n_err = sum(1 for v in worst.values() if v == Severity.ERROR)
    n_warn = sum(1 for v in worst.values() if v == Severity.WARNING)
    n_info = sum(1 for v in worst.values() if v == Severity.INFO)
    flagged = len(worst)
    segments = [
        {"key": "ERROR", "label": TEXT["overview_error"], "n": n_err,
         "icon": SEVERITY_ICON["ERROR"]},
        {"key": "WARNING", "label": TEXT["overview_warning"], "n": n_warn,
         "icon": SEVERITY_ICON["WARNING"]},
        {"key": "INFO", "label": TEXT["overview_info"], "n": n_info, "icon": SEVERITY_ICON["INFO"]},
        {"key": "CLEAN", "label": TEXT["overview_clean"], "n": n - flagged,
         "icon": SEVERITY_ICON["CLEAN"]},
    ]  # fmt: skip
    for s in segments:
        s["pct"] = _pct_of(s["n"], n)
        s["width"] = f"{100 * s['n'] / n:.3f}" if n else "0"
    return {
        "n": n,
        "flagged": flagged,
        "pct": _pct_of(flagged, n),
        "clean": n - flagged,
        "segments": segments,
        "dataset_level": dataset_level,
    }


def _samples_of(issues: Sequence[Issue], ids: set[str]) -> set[str]:
    return {s for i in issues for s in issue_sample_ids(i) if s in ids}


def _pairs_of(issues: Sequence[Issue]) -> set[tuple[str, str]]:
    return {pair_key(i) for i in issues if is_pair(i)}


def _dup_summary(pairs: Sequence[Issue], files: Sequence[Issue]) -> tuple[int, str, str]:
    """(count, tier text, highest severity) of duplicate findings: pairs counted once per pair
    and split by tier (near-identical / similar), identical files counted per file. The
    severity shown is the one the findings carry (L002: near-identical WARNING, similar INFO;
    L003: ERROR / WARNING), never a fixed one."""
    by_tier: dict[str, set[tuple[str, str]]] = defaultdict(set)
    sev_of: dict[str, int] = defaultdict(int)
    for i in pairs:
        tier = "near_identical" if i.data.get("tier") in ("near_identical", "exact") else "similar"
        by_tier[tier].add(pair_key(i))
        sev_of[tier] = max(sev_of[tier], int(i.severity))
    file_ids = {i.sample_id for i in files}
    parts = []
    for tier, key in (("near_identical", "tier_near_identical"), ("similar", "tier_similar")):
        if by_tier[tier]:
            sev = Severity(sev_of[tier]).name
            parts.append(TEXT[key].format(n=len(by_tier[tier]), sev=sev))
    if file_ids:
        sev = Severity(max(int(i.severity) for i in files)).name
        parts.append(TEXT["tier_identical_files"].format(n=len(file_ids), sev=sev))
    worst = max((int(i.severity) for i in (*pairs, *files)), default=int(Severity.INFO))
    n = sum(len(v) for v in by_tier.values()) + len(file_ids)
    return n, ", ".join(parts), Severity(worst).name


def _id_ranges(ids: Sequence[str]) -> str:
    """Check ids with runs of consecutive numbers joined: S001, S002, S003, T001 -> S001–S003,
    T001."""
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            out.append(run[0] if len(run) < 3 else f"{run[0]}\u2013{run[-1]}")
            if len(run) == 2:
                out.append(run[1])
        run.clear()

    for cid in ids:
        if run and (
            cid[0] != run[-1][0]
            or not (cid[1:].isdigit() and run[-1][1:].isdigit())
            or int(cid[1:]) != int(run[-1][1:]) + 1
        ):
            flush()
        run.append(cid)
    flush()
    return ", ".join(out)


def start_view(
    result: PipelineResult, budget: dict | None, checks_run: Collection[str] = ()
) -> dict:
    """The "Where to start" box: at most three plain sentences, most urgent first, and
    the two groups (definite defects / to review), using the budget classes of review.py."""
    ids = {s.id for s in result.samples}
    profile = profile_check_ids()
    issues = result.issues
    leak_n, leak_tiers, leak_level = _dup_summary(
        [i for i in issues if i.check_id == "L003"],
        [i for i in issues if i.check_id == "L001" and i.severity == Severity.ERROR],
    )
    hyg_n, hyg_tiers, hyg_level = _dup_summary(
        [i for i in issues if i.check_id == "L002"],
        [i for i in issues if i.check_id == "L001" and i.severity != Severity.ERROR],
    )
    definite = [i for i in issues if is_absolute(i)]
    uncertain = [
        i
        for i in issues
        if not is_absolute(i)
        and i.check_id not in HYGIENE_IDS
        and i.check_id not in profile
        and i.check_id != "R000"
    ]
    kinds = absolute_counts(issues)
    items: list[dict] = []
    def_link = unc_link = None
    if leak_n:
        txt = TEXT["start_leak"].format(n=leak_n, tiers=leak_tiers)
        items.append({"level": leak_level, "text": txt, "link": "pairs"})
    if definite:
        k_txt = ", ".join(f"{a['samples']} {a['label']} ({a['check']})" for a in kinds)
        n = len(_samples_of(definite, ids))
        worst = "ERROR" if any(i.severity == Severity.ERROR for i in definite) else "WARNING"
        def_link = (
            "absolute-list" if budget and budget.get("absolute_rows") else f"tab={worst.lower()}"
        )
        items.append(
            {
                "level": worst,
                "text": TEXT["start_definite"].format(n=n, kinds=k_txt),
                "link": def_link,
            }
        )
    n_unc = len(_samples_of(uncertain, ids))
    if n_unc:
        if budget and budget.get("budget"):
            txt = TEXT["start_uncertain_budget"].format(n=n_unc, budget=budget["budget"])
            link = "budget"
        else:
            top = Severity(max(int(i.severity) for i in uncertain)).name.lower()
            txt, link = TEXT["start_uncertain"].format(n=n_unc), f"tab={top}"
        unc_link = link
        items.append({"level": "WARNING", "text": txt, "link": link})
    if hyg_n:
        txt = TEXT["start_hygiene"].format(n=hyg_n, tiers=hyg_tiers)
        items.append({"level": hyg_level, "text": txt, "link": "pairs"})
    if not issues:
        items.append({"level": "CLEAN", "text": TEXT["start_clean"], "link": None})
    by_check: dict[str, set[str]] = defaultdict(set)
    for i in uncertain:
        by_check[i.check_id].update(s for s in issue_sample_ids(i) if s in ids)
    unc_groups = [
        {"check": c, "name": check_name(c), "samples": len(v)}
        for c, v in sorted(by_check.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        if v
    ]
    def_groups = [{**a, "name": check_name(a["check"])} for a in kinds]
    # definite-kind checks that ran and reported nothing at all (generated, not a fixed list)
    order = {cid: n for n, cid in enumerate(CHECK_INFO)}
    reported = {i.check_id for i in issues}
    clean_definite = sorted(
        (c for c in checks_run
         if c in CHECK_INFO and CHECK_INFO[c].kind in ("definite", "definite_warning")
         and c not in reported),
        key=lambda c: (order[c], c),
    )  # fmt: skip
    if clean_definite:
        definite_clean = TEXT["group_definite_clean"].format(ids=_id_ranges(clean_definite))
    else:
        definite_clean = TEXT["group_definite_clean_none"]
    return {
        "definite_clean": definite_clean,
        "items": items[:3],
        "definite_link": def_link,
        "uncertain_link": unc_link,
        "definite": def_groups,
        "n_definite": len(_samples_of(definite, ids)),
        "uncertain": unc_groups,
        "n_uncertain": n_unc,
    }


SEVERITIES = ("ERROR", "WARNING", "INFO")


def severity_counts(issues: Sequence[Issue]) -> dict[str, int]:
    """Findings per severity: the one source of the tab numbers and the overview counters."""
    c = Counter(i.severity.name for i in issues)
    return {s: c.get(s, 0) for s in SEVERITIES}


def severity_panels(
    result: PipelineResult,
    sections: Sequence[dict],
    pair_checks: Collection[str],
    shown_by_check: Counter[str],
    checks_run: Collection[str],
) -> list[dict]:
    """One panel per severity: the findings of that severity grouped by check (catalog order),
    each group with its example cards (the cards already selected per check; no new images).
    The first group of a check carries the `check-<id>` anchor."""
    order = {cid: n for n, cid in enumerate(CHECK_INFO)}
    by_sc = Counter((i.severity.name, i.check_id) for i in result.issues)
    total = Counter(i.check_id for i in result.issues)
    cards: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for sec in sections:
        for c in sec["cards"]:
            cards[(c["issue"].severity.name, sec["id"])].append(c)
    ran = sorted(set(checks_run), key=lambda c: (order.get(c, 999), c))
    seen: set[str] = set()
    panels = []
    for sev in SEVERITIES:
        groups = []
        for cid in sorted({c for s, c in by_sc if s == sev}, key=lambda c: (order.get(c, 999), c)):
            info = CHECK_INFO.get(cid)
            groups.append(
                {
                    "id": cid,
                    "name": check_name(cid),
                    "means": info.means if info else "",
                    "n": by_sc[(sev, cid)],
                    "cards": cards[(sev, cid)],
                    "anchor": f"check-{cid}" if cid not in seen else f"check-{cid}-{sev.lower()}",
                    "total": total[cid],
                    "shown": shown_by_check[cid],
                    "pair": cid in pair_checks,
                }
            )
            seen.add(cid)
        n = sum(g["n"] for g in groups)
        empty = None
        if not n:
            ids = [c for c in ran if c.startswith("S")] if sev == "ERROR" else ran
            key = "tab_empty_error" if sev == "ERROR" else "tab_empty"
            empty = (
                TEXT[key].format(sev=sev, ids=_id_ranges(ids))
                if ids
                else TEXT["tab_empty_none"].format(sev=sev)
            )
        panels.append(
            {
                "sev": sev,
                "key": sev.lower(),
                "groups": groups,
                "n": n,
                "n_images": sum(len(g["cards"]) for g in groups),
                "empty": empty,
            }
        )
    return panels


def _fmt_value(v: object) -> str:
    if v is None or v == "" or v == {} or v == []:
        return "not set"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def display_value(key: str, v: object, relative_k: float) -> str:
    """A config value as shown in the report. A per-check k of 0 means "use relative_k", so it
    is shown with the k that applies; the value itself is not changed."""
    short = key.removeprefix("thresholds.")
    if short.startswith("relative_k_") and isinstance(v, (int, float)) and v == 0:
        return TEXT["k_fallback"].format(v=_fmt_value(v), k=_fmt_value(float(relative_k)))
    return _fmt_value(v)


def _samples_text(n_samples: int, n_findings: int, n_pairs: int | None = None) -> str:
    """One cell for samples and findings: the number alone when they agree, "N samples
    (M findings)" when a sample has several findings, "N pairs (M samples)" for pair checks."""
    if n_pairs is not None:
        return TEXT["pairs_samples"].format(pairs=n_pairs, samples=n_samples)
    if n_samples == n_findings:
        return str(n_samples)
    return TEXT["samples_findings"].format(samples=n_samples, findings=n_findings)


def check_rows(
    result: PipelineResult,
    cfg: Config,
    checks_run: Collection[str],
    shown_by_check: Counter[str],
    pair_checks: Collection[str],
) -> list[dict]:
    """One row per check that ran or reported: counts, thresholds with their source, details."""
    eff = {k: (v, src) for k, v, src in effective_values(cfg)}
    k_global = cfg.thresholds.relative_k
    per_class_keys = {k for over in cfg.thresholds.per_class.values() for k in over}
    counts: Counter[str] = Counter(i.check_id for i in result.issues)
    sev: dict[str, Counter[str]] = defaultdict(Counter)
    samples: dict[str, set[str]] = defaultdict(set)
    pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for i in result.issues:
        sev[i.check_id][i.severity.name] += 1
        samples[i.check_id].update(issue_sample_ids(i))
        if is_pair(i):
            pairs[i.check_id].add(pair_key(i))
    order = {cid: n for n, cid in enumerate(CHECK_INFO)}
    rows = []
    for cid in sorted(set(checks_run) | set(counts), key=lambda c: (order.get(c, 999), c)):
        info = CHECK_INFO.get(cid)
        thresholds = []
        for key in info.settings if info else ():
            if key not in eff:
                continue
            v, src = eff[key]
            short = key.removeprefix("thresholds.")
            thresholds.append(
                {
                    "key": short,
                    "value": display_value(key, v, k_global),
                    "source": source_label(src),
                    "per_class": short in per_class_keys,
                }
            )
        rows.append(
            {
                "id": cid,
                "info": info,
                "kind": KIND_LABELS.get(info.kind, info.kind) if info else "",
                "total": counts[cid],
                "samples": len(samples[cid]),
                "samples_text": _samples_text(
                    len(samples[cid]), counts[cid], len(pairs[cid]) if cid in pair_checks else None
                ),
                "severities": {s: sev[cid][s] for s in ("ERROR", "WARNING", "INFO") if sev[cid][s]},
                "shown": shown_by_check[cid],
                "thresholds": thresholds,
                "anchor": "pairs" if cid in pair_checks else f"check-{cid}",
                "has_section": counts[cid] > 0,
            }
        )
    return rows


def findings_rows(result: PipelineResult, anchors: dict[int, str]) -> list[dict]:
    """Every finding as a compact row for the filterable list (rendered by the page script).
    Order: severity, then suspicion (percentile rank of the score within its check over the
    scanned samples, review.suspicion_scores), then score."""
    pct = suspicion_scores([s.id for s in result.samples], list(result.issues))

    def key(i: Issue):
        return (-int(i.severity), -pct.get(i.sample_id, {}).get(i.check_id, 0.0), -i.score,
                i.sample_id, i.check_id)  # fmt: skip

    rows = []
    for i in sorted(result.issues, key=key):
        splits = [i.split] if i.split else []
        if is_pair(i) and i.data.get("split_b"):
            splits.append(str(i.data["split_b"]))
        ratio = finding_ratio(i)
        # the message of a relative finding already states value, median and normal range
        relative = "median" in i.data and "measure" in i.data
        rows.append(
            {
                "s": i.severity.name,
                "c": i.check_id,
                "id": i.sample_id,
                "b": str(i.data["sample_b"]) if is_pair(i) else "",
                "sp": " ".join(splits),
                "cl": issue_class(i) or "",
                "m": i.message,
                "w": "" if relative else (why_sentence(i) or ""),
                "a": anchors.get(id(i), ""),
                "r": None if ratio is None else round(ratio, 3),
            }
        )
    return rows


ROW_FIELDS = ("s", "c", "id", "b", "sp", "cl", "m", "w", "a", "r")


def findings_payload(rows: list[dict]) -> dict:
    """The rows as arrays (field names once, check names once): a 10 000-sample report carries
    thousands of rows, and repeating keys and names would double the list's size."""
    return {
        "fields": list(ROW_FIELDS),
        "names": {c: check_name(c) for c in sorted({r["c"] for r in rows})},
        "rows": [[r[f] for f in ROW_FIELDS] for r in rows],
    }


def _json_for_script(data: object) -> str:
    """JSON that is safe inside <script type="application/json"> (no '</script>' break-out)."""
    return (
        json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def duplicates_view(result: PipelineResult) -> dict:
    l003 = [i for i in result.issues if i.check_id == "L003"]
    worst = max((int(i.severity) for i in l003), default=int(Severity.ERROR))
    return {
        "leak_pairs": len(_pairs_of(l003)),
        "leak_level": Severity(worst).name,
        "l001": len({i.sample_id for i in result.issues if i.check_id == "L001"}),
    }


def default_command(dataset: str, preset: str | None, budget: int | None) -> str:
    cmd = f"seglint check {dataset}"
    if preset and preset != "balanced":
        cmd += f" --sensitivity {preset}"
    if budget:
        cmd += f" --budget {budget}"
    return cmd + " --report report.html"


# --- HTML ----------------------------------------------------------------------------------


def _hex(c: tuple[int, int, int]) -> str:
    return "#" + "".join(f"{v:02x}" for v in c)


def _class_label(cls: int, cfg: Config) -> str:
    name = cfg.classes.get(cls)
    return f"{name} ({cls})" if name else TEXT["mask_class"].format(cls=cls)


def mask_note(style: MaskStyle, legend: Legend, cfg: Config) -> dict:
    """Caption of a mask panel: what white means (one-class masks) or a colour key of the
    classes in this mask (multi-class masks). The ignore index is always named."""
    ign = cfg.ignore_index % 256
    has_ignore = any(k == ign for k, _ in legend)
    classes = [(k, c) for k, c in legend if k != ign]
    if style.binary:
        cls = style.fg_class if style.fg_class is not None else (classes[0][0] if classes else 1)
        text = TEXT["mask_binary"].format(label=_class_label(cls, cfg))
        if has_ignore:
            text += TEXT["mask_binary_ignore"].format(v=cfg.ignore_index)
        return {"text": text, "legend": []}
    keys = [{"color": _hex(c), "label": _class_label(k, cfg)} for k, c in classes]
    if has_ignore:
        keys.append(
            {"color": _hex(MASK_IGNORE), "label": TEXT["mask_ignore"].format(v=cfg.ignore_index)}
        )
    return {"text": TEXT["mask_multi"] if keys else TEXT["mask_empty"], "legend": keys}


def _uris(arrays: dict[str, np.ndarray | None]) -> tuple[dict, int]:
    """Embed each array: masks and diffs as PNG, images and overlays as JPEG."""
    out: dict = {}
    total = 0
    for key, a in arrays.items():
        uri, n = _uri(a, "PNG" if key.startswith(("mask", "diff")) else "JPEG")
        out[key] = uri
        total += n
    return out, total


DEFAULT_REVIEW_LIMIT = 30


def render_report(
    result: PipelineResult,
    cfg: Config,
    dataset_label_text: str,
    max_examples: int = 50,
    review_checks: Collection[str] = (),
    max_bytes: int = DEFAULT_MAX_BYTES,
    checks_run: Collection[str] = (),
    review_limit: int | None = DEFAULT_REVIEW_LIMIT,
    dataset_normal: dict | None = None,
    budget: dict | None = None,
    provenance: Sequence[tuple[str, object, str]] | None = None,
    skipped_junk: int = 0,
    warnings: Sequence[dict] = (),
    command: str | None = None,
) -> tuple[str, dict[str, int]]:
    """Return (html, info).

    review_limit: rows of the reviewer list that are shown (None or 0: all of them).
    checks_run: ids of the checks that ran; those without findings are listed at the bottom.
    dataset_normal / budget / provenance: the JSON blocks of the same names (see review.py and
    config.effective_values); each adds a section to the report when given.
    command: the command line shown in the footer (default: rebuilt from the settings).
    """
    samples = {s.id: s for s in result.samples}
    lut = _lut(cfg)
    style = mask_style(cfg, result.records)
    cache: dict[object, tuple[dict, int]] = {}
    spent = 0
    omitted = 0

    def panels_for(target) -> tuple[dict | None, int]:
        """(uris, bytes) for a sample id or a pair issue."""
        if isinstance(target, Issue):
            a, b = samples.get(target.sample_id), samples.get(target.data["sample_b"])
            if a is None or b is None:
                return None, 0
            tid = int(target.data["transform_id"])
            key: object = ("pair", target.sample_id, target.data["sample_b"], tid)
            if key not in cache:
                pp = build_pair_panels(a, b, tid, cfg, lut=lut, style=style)
                uris, cost = _uris(
                    {
                        "image_a": pp.image_a,
                        "image_b": pp.image_b,
                        "mask_a": pp.mask_a,
                        "mask_b": pp.mask_b,
                        "diff": pp.diff,
                    }
                )
                uris["note_mask_a"] = mask_note(style, pp.legend_a, cfg)
                uris["note_mask_b"] = mask_note(style, pp.legend_b, cfg)
                cache[key] = uris, cost
        else:
            key = target
            if key not in cache:
                s = samples.get(target)
                if s is None:
                    return None, 0
                p = build_panels(s, cfg, lut=lut, style=style)
                uris, cost = _uris({"image": p.image, "mask": p.mask, "overlay": p.overlay})
                uris["note_mask"] = mask_note(style, p.legend, cfg)
                cache[key] = uris, cost
        return cache[key]

    review_all = build_review_list(result.issues, review_checks)
    review = review_all[:review_limit] if review_limit else review_all
    review_view = []
    for n, r in enumerate(review):
        uris = None
        if spent < max_bytes:
            uris, cost = panels_for(r.sample_id) or (None, 0)
            spent += cost
        else:
            omitted += 1
        review_view.append({"row": r, "anchor": f"rv{n}", "panels": uris})

    per_check, groups = select_cards(result.issues, max_examples)
    counts = Counter(i.check_id for i in result.issues)
    sev_by_check: dict[str, Counter[str]] = defaultdict(Counter)
    for i in result.issues:
        sev_by_check[i.check_id][i.severity.name] += 1
    sections = []
    shown_by_check: Counter[str] = Counter()
    anchors: dict[int, str] = {}  # id(issue) -> anchor of its example card
    n_cards = 0
    for cid, items in per_check.items():
        cards = []
        for i in items:
            if spent >= max_bytes:
                omitted += 1
                continue
            uris, cost = panels_for(i.sample_id)
            spent += cost
            anchors[id(i)] = f"c{n_cards}"
            cards.append(
                {
                    "issue": i,
                    "anchor": f"c{n_cards}",
                    "name": check_name(cid),
                    "cls": issue_class(i) or "",
                    "panels": uris,
                    "why": why_sentence(i),
                    "ratio": finding_ratio(i),
                }
            )
            n_cards += 1
        shown_by_check[cid] = len(cards)
        sections.append(
            {
                "id": cid,
                "name": check_name(cid),
                "total": counts[cid],
                "shown": len(cards),
                "severities": dict(sev_by_check[cid]),
                "cards": cards,
            }
        )
    pair_cards = []
    for g in groups:
        if spent >= max_bytes:
            omitted += 1
            continue
        uris, cost = panels_for(g.primary)
        spent += cost
        for c in g.checks:
            shown_by_check[c] += 1
        for i in g.issues:
            anchors[id(i)] = f"c{n_cards}"
        pair_cards.append({"group": g, "anchor": f"c{n_cards}", "panels": uris})
        n_cards += 1
    n_pairs = len(pair_cards)
    n_multi = sum(1 for c in pair_cards if len(c["group"].issues) > 1)
    pair_checks = sorted({i.check_id for i in result.issues if is_pair(i)})
    summary = [
        {
            "id": cid,
            "total": counts[cid],
            "severities": dict(sev_by_check[cid]),
            "shown": shown_by_check[cid],
            "anchor": "pairs" if cid in pair_checks else f"check-{cid}",
        }
        for cid in sorted(counts)
    ]

    budget_view = None
    if budget:
        brows = []
        for r in budget.get("rows", []):
            uris = None
            if spent < max_bytes:
                uris, cost = panels_for(r["sample_id"]) or (None, 0)
                spent += cost
            else:
                omitted += 1
            why = r.get("why")
            brows.append(
                {
                    "row": r,
                    "panels": uris,
                    "anchor": f"bg{r['rank']}",
                    "why": why_from_entry(why, r["ratio"]) if why else None,
                }
            )
        arows = []
        for r in budget.get("absolute_rows", []):
            uris = None
            if spent < max_bytes:
                uris, cost = panels_for(r["sample_id"]) or (None, 0)
                spent += cost
            else:
                omitted += 1
            arows.append({"row": r, "panels": uris, "anchor": f"ba{r['rank']}"})
        budget_view = {
            "summary": budget.get("summary"),
            "absolute_rows": arows,
            "absolute_by_check": budget.get("absolute_by_check", []),
            "budget": budget.get("budget"),
            "returned": budget.get("returned"),
            "n_below": budget.get("n_below_threshold", 0),
            "overrides": budget.get("overrides_sensitivity"),
            "rows": brows,
        }
    ratios = [c["ratio"] for sec in sections for c in sec["cards"] if c["ratio"] is not None]
    slider_max = max(1.5, math.ceil(max(ratios) * 10) / 10) if ratios else None

    sev_counts = severity_counts(result.issues)
    splits = sorted(
        {s.split for s in result.samples if s.split}
        | {str(i.data["split_b"]) for i in result.issues if is_pair(i) and i.data.get("split_b")}
    )
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES)),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    clean = sorted({c for c in checks_run if counts[c] == 0})
    normal = normal_view(dataset_normal)
    k = cfg.thresholds.relative_k
    preset = (normal or {}).get("preset") or {v: n for n, v in SENSITIVITY_K.items()}.get(k)
    budget_n = (budget or {}).get("budget") or (dataset_normal or {}).get("budget")
    frows = findings_rows(result, anchors)
    classes = sorted({r["cl"] for r in frows if r["cl"]}, key=lambda c: (len(c), c))
    html = env.get_template("report.html.j2").render(
        t=TEXT,
        icons=SEVERITY_ICON,
        check_name=check_name,
        meta={"preset": preset, "k": _fmt_value(float(k)), "budget": budget_n},
        overview=overview_view(result),
        start=start_view(result, budget, checks_run),
        check_rows=check_rows(result, cfg, checks_run, shown_by_check, pair_checks),
        findings_json=_json_for_script(findings_payload(frows)),
        n_findings=len(frows),
        classes=classes,
        dup=duplicates_view(result),
        command=command or default_command(dataset_label_text, preset, budget_n),
        version=__version__,
        dataset=dataset_label_text,
        date=_dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        n_samples=len(result.samples),
        absolute_kinds=absolute_counts(result.issues),
        warnings=[w for w in warnings if w.get("kind") not in NOTE_KINDS],
        skipped_junk=skipped_junk,
        n_issues=len(result.issues),
        sev=sev_counts,
        sev_panels=severity_panels(result, sections, pair_checks, shown_by_check, checks_run),
        review_n=(
            budget_view["returned"] if budget_view else (len(review_all) if review_checks else None)
        ),
        notes=[w for w in warnings if w.get("kind") in NOTE_KINDS],
        sections=sections,
        summary=summary,
        pair_cards=pair_cards,
        pair_checks=pair_checks,
        tier_label=tier_label,
        review=review_view,
        review_total=len(review_all),
        review_checks=sorted({c.strip().upper() for c in review_checks if c.strip()}),
        check_ids=sorted(counts),
        splits=splits,
        max_examples=max_examples,
        omitted=omitted,
        clean_checks=clean,
        normal=normal,
        budget_view=budget_view,
        provenance=[
            (
                k,
                display_value(k, v, cfg.thresholds.relative_k)
                if k.startswith("thresholds.relative_k_")
                else str(v),
                src,
            )
            for k, v, src in (provenance or [])
        ],
        slider_max=slider_max,
        timing=dict(result.timing),
    )
    info = {
        "embedded_bytes": sum(n for _, n in cache.values()),
        "cards": n_cards,
        "pair_cards": n_pairs,
        "pair_cards_multi_badge": n_multi,
        "review_rows": len(review),
        "review_rows_total": len(review_all),
        "omitted_by_budget": omitted,
    }
    return html, info


def write_report(
    result: PipelineResult,
    cfg: Config,
    dataset_label_text: str,
    out: Path,
    max_examples: int = 50,
    review_checks: Collection[str] = (),
    max_bytes: int = DEFAULT_MAX_BYTES,
    checks_run: Collection[str] = (),
    review_limit: int | None = DEFAULT_REVIEW_LIMIT,
    dataset_normal: dict | None = None,
    budget: dict | None = None,
    provenance: Sequence[tuple[str, object, str]] | None = None,
    skipped_junk: int = 0,
    warnings: Sequence[dict] = (),
    command: str | None = None,
) -> dict[str, int]:
    html, info = render_report(
        result,
        cfg,
        dataset_label_text,
        max_examples,
        review_checks,
        max_bytes,
        checks_run,
        review_limit,
        dataset_normal,
        budget,
        provenance,
        skipped_junk,
        warnings,
        command,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    info["file_bytes"] = out.stat().st_size
    return info
