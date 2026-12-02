"""Self-contained HTML report (one file, no external resources) and PNG example export.

Every suspicious example gets three panels: image | colorized mask | semi-transparent overlay.
Thumbnails are base64-embedded (JPEG for image/overlay, PNG for the mask).
"""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import io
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
from seglint.config import Config
from seglint.hashing import apply_dihedral
from seglint.loaders.coco import rasterize
from seglint.loaders.png_masks import load_mask
from seglint.models import Issue, Sample, Severity
from seglint.pipeline import PipelineResult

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


@dataclass
class Panels:
    """Three equally sized RGB uint8 arrays; None when the source file is missing/unreadable."""

    image: np.ndarray | None
    mask: np.ndarray | None
    overlay: np.ndarray | None
    size: tuple[int, int]  # (width, height) of each panel


def _lut(cfg: Config) -> np.ndarray:
    lut = np.zeros((256, 3), np.uint8)
    for k in range(1, 256):
        lut[k] = _BASE_COLORS[(k - 1) % len(_BASE_COLORS)]
    for color, cls in cfg.palette.items():
        lut[cls % 256] = color
    lut[cfg.ignore_index % 256] = (128, 128, 128)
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
) -> tuple[Panels, np.ndarray | None]:
    """Panels of one (image, mask) at `size`; also the thumbnail class ids (None: no/RGB mask)."""
    tw, th = size
    img_t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA) if img is not None else None
    mask_rgb = fg = m8 = None
    if mask is not None:
        if mask.ndim == 3:  # multichannel mask without palette: show it as is
            rgb = np.ascontiguousarray(mask[..., :3]).astype(np.uint8)
            if rgb.shape[2] < 3:
                rgb = np.repeat(rgb[..., :1], 3, axis=2)
            mask_rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_NEAREST)
            fg = mask_rgb.any(axis=2)
        else:
            m8 = cv2.resize(
                (mask.astype(np.int64) % 256).astype(np.uint8),
                (tw, th),
                interpolation=cv2.INTER_NEAREST,
            )
            mask_rgb = lut[m8]
            fg = m8 != (cfg.background_index % 256) if cfg.background_index >= 0 else m8 >= 0
    overlay = None
    if img_t is not None and mask_rgb is not None:
        blend = img_t * (1 - OVERLAY_ALPHA) + mask_rgb * OVERLAY_ALPHA
        overlay = np.where(fg[..., None], blend, img_t).astype(np.uint8)
    return Panels(img_t, mask_rgb, overlay, (tw, th)), m8


def _size_of(img: np.ndarray | None, mask: np.ndarray | None, side: int) -> tuple[int, int] | None:
    ref = img if img is not None else mask
    return None if ref is None else _thumb_size(ref.shape[1], ref.shape[0], side)


def build_panels(
    s: Sample, cfg: Config, side: int = THUMB, lut: np.ndarray | None = None
) -> Panels:
    """Render the image / colorized mask / overlay panels of one sample."""
    lut = _lut(cfg) if lut is None else lut
    img, mask = _load(s, cfg, side)
    size = _size_of(img, mask, side)
    if size is None:
        return Panels(None, None, None, (side, side))
    return _render(img, mask, size, cfg, lut)[0]


@dataclass
class PairPanels:
    """image A | image B | mask A | mask B | mask difference (B aligned to A)."""

    image_a: np.ndarray | None
    image_b: np.ndarray | None
    mask_a: np.ndarray | None
    mask_b: np.ndarray | None
    diff: np.ndarray | None
    size: tuple[int, int]


def build_pair_panels(
    a: Sample,
    b: Sample,
    transform: int,
    cfg: Config,
    side: int = THUMB,
    lut: np.ndarray | None = None,
) -> PairPanels:
    """Five panels of a duplicate pair. Image and mask of B are aligned with A by `transform`
    (the dihedral id stored by L002-L004). Difference: red = only A, blue = only B, gray = both
    agree on a foreground class, black = both background."""
    lut = _lut(cfg) if lut is None else lut
    img_a, m_a = _load(a, cfg, side)
    img_b, m_b = _load(b, cfg, side)
    if img_b is not None:
        img_b = np.ascontiguousarray(_dihedral(img_b, transform))
    if m_b is not None:
        m_b = np.ascontiguousarray(_dihedral(m_b, transform))
    size = _size_of(img_a, m_a, side) or _size_of(img_b, m_b, side)
    if size is None:
        return PairPanels(None, None, None, None, None, (side, side))
    pa, ma8 = _render(img_a, m_a, size, cfg, lut)
    pb, mb8 = _render(img_b, m_b, size, cfg, lut)
    diff = None
    if ma8 is not None and mb8 is not None:
        bg = cfg.background_index % 256 if cfg.background_index >= 0 else -1
        fa, fb = ma8 != bg, mb8 != bg
        diff = np.zeros((*ma8.shape, 3), np.uint8)
        diff[fa & fb & (ma8 == mb8)] = (150, 150, 150)
        diff[fa & ~(fb & (ma8 == mb8))] = (220, 40, 40)
        diff[fb & ~(fa & (ma8 == mb8))] = (40, 80, 220)
        diff[fa & fb & (ma8 != mb8)] = (200, 40, 200)  # both foreground but different classes
    return PairPanels(pa.image, pb.image, pa.mask, pb.mask, diff, size)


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


def _dihedral(a: np.ndarray, t: int) -> np.ndarray:
    """apply_dihedral for HxW and HxWxC arrays (the transposes swap only the first two axes)."""
    if a.ndim == 3 and t in (6, 7):
        a = a[::-1, ::-1] if t == 7 else a
        return a.transpose(1, 0, 2)
    return apply_dihedral(a, t)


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


def safe_name(text: str, limit: int = 80) -> str:
    """File-name-safe version of a sample id (path separators and reserved characters removed)."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._") or "sample"
    return s[:limit]


def export_examples(
    result: PipelineResult, cfg: Config, out_dir: Path, max_examples: int = 50
) -> list[Path]:
    """Write one PNG per selected (check, sample): `<check>__<sample>.png`.

    Sample findings get image | mask | overlay; pair findings (L002-L004) get image A | image B |
    mask A | mask B | mask difference and the file name also carries sample B.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = {s.id: s for s in result.samples}
    lut = _lut(cfg)
    written: list[Path] = []
    used: set[str] = set()
    cache: dict[str, np.ndarray] = {}
    for cid, items in select_examples(result.issues, max_examples).items():
        for i in items:
            s = samples.get(i.sample_id)
            if s is None:
                continue
            pair = is_pair(i)
            sb = samples.get(i.data["sample_b"]) if pair else None
            if sb is None:
                pair = False
            name = f"{safe_name(cid, 16)}__{safe_name(i.sample_id)}"
            if pair:
                name += f"__{safe_name(i.data['sample_b'])}"
            if name.lower() in used:  # different ids can collapse to one name
                name += "_" + hashlib.sha1(repr((i.sample_id, i.data)).encode()).hexdigest()[:6]
            used.add(name.lower())
            if pair:
                img = compose(build_pair_panels(s, sb, int(i.data["transform_id"]), cfg, lut=lut))
            else:
                if i.sample_id not in cache:
                    cache = {i.sample_id: compose(build_panels(s, cfg, lut=lut))}
                img = cache[i.sample_id]
            path = out_dir / f"{name}.png"
            Image.fromarray(img).save(path, optimize=True)
            written.append(path)
    return written


# --- HTML ----------------------------------------------------------------------------------


def _uris(arrays: dict[str, np.ndarray | None]) -> tuple[dict[str, str | None], int]:
    """Embed each array: masks and diffs as PNG, images and overlays as JPEG."""
    out: dict[str, str | None] = {}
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
) -> tuple[str, dict[str, int]]:
    """Return (html, info).

    review_limit: rows of the reviewer list that are shown (None or 0: all of them).
    checks_run: ids of the checks that ran; those without findings are listed at the bottom.
    """
    samples = {s.id: s for s in result.samples}
    lut = _lut(cfg)
    cache: dict[object, tuple[dict[str, str | None], int]] = {}
    spent = 0
    omitted = 0

    def panels_for(target) -> tuple[dict[str, str | None] | None, int]:
        """(uris, bytes) for a sample id or a pair issue."""
        if isinstance(target, Issue):
            a, b = samples.get(target.sample_id), samples.get(target.data["sample_b"])
            if a is None or b is None:
                return None, 0
            tid = int(target.data["transform_id"])
            key: object = ("pair", target.sample_id, target.data["sample_b"], tid)
            if key not in cache:
                pp = build_pair_panels(a, b, tid, cfg, lut=lut)
                cache[key] = _uris(
                    {
                        "image_a": pp.image_a,
                        "image_b": pp.image_b,
                        "mask_a": pp.mask_a,
                        "mask_b": pp.mask_b,
                        "diff": pp.diff,
                    }
                )
        else:
            key = target
            if key not in cache:
                s = samples.get(target)
                if s is None:
                    return None, 0
                p = build_panels(s, cfg, lut=lut)
                cache[key] = _uris({"image": p.image, "mask": p.mask, "overlay": p.overlay})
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

    chosen = select_examples(result.issues, max_examples)
    counts = Counter(i.check_id for i in result.issues)
    sev_by_check: dict[str, Counter[str]] = defaultdict(Counter)
    for i in result.issues:
        sev_by_check[i.check_id][i.severity.name] += 1
    sections = []
    n_cards = n_pairs = 0
    for cid, items in chosen.items():
        cards = []
        for i in items:
            if spent >= max_bytes:
                omitted += 1
                continue
            pair = is_pair(i)
            uris, cost = panels_for(i if pair else i.sample_id)
            spent += cost
            n_pairs += pair
            cards.append({"issue": i, "anchor": f"c{n_cards}", "panels": uris, "pair": pair})
            n_cards += 1
        sections.append(
            {
                "id": cid,
                "total": counts[cid],
                "shown": len(cards),
                "severities": dict(sev_by_check[cid]),
                "cards": cards,
            }
        )

    sev_counts = Counter(i.severity.name for i in result.issues)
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
    html = env.get_template("report.html.j2").render(
        version=__version__,
        dataset=dataset_label_text,
        date=_dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        n_samples=len(result.samples),
        n_issues=len(result.issues),
        sev={s.name: sev_counts.get(s.name, 0) for s in reversed(list(Severity))},
        sections=sections,
        review=review_view,
        review_total=len(review_all),
        review_checks=sorted({c.strip().upper() for c in review_checks if c.strip()}),
        check_ids=sorted(counts),
        splits=splits,
        max_examples=max_examples,
        omitted=omitted,
        clean_checks=clean,
    )
    info = {
        "embedded_bytes": sum(n for _, n in cache.values()),
        "cards": n_cards,
        "pair_cards": n_pairs,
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
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    info["file_bytes"] = out.stat().st_size
    return info
