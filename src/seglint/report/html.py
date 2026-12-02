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


def build_panels(
    s: Sample, cfg: Config, side: int = THUMB, lut: np.ndarray | None = None
) -> Panels:
    """Render the image / colorized mask / overlay panels of one sample."""
    lut = _lut(cfg) if lut is None else lut
    img = None
    if s.image_path is not None:
        try:
            img = _read_image(s.image_path, side)
        except Exception:
            img = None
    mask = _read_mask(s, cfg)
    if img is not None:
        tw, th = _thumb_size(img.shape[1], img.shape[0], side)
    elif mask is not None:
        tw, th = _thumb_size(mask.shape[1], mask.shape[0], side)
    else:
        return Panels(None, None, None, (side, side))
    img_t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA) if img is not None else None
    mask_rgb = fg = None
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
    return Panels(img_t, mask_rgb, overlay, (tw, th))


def compose(p: Panels, gap: int = 4) -> np.ndarray:
    """The three panels side by side in one RGB array (missing panels become gray)."""
    w, h = p.size
    blank = np.full((h, w, 3), 200, np.uint8)
    parts: list[np.ndarray] = []
    for k, a in enumerate((p.image, p.mask, p.overlay)):
        if k:
            parts.append(np.full((h, gap, 3), 255, np.uint8))
        parts.append(blank if a is None else a)
    return np.hstack(parts)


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
    """One row per unique sample flagged by any of `review_checks` (max score first)."""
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
    out.sort(key=lambda r: (-r.max_score, r.sample_id))
    return out


def safe_name(text: str, limit: int = 80) -> str:
    """File-name-safe version of a sample id (path separators and reserved characters removed)."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._") or "sample"
    return s[:limit]


def export_examples(
    result: PipelineResult, cfg: Config, out_dir: Path, max_examples: int = 50
) -> list[Path]:
    """Write one three-panel PNG per selected (check, sample): `<check>__<sample>.png`."""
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
            name = f"{safe_name(cid, 16)}__{safe_name(i.sample_id)}"
            if name.lower() in used:  # different ids can collapse to one name
                name += "_" + hashlib.sha1(i.sample_id.encode()).hexdigest()[:6]
            used.add(name.lower())
            if i.sample_id not in cache:
                cache = {i.sample_id: compose(build_panels(s, cfg, lut=lut))}
            path = out_dir / f"{name}.png"
            Image.fromarray(cache[i.sample_id]).save(path, optimize=True)
            written.append(path)
    return written


# --- HTML ----------------------------------------------------------------------------------


def _panel_uris(p: Panels) -> tuple[dict[str, str | None], int]:
    ui, a = _uri(p.image, "JPEG")
    um, b = _uri(p.mask, "PNG")
    uo, c = _uri(p.overlay, "JPEG")
    return {"image": ui, "mask": um, "overlay": uo}, a + b + c


def render_report(
    result: PipelineResult,
    cfg: Config,
    dataset_path: str,
    max_examples: int = 50,
    review_checks: Collection[str] = (),
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[str, dict[str, int]]:
    """Return (html, info). info: embedded_bytes, cards, review_rows, omitted_by_budget."""
    samples = {s.id: s for s in result.samples}
    lut = _lut(cfg)
    cache: dict[str, tuple[dict[str, str | None], int]] = {}
    spent = 0
    omitted = 0

    def panels_for(sid: str) -> dict[str, str | None] | None:
        nonlocal spent, omitted
        if sid in cache:
            return cache[sid][0]
        s = samples.get(sid)
        if s is None:
            return None
        uris, n = _panel_uris(build_panels(s, cfg, lut=lut))
        cache[sid] = (uris, n)
        return uris

    def cost(sid: str) -> int:
        return cache[sid][1] if sid in cache else 0

    review = build_review_list(result.issues, review_checks)
    review_view = []
    for n, r in enumerate(review):
        uris = None
        if spent < max_bytes:
            uris = panels_for(r.sample_id)
            spent += cost(r.sample_id)
        else:
            omitted += 1
        review_view.append({"row": r, "anchor": f"rv{n}", "panels": uris})

    chosen = select_examples(result.issues, max_examples)
    counts = Counter(i.check_id for i in result.issues)
    sev_by_check: dict[str, Counter[str]] = defaultdict(Counter)
    for i in result.issues:
        sev_by_check[i.check_id][i.severity.name] += 1
    sections = []
    n_cards = 0
    for cid, items in chosen.items():
        cards = []
        for i in items:
            if spent >= max_bytes:
                omitted += 1
                continue
            uris = panels_for(i.sample_id)
            spent += cost(i.sample_id)
            cards.append({"issue": i, "anchor": f"c{n_cards}", "panels": uris})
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
    splits = sorted({s.split for s in result.samples if s.split})
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES)),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    html = env.get_template("report.html.j2").render(
        version=__version__,
        dataset=dataset_path,
        date=_dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        n_samples=len(result.samples),
        n_issues=len(result.issues),
        sev={s.name: sev_counts.get(s.name, 0) for s in reversed(list(Severity))},
        sections=sections,
        review=review_view,
        review_checks=sorted({c.strip().upper() for c in review_checks if c.strip()}),
        check_ids=sorted(counts),
        splits=splits,
        max_examples=max_examples,
        omitted=omitted,
    )
    info = {
        "embedded_bytes": sum(n for _, n in cache.values()),
        "cards": n_cards,
        "review_rows": len(review),
        "omitted_by_budget": omitted,
    }
    return html, info


def write_report(
    result: PipelineResult,
    cfg: Config,
    dataset_path: str,
    out: Path,
    max_examples: int = 50,
    review_checks: Collection[str] = (),
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> dict[str, int]:
    html, info = render_report(result, cfg, dataset_path, max_examples, review_checks, max_bytes)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    info["file_bytes"] = out.stat().st_size
    return info
