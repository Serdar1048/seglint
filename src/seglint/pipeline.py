"""Two-pass runner: pass 1 (per sample, optional process pool), pass 2 (dataset scope)."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Collection, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from seglint.checks._limits import has_small_features
from seglint.checks.base import Check, CheckContext, checks_by_id
from seglint.config import Config
from seglint.features import extract_class_features
from seglint.hashing import image_hash_set
from seglint.loaders.coco import rasterize
from seglint.loaders.png_masks import load_image, load_mask
from seglint.maskthumb import make_thumb
from seglint.models import ComponentStat, Issue, Sample, SampleRecord, Severity


@dataclass
class PipelineResult:
    samples: list[Sample]
    records: list[SampleRecord] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    # wall-clock seconds per stage (time.perf_counter); never part of a comparison
    timing: dict[str, float] = field(default_factory=dict, compare=False, repr=False)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _present_classes(mask: np.ndarray) -> list[int]:
    if mask.dtype == np.uint8:
        return np.flatnonzero(np.bincount(mask.ravel(), minlength=1)).tolist()
    return [int(v) for v in np.unique(mask)]


def class_counts(mask: np.ndarray, ignore_index: int) -> dict[int, int]:
    """Pixel count per class id (ignore_index excluded)."""
    if mask.size and int(mask.min()) >= 0 and int(mask.max()) < 1 << 16:
        bc = np.bincount(mask.ravel())
        return {int(k): int(bc[k]) for k in np.flatnonzero(bc) if int(k) != ignore_index}
    vals, counts = np.unique(mask, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, counts, strict=True) if int(v) != ignore_index}


def downscale_mask(mask: np.ndarray, max_side: int) -> np.ndarray:
    """Nearest-neighbour downscale so the longer side is <= max_side (0 = disabled)."""
    h, w = mask.shape
    if max_side <= 0 or max(h, w) <= max_side:
        return mask
    f = max_side / max(h, w)
    nw, nh = max(1, round(w * f)), max(1, round(h * f))
    if mask.dtype not in (np.uint8, np.uint16, np.int16, np.int32):
        mask = mask.astype(np.int32)
    return cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)


def _border_length(contour: np.ndarray, w: int, h: int) -> float:
    """Arc length of the closed contour that runs along one image edge (both ends on that edge)."""
    p = contour[:, 0, :].astype(np.int64)
    if p[:, 0].min() > 0 and p[:, 1].min() > 0 and p[:, 0].max() < w - 1 and p[:, 1].max() < h - 1:
        return 0.0
    q = np.roll(p, -1, axis=0)
    seg = np.hypot(*(q - p).T.astype(np.float64))
    on_edge = np.zeros(len(p), bool)
    for axis, edge in ((0, 0), (0, w - 1), (1, 0), (1, h - 1)):
        on_edge |= (p[:, axis] == edge) & (q[:, axis] == edge)
    return float(seg[on_edge].sum())


def extract_components(
    mask: np.ndarray, ignore_index: int, skip: Collection[int] = ()
) -> dict[int, list[ComponentStat]]:
    """Per-class connected components (8-connectivity): area, bbox, perimeter, holes.

    Perimeter is cv2.arcLength of the closed outer contour (contour points are boundary pixel
    centres, so a w x h filled rectangle has perimeter 2*((w-1)+(h-1))). A hole is a 4-connected
    non-class region that does not touch the image border and holds no ignore pixel (a void
    region is not a gap in the annotation); its area is exact. `touches_ignore` marks components
    next to an ignore pixel (8-neighbourhood).
    """
    out: dict[int, list[ComponentStat]] = {}
    h, w = mask.shape
    ignore = mask == ignore_index
    has_ignore = bool(ignore.any())
    near_ignore = (
        cv2.dilate(ignore.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if has_ignore
        else None
    )
    for cls in _present_classes(mask):
        if cls == ignore_index or cls in skip:
            continue
        binm = (mask == cls).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
        perim = [0.0] * n
        bperim = [0.0] * n
        holes: list[list[int]] = [[] for _ in range(n)]
        contours, hier = cv2.findContours(binm, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        has_holes = False
        for i, c in enumerate(contours):
            if hier[0][i][3] == -1:  # outer contour
                x, y = c[0][0]
                lab = int(labels[y, x])
                perim[lab] += float(cv2.arcLength(c, True))
                bperim[lab] += _border_length(c, w, h)
            else:
                has_holes = True
        if has_holes:
            nb, lb, sb, _ = cv2.connectedComponentsWithStats(1 - binm, connectivity=4)
            void = np.bincount(lb[ignore], minlength=nb) > 0 if has_ignore else None
            for j in range(1, nb):
                x, y, bw, bh, area = (int(v) for v in sb[j])
                if x == 0 or y == 0 or x + bw == w or y + bh == h:
                    continue  # open to the outside: background, not a hole
                if void is not None and void[j]:
                    continue  # holds ignore pixels: a void region, not a hole
                x0 = x + int(np.argmax(lb[y, x : x + bw] == j))  # first pixel of the top row
                holes[int(labels[y - 1, x0])].append(area)
        touch = np.bincount(labels[near_ignore], minlength=n) > 0 if has_ignore else None
        out[cls] = [
            ComponentStat(
                int(stats[i, cv2.CC_STAT_AREA]),
                tuple(int(stats[i, k]) for k in (0, 1, 2, 3)),  # type: ignore[arg-type]
                perim[i],
                len(holes[i]),
                tuple(holes[i]),
                bperim[i],
                bool(touch[i]) if touch is not None else False,
            )
            for i in range(1, n)
        ]
    return out


def build_record(
    sample: Sample, mask: np.ndarray, cfg: Config, image: np.ndarray | None = None
) -> SampleRecord:
    """Extract shared features once; pHash/dHash come from `image` when it is given.

    Class pixel counts use the true-size mask; components use the downscaled analysis grid.
    """
    multichannel = mask.ndim != 2
    m2 = mask[..., 0] if multichannel else mask
    pix = class_counts(m2, cfg.ignore_index)
    comps: dict[int, list[ComponentStat]] = {}
    fine: dict[int, list[ComponentStat]] | None = None
    feats = {}
    gh, gw = m2.shape
    if not multichannel:
        grid = downscale_mask(m2, cfg.analysis_max_side)
        gh, gw = grid.shape
        skip = () if cfg.background_index < 0 else (cfg.background_index,)
        comps = extract_components(grid, cfg.ignore_index, skip)
        feats = extract_class_features(grid, comps, cfg, pix, m2.shape[0] * m2.shape[1])
        if grid.shape != m2.shape and has_small_features(cfg, comps, gh * gw):
            # Confirm speckle/hole candidates at true resolution (the downscale can fragment a
            # connected mask); only ~1 in 5 ISIC masks needs this extra pass.
            fine = extract_components(m2, cfg.ignore_index, skip)
    sha = _sha256(sample.image_path) if sample.image_path else ""
    ph, dh, variants = image_hash_set(image) if image is not None else (0, 0, ())
    thumb = make_thumb(m2) if not multichannel else b""
    return SampleRecord(
        sample.id, sample.split, m2.shape[0], m2.shape[1], pix, comps, sha, ph, dh, variants, thumb,
        comp_height=gh, comp_width=gw, fine_components=fine, valid_labels=not multichannel,
        class_features=feats,
    )  # fmt: skip


def _process_sample(
    s: Sample,
    sample_checks: Sequence[Check],
    cfg: Config,
    ctx: CheckContext,
    report_load_errors: bool,
) -> tuple[SampleRecord | None, list[Issue]]:
    issues: list[Issue] = []
    image = mask = None
    errs: list[str] = []
    if s.image_path is not None:
        try:
            image = load_image(s.image_path)
        except Exception as e:  # corrupt file must not stop the scan
            errs.append(f"image {s.image_path.name}: {e}")
    if s.mask_path is None and s.ann_ref is not None:  # COCO: rasterize the annotations
        try:
            mask = rasterize(s.ann_ref, cfg.ignore_index)
        except Exception as e:
            errs.append(f"annotations of {s.id}: {e}")
    if s.mask_path is not None:
        try:
            mask = load_mask(s.mask_path, cfg.binary, cfg.palette or None, cfg.ignore_index)
        except Exception as e:
            errs.append(f"mask {s.mask_path.name}: {e}")
    if errs:
        ctx.load_errors[s.id] = "; ".join(errs)
        if report_load_errors:
            issues.append(
                Issue(
                    "S004",
                    Severity.ERROR,
                    s.id,
                    s.split,
                    f"unreadable file: {errs[0]}",
                    1.0,
                    {"errors": errs},
                )  # fmt: skip
            )
    complete = image is not None and mask is not None
    record = None
    if complete:
        try:
            record = build_record(s, mask, cfg, image)
        except Exception as e:
            ctx.load_errors[s.id] = f"feature extraction failed: {e}"
    for c in sample_checks:
        if complete or c.run_on_incomplete:
            issues.extend(c.run_sample(ctx, s, image, mask))
        if record is not None and record.valid_labels:
            issues.extend(c.run_record(ctx, record))
    return record, issues


def _run_chunk(
    samples: Sequence[Sample], check_ids: list[str], cfg: Config, report_load_errors: bool
) -> tuple[list[SampleRecord], list[Issue], dict[str, str]]:
    """Worker entry point (module level so it pickles under the Windows spawn start method)."""
    ctx = CheckContext(cfg)
    checks = checks_by_id(check_ids)
    records: list[SampleRecord] = []
    issues: list[Issue] = []
    for s in samples:
        rec, iss = _process_sample(s, checks, cfg, ctx, report_load_errors)
        if rec is not None:
            records.append(rec)
        issues.extend(iss)
    return records, issues, ctx.load_errors


def _poolable(checks: Sequence[Check]) -> bool:
    """Workers re-import checks by id, so only built-in checks can run in a process pool."""
    return all(type(c).__module__.startswith("seglint.checks.") for c in checks)


def run_pass1(
    samples: Sequence[Sample],
    checks: Sequence[Check],
    cfg: Config,
    report_load_errors: bool = True,
    progress: Callable[[], None] | None = None,
    workers: int = 1,
) -> tuple[list[SampleRecord], list[Issue], CheckContext]:
    """Per-sample pass. With workers > 1 samples go to a process pool in contiguous chunks and
    results are concatenated in input order, so output is identical to workers=1."""
    ctx = CheckContext(cfg)
    sample_checks = [c for c in checks if c.scope == "sample"]
    records: list[SampleRecord] = []
    issues: list[Issue] = []
    if workers > 1 and len(samples) > 1 and _poolable(sample_checks):
        size = max(1, min(64, -(-len(samples) // (workers * 4))))
        chunks = [samples[i : i + size] for i in range(0, len(samples), size)]
        ids = [c.id for c in sample_checks]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_chunk, ch, ids, cfg, report_load_errors) for ch in chunks]
            for fut in futures:  # consumed in submission order => deterministic
                r, i, errs = fut.result()
                records += r
                issues += i
                ctx.load_errors.update(errs)
                if progress:
                    progress()
        return records, issues, ctx
    for s in samples:
        rec, iss = _process_sample(s, sample_checks, cfg, ctx, report_load_errors)
        if rec is not None:
            records.append(rec)
        issues += iss
        if progress:
            progress()
    return records, issues, ctx


def run_pass2(
    records: Sequence[SampleRecord], checks: Sequence[Check], ctx: CheckContext
) -> list[Issue]:
    """Dataset-scope checks over SampleRecords only (no disk access)."""
    issues: list[Issue] = []
    for c in checks:
        if c.scope == "dataset":
            issues.extend(c.run_dataset(ctx, list(records)))
    return issues


def run_pipeline(
    samples: Sequence[Sample],
    checks: Sequence[Check],
    cfg: Config,
    report_load_errors: bool = True,
    workers: int = 1,
) -> PipelineResult:
    """Run pass 1 then pass 2; issues come back sorted by severity, then score (desc)."""
    t0 = time.perf_counter()
    records, issues, ctx = run_pass1(samples, checks, cfg, report_load_errors, workers=workers)
    t1 = time.perf_counter()
    issues += run_pass2(records, checks, ctx)
    t2 = time.perf_counter()
    issues.sort(key=lambda i: (-int(i.severity), -i.score, i.check_id, i.sample_id))
    return PipelineResult(list(samples), records, issues, {"pass1_s": t1 - t0, "pass2_s": t2 - t1})
