"""Two-pass runner. Pass 1 (per sample) is implemented; pass 2 (dataset scope) is a hook."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from seglint.checks.base import Check, CheckContext
from seglint.config import Config
from seglint.loaders.png_masks import load_image, load_mask
from seglint.models import ComponentStat, Issue, Sample, SampleRecord, Severity


@dataclass
class PipelineResult:
    samples: list[Sample]
    records: list[SampleRecord] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_components(mask: np.ndarray, ignore_index: int) -> dict[int, list[ComponentStat]]:
    """Per-class connected components (area, bbox, outer perimeter, hole count)."""
    out: dict[int, list[ComponentStat]] = {}
    for cls in np.unique(mask):
        cls = int(cls)
        if cls == ignore_index:
            continue
        binm = (mask == cls).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
        perim = [0.0] * n
        holes = [0] * n
        contours, hier = cv2.findContours(binm, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for i, c in enumerate(contours):
            x, y = c[0][0]
            lab = int(labels[y, x])
            if hier[0][i][3] == -1:  # outer contour
                perim[lab] += float(cv2.arcLength(c, True))
            else:
                holes[lab] += 1
        out[cls] = [
            ComponentStat(
                int(stats[i, cv2.CC_STAT_AREA]),
                tuple(int(stats[i, k]) for k in (0, 1, 2, 3)),  # type: ignore[arg-type]
                perim[i],
                holes[i],
            )
            for i in range(1, n)
        ]
    return out


def build_record(sample: Sample, mask: np.ndarray, cfg: Config) -> SampleRecord:
    """Extract shared features once. phash/dhash stay 0 until hashing.py (phase 2)."""
    m2 = mask if mask.ndim == 2 else mask[..., 0]
    vals, counts = np.unique(m2, return_counts=True)
    pix = {int(v): int(c) for v, c in zip(vals, counts, strict=True) if int(v) != cfg.ignore_index}
    comps = extract_components(m2, cfg.ignore_index) if mask.ndim == 2 else {}
    sha = _sha256(sample.image_path) if sample.image_path else ""
    return SampleRecord(sample.id, sample.split, m2.shape[0], m2.shape[1], pix, comps, sha)


def run_pass1(
    samples: Sequence[Sample],
    checks: Sequence[Check],
    cfg: Config,
    report_load_errors: bool = True,
    progress: Callable[[], None] | None = None,
) -> tuple[list[SampleRecord], list[Issue], CheckContext]:
    ctx = CheckContext(cfg)
    records: list[SampleRecord] = []
    issues: list[Issue] = []
    sample_checks = [c for c in checks if c.scope == "sample"]
    for s in samples:
        image = mask = None
        errs: list[str] = []
        if s.image_path is not None:
            try:
                image = load_image(s.image_path)
            except Exception as e:  # corrupt file must not stop the scan
                errs.append(f"image {s.image_path.name}: {e}")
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
        if complete:
            try:
                records.append(build_record(s, mask, cfg))
            except Exception as e:
                ctx.load_errors[s.id] = f"feature extraction failed: {e}"
        for c in sample_checks:
            if complete or c.run_on_incomplete:
                issues.extend(c.run_sample(ctx, s, image, mask))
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
) -> PipelineResult:
    """Run pass 1 then pass 2; issues come back sorted by severity, then score (desc)."""
    records, issues, ctx = run_pass1(samples, checks, cfg, report_load_errors)
    issues += run_pass2(records, checks, ctx)
    issues.sort(key=lambda i: (-int(i.severity), -i.score, i.check_id, i.sample_id))
    return PipelineResult(list(samples), records, issues)
