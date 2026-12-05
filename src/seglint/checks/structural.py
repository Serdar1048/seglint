"""Structural checks S001-S008 (S004 is emitted by the pipeline itself, see pipeline.py).

All of them report facts about files (presence, size, mode, format, class ids), phrased as
"suspicious" because the dataset may be using an unusual-but-intentional convention.
"""

from __future__ import annotations

import numpy as np

from seglint.checks.base import BaseCheck, register
from seglint.loaders.png_masks import LOSSY_FORMATS, inspect_mask, read_exif_orientation
from seglint.models import Severity

# PIL modes that carry class ids directly in a single channel.
SINGLE_CHANNEL_MODES = {"P", "L", "1", "I", "I;16", "I;16L", "I;16B"}
COLOR_MODES = {"RGB", "RGBA"}
MAX_LISTED_VALUES = 20


def _header(sample):
    """Mask header info, or None when it cannot be read (S004 already covers that)."""
    try:
        return inspect_mask(sample.mask_path)
    except Exception:
        return None


@register
class S001(BaseCheck):
    id = "S001"
    default_severity = Severity.ERROR
    run_on_incomplete = True

    def run_sample(self, ctx, sample, image, mask):
        if sample.mask_path is None and sample.ann_ref is None and sample.image_path is not None:
            msg = "image has no matching mask file (suspicious; other naming? see --mask-suffix)"
            return [self.issue(sample, msg, 1.0)]
        return []


@register
class S002(BaseCheck):
    id = "S002"
    default_severity = Severity.ERROR
    run_on_incomplete = True

    def run_sample(self, ctx, sample, image, mask):
        if sample.image_path is None and (sample.mask_path or sample.ann_ref) is not None:
            msg = "mask has no matching image file (orphan; other naming? see --mask-suffix)"
            return [self.issue(sample, msg, 1.0)]
        return []


@register
class S003(BaseCheck):
    id = "S003"
    default_severity = Severity.ERROR

    def run_sample(self, ctx, sample, image, mask):
        ih, iw = image.shape[:2]
        mh, mw = mask.shape[:2]
        if (ih, iw) == (mh, mw):
            return []
        data = {"image_size": [iw, ih], "mask_size": [mw, mh]}
        msg = f"image is {iw}x{ih} but mask is {mw}x{mh} (suspicious size mismatch)"
        if (mh, mw) == (iw, ih):
            msg += "; mask matches the image with width and height swapped (rotation/EXIF?)"
            data["transposed"] = True
        return [self.issue(sample, msg, 1.0, **data)]


@register
class S005(BaseCheck):
    id = "S005"
    default_severity = Severity.ERROR

    def run_sample(self, ctx, sample, image, mask):
        known = ctx.config.known_classes
        if known is None or mask.ndim != 2:  # no class list, or multichannel (see S006)
            return []
        info = _header(sample)
        if info is not None and info.format in LOSSY_FORMATS:
            return []  # compression noise creates bogus values; S008 already reports it
        vals, counts = np.unique(mask, return_counts=True)
        bad = {
            int(v): int(c)
            for v, c in zip(vals, counts, strict=True)
            if int(v) != ctx.config.ignore_index and int(v) not in known
        }
        if not bad:
            return []
        shown = sorted(bad)[:MAX_LISTED_VALUES]
        return [
            self.issue(
                sample,
                f"mask contains values outside the declared classes: {shown} (suspicious)",
                1.0,
                values=shown,
                pixels={str(v): bad[v] for v in shown},
                fraction=sum(bad.values()) / mask.size,
            )
        ]


@register
class S006(BaseCheck):
    id = "S006"
    default_severity = Severity.WARNING

    def run_sample(self, ctx, sample, image, mask):
        info = _header(sample)
        mode = info.mode if info else None
        if mode in COLOR_MODES and ctx.config.palette:
            return []  # color mask mapped through the palette
        if mask.ndim == 3 or (mode is not None and mode not in SINGLE_CHANNEL_MODES):
            shown = mode or f"{mask.shape[-1]} channels"
            hint = "pass --palette to map colors to classes" if mode in COLOR_MODES else ""
            return [
                self.issue(
                    sample,
                    f"unexpected mask mode {shown}; expected a single-channel/indexed mask. "
                    f"{hint}".strip(),
                    1.0,
                    mode=mode,
                )
            ]
        return []


@register
class S007(BaseCheck):
    id = "S007"
    default_severity = Severity.WARNING

    def run_sample(self, ctx, sample, image, mask):
        ih, iw = image.shape[:2]
        if ih == iw or mask.shape[:2] != (ih, iw):
            return []  # square images never change size; a mismatch is S003's business
        try:
            orientation = read_exif_orientation(sample.image_path)
        except Exception:
            return []
        if orientation not in (5, 6, 7, 8):
            return []
        return [
            self.issue(
                sample,
                f"image has EXIF orientation {orientation} (swaps width/height) but the mask "
                f"only matches the raw {iw}x{ih} size; mask may be misaligned (suspicious)",
                1.0,
                orientation=orientation,
                raw_size=[iw, ih],
            )
        ]


@register
class S008(BaseCheck):
    id = "S008"
    default_severity = Severity.WARNING

    def run_sample(self, ctx, sample, image, mask):
        info = _header(sample)
        if info is not None and info.format in LOSSY_FORMATS:
            return [
                self.issue(
                    sample,
                    f"mask is stored as {info.format}; lossy compression can corrupt class ids "
                    "(suspicious)",
                    1.0,
                    format=info.format,
                )
            ]
        return []
