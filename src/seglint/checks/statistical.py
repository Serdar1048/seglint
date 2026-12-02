"""Statistical checks T001-T004.

T001 runs per sample on the extracted features; T002-T004 are dataset scope (pass 2) and only
read SampleRecords. Dataset-level findings are not tied to one file, so their `sample_id` is a
pseudo id: `split:<name>` or `split:<name>/class:<id>` (`dataset/class:<id>` without splits).
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from seglint.checks._robust import robust_z
from seglint.checks.base import BaseCheck, register
from seglint.models import Issue, Severity


def _split_name(split: str | None) -> str:
    return split if split else ""


def _pseudo_id(split: str, cls: int | None = None) -> str:
    base = f"split:{split}" if split else "dataset"
    return base if cls is None else f"{base}/class:{cls}"


def _pseudo(check: BaseCheck, split: str, message: str, score: float, cls=None, **data) -> Issue:
    return Issue(
        check.id,
        check.default_severity,
        _pseudo_id(split, cls),
        split or None,
        message,
        max(0.0, min(1.0, score)),
        data,
    )


@register
class T001(BaseCheck):
    id = "T001"
    default_severity = Severity.WARNING

    def run_record(self, ctx, record):
        if ctx.config.allow_empty_masks:
            return []
        bg = ctx.config.background_index
        if any(n > 0 and c != bg for c, n in record.class_pixel_counts.items()):
            return []
        return [
            self.issue(
                record,
                "mask has no foreground pixels (only background/ignore); suspicious unless "
                "negative samples are intentional (allow_empty_masks)",
                1.0,
            )
        ]


def _fg_share(ctx, record) -> float | None:
    """Share of the image covered by foreground classes (everything except background and
    ignore); None when there is no background class (dense labelling: not meaningful)."""
    bg = ctx.config.background_index
    if bg < 0 or not record.valid_labels:
        return None
    fg = sum(n for c, n in record.class_pixel_counts.items() if c != bg)
    return fg / record.fine_area if record.fine_area else None


@register
class T005(BaseCheck):
    """Near-empty mask: foreground covers 0 < share < near_empty_info_frac of the image.
    WARNING below near_empty_warn_frac, else INFO. Absolute (fixed) thresholds; T001 covers 0."""

    id = "T005"
    default_severity = Severity.WARNING

    def run_record(self, ctx, record):
        share = _fg_share(ctx, record)
        th = ctx.config.thresholds
        if share is None or share <= 0 or share >= th.near_empty_info_frac:
            return []
        fg_px = round(share * record.fine_area)
        return [
            self.issue(
                record,
                f"mask is almost empty: foreground covers {share:.4%} of the image "
                f"({fg_px} px); suspicious unless tiny objects are expected",
                1 - share / th.near_empty_info_frac,
                severity=Severity.WARNING if share < th.near_empty_warn_frac else Severity.INFO,
                foreground_frac=share,
                foreground_px=fg_px,
                threshold=th.near_empty_info_frac,
                warn_threshold=th.near_empty_warn_frac,
            )
        ]


@register
class T006(BaseCheck):
    """Mask covers (almost) the whole image: foreground share >= full_mask_info_frac. WARNING from
    full_mask_warn_frac, else INFO. Absolute (fixed) thresholds."""

    id = "T006"
    default_severity = Severity.WARNING

    def run_record(self, ctx, record):
        share = _fg_share(ctx, record)
        th = ctx.config.thresholds
        if share is None or share < th.full_mask_info_frac:
            return []
        return [
            self.issue(
                record,
                f"mask covers {share:.1%} of the image; suspicious (is the background missing?)",
                0.5
                + 0.5
                * min(
                    1.0, (share - th.full_mask_info_frac) / max(1e-9, 1 - th.full_mask_info_frac)
                ),
                severity=Severity.WARNING if share >= th.full_mask_warn_frac else Severity.INFO,
                foreground_frac=share,
                threshold=th.full_mask_info_frac,
                warn_threshold=th.full_mask_warn_frac,
            )
        ]


def _class_universe(ctx, records) -> list[int]:
    seen = {c for r in records for c in r.class_pixel_counts}
    return sorted(seen | set(ctx.config.classes))


@register
class T002(BaseCheck):
    id = "T002"
    default_severity = Severity.WARNING
    scope = "dataset"

    def run_dataset(self, ctx, records):
        recs = [r for r in records if r.valid_labels]
        if not recs:
            return []
        th = ctx.config.thresholds
        per_split: dict[str, Counter] = {}
        for r in recs:
            per_split.setdefault(_split_name(r.split), Counter()).update(r.class_pixel_counts)
        classes = _class_universe(ctx, recs)
        issues: list[Issue] = []
        for c in classes:  # declared classes that never appear anywhere: one finding
            if all(o.get(c, 0) == 0 for o in per_split.values()):
                msg = f"declared class {c} never appears in the dataset (suspicious)"
                issues.append(_pseudo(self, "", msg, 1.0, c, pixels=0, fraction=0.0))
        for split, counts in sorted(per_split.items()):
            total = sum(counts.values())
            for c in classes:
                px = counts.get(c, 0)
                elsewhere = [s for s, o in per_split.items() if s != split and o.get(c, 0) > 0]
                where = f"split {split!r}" if split else "the dataset"
                if px == 0:
                    if elsewhere:
                        names = ", ".join(repr(s) for s in sorted(elsewhere))
                        msg = f"class {c} never appears in {where} (present in: {names})"
                        issues.append(
                            _pseudo(
                                self, split, msg + " (suspicious)", 1.0, c, pixels=0, fraction=0.0
                            )  # fmt: skip
                        )
                    continue
                frac = px / total if total else 0.0
                limit = th.for_class(c, "rare_class_pixel_frac")
                if frac < limit:
                    score = 0.5 + 0.5 * min(1.0, 1 - frac / limit)
                    issues.append(
                        _pseudo(
                            self,
                            split,
                            f"class {c} is very rare in {where}: {frac:.3%} of labelled pixels "
                            f"(limit {limit:.3%}) (suspicious)",
                            score,
                            c,
                            pixels=px,
                            fraction=frac,
                        )
                    )
        return issues


def resolution_outliers(records, th) -> tuple[dict[int, list[str]], dict[int, float], tuple]:
    """Indices of records whose image size/aspect is a robust outlier, the features that made
    them one, their worst |z|, and the median (width, height)."""
    if len(records) < 3:
        return {}, {}, (0, 0)
    h = np.array([r.height for r in records], dtype=np.float64)
    w = np.array([r.width for r in records], dtype=np.float64)
    feats = {"area": np.log(h * w), "aspect": np.log(w / h)}
    min_dev = math.log1p(th.resolution_min_rel_dev)
    flagged: dict[int, list[str]] = {}
    worst: dict[int, float] = {}
    for name, x in feats.items():
        z = robust_z(x)
        dev = np.abs(x - np.median(x))
        for i in np.flatnonzero((np.abs(z) > th.resolution_mad_z) & (dev >= min_dev)):
            flagged.setdefault(int(i), []).append(name)
            worst[int(i)] = max(worst.get(int(i), 0.0), float(abs(z[i])))
    return flagged, worst, (int(np.median(w)), int(np.median(h)))


@register
class T003(BaseCheck):
    """Resolution outliers. A PROFILE check: off by default; the resolution spread is reported
    as a dataset-profile fact instead (image size says nothing about mask quality)."""

    id = "T003"
    default_severity = Severity.INFO
    scope = "dataset"
    profile = True

    def run_dataset(self, ctx, records):
        if len(records) < 3:
            return []
        th = ctx.config.thresholds
        flagged, worst, med = resolution_outliers(records, th)
        return [
            self.issue(
                records[i],
                f"resolution {records[i].width}x{records[i].height} is an outlier "
                f"({'/'.join(names)}; median {med[0]}x{med[1]})",
                worst[i] / (2 * th.resolution_mad_z),
                width=records[i].width,
                height=records[i].height,
                median_size=list(med),
                robust_z=worst[i],
            )
            for i, names in sorted(flagged.items())
        ]


@register
class T004(BaseCheck):
    """Class-mix drift of a split against `train` (or, without a train split, the other splits).

    A split is reported when a Welch z-test on per-sample class fractions is significant for some
    class (|z| > split_drift_z) and the pooled class distributions also differ by more than
    split_drift_min_tv in total variation, so huge datasets do not flag trivial shifts.
    """

    id = "T004"
    default_severity = Severity.INFO
    scope = "dataset"

    def run_dataset(self, ctx, records):
        th = ctx.config.thresholds
        recs = [
            r for r in records if r.valid_labels and r.split and sum(r.class_pixel_counts.values())
        ]
        by_split: dict[str, list] = {}
        for r in recs:
            by_split.setdefault(r.split, []).append(r)
        if len(by_split) < 2:
            return []
        classes = sorted({c for r in recs for c in r.class_pixel_counts})

        def fractions(rs) -> np.ndarray:
            f = np.zeros((len(rs), len(classes)))
            for i, r in enumerate(rs):
                tot = sum(r.class_pixel_counts.values())
                for j, c in enumerate(classes):
                    f[i, j] = r.class_pixel_counts.get(c, 0) / tot
            return f

        issues = []
        for split, rs in sorted(by_split.items()):
            if split == "train" and "train" in by_split:
                continue  # train is the reference
            ref_names = (
                ["train"] if "train" in by_split else sorted(s for s in by_split if s != split)
            )
            ref = [r for s in ref_names for r in by_split[s]]
            if len(rs) < th.min_split_samples or len(ref) < th.min_split_samples:
                continue
            fa, fb = fractions(rs), fractions(ref)
            se = np.sqrt(fa.var(axis=0, ddof=1) / len(fa) + fb.var(axis=0, ddof=1) / len(fb))
            diff = fa.mean(axis=0) - fb.mean(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                z = np.where(se > 0, diff / se, np.where(diff != 0, np.inf, 0.0))
            pooled_a = np.array(
                [sum(r.class_pixel_counts.get(c, 0) for r in rs) for c in classes], float
            )
            pooled_b = np.array(
                [sum(r.class_pixel_counts.get(c, 0) for r in ref) for c in classes], float
            )
            p, q = pooled_a / pooled_a.sum(), pooled_b / pooled_b.sum()
            tv = float(np.abs(p - q).sum() / 2)
            top = int(np.argmax(np.abs(z)))
            zmax = float(abs(z[top]))
            if zmax <= th.split_drift_z or tv <= th.split_drift_min_tv:
                continue
            issues.append(
                _pseudo(
                    self,
                    split,
                    f"class distribution of split {split!r} differs from "
                    f"{'/'.join(repr(s) for s in ref_names)} (total variation {tv:.3f}; largest "
                    f"shift: class {classes[top]}, {q[top]:.2%} -> {p[top]:.2%}, z={zmax:.1f})",
                    min(1.0, zmax / (2 * th.split_drift_z)),
                    tv=tv,
                    z=zmax,
                    reference=ref_names,
                    fractions={str(c): float(p[i]) for i, c in enumerate(classes)},
                    reference_fractions={str(c): float(q[i]) for i, c in enumerate(classes)},
                )
            )
        return issues
