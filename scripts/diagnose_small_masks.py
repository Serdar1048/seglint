#!/usr/bin/env python
"""Which checks flag small masks more often, and what drives it (analysis only).

Runs seglint.check() with the default settings on one dataset, splits the samples into equal-count
bins by foreground share (foreground pixels / image pixels; ignore and background excluded), and
prints Markdown tables:

1. per bin: samples, median foreground share and pixels, the share of samples flagged by each
   check (WARNING, INFO), and the share flagged by any check;
2. G003 / G002 in each bin: how many samples have small holes / specks, their count, their size
   in pixels (median, p90, p99, on the grid the checks use);
3. what-if: how many G003 candidates (and how many reach the WARNING share rule) remain if only
   holes of at least 3, 5 or 10 px counted. Nothing is changed in seglint; the relative INFO tier
   is not recomputed for these rows.

    python scripts/diagnose_small_masks.py C:/datasets/isic2018 --mask-suffix _segmentation \
        --binary --workers 8 --label "ISIC 2018" >> bench_out/small_mask_diagnosis.md
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SEVERITIES = ("WARNING", "INFO")
WHAT_IF_MIN_HOLE = (3, 5, 10)


def foreground_share(record, background: int) -> tuple[float, int]:
    """(foreground pixels / image pixels, foreground pixels) of one record."""
    fg = sum(n for c, n in record.class_pixel_counts.items() if c != background)
    total = record.height * record.width
    return (fg / total if total else 0.0), fg


def equal_count_bins(values: list[float], n_bins: int = 5) -> list[int]:
    """Bin index (0 = smallest) per value; bins hold equal counts (+-1), ties broken by order."""
    order = np.argsort(np.asarray(values, dtype=np.float64), kind="stable")
    out = [0] * len(values)
    for b, chunk in enumerate(np.array_split(order, n_bins)):
        for i in chunk:
            out[int(i)] = b
    return out


def small_features(record, cfg) -> tuple[list[float], list[float], float]:
    """(small-hole sizes, speck sizes, class area) over the foreground classes, using the same
    view and limits as G003/G002."""
    from seglint.checks._limits import hole_limit, small_view, speckle_limit

    comps_by_cls, area, _, _ = small_view(record)
    holes, specks, class_area = [], [], 0.0
    for cls, comps in comps_by_cls.items():
        if cls == cfg.background_index:
            continue
        hl, sl = hole_limit(cfg, cls, area), speckle_limit(cfg, cls, area)
        holes += [a for c in comps for a in c.hole_areas if a <= hl]
        specks += [c.area for c in comps if c.area <= sl]
        class_area += sum(c.area for c in comps)
    return holes, specks, class_area


def what_if_holes(record, cfg, min_px: int) -> tuple[bool, bool]:
    """(still a G003 candidate, still at the WARNING share) if holes below `min_px` were ignored;
    per class, like G003."""
    from seglint.checks._limits import hole_limit, small_view

    comps_by_cls, area, _, _ = small_view(record)
    cand = warn = False
    for cls, comps in comps_by_cls.items():
        if cls == cfg.background_index or not comps:
            continue
        lim = hole_limit(cfg, cls, area)
        small = [a for c in comps for a in c.hole_areas if min_px <= a <= lim]
        if small:
            cand = True
            ca = sum(c.area for c in comps)
            th = cfg.thresholds.for_class(cls, "small_hole_warn_area_frac")
            warn |= bool(ca) and sum(small) / ca >= th
    return cand, warn


def _pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%" if d else "-"


def _q(values: list[float], q: float) -> str:
    return f"{np.percentile(values, q):.0f}" if values else "-"


def diagnose(result, n_bins: int = 5) -> dict:
    """All numbers of the report, from a seglint Result."""
    cfg = result.config
    recs = [r for r in result.records if r.valid_labels]
    shares = [foreground_share(r, cfg.background_index) for r in recs]
    bins = equal_count_bins([s for s, _ in shares], n_bins)
    flagged: dict[tuple[str, str], set[str]] = defaultdict(set)
    anyf: set[str] = set()
    for i in result.findings:
        ids = {i.sample_id} | ({i.data["sample_b"]} if "sample_b" in i.data else set())
        for sid in ids:
            flagged[(i.check_id, i.severity.name)].add(sid)
            anyf.add(sid)
    checks = sorted({c for c, _ in flagged})
    out = {"n": len(recs), "checks": checks, "bins": []}
    for b in range(n_bins):
        idx = [k for k, x in enumerate(bins) if x == b]
        ids = {recs[k].sample_id for k in idx}
        holes_n = specks_n = 0
        hole_sizes: list[float] = []
        speck_sizes: list[float] = []
        g003 = {s for sev in SEVERITIES for s in flagged[("G003", sev)]} & ids
        what_if = {m: [0, 0] for m in WHAT_IF_MIN_HOLE}
        for k in idx:
            h, s, _ = small_features(recs[k], cfg)
            holes_n += bool(h)
            specks_n += bool(s)
            hole_sizes += h
            speck_sizes += s
            if recs[k].sample_id in g003:
                for m in WHAT_IF_MIN_HOLE:
                    c, w = what_if_holes(recs[k], cfg, m)
                    what_if[m][0] += c
                    what_if[m][1] += w
        out["bins"].append(
            {
                "n": len(idx),
                "share_lo": min(shares[k][0] for k in idx) if idx else 0.0,
                "share_hi": max(shares[k][0] for k in idx) if idx else 0.0,
                "median_px": float(np.median([shares[k][1] for k in idx])) if idx else 0.0,
                "rates": {
                    (c, sev): len(flagged[(c, sev)] & ids) for c in checks for sev in SEVERITIES
                },
                "any": len(anyf & ids),
                "g003": len(g003),
                "g003_warn": len(flagged[("G003", "WARNING")] & ids),
                "holes_samples": holes_n,
                "hole_sizes": hole_sizes,
                "specks_samples": specks_n,
                "speck_sizes": speck_sizes,
                "g002": len({s for sev in SEVERITIES for s in flagged[("G002", sev)]} & ids),
                "what_if": what_if,
            }
        )
    return out


def to_markdown(label: str, d: dict) -> str:
    L = [
        f"## {label}: {d['n']} samples in {len(d['bins'])} equal-count bins by foreground share",
        "",
    ]
    head = ["bin", "samples", "foreground share", "median fg px", "any check"]
    cols = [
        (c, s)
        for c in d["checks"]
        for s in SEVERITIES
        if any(b["rates"][(c, s)] for b in d["bins"])
    ]
    L.append("| " + " | ".join(head + [f"{c} {s[0]}" for c, s in cols]) + " |")
    L.append("|" + "---|" * (len(head) + len(cols)))
    for k, b in enumerate(d["bins"]):
        row = [
            str(k + 1),
            str(b["n"]),
            f"{b['share_lo']:.4f}-{b['share_hi']:.4f}",
            f"{b['median_px']:.0f}",
            _pct(b["any"], b["n"]),
        ] + [_pct(b["rates"][c], b["n"]) for c in cols]
        L.append("| " + " | ".join(row) + " |")
    L += ["", "W = WARNING, I = INFO: share of the samples of the bin flagged by that check.", ""]
    L.append("### Small holes (G003) and specks (G002) per bin")
    L.append("")
    L.append(
        "| bin | samples with small holes | holes | hole px median / p90 / p99 | G003 flagged "
        "(WARNING) | samples with specks | specks | speck px median / p90 / p99 | G002 flagged |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|")
    for k, b in enumerate(d["bins"]):
        hs, ss = b["hole_sizes"], b["speck_sizes"]
        L.append(
            f"| {k + 1} | {b['holes_samples']} | {len(hs)} | {_q(hs, 50)} / {_q(hs, 90)} / "
            f"{_q(hs, 99)} | {b['g003']} ({b['g003_warn']}) | {b['specks_samples']} | {len(ss)} | "
            f"{_q(ss, 50)} / {_q(ss, 90)} / {_q(ss, 99)} | {b['g002']} |"
        )
    L += ["", "### What-if: G003 if only holes of at least N px counted (no threshold changed)", ""]
    cols_what_if = [
        f"still candidate (WARNING share) with holes >= {m} px" for m in WHAT_IF_MIN_HOLE
    ]
    L.append("| bin | G003 flagged now | " + " | ".join(cols_what_if) + " |")
    L.append("|---|---|" + "---|" * len(WHAT_IF_MIN_HOLE))
    for k, b in enumerate(d["bins"]):
        cells = [f"{b['what_if'][m][0]} ({b['what_if'][m][1]})" for m in WHAT_IF_MIN_HOLE]
        L.append(f"| {k + 1} | {b['g003']} ({b['g003_warn']}) | " + " | ".join(cells) + " |")
    L += [
        "",
        "Hole and speck sizes are pixels on the grid the checks use (true resolution when the "
        "pipeline confirmed small features there). The what-if columns count the samples G003 "
        "flags now that would keep at least one small hole of that size, and in brackets those "
        "whose remaining holes still reach the WARNING share; the relative INFO tier is not "
        "recomputed.",
        "",
    ]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--label", default=None)
    ap.add_argument("--bins", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--binary", action="store_true")
    ap.add_argument("--mask-suffix", default=None)
    ap.add_argument("--classes", type=Path, default=None)
    args = ap.parse_args(argv)
    import seglint

    kwargs: dict = {"workers": args.workers, "binary": args.binary}
    if args.mask_suffix is not None:
        kwargs["mask_suffix"] = args.mask_suffix
    if args.classes is not None:
        kwargs["classes"] = args.classes
    result = seglint.check(args.path, **kwargs)
    sys.stdout.write(to_markdown(args.label or args.path.name, diagnose(result, args.bins)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
