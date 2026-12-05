#!/usr/bin/env python
"""Median wall time per stage of `seglint check` + report, over several runs on one dataset.

Each run calls seglint.check() and Result.write_report() (the report goes to a temporary folder
and is deleted). Stages come from Result.timing (time.perf_counter): discovery, pass 1, pass 2,
total scan, report writing. Prints a Markdown table with the median of each stage and the machine
info; --json also writes the raw numbers. One machine, one setup: not a general speed claim.

    python scripts/time_report.py <ISIC_ROOT> --mask-suffix _segmentation --binary --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
from pathlib import Path

STAGES = (
    ("discovery_s", "discovery"),
    ("pass1_s", "pass 1"),
    ("pass2_s", "pass 2"),
    ("total_s", "total scan"),
    ("report_s", "report writing"),
)


def machine_info(workers: int) -> dict:
    return {
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "workers": workers,
    }


def summarize(runs: list[dict]) -> dict:
    """Median and range of every stage over the runs (seconds)."""
    out = {}
    for key, _ in STAGES:
        vals = [r[key] for r in runs if key in r]
        if vals:
            out[key] = {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}
    return out


def to_markdown(label: str, n_samples: int, runs: list[dict], machine: dict) -> str:
    summary = summarize(runs)
    lines = [
        f"### {label}: {n_samples} samples, {len(runs)} runs",
        "",
        "| stage | median (s) | min (s) | max (s) |",
        "|---|---:|---:|---:|",
    ]
    for key, name in STAGES:
        if key in summary:
            s = summary[key]
            lines.append(f"| {name} | {s['median']:.2f} | {s['min']:.2f} | {s['max']:.2f} |")
    lines += [
        "",
        f"Machine: {machine['os']}; {machine['cpu_count']} logical CPU cores; "
        f"{machine['processor'] or 'processor unknown'}; Python {machine['python']}; "
        f"workers {machine['workers']}.",
    ]
    return "\n".join(lines) + "\n"


def run_once(path: Path, kwargs: dict, budget: int | None) -> dict:
    import seglint

    res = seglint.check(path, budget=budget, **kwargs)
    with tempfile.TemporaryDirectory(prefix="seglint_time_") as tmp:
        res.write_report(Path(tmp) / "report.html")
    return dict(res.timing)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--label", default=None, help="name in the table (default: folder name)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--binary", action="store_true")
    ap.add_argument("--mask-suffix", default=None)
    ap.add_argument("--ignore-index", type=int, default=None)
    ap.add_argument("--classes", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None, help="also write the raw numbers here")
    args = ap.parse_args(argv)

    kwargs: dict = {"workers": args.workers, "binary": args.binary}
    if args.mask_suffix is not None:
        kwargs["mask_suffix"] = args.mask_suffix
    if args.ignore_index is not None:
        kwargs["ignore_index"] = args.ignore_index
    if args.classes is not None:
        kwargs["classes"] = args.classes
    runs = [run_once(args.path, kwargs, args.budget) for _ in range(args.runs)]
    machine = machine_info(args.workers)
    label = args.label or args.path.name
    n = int(runs[0]["n_samples"]) if runs else 0
    sys.stdout.write(to_markdown(label, n, runs, machine))
    if args.json is not None:
        data = {"label": label, "n_samples": n, "machine": machine, "runs": runs,
                "summary": summarize(runs)}  # fmt: skip
        args.json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
