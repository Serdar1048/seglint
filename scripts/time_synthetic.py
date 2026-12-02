#!/usr/bin/env python
"""Wall-time of `seglint check` on N synthetic samples for several --workers values.

The dataset is generated in a temporary directory outside the repository (tests/fixtures/
make_stat_geo.py, layout A) and deleted afterwards. Prints one JSON object with the timings and
machine info (this is where the numbers in docs/checks.md come from). Not part of CI.

    python scripts/time_synthetic.py --n 10000 --workers 1 8
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=10000, help="total number of samples")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from tests.fixtures.make_stat_geo import TG_INJECTIONS, make_stat_geo_dataset

    n_inject = sum(n for n, _ in TG_INJECTIONS.values())
    tmp = Path(tempfile.mkdtemp(prefix="seglint_timing_"))
    result: dict = {
        "n_samples": args.n,
        "machine": {
            "cpu_count": os.cpu_count(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
        },
        "wall_seconds": {},
        "note": "one untimed warm-up run first; json report written in every run",
    }
    try:
        t = time.perf_counter()
        gt = make_stat_geo_dataset(tmp / "ds", seed=args.seed, n_clean=args.n - n_inject)
        result["generation_seconds"] = round(time.perf_counter() - t, 1)
        assert gt.n_samples + 2 >= args.n  # + the two dataset-level pseudo ids
        exe = Path(sys.executable).parent / ("seglint.exe" if os.name == "nt" else "seglint")
        issue_counts = set()

        def run_cli(w: int, out: Path):
            return subprocess.run(
                [str(exe), "check", str(tmp / "ds"), "--workers", str(w), "--json", str(out), "-q"],
                capture_output=True,
                text=True,
            )

        run_cli(max(args.workers), tmp / "warmup.json")  # untimed: warms the file cache
        for w in args.workers:
            out = tmp / f"report_w{w}.json"
            t = time.perf_counter()
            proc = run_cli(w, out)
            dt = time.perf_counter() - t
            if proc.returncode not in (0, 1):
                sys.exit(f"seglint failed (exit {proc.returncode}): {proc.stderr[-500:]}")
            result["wall_seconds"][str(w)] = round(dt, 1)
            rep = json.loads(out.read_text(encoding="utf-8"))
            issue_counts.add(json.dumps(rep["issues"], sort_keys=True))
            result["n_issues"] = rep["summary"]["n_issues"]
        result["identical_issues_across_workers"] = len(issue_counts) == 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
