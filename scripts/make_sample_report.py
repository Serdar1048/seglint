"""Regenerate docs/sample_report.html from `seglint demo` (synthetic data only, no real images).

Run after any change to the checks or the report:

    python scripts/make_sample_report.py
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="seglint-sample-") as tmp:
        cmd = [sys.executable, "-c", "from seglint.cli import app; app()", "demo", "--out", tmp]
        subprocess.run(cmd, check=True)
        dst = ROOT / "docs" / "sample_report.html"
        shutil.copyfile(Path(tmp) / "report.html", dst)
    size = dst.stat().st_size
    print(f"wrote {dst.relative_to(ROOT)} ({size / 1e6:.2f} MB)")
    if size >= 2_000_000:
        raise SystemExit("sample report is 2 MB or larger; keep it small")


if __name__ == "__main__":
    main()
