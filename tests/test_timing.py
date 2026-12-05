"""Stage timing: present, finite, never negative, out of every comparison, and silent with -q."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import seglint
from seglint.cli import app, timing_line

from .conftest import write_pair

runner = CliRunner()
STAGES = ("discovery_s", "pass1_s", "pass2_s", "total_s")


def _dataset(root, n=6):
    for k in range(n):
        m = np.zeros((16, 16), np.uint8)
        m[3 : 8 + k % 3, 4:10] = 1
        write_pair(root / "images", root / "masks", f"s{k}", mask=m)
    return root


def _finite(v):
    return isinstance(v, float) and math.isfinite(v) and v >= 0


def test_timing_fields_exist_and_are_finite(tmp_path):
    res = seglint.check(_dataset(tmp_path / "d"), workers=1)
    t = res.timing
    assert all(_finite(t[k]) for k in STAGES), t
    assert t["workers"] == 1 and t["n_samples"] == 6
    assert t["total_s"] >= t["pass1_s"] and t["total_s"] >= t["pass2_s"]
    assert "report_s" not in t
    res.write_report(tmp_path / "r.html")
    assert _finite(res.timing["report_s"])
    html = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert 'id="timing"' in html and f"scanned in {t['total_s']:.1f} s" in html


def test_timing_never_changes_the_findings_or_a_comparison(tmp_path):
    root = _dataset(tmp_path / "d")
    a, b = seglint.check(root), seglint.check(root)
    a.timing["total_s"] = 1e9  # a different time must not make the results differ
    assert a.findings == b.findings and a._pipeline == b._pipeline
    assert a.to_json() == b.to_json() and "total_s" not in a.to_json()


def test_timing_line_and_quiet(tmp_path):
    root = _dataset(tmp_path / "d")
    r = runner.invoke(app, ["check", str(root), "--report", str(tmp_path / "r.html")])
    assert r.exit_code == 0, r.output
    line = [x for x in r.output.splitlines() if x.startswith("Scanned 6 samples in ")]
    assert len(line) == 1 and line[0].endswith(" s") and "(1 worker); report written in " in line[0]
    q = runner.invoke(app, ["check", str(root), "-q", "--report", str(tmp_path / "q.html")])
    assert q.exit_code == 0 and "Scanned" not in q.output
    no_report = {"n_samples": 2594, "workers": 8, "total_s": 41.24}
    assert timing_line(no_report) == "Scanned 2594 samples in 41.2 s (8 workers)"
    assert timing_line({**no_report, "report_s": 3.06}).endswith("; report written in 3.1 s")


def _script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "time_report.py"
    if not path.exists():  # scripts/ is not in the source archive (sdist)
        pytest.skip("needs the repository's scripts/ folder")
    spec = importlib.util.spec_from_file_location("time_report", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_time_report_script_prints_medians_and_machine(tmp_path, capsys):
    tr = _script()
    runs = [{"discovery_s": d, "pass1_s": 2.0 * d, "total_s": 3.0 * d} for d in (1.0, 3.0, 2.0)]
    md = tr.to_markdown("x", 10, runs, tr.machine_info(4))
    assert (
        "| discovery | 2.00 | 1.00 | 3.00 |" in md and "| total scan | 6.00 | 3.00 | 9.00 |" in md
    )
    assert "report writing" not in md and "workers 4." in md and "logical CPU cores" in md
    out = tmp_path / "t.json"
    assert tr.main([str(_dataset(tmp_path / "d")), "--runs", "2", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("### d: 6 samples, 2 runs") and "| report writing |" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["runs"]) == 2 and data["summary"]["total_s"]["median"] >= 0
