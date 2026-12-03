"""Majority notice: a relative check flagging more than 20% of the samples warns (notice only)."""

import json
from types import SimpleNamespace

import numpy as np
from typer.testing import CliRunner

from seglint.cli import app
from seglint.config import Config
from seglint.models import Issue, Sample, Severity
from seglint.pipeline import PipelineResult
from seglint.review import majority_warnings

from .conftest import write_pair

runner = CliRunner()


def _result(n: int, flagged: dict[str, int]) -> PipelineResult:
    samples = [Sample(f"s{i:03d}", None, None, None) for i in range(n)]
    records = [SimpleNamespace(valid_labels=True) for _ in range(n)]
    issues = []
    for cid, k in flagged.items():
        tier = {"tier": "relative"} if cid in ("G002", "G003") else {}
        issues += [Issue(cid, Severity.INFO, f"s{i:03d}", None, "x", 0.5, tier) for i in range(k)]
    return PipelineResult(samples, records, issues)


def test_silent_at_or_below_twenty_percent_warns_above():
    assert majority_warnings(_result(100, {"R001": 20}), Config()) == []  # exactly 20%: silent
    w = majority_warnings(_result(100, {"R001": 21, "R002": 5}), Config())
    assert [x["check"] for x in w] == ["R001"]
    assert w[0]["n_flagged"] == 21 and w[0]["n_samples"] == 100 and w[0]["threshold"] == 0.20
    assert "R001 flagged 21% of the samples" in w[0]["message"]
    assert "What is normal in this dataset" in w[0]["message"]


def test_relative_tiers_of_g002_g003_count_absolute_findings_do_not():
    res = _result(100, {"G003": 30})
    res.issues += [Issue("T006", Severity.WARNING, f"s{i:03d}", None, "x", 1.0) for i in range(90)]
    w = majority_warnings(res, Config())
    assert [x["check"] for x in w] == ["G003 (relative tier)"]  # T006 is absolute: no notice


def test_no_notice_when_relative_checks_are_skipped_for_small_datasets():
    assert majority_warnings(_result(40, {"R001": 40}), Config()) == []  # < 50 samples


def test_threshold_is_configurable():
    cfg = Config()
    cfg.thresholds.majority_warn_fraction = 0.5
    assert majority_warnings(_result(100, {"R001": 40}), cfg) == []


def _mostly_full(root, n_full=45, n_normal=15):
    """A synthetic dataset where 75% of the masks (almost) fill the image: a majority defect.

    With the logit scale of R001 (v0.1.1) an exact 50/50 mix flags nothing (the near-full masks
    spread out on that scale and widen the normal range); at 75% the untouched minority becomes
    extreme and R001 passes the 20% notice threshold (measured: 16 of 60)."""
    img, msk = root / "images", root / "masks"
    rng = np.random.default_rng(0)
    for i in range(n_full):  # (almost) image-filling masks, 0-2 px margins: area 77%-100%
        m = np.zeros((32, 32), np.uint8)
        a, b, c, d = (int(x) for x in rng.integers(0, 3, size=4))
        m[a : 32 - b, c : 32 - d] = 1
        write_pair(img, msk, f"full{i:02d}", mask=m, size=(32, 32))
    for i in range(n_normal):
        m = np.zeros((32, 32), np.uint8)
        r = int(rng.integers(5, 8))
        m[16 - r : 16 + r, 16 - r : 16 + r] = 1
        write_pair(img, msk, f"norm{i:02d}", mask=m, size=(32, 32))
    return root


def test_mostly_full_dataset_triggers_the_r001_notice_without_changing_findings(tmp_path):
    root = _mostly_full(tmp_path / "ds")
    out = tmp_path / "o.json"
    r = runner.invoke(app, ["check", str(root), "--json", str(out)])
    data = json.loads(out.read_text())
    assert any(w["check"] == "R001" and w["kind"] == "majority" for w in data["warnings"])
    assert "R001 flagged" in r.output and "warning:" in r.output
    # notice only: the same findings and exit code without it
    cfg = tmp_path / "seglint.toml"
    cfg.write_text("[thresholds]\nmajority_warn_fraction = 1.0\n", encoding="utf-8")
    out2 = tmp_path / "o2.json"
    r2 = runner.invoke(app, ["check", str(root), "--json", str(out2), "--config", str(cfg)])
    data2 = json.loads(out2.read_text())
    assert data2["warnings"] == []
    assert data2["summary"]["by_check"] == data["summary"]["by_check"]
    assert r2.exit_code == r.exit_code


def test_notice_is_shown_at_the_top_of_the_report(tmp_path):
    root = _mostly_full(tmp_path / "ds")
    rep = tmp_path / "r.html"
    r = runner.invoke(app, ["check", str(root), "--report", str(rep)])
    assert r.exit_code in (0, 1), r.output
    html = rep.read_text(encoding="utf-8")
    assert 'id="majority-warning"' in html and "R001 flagged" in html
    assert html.index('id="majority-warning"') < html.index('id="normal"')
