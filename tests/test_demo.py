"""`seglint demo`: fast, deterministic, and its planted defects are reported by the expected
checks. This is a consistency test of the demo data, not a new detection claim."""

import hashlib
import json
import time

from typer.testing import CliRunner

from seglint.cli import app

runner = CliRunner()


def _run(out):
    t0 = time.time()
    r = runner.invoke(app, ["demo", "--out", str(out)])
    return r, time.time() - t0


def _digest(folder):
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*.png")):
        h.update(p.relative_to(folder).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def test_demo_runs_fast_and_writes_its_files(tmp_path):
    r, secs = _run(tmp_path / "d")
    assert r.exit_code == 0, r.output
    assert secs < 10
    for name in ("report.html", "results.json", "demo_answer_key.json"):
        assert (tmp_path / "d" / name).is_file()
    assert (tmp_path / "d" / "data" / "train" / "images").is_dir()
    assert "Planted defects" in r.output and "report:" in r.output


def test_every_planted_defect_is_reported_by_the_expected_check(tmp_path):
    r, _ = _run(tmp_path / "d")
    key = json.loads((tmp_path / "d" / "demo_answer_key.json").read_text())
    res = json.loads((tmp_path / "d" / "results.json").read_text())
    found = {(i["check_id"], i["sample_id"]) for i in res["issues"]}
    for i in res["issues"]:
        for k in ("sample_a", "sample_b"):
            if (i.get("data") or {}).get(k):
                found.add((i["check_id"], i["data"][k]))
    assert len(key["planted"]) == 10
    for p in key["planted"]:
        assert (p["expected_check"], p["sample_id"]) in found, p
    assert " NO " not in r.output  # the terminal summary marks every defect as reported


def test_no_finding_outside_the_planted_samples(tmp_path):
    _run(tmp_path / "d")
    key = json.loads((tmp_path / "d" / "demo_answer_key.json").read_text())
    planted = {p["sample_id"] for p in key["planted"]}
    planted |= {"train/img_010", "val/img_050"}  # second members of the planted pairs
    res = json.loads((tmp_path / "d" / "results.json").read_text())
    assert {i["sample_id"] for i in res["issues"]} <= planted


def test_demo_is_deterministic(tmp_path):
    _run(tmp_path / "a")
    _run(tmp_path / "b")
    assert _digest(tmp_path / "a" / "data") == _digest(tmp_path / "b" / "data")
    ia = json.loads((tmp_path / "a" / "results.json").read_text())["issues"]
    ib = json.loads((tmp_path / "b" / "results.json").read_text())["issues"]
    assert ia == ib
    assert (tmp_path / "a" / "demo_answer_key.json").read_text() == (
        tmp_path / "b" / "demo_answer_key.json"
    ).read_text()
