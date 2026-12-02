"""G004/T003 are dataset-profile facts, not findings, unless explicitly turned on."""

import json

import numpy as np
from typer.testing import CliRunner

from seglint.checks.base import get_checks
from seglint.cli import app
from seglint.config import Config
from seglint.loaders.png_masks import discover
from seglint.pipeline import run_pipeline
from seglint.profile import dataset_profile, profile_lines

from .conftest import write_pair


def _border_dataset(root, n_touch=3, n_inside=1):
    """Masks touching the left border (n_touch) and fully inside (n_inside)."""
    img, msk = root / "images", root / "masks"
    for i in range(n_touch):
        m = np.zeros((32, 32), np.uint8)
        m[8:20, 0:12] = 1
        write_pair(img, msk, f"t{i}", mask=m, size=(32, 32))
    for i in range(n_inside):
        m = np.zeros((32, 32), np.uint8)
        m[10:20, 10:20] = 1
        write_pair(img, msk, f"in{i}", mask=m, size=(32, 32))
    return root


def test_profile_checks_are_off_by_default():
    ids = {c.id for c in get_checks()}
    assert "G004" not in ids and "T003" not in ids
    assert {"G004", "T003"} <= {c.id for c in get_checks(include_profile=True)}
    assert {c.id for c in get_checks(select=["G004"])} == {"G004"}  # exact id turns it on
    assert "G004" not in {c.id for c in get_checks(select=["G"])}  # a prefix does not


def test_profile_reports_border_share_and_resolution(tmp_path):
    root = _border_dataset(tmp_path)
    res = run_pipeline(discover(root).samples, get_checks(), Config())
    assert not [i for i in res.issues if i.check_id in ("G004", "T003")]
    prof = dataset_profile(res.records, Config())
    assert prof["border_touch"] == {"n_samples": 4, "n_touching": 3, "fraction": 0.75}
    assert prof["resolution"]["n_distinct_sizes"] == 1
    assert prof["resolution"]["most_common"] == [[32, 32, 4]]
    lines = profile_lines(prof)
    assert lines[0].startswith("75.0% of the masks touch the image border")
    assert any("may be cropped" in line for line in lines)  # > 50% gets the comment


def test_no_cropping_note_at_or_below_half(tmp_path):
    root = _border_dataset(tmp_path, n_touch=1, n_inside=3)
    res = run_pipeline(discover(root).samples, get_checks(), Config())
    prof = dataset_profile(res.records, Config())
    assert prof["border_touch"]["fraction"] == 0.25 and prof["notes"] == []


def test_cli_flag_and_config_turn_profile_checks_back_on(tmp_path):
    root = _border_dataset(tmp_path / "ds")
    out = tmp_path / "o.json"
    r = CliRunner().invoke(app, ["check", str(root), "--json", str(out)])
    assert r.exit_code == 0, r.output
    assert "G004" not in json.loads(out.read_text())["summary"]["by_check"]
    r = CliRunner().invoke(
        app, ["check", str(root), "--json", str(out), "--include-profile-checks"]
    )
    assert json.loads(out.read_text())["summary"]["by_check"]["G004"] == 3
    cfg = tmp_path / "seglint.toml"
    cfg.write_text("include_profile_checks = true\n", encoding="utf-8")
    r = CliRunner().invoke(app, ["check", str(root), "--json", str(out), "--config", str(cfg)])
    assert json.loads(out.read_text())["summary"]["by_check"]["G004"] == 3


def test_profile_in_stats_json_and_report_never_in_budget(tmp_path):
    root = _border_dataset(tmp_path / "ds")
    out = tmp_path / "s.json"
    r = CliRunner().invoke(app, ["stats", str(root), "--json", str(out)])
    assert r.exit_code == 0, r.output
    assert "touch the image border" in r.output
    assert json.loads(out.read_text())["profile"]["border_touch"]["n_touching"] == 3

    rep, js = tmp_path / "r.html", tmp_path / "c.json"
    r = CliRunner().invoke(
        app,
        ["check", str(root), "--report", str(rep), "--json", str(js), "--budget", "4",
         "--include-profile-checks"],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    html = rep.read_text(encoding="utf-8")
    assert 'id="profile"' in html and "75.0% of the masks touch the image border" in html
    data = json.loads(js.read_text())
    assert data["summary"]["by_check"]["G004"] == 3  # reported as findings when asked ...
    assert all("G004" not in row["checks"] for row in data["budget"]["rows"])  # ... never ranked
    assert data["dataset_normal"]["profile"]["border_touch"]["n_touching"] == 3


def test_g005_is_experimental_and_off_by_default(tmp_path):
    assert "G005" not in {c.id for c in get_checks()}
    assert "G005" not in {c.id for c in get_checks(select=["G005"])}  # needs --experimental
    assert "G005" in {c.id for c in get_checks(experimental=True)}
    root = _border_dataset(tmp_path / "ds")
    cfg = tmp_path / "seglint.toml"
    cfg.write_text("experimental = true\n", encoding="utf-8")
    r = CliRunner().invoke(
        app, ["check", str(root), "--config", str(cfg), "--explain-config"], terminal_width=200
    )
    assert r.exit_code == 0
    line = next(ln for ln in r.output.splitlines() if " experimental " in ln)
    assert "True" in line and "user config" in line
