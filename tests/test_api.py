"""Python API: same findings and JSON as the CLI, a small stable public surface."""

import json

import pytest
from typer.testing import CliRunner

import seglint
from seglint._toml import tomllib
from seglint.cli import app
from seglint.demo import build_dataset

runner = CliRunner()

PUBLIC = [
    "Calibration",
    "Finding",
    "Result",
    "SeglintError",
    "Severity",
    "__version__",
    "calibrate",
    "check",
]


@pytest.fixture(scope="module")
def demo_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("api") / "data"
    build_dataset(root, seed=0)
    return root


def _key(i):
    return (i["check_id"], i["severity"], i["sample_id"], round(i["score"], 9))


def test_public_surface_is_fixed():
    assert sorted(seglint.__all__) == sorted(PUBLIC)
    assert all(hasattr(seglint, n) for n in PUBLIC)
    assert isinstance(seglint.__version__, str)


def test_api_and_cli_give_the_same_findings_and_json(demo_root, tmp_path):
    out = tmp_path / "cli.json"
    r = runner.invoke(app, ["check", str(demo_root), "--json", str(out), "--budget", "5"])
    assert r.exit_code == 1, r.output  # the demo has ERROR findings
    cli = json.loads(out.read_text())
    res = seglint.check(demo_root, budget=5)
    assert res.failed and res.layout == "A"
    api = json.loads(res.to_json())
    assert sorted(map(_key, api["issues"])) == sorted(map(_key, cli["issues"]))
    assert api.keys() == cli.keys()
    assert api["summary"] == cli["summary"] and api["budget"] == cli["budget"]
    assert api["dataset_normal"] == cli["dataset_normal"] and api["warnings"] == cli["warnings"]


def test_result_accessors(demo_root, tmp_path):
    res = seglint.check(demo_root, select=["S", "T"], fail_on="warning")
    s = res.summary
    assert s["n_samples"] == res.n_samples == 56 and s["fail_on"] == "WARNING"
    assert set(s["by_check"]) <= {"S001", "S003", "T001", "T005", "T006"}
    assert {a["check"] for a in s["absolute_by_kind"]} == {"S001", "S003", "T001", "T006"}
    assert all(isinstance(f, seglint.Finding) for f in res.findings)
    assert "border_touch" in res.dataset_profile and res.budget is None
    info = res.write_report(tmp_path / "r.html")
    assert (tmp_path / "r.html").is_file() and info["file_bytes"] > 0
    res.to_json(tmp_path / "r.json")
    assert json.loads((tmp_path / "r.json").read_text())["summary"]["n_samples"] == 56


def test_sensitivity_none_keeps_the_configured_k_and_strict_changes_it(demo_root):
    assert seglint.check(demo_root).dataset_normal["k"] == 3.5
    assert seglint.check(demo_root, sensitivity="strict").dataset_normal["k"] == 2.5
    b = seglint.check(demo_root, sensitivity="strict", budget=3)  # budget wins, as in the CLI
    assert b.dataset_normal["k"] == 3.5


def test_calibrate_writes_a_valid_toml_and_keeps_the_user_part(demo_root, tmp_path):
    cal = seglint.calibrate(demo_root, sensitivity="relaxed")
    d = cal.to_dict()
    assert d["n_samples"] == 56 and d["k"] == 5.0 and d["sensitivity"] == "relaxed"
    out = tmp_path / "seglint.toml"
    cal.write_toml(out)
    assert tomllib.loads(out.read_text())["calibrated"]["thresholds"]["relative_k"] == 5.0
    out.write_text("# my note\n" + out.read_text(), encoding="utf-8")
    cal.write_toml(out)  # rewrite: the user part above the marker survives
    assert out.read_text().startswith("# my note")
    foreign = tmp_path / "other.toml"
    foreign.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(seglint.SeglintError):
        cal.write_toml(foreign)
    cal.write_toml(foreign, force=True)


def test_calibration_to_toml_returns_the_text_without_writing(demo_root, tmp_path):
    cal = seglint.calibrate(demo_root, sensitivity="relaxed")
    text = cal.to_toml()
    assert text == cal.to_dict()["toml"]
    assert tomllib.loads(text)["calibrated"]["thresholds"]["relative_k"] == 5.0
    assert not list(tmp_path.iterdir())  # nothing written


def test_usage_errors_raise_seglint_error(tmp_path):
    with pytest.raises(seglint.SeglintError):
        seglint.check(tmp_path / "missing")
    with pytest.raises(seglint.SeglintError):
        seglint.check(tmp_path, fail_on="loud")
    with pytest.raises(seglint.SeglintError):
        seglint.check(tmp_path, format="tiff")


def test_cli_version_flag():
    r = runner.invoke(app, ["--version"])
    assert r.exit_code == 0 and r.output.strip() == f"seglint {seglint.__version__}"
