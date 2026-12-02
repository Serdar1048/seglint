import json

import numpy as np
import pytest
from typer.testing import CliRunner

from seglint import __version__
from seglint.checks import base
from seglint.checks.base import BaseCheck, register, unregister
from seglint.cli import app
from seglint.models import Severity

from .conftest import write_pair

runner = CliRunner()


def test_version_command_prints_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"seglint {__version__}"


class _Flag(BaseCheck):
    """Flags samples whose id ends with 'bad1' at severity `level`."""

    id = "X800"
    level = Severity.WARNING

    def run_sample(self, ctx, sample, image, mask):
        if sample.id.endswith("bad1"):
            return [self.issue(sample, "flagged", 0.9, severity=type(self).level)]
        return []


@pytest.fixture
def flag():
    register(_Flag)
    _Flag.level = Severity.WARNING
    yield _Flag
    unregister("X800")
    assert "X800" not in base._REGISTRY


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "ds"
    for split in ("train", "val"):
        i, m = root / split / "images", root / split / "masks"
        write_pair(i, m, "good1")
        write_pair(i, m, "bad1", mask=np.full((16, 16), 2, np.uint8))
    return root


def test_clean_run_exit_0_and_json(dataset, tmp_path):
    out = tmp_path / "o.json"
    r = runner.invoke(app, ["check", str(dataset), "--json", str(out), "--select", "NOPE"])
    assert r.exit_code == 0, r.output
    rep = json.loads(out.read_text())
    assert rep["schema_version"] == 1
    assert rep["summary"]["n_samples"] == 4 and rep["summary"]["n_issues"] == 0
    assert rep["splits"] == {"train": 2, "val": 2}
    assert set(rep["class_stats"]["pixels"]) == {"0", "1", "2"}
    assert {"summary", "config", "issues", "class_stats", "splits"} <= set(rep)


def test_fail_on_thresholds_and_json_issues(dataset, tmp_path, flag):
    out = tmp_path / "o.json"
    args = ["check", str(dataset), "--select", "X800", "--json", str(out)]
    r = runner.invoke(app, args)  # WARNING issues, default fail-on=error
    assert r.exit_code == 0, r.output
    rep = json.loads(out.read_text())
    assert rep["summary"]["by_severity"]["WARNING"] == 2
    issue = rep["issues"][0]
    assert issue["check_id"] == "X800" and issue["sample_id"].endswith("bad1")
    assert issue["severity"] == "WARNING" and issue["split"] in ("train", "val")
    assert runner.invoke(app, [*args, "--fail-on", "warning"]).exit_code == 1
    flag.level = Severity.ERROR
    assert runner.invoke(app, args).exit_code == 1
    assert runner.invoke(app, [*args, "--ignore", "X800"]).exit_code == 0
    assert runner.invoke(app, [*args, "-q"]).exit_code == 1


def test_corrupt_file_reported_as_s004(dataset, tmp_path):
    (dataset / "train" / "images" / "good1.png").write_bytes(b"junk")
    out = tmp_path / "o.json"
    r = runner.invoke(app, ["check", str(dataset), "--json", str(out), "--select", "S"])
    assert r.exit_code == 1
    rep = json.loads(out.read_text())
    assert [i["check_id"] for i in rep["issues"]] == ["S004"]
    # train/val hold identical images by construction: L001 is expected, so ignore it as well
    assert runner.invoke(app, ["check", str(dataset), "--ignore", "S004,L001"]).exit_code == 0


@pytest.mark.parametrize(
    "extra",
    [["--format", "coco"], ["--fail-on", "bogus"], ["--layout", "Q"], ["--config", "missing.toml"]],
)
def test_usage_errors_exit_2(dataset, extra):
    assert runner.invoke(app, ["check", str(dataset), *extra]).exit_code == 2


def test_missing_path_and_bad_config_exit_2(tmp_path):
    assert runner.invoke(app, ["check", str(tmp_path / "nope")]).exit_code == 2
    (tmp_path / "seglint.toml").write_text("bogus = 1")
    assert runner.invoke(app, ["check", str(tmp_path)]).exit_code == 2


def test_images_masks_flags_classes_palette(tmp_path):
    write_pair(tmp_path / "i", tmp_path / "m", "p", mask_name="p_mask")
    (tmp_path / "classes.json").write_text('{"0": "bg", "1": "fg"}')
    (tmp_path / "pal.json").write_text('{"1": [255, 0, 0]}')
    base_args = ["--images", str(tmp_path / "i"), "--masks", str(tmp_path / "m")]
    r = runner.invoke(
        app,
        [
            "check",
            *base_args,
            "--classes",
            str(tmp_path / "classes.json"),
            "--palette",
            str(tmp_path / "pal.json"),
            "--mask-suffix",
            "_mask",
            "--ignore-index",
            "254",
            "--binary",
            "--report",
            str(tmp_path / "r.html"),
        ],
    )
    assert r.exit_code == 0, r.output
    (tmp_path / "bad.json").write_text("{")
    r = runner.invoke(app, ["check", *base_args, "--classes", str(tmp_path / "bad.json")])
    assert r.exit_code == 2


def test_stats(dataset, tmp_path):
    out = tmp_path / "s.json"
    r = runner.invoke(app, ["stats", str(dataset), "--json", str(out)])
    assert r.exit_code == 0, r.output
    data = json.loads(out.read_text())
    assert data["n_samples"] == 4 and data["splits"] == {"train": 2, "val": 2}
    assert "samples: 4" in r.output
    assert runner.invoke(app, ["stats", str(tmp_path / "nope")]).exit_code == 2


def test_check_on_synthetic_dataset_end_to_end(tmp_path):
    from .fixtures.make_dataset import CLASSES, INJECTIONS, make_dataset

    gt = make_dataset(tmp_path / "ds", seed=0)
    (tmp_path / "classes.json").write_text(json.dumps({str(k): v for k, v in CLASSES.items()}))
    out = tmp_path / "o.json"
    args = ["check", str(tmp_path / "ds"), "--classes", str(tmp_path / "classes.json")]
    r = runner.invoke(app, [*args, "--select", "S", "--json", str(out)])
    assert r.exit_code == 1, r.output  # ERROR-level issues present
    rep = json.loads(out.read_text())
    assert rep["summary"]["n_samples"] == gt.n_samples
    assert rep["summary"]["by_check"] == {k: n for k, (n, _) in INJECTIONS.items()}
    for check, sids in gt.by_check.items():
        assert {i["sample_id"] for i in rep["issues"] if i["check_id"] == check} == sids
    # warnings alone (S006-S008) do not fail the default run
    r = runner.invoke(app, [*args, "--select", "S006,S007,S008"])
    assert r.exit_code == 0, r.output
    assert runner.invoke(app, [*args, "--select", "S006", "--fail-on", "warning"]).exit_code == 1
