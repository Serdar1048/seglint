"""--workers N must give exactly the same results as the serial run (spawn-safe on Windows)."""

import json

import pytest
from typer.testing import CliRunner

from seglint.checks.base import get_checks
from seglint.cli import app
from seglint.config import Config
from seglint.loaders.png_masks import discover
from seglint.pipeline import run_pipeline

from .conftest import write_pair
from .fixtures.make_dataset import CLASSES, make_dataset
from .fixtures.make_stat_geo import TG_CLASSES, make_stat_geo_dataset

runner = CliRunner()


def key(res):
    return [
        (i.check_id, int(i.severity), i.sample_id, i.split, i.message, i.score, i.data)
        for i in res.issues
    ]


@pytest.mark.slow
def test_workers_give_identical_results_on_statistical_geometric_dataset(tmp_path):
    make_stat_geo_dataset(tmp_path, seed=0, n_clean=60)
    samples = discover(tmp_path).samples
    cfg = Config(classes=dict(TG_CLASSES))
    serial = run_pipeline(samples, get_checks(), cfg, workers=1)
    parallel = run_pipeline(samples, get_checks(), cfg, workers=2)
    assert serial.issues and key(serial) == key(parallel)
    assert serial.records == parallel.records  # same order, same features


@pytest.mark.slow
def test_workers_identical_with_corrupt_and_orphan_files(tmp_path):
    make_dataset(tmp_path, seed=1)  # corrupt files, orphans, size mismatches, ...
    samples = discover(tmp_path).samples
    cfg = Config(classes=dict(CLASSES))
    serial = run_pipeline(samples, get_checks(), cfg, workers=1)
    parallel = run_pipeline(samples, get_checks(), cfg, workers=3)
    assert any(i.check_id == "S004" for i in serial.issues)  # corrupt file did not stop the scan
    assert key(serial) == key(parallel)
    assert serial.records == parallel.records


@pytest.mark.slow
def test_cli_workers_flag_matches_serial_json(tmp_path):
    make_stat_geo_dataset(tmp_path / "ds", seed=2, n_clean=40)
    outs = {}
    for n in (1, 2):
        out = tmp_path / f"o{n}.json"
        r = runner.invoke(
            app, ["check", str(tmp_path / "ds"), "--workers", str(n), "--json", str(out)]
        )
        assert r.exit_code in (0, 1), r.output
        outs[n] = json.loads(out.read_text())
    assert outs[1]["issues"] == outs[2]["issues"]
    assert outs[1]["summary"] == outs[2]["summary"]


def test_workers_must_be_positive(tmp_path):
    write_pair(tmp_path / "images", tmp_path / "masks", "a")
    r = runner.invoke(app, ["check", str(tmp_path), "--workers", "0"])
    assert r.exit_code == 2


def test_unregistered_custom_checks_fall_back_to_serial(tmp_path):
    from seglint.checks import base
    from seglint.checks.base import BaseCheck, unregister

    class X950(BaseCheck):
        id = "X950"

        def run_sample(self, ctx, sample, image, mask):
            return [self.issue(sample, "custom")]

    write_pair(tmp_path / "images", tmp_path / "masks", "a")
    write_pair(tmp_path / "images", tmp_path / "masks", "b")
    base._REGISTRY["X950"] = X950()
    try:
        res = run_pipeline(
            discover(tmp_path).samples, get_checks(select=["X950"]), Config(), workers=2
        )
    finally:
        unregister("X950")
    assert [i.sample_id for i in res.issues] == ["a", "b"]


def test_check_ids_missing_in_worker_raise_clearly():
    from seglint.checks.base import checks_by_id

    with pytest.raises(KeyError):
        checks_by_id(["Z999"])
