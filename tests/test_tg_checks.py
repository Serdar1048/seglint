"""Accuracy tests for the statistical (T) and geometric (G) checks on the synthetic dataset."""

import pytest

from seglint.checks.base import get_checks
from seglint.config import Config
from seglint.loaders.png_masks import discover
from seglint.pipeline import run_pipeline

from .fixtures.make_stat_geo import TG_CLASSES, TG_INJECTIONS, make_stat_geo_dataset

CHECKS = ["T001", "T002", "T003", "T004", "G001", "G002", "G003", "G004", "G005"]
SEEDS = (0, 1)
MIN_RECALL = 0.9  # acceptance floor for the T and G checks
MAX_CLEAN_FALSE_ALARM = 0.01  # share of clean samples a check may flag (measured: 0, see docs)


@pytest.fixture(scope="module", params=SEEDS)
def synthetic(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"tg{request.param}")
    gt = make_stat_geo_dataset(root, seed=request.param)
    cfg = Config(classes=dict(TG_CLASSES))
    res = run_pipeline(
        discover(root).samples,
        get_checks(select=["T", "G", "L"], experimental=True, include_profile=True),
        cfg,
    )
    return gt, res


def ids(res, check):
    return {i.sample_id for i in res.issues if i.check_id == check}


def test_generator_deterministic_and_ground_truth_shape(tmp_path):
    a = make_stat_geo_dataset(tmp_path / "a", seed=5, n_clean=40)
    b = make_stat_geo_dataset(tmp_path / "b", seed=5, n_clean=40)
    assert a.to_json() == b.to_json()
    name = sorted(a.clean)[0] + ".png"
    assert (tmp_path / "a" / name.replace("/", "/masks/")).read_bytes() == (
        tmp_path / "b" / name.replace("/", "/masks/")
    ).read_bytes()
    for check, (n, _desc) in TG_INJECTIONS.items():
        assert len(a.by_check[check]) == n
    assert len(a.clean) == 40 and len(a.by_check["T002"]) == 2 and len(a.by_check["T004"]) == 1


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.slow
def test_recall_and_clean_false_alarms(synthetic, check):
    gt, res = synthetic
    found, expected = ids(res, check), gt.by_check[check]
    recall = len(found & expected) / len(expected)
    clean_fa = len(found & gt.clean)
    print(
        f"{check}: recall={recall:.0%} ({len(found & expected)}/{len(expected)}) "
        f"clean false alarms={clean_fa}/{len(gt.clean)}"
    )
    assert recall >= MIN_RECALL, f"{check} missed {sorted(expected - found)}"
    assert clean_fa / len(gt.clean) <= MAX_CLEAN_FALSE_ALARM


@pytest.mark.slow
def test_no_unexpected_dataset_level_findings(synthetic):
    gt, res = synthetic
    for check in ("T002", "T004"):
        assert ids(res, check) == gt.by_check[check]


def test_no_findings_on_clean_samples_at_all(synthetic):
    gt, res = synthetic
    assert not [i for i in res.issues if i.sample_id in gt.clean]


@pytest.mark.slow
def test_clean_only_dataset_has_no_sample_findings(tmp_path):
    gt = make_stat_geo_dataset(tmp_path, seed=3, n_clean=40, inject=False)
    res = run_pipeline(
        discover(tmp_path).samples,
        get_checks(select=["T", "G"], experimental=True, include_profile=True),
        Config(),
    )
    assert not [i for i in res.issues if i.check_id not in ("T002", "T004", "R000")]
    assert len(gt.clean) == 40
