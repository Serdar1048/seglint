"""Accuracy and unit tests for L001-L003 on the synthetic leakage dataset."""

import numpy as np
import pytest

from seglint.checks.base import CheckContext, get_checks
from seglint.checks.leakage import L001, L002, L003
from seglint.config import Config
from seglint.loaders.png_masks import discover
from seglint.models import SampleRecord, Severity
from seglint.pipeline import run_pipeline

from .fixtures.make_leakage import make_leakage_dataset

SEEDS = (0, 1, 2)
MIN_RECALL = 0.95  # spec acceptance for phase 3 (exact and lightly modified copies)
MAX_CLEAN_FALSE_ALARM = 0.01


@pytest.fixture(scope="module", params=SEEDS)
def leak(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"leak{request.param}")
    gt = make_leakage_dataset(root, seed=request.param)
    res = run_pipeline(discover(root).samples, get_checks(select=["L"]), Config())
    return gt, res


def ids(res, check):
    return {i.sample_id for i in res.issues if i.check_id == check}


@pytest.mark.parametrize("check", ["L001", "L002", "L003"])
def test_recall_and_clean_false_alarms(leak, check):
    gt, res = leak
    found, expected = ids(res, check), gt.by_check[check]
    recall = len(found & expected) / len(expected)
    copies_found = len(found & gt.copies[check]) / len(gt.copies[check])
    clean_fa = len(found & gt.clean)
    print(
        f"{check}: recall={recall:.0%} copies={copies_found:.0%} "
        f"clean false alarms={clean_fa}/{len(gt.clean)}"
    )
    assert recall >= MIN_RECALL, f"{check} missed {sorted(expected - found)}"
    assert copies_found >= MIN_RECALL
    assert clean_fa / len(gt.clean) <= MAX_CLEAN_FALSE_ALARM
    # nothing outside the injected pairs is flagged by this check
    assert found <= expected | gt.crop.get(check, set())


def test_every_modification_kind_is_found(leak):
    gt, res = leak
    found = ids(res, "L002") | ids(res, "L003")
    for kind in ("resize", "jpeg", "brightness", "noise"):
        copies = {c for c, k in gt.kinds.items() if k == kind}
        assert copies and len(copies & found) / len(copies) >= MIN_RECALL, kind


def test_small_crop_is_the_known_weak_spot(leak):
    """1 px off every side of a 96x128 image (~1%): measured recall over 10 seeds is 67%
    (docs/checks.md); pHash is not crop-robust. The floor guards against it getting worse."""
    gt, res = leak
    found = ids(res, "L002") | ids(res, "L003")
    copies = {c for c, k in gt.kinds.items() if k == "crop"}
    recall = len(copies & found) / len(copies)
    print(f"crop recall={recall:.0%} ({len(copies & found)}/{len(copies)})")
    assert recall >= 0.3  # per seed (9 copies) it ranges 44%-78%


def test_exact_copies_are_l001_not_near_duplicates(leak):
    gt, res = leak
    exact = gt.by_check["L001"]
    assert not (exact & (ids(res, "L002") | ids(res, "L003")))
    sev = {i.sample_id: i.severity for i in res.issues if i.check_id == "L001"}
    assert set(sev.values()) <= {Severity.ERROR, Severity.WARNING}
    assert Severity.ERROR in sev.values() and Severity.WARNING in sev.values()
    assert {i.severity for i in res.issues if i.check_id == "L003"} == {Severity.ERROR}
    assert {i.severity for i in res.issues if i.check_id == "L002"} == {Severity.WARNING}


def test_clean_only_dataset_has_no_leakage_findings(tmp_path):
    gt = make_leakage_dataset(tmp_path, seed=4, n_clean=120, n_exact=(0, 0), n_per_kind=(0, 0))
    res = run_pipeline(discover(tmp_path).samples, get_checks(select=["L"]), Config())
    assert len(gt.clean) == 120 and not res.issues


# --- unit tests on records ---------------------------------------------------------------------


def rec(sid, split, sha, ph=0, dh=0):
    return SampleRecord(sid, split, 10, 10, {}, {}, sha, ph, dh)


def run(check, records, cfg=None):
    return check.run_dataset(CheckContext(cfg or Config()), records)


def test_l001_severity_depends_on_splits():
    recs = [rec("a", "train", "x"), rec("b", "test", "x"), rec("c", "train", "y")]
    got = {i.sample_id: i.severity for i in run(L001(), recs)}
    assert got == {"a": Severity.ERROR, "b": Severity.ERROR}
    same = {
        i.sample_id: i.severity
        for i in run(L001(), [rec("a", "train", "x"), rec("b", "train", "x")])
    }
    assert same == {"a": Severity.WARNING, "b": Severity.WARNING}
    nosplit = run(L001(), [rec("a", None, "x"), rec("b", None, "x"), rec("c", None, "")])
    assert {i.severity for i in nosplit} == {Severity.WARNING} and len(nosplit) == 2


def test_near_duplicate_thresholds_and_dhash_confirmation():
    base = 0x0123456789ABCDEF
    far = base ^ ((1 << 7) - 1)  # 7 bits: beyond the pHash limit of 6
    near = base ^ 0b111111  # 6 bits: exactly at the limit
    cfg = Config()
    assert cfg.thresholds.near_dup_hamming == 6 and cfg.thresholds.near_dup_dhash_hamming == 8
    recs = [rec("a", "train", "1", base, 5), rec("b", "train", "2", near, 5)]
    (i1, i2) = run(L002(), recs)
    assert {i1.sample_id, i2.sample_id} == {"a", "b"} and i1.data["min_distance"] == 6
    assert not run(L002(), [rec("a", "train", "1", base, 5), rec("b", "train", "2", far, 5)])
    # same pHash but a different dHash (only a similar composition): not a duplicate
    assert not run(
        L002(), [rec("a", "train", "1", base, 0), rec("b", "train", "2", base, 2**20 - 1)]
    )
    cfg.thresholds.near_dup_dhash_hamming = 64
    assert run(
        L002(), [rec("a", "train", "1", base, 0), rec("b", "train", "2", base, 2**20 - 1)], cfg
    )


def test_split_assignment_l002_vs_l003():
    h = 0xF0F0F0F0F0F0F0F0
    same = [rec("a", "train", "1", h, 1), rec("b", "train", "2", h, 1)]
    cross = [rec("a", "train", "1", h, 1), rec("b", "val", "2", h, 1)]
    none = [rec("a", None, "1", h, 1), rec("b", None, "2", h, 1)]
    assert len(run(L002(), same)) == 2 and not run(L003(), same)
    assert len(run(L003(), cross)) == 2 and not run(L002(), cross)
    assert len(run(L002(), none)) == 2 and not run(L003(), none)


def test_identical_files_and_unhashed_records_are_not_near_duplicates():
    h = 0xAAAAAAAAAAAAAAAA
    assert not run(L002(), [rec("a", "t", "same", h, 1), rec("b", "t", "same", h, 1)])
    assert not run(L002(), [rec("a", "t", "1", 0, 0), rec("b", "t", "2", 0, 0)])  # no hashes


def test_many_samples_use_the_index(tmp_path):
    rng = np.random.default_rng(0)
    hs = [int(v) for v in rng.integers(0, 2**64, 3000, dtype=np.uint64)]
    recs = [rec(f"s{i}", "train", str(i), h, 0) for i, h in enumerate(hs)]
    recs.append(rec("copy", "val", "copy", hs[17] ^ 0b11, 0))
    got = {i.sample_id for i in run(L003(), recs)}
    assert got == {"s17", "copy"}
