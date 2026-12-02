import numpy as np
import pytest

from seglint.checks._robust import robust_z
from seglint.checks.base import CheckContext
from seglint.checks.statistical import T001, T002, T003, T004
from seglint.config import Config
from seglint.models import SampleRecord


def rec(sid, split, counts, h=100, w=100):
    return SampleRecord(sid, split, h, w, dict(counts), {}, "")


def ctx(**kw):
    cfg = Config(**kw)
    return CheckContext(cfg)


# --- robust_z ---------------------------------------------------------------------------------


def test_robust_z_basic_and_degenerate_cases():
    z = robust_z(np.array([10.0, 10, 11, 9, 10, 100]))
    assert z[-1] > 50 and abs(z[0]) < 1
    assert not robust_z(np.full(5, 3.0)).any()  # no variation
    z = robust_z(np.array([5.0] * 99 + [9.0]))  # MAD == 0: mean-AD fallback still isolates it
    assert z[-1] > 50 and not z[:-1].any()
    assert robust_z(np.array([])).size == 0


# --- T001 --------------------------------------------------------------------------------------


def test_t001_empty_mask_and_override():
    assert T001().run_record(ctx(), rec("a", None, {0: 100}))
    assert T001().run_record(ctx(), rec("a", None, {}))  # everything ignored
    assert not T001().run_record(ctx(), rec("a", None, {0: 90, 1: 10}))
    assert not T001().run_record(ctx(allow_empty_masks=True), rec("a", None, {0: 100}))
    assert not T001().run_record(ctx(background_index=-1), rec("a", None, {0: 100}))


# --- T002 --------------------------------------------------------------------------------------


def test_t002_missing_rare_and_declared_never_seen():
    recs = [rec(f"t{i}", "train", {0: 900, 1: 90, 2: 10}) for i in range(5)]
    recs += [rec(f"v{i}", "val", {0: 900, 1: 100}) for i in range(5)]  # class 2 missing in val
    recs += [rec("x", "test", {0: 1_000_000, 1: 100_000, 2: 5})]  # class 2 rare in test
    got = {
        i.sample_id: i
        for i in T002().run_dataset(ctx(classes={0: "b", 1: "a", 2: "c", 3: "d"}), recs)
    }
    assert set(got) == {"split:val/class:2", "split:test/class:2", "dataset/class:3"}
    assert "never appears" in got["split:val/class:2"].message
    assert "very rare" in got["split:test/class:2"].message
    assert got["split:test/class:2"].data["fraction"] < 1e-3


def test_t002_single_split_dataset_and_clean_data():
    recs = [rec(f"a{i}", None, {0: 900, 1: 100}) for i in range(4)]
    assert not T002().run_dataset(ctx(), recs)
    assert not T002().run_dataset(ctx(), [])


# --- T003 --------------------------------------------------------------------------------------


def sized(sizes):
    return [rec(f"s{i}", None, {0: 1}, h, w) for i, (h, w) in enumerate(sizes)]


def test_t003_outlier_resolution_even_when_mad_is_zero():
    recs = sized([(100, 100)] * 40 + [(300, 300), (30, 30)])
    got = {i.sample_id for i in T003().run_dataset(ctx(), recs)}
    assert got == {"s40", "s41"}


def test_t003_small_deviation_and_minority_mode_are_not_flagged():
    assert not T003().run_dataset(ctx(), sized([(100, 100)] * 40 + [(103, 100)]))
    # 40% of the data at another size: not an outlier
    assert not T003().run_dataset(ctx(), sized([(100, 100)] * 6 + [(300, 300)] * 4))
    assert not T003().run_dataset(ctx(), sized([(10, 10), (500, 500)]))  # too few records


def test_t003_flags_aspect_ratio_outliers():
    recs = sized([(100, 100)] * 40 + [(25, 400)])  # same area, very different aspect
    assert {i.sample_id for i in T003().run_dataset(ctx(), recs)} == {"s40"}


# --- T004 --------------------------------------------------------------------------------------


def split_recs(rng, name, n, fg_mean, spread=0.02):
    out = []
    for i in range(n):
        fg = max(0.0, rng.normal(fg_mean, spread))
        out.append(rec(f"{name}{i}", name, {0: int(10000 * (1 - fg)), 1: int(10000 * fg)}))
    return out


def test_t004_flags_drifted_split_only():
    rng = np.random.default_rng(0)
    recs = split_recs(rng, "train", 100, 0.20) + split_recs(rng, "val", 40, 0.20)
    recs += split_recs(rng, "test", 40, 0.35)
    got = T004().run_dataset(ctx(), recs)
    assert [i.sample_id for i in got] == ["split:test"]
    assert got[0].data["reference"] == ["train"] and got[0].data["tv"] > 0.1


def test_t004_quiet_without_drift_few_samples_or_single_split():
    rng = np.random.default_rng(1)
    same = split_recs(rng, "train", 100, 0.2) + split_recs(rng, "val", 40, 0.2)
    assert not T004().run_dataset(ctx(), same)
    small = split_recs(rng, "train", 100, 0.2) + split_recs(
        rng, "test", 5, 0.5
    )  # < min_split_samples
    assert not T004().run_dataset(ctx(), small)
    assert not T004().run_dataset(ctx(), split_recs(rng, "train", 50, 0.2))
    assert not T004().run_dataset(ctx(), [rec("a", None, {0: 5, 1: 5})] * 40)


def test_t004_without_train_compares_against_the_other_splits():
    rng = np.random.default_rng(2)
    recs = (
        split_recs(rng, "a", 60, 0.2)
        + split_recs(rng, "b", 60, 0.2)
        + split_recs(rng, "c", 60, 0.4)
    )
    got = T004().run_dataset(ctx(), recs)
    assert "split:c" in {i.sample_id for i in got}


@pytest.mark.parametrize("bad", ["resolution_mad_z", "split_drift_z"])
def test_new_thresholds_are_configurable(bad):
    from seglint.config import config_from_dict

    assert getattr(config_from_dict({"thresholds": {bad: 9}}).thresholds, bad) == 9
