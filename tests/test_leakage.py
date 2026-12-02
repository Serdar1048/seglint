"""Accuracy and unit tests for L001-L004 on the synthetic leakage dataset."""

import numpy as np
import pytest

from seglint.checks.base import CheckContext, get_checks
from seglint.checks.leakage import L001, L002, L003, L004
from seglint.config import Config
from seglint.hashing import DIHEDRAL_INVERSE, DIHEDRAL_NAMES, apply_dihedral
from seglint.loaders.png_masks import discover
from seglint.maskthumb import THUMB, make_thumb
from seglint.models import SampleRecord, Severity
from seglint.pipeline import run_pipeline

from .fixtures.make_leakage import BAD_MASK_KINDS, DIHEDRAL_KINDS, make_leakage_dataset

SEEDS = (0, 1, 2)
MIN_RECALL = 0.95  # spec acceptance for phase 3 (exact and lightly modified copies)
MAX_CLEAN_FALSE_ALARM = 0.01
ALL_KINDS = ("resize", "jpeg", "brightness", "noise", *DIHEDRAL_KINDS)


@pytest.fixture(scope="module", params=SEEDS)
def leak(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"leak{request.param}")
    gt = make_leakage_dataset(root, seed=request.param)
    res = run_pipeline(discover(root).samples, get_checks(select=["L"]), Config())
    return gt, res


def members(res, check):
    """Sample ids taking part in a finding: L001 per sample, L002-L004 both ends of each pair."""
    out = set()
    for i in res.issues:
        if i.check_id == check:
            out |= (
                {i.data["sample_a"], i.data["sample_b"]} if "sample_a" in i.data else {i.sample_id}
            )
    return out


@pytest.mark.parametrize("check", ["L001", "L002", "L003", "L004"])
@pytest.mark.slow
def test_recall_and_clean_false_alarms(leak, check):
    gt, res = leak
    found, expected = members(res, check), gt.by_check[check]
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
    allowed = gt.l004_allowed if check == "L004" else gt.crop.get(check, set())
    assert found <= expected | allowed


@pytest.mark.slow
def test_every_modification_kind_is_found_including_mirrored_and_rotated(leak):
    gt, res = leak
    found = members(res, "L002") | members(res, "L003")
    for kind in ALL_KINDS:
        copies = {c for c, k in gt.kinds.items() if k == kind}
        assert copies and len(copies & found) / len(copies) >= MIN_RECALL, kind


def test_matched_transform_is_recorded_for_each_pair(leak):
    gt, res = leak
    want = {"flip": {"flipH"}, "rot180": {"rot180"}, "mirror_rot": {"transpose"}}
    for i in res.issues:
        if i.check_id not in ("L002", "L003"):
            continue
        a, b = i.data["sample_a"], i.data["sample_b"]
        kind = gt.kinds.get(a) if a in gt.kinds else gt.kinds.get(b)
        if kind in want:
            assert i.data["transform"] in want[kind], (kind, i.data)
        if kind == "rot90":  # B aligned to A: rot90 if the copy is A, else the inverse rotation
            expected = "rot90" if a in gt.kinds else "rot270"
            assert i.data["transform"] == expected
        if kind in ("resize", "jpeg", "brightness", "noise"):
            assert i.data["transform"] == "identity" and i.data["transform_id"] == 0


def test_pairs_are_reported_once_with_a_stable_primary_id(leak):
    _, res = leak
    seen = set()
    for i in res.issues:
        if i.check_id not in ("L002", "L003", "L004"):
            continue
        d = i.data
        assert i.sample_id == d["sample_a"] < d["sample_b"]
        assert i.split == d["split_a"]
        assert {"phash_distance", "dhash_distance", "transform", "transform_id", "exact"} <= set(d)
        if i.check_id != "L004":
            key = frozenset((d["sample_a"], d["sample_b"]))
            assert key not in seen, "pair reported twice"
            seen.add(key)
    l003 = [i for i in res.issues if i.check_id == "L003"]
    assert all(i.data["split_a"] != i.data["split_b"] for i in l003)
    l002 = [i for i in res.issues if i.check_id == "L002"]
    assert all(i.data["split_a"] == i.data["split_b"] for i in l002)


def test_l004_reports_iou_and_flags_only_inconsistent_masks(leak):
    gt, res = leak
    l004 = [i for i in res.issues if i.check_id == "L004"]
    assert l004
    for i in l004:
        assert i.data["iou"] < 0.9 and i.score == pytest.approx(1 - i.data["iou"])
        assert (i.data["iou_warn"], i.data["iou_info"], i.data["iou_threshold"]) == (0.5, 0.9, 0.9)
        assert "class_iou" in i.data and i.data["tier"] in ("exact", "near_identical")
        want = Severity.WARNING if i.data["iou"] < 0.5 else Severity.INFO
        assert i.severity == want
    injected = [i for i in l004 if i.data["sample_a"] not in gt.l004_allowed]
    assert {i.severity for i in injected} == {Severity.WARNING}  # a different mask: IoU ~ 0
    # exactly one finding per injected inconsistent pair (a cropped or resized copy may add one:
    # its mask sits in a shifted frame or lost resolution, see docs/checks.md)
    assert len(injected) == len(gt.copies["L004"])
    assert len(BAD_MASK_KINDS) == 2


def test_exact_copies_are_l001_not_near_duplicates(leak):
    gt, res = leak
    exact = {c for c, k in gt.kinds.items() if k == "exact"}
    assert not (exact & (members(res, "L002") | members(res, "L003")) - gt.by_check["L001"])
    sev = {i.sample_id: i.severity for i in res.issues if i.check_id == "L001"}
    assert set(sev.values()) <= {Severity.ERROR, Severity.WARNING}
    assert Severity.ERROR in sev.values() and Severity.WARNING in sev.values()


def test_tiers_set_the_severity_and_modified_copies_are_near_identical(leak):
    gt, res = leak
    tier_sev = {
        "L002": {"near_identical": Severity.WARNING, "similar": Severity.INFO},
        "L003": {"near_identical": Severity.ERROR, "similar": Severity.WARNING},
    }
    n = ni = 0
    for i in res.issues:
        if i.check_id in tier_sev:
            assert i.severity == tier_sev[i.check_id][i.data["tier"]]
            a, b = i.data["sample_a"], i.data["sample_b"]
            kind = gt.kinds.get(a) or gt.kinds.get(b)
            if kind in ALL_KINDS:  # lightly modified copies, crop excluded
                n += 1
                ni += i.data["tier"] == "near_identical"
    assert n and ni / n >= MIN_RECALL, (ni, n)  # the tight tier keeps >= 95% of them


def test_small_crop_is_the_known_weak_spot(leak):
    """3-4 px off every side of a 96x128 image (3% per side): measured recall over 10 seeds is 67%
    (docs/checks.md); pHash is not crop-robust. The floor guards against it getting worse."""
    gt, res = leak
    found = members(res, "L002") | members(res, "L003")
    copies = {c for c, k in gt.kinds.items() if k == "crop"}
    recall = len(copies & found) / len(copies)
    print(f"crop recall={recall:.0%} ({len(copies & found)}/{len(copies)})")
    assert recall >= 0.3  # per seed (9 copies) it ranges 44%-78%


@pytest.mark.slow
def test_clean_only_dataset_has_no_leakage_findings(tmp_path):
    gt = make_leakage_dataset(
        tmp_path, seed=4, n_clean=120, n_exact=(0, 0), n_per_kind=(0, 0), n_bad_mask=(0, 0)
    )
    res = run_pipeline(discover(tmp_path).samples, get_checks(select=["L"]), Config())
    assert len(gt.clean) == 120 and not res.issues


# --- unit tests on records ---------------------------------------------------------------------


def rec(sid, split, sha, ph=0, dh=0, variants=(), thumb=b""):
    return SampleRecord(sid, split, 10, 10, {}, {}, sha, ph, dh, variants, thumb)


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
    (issue,) = run(L002(), [rec("a", "train", "1", base, 5), rec("b", "train", "2", near, 5)])
    assert issue.data["phash_distance"] == 6 and issue.data["dhash_distance"] == 0
    assert (issue.sample_id, issue.data["sample_b"]) == ("a", "b")
    assert issue.data["tier"] == "similar" and issue.severity == Severity.INFO  # 6 bits: loose
    assert not run(L002(), [rec("a", "train", "1", base, 5), rec("b", "train", "2", far, 5)])
    # same pHash but a different dHash (only a similar composition): not a duplicate
    other = [rec("a", "train", "1", base, 0), rec("b", "train", "2", base, 2**20 - 1)]
    assert not run(L002(), other)
    cfg.thresholds.near_dup_dhash_hamming = 64
    assert len(run(L002(), other, cfg)) == 1


def test_one_finding_per_pair_in_either_input_order():
    h = 0xF0F0F0F0F0F0F0F0
    recs = [
        rec("b", "train", "2", h, 1),
        rec("a", "train", "1", h, 1),
        rec("c", "train", "3", h, 1),
    ]
    got = run(L002(), recs)
    pairs = sorted((i.sample_id, i.data["sample_b"]) for i in got)
    assert pairs == [("a", "b"), ("a", "c"), ("b", "c")]  # 3 unordered pairs, none twice


def test_split_assignment_l002_vs_l003():
    h = 0xF0F0F0F0F0F0F0F0
    same = [rec("a", "train", "1", h, 1), rec("b", "train", "2", h, 1)]
    cross = [rec("a", "train", "1", h, 1), rec("b", "val", "2", h, 1)]
    none = [rec("a", None, "1", h, 1), rec("b", None, "2", h, 1)]
    assert len(run(L002(), same)) == 1 and not run(L003(), same)
    (i,) = run(L003(), cross)
    assert not run(L002(), cross) and (i.data["split_a"], i.data["split_b"]) == ("train", "val")
    assert len(run(L002(), none)) == 1 and not run(L003(), none)


def test_identical_files_and_unhashed_records_are_not_near_duplicates():
    h = 0xAAAAAAAAAAAAAAAA
    assert not run(L002(), [rec("a", "t", "same", h, 1), rec("b", "t", "same", h, 1)])
    assert not run(L002(), [rec("a", "t", "1", 0, 0), rec("b", "t", "2", 0, 0)])  # no hashes


def test_dihedral_variant_matches_and_names_the_transform():
    a_hash, b_hash = 0x1234567890ABCDEF, 0x0FEDCBA987654321
    # image B looks like image A flipped horizontally (variant 1 of A): B.phash == A.variant[1]
    variants = [(0, 0)] * 7
    variants[0] = (b_hash, 3)  # t=1 (flipH)
    a = rec("a", "train", "1", a_hash, 0, tuple(variants))
    b = rec("b", "val", "2", b_hash, 3)
    (i,) = run(L003(), [a, b])
    assert i.data["transform"] == "flipH" and i.data["transform_id"] == 1
    assert i.data["dhash_distance"] == 0
    # found from the other side (B is the query record): the pair is reported once, A primary
    b2 = rec("b", "val", "2", b_hash, 3, tuple((0, 0) for _ in range(7)))
    a2 = rec("a", "train", "1", 0xFFFF0000FFFF0000, 0, ())
    assert not run(L003(), [a2, b2])
    # rot90 variant of the query side B means A needs rot90 applied to B ... check the inverse
    vb = [(0, 0)] * 7
    vb[2] = (a_hash, 0)  # t=3 (rot90) of B equals A: A ~ rot90(B), apply rot90 to B
    (j,) = run(
        L003(), [rec("a", "train", "1", a_hash, 0), rec("b", "val", "2", b_hash, 0, tuple(vb))]
    )
    assert j.data["transform"] == "rot90"
    va = [(0, 0)] * 7
    va[2] = (b_hash, 0)  # t=3 of A equals B: B ~ rot90(A), so align B with the inverse, rot270
    (k,) = run(
        L003(), [rec("a", "train", "1", a_hash, 0, tuple(va)), rec("b", "val", "2", b_hash, 0)]
    )
    assert k.data["transform"] == "rot270"


def test_many_samples_use_the_index():
    rng = np.random.default_rng(0)
    hs = [int(v) for v in rng.integers(0, 2**64, 3000, dtype=np.uint64)]
    recs = [rec(f"s{i}", "train", str(i), h, 0) for i, h in enumerate(hs)]
    recs.append(rec("copy", "val", "copy", hs[17] ^ 0b11, 0))
    got = run(L003(), recs)
    assert [(i.sample_id, i.data["sample_b"]) for i in got] == [("copy", "s17")]


# --- L004 --------------------------------------------------------------------------------------


def mask(box, shape=(60, 80), cls=1):
    m = np.zeros(shape, np.uint8)
    y0, y1, x0, x1 = box
    m[y0:y1, x0:x1] = cls
    return m


def pair_records(mask_a, mask_b, transform=0, sha=("1", "2")):
    h = 0xF0F0F0F0F0F0F0F0
    return [
        rec("a", "train", sha[0], h, 1, thumb=make_thumb(mask_a)),
        rec("b", "val", sha[1], h, 1, thumb=make_thumb(mask_b)),
    ]


def test_l004_consistent_pair_not_flagged_inconsistent_pair_flagged():
    base = mask((10, 100, 10, 100), shape=(120, 120))
    assert not run(L004(), pair_records(base, base))
    shifted = mask((11, 101, 11, 101), shape=(120, 120))  # 1 px shift (IoU 0.96): consistent
    assert not run(L004(), pair_records(base, shifted))
    different = mask((100, 118, 0, 8), shape=(120, 120))  # a different region altogether
    (i,) = run(L004(), pair_records(base, different))
    assert i.check_id == "L004" and i.severity == Severity.WARNING
    assert i.data["iou"] == pytest.approx(0.0) and i.score == pytest.approx(1.0)
    assert i.data["sample_a"] == "a" and i.data["class_iou"] == {"1": 0.0}


def test_l004_exact_duplicate_files_are_compared_too():
    base, different = mask((10, 40, 20, 60)), mask((40, 58, 2, 18))
    got = run(L004(), pair_records(base, different, sha=("same", "same")))
    assert len(got) == 1 and got[0].data["exact"] is True


def test_l004_applies_the_matched_transform_to_mask_b():
    h = 0xF0F0F0F0F0F0F0F0
    a_mask = mask((5, 30, 10, 35), shape=(128, 128))  # not symmetric under any transform
    for t in range(1, 8):
        # applying transform t to B aligns it with A, so B is A transformed by the inverse
        b_mask = np.ascontiguousarray(apply_dihedral(a_mask, DIHEDRAL_INVERSE[t]))
        variants = tuple((h, 1) if k == t - 1 else (0, 0) for k in range(7))
        a = rec("a", "train", "1", h, 1, thumb=make_thumb(a_mask))
        b = rec("b", "val", "2", 0x0123456789ABCDEF, 1, variants, make_thumb(b_mask))
        assert not run(L004(), [a, b]), DIHEDRAL_NAMES[t]  # aligned: the masks agree
        # without the alignment the same pair would look inconsistent
        wrong = rec("b", "val", "2", h, 1, thumb=make_thumb(b_mask))
        assert t in (1, 2, 4, 3, 5, 6, 7)
        assert run(L004(), [a, wrong]) or np.array_equal(b_mask, a_mask)


def test_l004_skips_empty_masks_and_missing_thumbnails():
    empty = np.zeros((60, 80), np.uint8)
    assert not run(L004(), pair_records(empty, empty))
    h = 0xF0F0F0F0F0F0F0F0
    assert not run(L004(), [rec("a", "t", "1", h, 1), rec("b", "t", "2", h, 1)])
    assert THUMB == 128


def test_l004_severity_tiers_and_multi_class_uses_micro_iou():
    a = mask((10, 40, 20, 60))
    half = a.copy()
    half[10:40, 40:60] = 0  # half of the object is missing: IoU 0.5 -> INFO
    quarter = a.copy()
    quarter[10:40, 30:60] = 0  # a quarter is left: IoU 0.25 -> WARNING
    near = a.copy()
    near[10:12, 20:60] = 0  # 7% missing: IoU 0.93 -> nothing
    assert [i.severity for i in run(L004(), pair_records(a, half))] == [Severity.INFO]
    assert [i.severity for i in run(L004(), pair_records(a, quarter))] == [Severity.WARNING]
    assert not run(L004(), pair_records(a, near))
    cfg = Config()
    cfg.thresholds.mask_iou_warn = 0.6
    assert [i.severity for i in run(L004(), pair_records(a, half), cfg)] == [Severity.WARNING]
    cfg.thresholds.mask_iou_info = 0.4
    assert not run(L004(), pair_records(a, half), cfg)
    two = a.copy()
    two[10:20, 20:60] = 2
    (i,) = run(L004(), pair_records(two, a))
    assert set(i.data["class_iou"]) == {"1", "2"}


def test_tier_limits_identity_and_dihedral():
    th = Config().thresholds
    assert (th.near_identical_hamming, th.near_identical_dhash_hamming) == (4, 4)
    assert (th.near_identical_dihedral_hamming, th.near_identical_dihedral_dhash_hamming) == (2, 4)
    base = 0x0123456789ABCDEF

    def tier_of(bits, dh, check=L002):
        (i,) = run(
            check(), [rec("a", "train", "1", base, 0), rec("b", "train", "2", base ^ bits, dh)]
        )
        return i.data["tier"], i.severity

    assert tier_of(0b1111, 0b1111) == (
        "near_identical",
        Severity.WARNING,
    )  # 4 bits / dHash 4: tight
    assert tier_of(0b1111, 0b11111)[0] == "similar"  # dHash 5 is outside the tight limit
    assert tier_of(0b111111, 0) == ("similar", Severity.INFO)  # 6 bits is outside the tight limit
    # across splits the same tiers give ERROR / WARNING
    h = 0xF0F0F0F0F0F0F0F0
    for bits, want in ((0b11, Severity.ERROR), (0b111111, Severity.WARNING)):
        (i,) = run(L003(), [rec("a", "train", "1", h, 0), rec("b", "val", "2", h ^ bits, 0)])
        assert i.severity == want
    # a mirrored match uses the tighter dihedral limits: 4 bits is "similar", 2 bits tight
    for bits, tier in ((0b11, "near_identical"), (0b1111, "similar")):
        variants = tuple((base, 3) if k == 0 else (0, 0) for k in range(7))  # flipH of A
        a = rec("a", "train", "1", h, 0, variants)
        b = rec("b", "train", "2", base ^ bits, 3)
        (i,) = run(L002(), [a, b])
        assert i.data["transform"] == "flipH" and i.data["tier"] == tier, (bits, i.data)


def test_l004_runs_only_on_near_identical_and_exact_pairs():
    base = mask((10, 100, 10, 100), shape=(120, 120))
    other = mask((100, 118, 0, 8), shape=(120, 120))
    h = 0xF0F0F0F0F0F0F0F0
    # same hash distances, but "similar" tier (6 bits): different masks are not reported
    similar = [
        rec("a", "train", "1", h, 0, thumb=make_thumb(base)),
        rec("b", "train", "2", h ^ 0b111111, 0, thumb=make_thumb(other)),
    ]
    assert not run(L004(), similar)
    tight = [
        rec("a", "train", "1", h, 0, thumb=make_thumb(base)),
        rec("b", "train", "2", h ^ 0b11, 0, thumb=make_thumb(other)),
    ]
    (i,) = run(L004(), tight)
    assert i.data["tier"] == "near_identical" and i.severity == Severity.WARNING
