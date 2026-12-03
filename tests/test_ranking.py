"""Budget ranking: severity first, then each check's score as a percentile rank in the dataset."""

from seglint.config import Config
from seglint.models import Issue, Sample, Severity
from seglint.pipeline import PipelineResult
from seglint.review import _percentile_ranks, rank_samples, suspicion_scores

INFO, WARN, ERR = Severity.INFO, Severity.WARNING, Severity.ERROR


def _result(issues, n=20):
    samples = [Sample(f"s{i:02d}", None, None, None) for i in range(n)]
    return PipelineResult(samples, [], issues)


def _iss(cid, sid, score, sev=INFO, **data):
    return Issue(cid, sev, sid, None, f"{cid} on {sid}", score, data)


def _order(issues, n=20):
    rows = rank_samples(_result(issues, n), Config(), {})
    return [r["sample_id"] for r in rows], {r["sample_id"]: r for r in rows}


def test_percentile_ranks_count_ties_half():
    r = _percentile_ranks([0.0, 0.0, 0.0, 1.0])
    assert r == {0.0: 0.375, 1.0: 0.875}


def test_raw_score_scale_does_not_decide_the_order():
    # G003 (relative tier) fires on 10 of 20 samples with large raw scores 1.0..1.9;
    # R002 fires on one sample with a tiny raw score 0.05. Old rule: G003 always first.
    issues = [_iss("G003", f"s{i:02d}", 1.0 + i / 10, tier="relative") for i in range(10)]
    issues.append(_iss("R002", "s19", 0.05))
    pct = suspicion_scores([f"s{i:02d}" for i in range(20)], issues)
    assert pct["s19"]["R002"] == 0.975  # 19 lower (0 for unflagged), itself counts half
    assert pct["s09"]["G003"] == 0.975  # top of its own check: same footing
    assert pct["s04"]["G003"] < pct["s19"]["R002"]  # a middling G003 finding ranks lower
    order, rows = _order(issues)
    assert order.index("s19") < order.index("s08")
    assert rows["s19"]["suspicion"] == rows["s09"]["suspicion"] == 0.975


def test_severity_first_structural_errors_on_top_and_unranked_checks_ignored():
    issues = [
        _iss("G003", "s01", 1.9, tier="relative"),
        _iss("R001", "s02", 0.9),
        _iss("G003", "s03", 0.1, WARN),  # absolute floor of G003: WARNING beats any INFO
        _iss("S001", "s04", 0.01, ERR),  # structural ERROR: always first
        _iss("G004", "s05", 1.0),  # dataset-profile check: never ranked
        _iss("T003", "s06", 1.0),
        _iss("L002", "s07", 1.0, WARN),  # duplicates are hygiene, not mask quality
        _iss("R000", "s08", 0.0),
        _iss("L004", "s09", 0.4, WARN),  # duplicate pair with disagreeing masks: ranked
    ]
    order, rows = _order(issues)
    assert order[0] == "s04" and set(order[1:3]) == {"s03", "s09"}
    # both WARNING; s03 is the lower of two G003 findings, L004 fires once -> s09 first
    assert order[1:3] == ["s09", "s03"]
    assert set(order[3:5]) == {"s01", "s02"}
    for sid in ("s05", "s06", "s07", "s08"):
        assert rows[sid]["below_threshold"] and rows[sid]["checks"] == []
    assert rows["s04"]["max_severity"] == "ERROR"


def test_rows_are_a_complete_ranking():
    issues = [_iss("G003", f"s{i:02d}", 1.0 + i, tier="relative") for i in range(3)]
    order, rows = _order(issues, n=5)
    assert sorted(order) == [f"s{i:02d}" for i in range(5)]
    assert [rows[s]["rank"] for s in order] == [1, 2, 3, 4, 5]
    assert order[:3] == ["s02", "s01", "s00"]  # higher score -> higher percentile


# ---- budget: absolute findings are never cut ----------------------------------------------------
from seglint.review import absolute_counts, budget_summary, is_absolute  # noqa: E402


def test_is_absolute_covers_fixed_threshold_checks_only():
    assert is_absolute(_iss("T001", "a", 0.1, WARN))
    assert is_absolute(_iss("G003", "a", 0.1, WARN))  # fixed WARNING floor
    assert not is_absolute(_iss("G003", "a", 0.9, tier="relative"))  # relative tier
    assert not is_absolute(_iss("R001", "a", 0.9))
    assert not is_absolute(_iss("L004", "a", 0.9, WARN))  # dataset hygiene
    assert not is_absolute(_iss("G004", "a", 0.9))  # profile check


def test_budget_smaller_than_absolute_count_keeps_every_absolute_row():
    # 40 empty masks (T001) + 30 relative findings + budget 10
    issues = [_iss("T001", f"s{i:02d}", 0.01, WARN) for i in range(40)]
    issues += [_iss("R002", f"s{i:02d}", 0.5 + i / 200) for i in range(40, 70)]
    rows = rank_samples(_result(issues, n=80), Config(), {})
    b = budget_summary(rows, 10, None)
    assert b["n_absolute"] == len(b["absolute_rows"]) == 40  # not cut by the budget of 10
    assert b["returned"] == len(b["rows"]) == 10  # the budget limits only the rest
    assert all(r["checks"] == ["R002"] for r in b["rows"])
    assert b["summary"].startswith("40 samples with absolute findings + the 10 most suspicious")
    assert b["absolute_by_check"] == [{"check": "T001", "label": "empty mask", "samples": 40}]
    # the 10 kept relative rows are the 10 highest R002 scores
    assert [r["sample_id"] for r in b["rows"]] == [f"s{i:02d}" for i in range(69, 59, -1)]


def test_budget_selection_is_deterministic():
    issues = [_iss("T006", f"s{i:02d}", 1.0, WARN) for i in range(5)]
    issues += [_iss("R001", f"s{i:02d}", 0.5) for i in range(5, 15)]  # ties broken by id
    a = budget_summary(rank_samples(_result(issues), Config(), {}), 4, None)
    b = budget_summary(rank_samples(_result(issues), Config(), {}), 4, None)
    assert a == b
    assert [r["sample_id"] for r in a["rows"]] == ["s05", "s06", "s07", "s08"]
    assert [r["rank"] for r in a["absolute_rows"]] == [1, 2, 3, 4, 5]


def test_absolute_counts_per_kind():
    issues = [_iss("T001", "a", 0.1, WARN), _iss("T001", "b", 0.1, WARN),
              _iss("T006", "c", 1.0, WARN), _iss("R001", "d", 0.9)]  # fmt: skip
    assert absolute_counts(issues) == [
        {"check": "T001", "label": "empty mask", "samples": 2},
        {"check": "T006", "label": "mask fills the image", "samples": 1},
    ]
