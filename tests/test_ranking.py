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
    # v0.1.1b: a fixed but heuristic threshold is "uncertain", not absolute (user-approved change)
    assert not is_absolute(_iss("G003", "a", 0.1, WARN))  # fixed WARNING floor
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


# ---- v0.1.1b: heuristic fixed-threshold findings are "uncertain" (limited by the budget) ----
ABS_EXPECTED = {"S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008",
                "T001", "T005", "T006"}  # fmt: skip


def _mixed_issues():
    issues = [_iss("G003", f"s{i:02d}", 0.2 + i / 100, WARN) for i in range(20)]  # floor WARNING
    issues += [_iss("G002", "s20", 0.5, WARN), _iss("G001", "s21", 0.6, WARN)]
    issues += [_iss("T001", "s22", 0.01, WARN), _iss("T006", "s23", 1.0, WARN)]
    issues += [_iss("S003", "s24", 1.0, ERR), _iss("T005", "s25", 0.1, INFO)]
    return issues


def test_g001_g002_g003_are_uncertain_and_cut_by_the_budget():
    for cid in ("G001", "G002", "G003"):
        assert not is_absolute(_iss(cid, "a", 0.5, WARN))
    b = budget_summary(rank_samples(_result(_mixed_issues(), n=40), Config(), {}), 5, None)
    assert b["returned"] == len(b["rows"]) == 5  # 22 uncertain WARNING rows, only 5 kept
    assert {c for r in b["rows"] for c in r["checks"]} <= {"G001", "G002", "G003"}


def test_t001_t006_t005_and_s_findings_are_never_cut():
    b = budget_summary(rank_samples(_result(_mixed_issues(), n=40), Config(), {}), 1, None)
    # v0.1.1c (user-approved): T005/T006 INFO are uncertain; s25 (T005 INFO) is not absolute
    assert {r["sample_id"] for r in b["absolute_rows"]} == {"s22", "s23", "s24"}
    assert b["absolute_rows"][0]["sample_id"] == "s24"  # ERROR first


def test_absolute_rows_contain_only_absolute_checks():
    for n in (1, 5, 30):
        b = budget_summary(rank_samples(_result(_mixed_issues(), n=40), Config(), {}), n, None)
        assert all(set(r["absolute_checks"]) <= ABS_EXPECTED and r["absolute_checks"]
                   for r in b["absolute_rows"])  # fmt: skip
        assert all(not r["absolute_checks"] for r in b["rows"])
        assert {a["check"] for a in b["absolute_by_check"]} <= ABS_EXPECTED


def test_mixed_budget_list_is_deterministic():
    a = budget_summary(rank_samples(_result(_mixed_issues(), n=40), Config(), {}), 7, None)
    b = budget_summary(rank_samples(_result(_mixed_issues(), n=40), Config(), {}), 7, None)
    assert a == b


def test_t005_t006_warning_tier_is_absolute_info_tier_is_uncertain():
    for cid in ("T005", "T006"):
        assert is_absolute(_iss(cid, "a", 0.5, WARN))
        assert not is_absolute(_iss(cid, "a", 0.5, INFO))
    issues = [_iss("T006", f"s{i:02d}", 0.9, INFO) for i in range(10)]  # 95-99%: INFO
    issues += [_iss("T005", "s10", 0.9, WARN), _iss("T006", "s11", 1.0, WARN)]
    b = budget_summary(rank_samples(_result(issues, n=20), Config(), {}), 3, None)
    assert {r["sample_id"] for r in b["absolute_rows"]} == {"s10", "s11"}  # never cut
    assert b["returned"] == 3 and all(r["checks"] == ["T006"] for r in b["rows"])  # INFO: cut
