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
