"""The report's overview layer: summary card, where to start, check table, findings list,
duplicates section and footer. Presentation only: the findings themselves are made by hand."""

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from seglint.checks.base import _REGISTRY, load_builtin_checks
from seglint.checks.catalog import CHECK_INFO, KIND_LABELS
from seglint.cli import app
from seglint.config import Config, apply_sensitivity, config_from_dict, effective_values
from seglint.models import Issue, Sample, Severity
from seglint.pipeline import PipelineResult
from seglint.report.html import overview_view, render_report, start_view
from seglint.report.text import TEXT

from .conftest import write_pair

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _samples(n, split="train"):
    return [Sample(f"{split}/s{k}", split, None, None) for k in range(n)]


def _pair(cid, sev, a, b, tier="near_identical"):
    data = {
        "sample_a": a.id, "sample_b": b.id, "split_a": a.split, "split_b": b.split,
        "phash_distance": 1, "dhash_distance": 1, "transform": "identity", "transform_id": 0,
        "exact": False, "tier": tier,
    }  # fmt: skip
    return Issue(cid, sev, a.id, a.split, f"{cid} pair", 0.9, data)


def _mixed():
    """6 samples: s0 ERROR, s1 WARNING + INFO, s2 INFO, s3/s4 an in-split duplicate pair (INFO),
    s5 clean; plus one dataset-level finding (T002 pseudo id)."""
    s = _samples(6)
    issues = [
        Issue("S003", Severity.ERROR, s[0].id, "train", "size mismatch", 1.0),
        Issue("G001", Severity.WARNING, s[1].id, "train", "fragments", 0.8, {"cls": 1}),
        Issue("G002", Severity.INFO, s[1].id, "train", "specks", 0.2, {"cls": 1}),
        Issue("G003", Severity.INFO, s[2].id, "train", "holes", 0.3, {"cls": 2}),
        _pair("L002", Severity.INFO, s[3], s[4], tier="similar"),
        Issue("T002", Severity.WARNING, "split:train/class:3", "train", "rare class", 0.5),
    ]
    return PipelineResult(s, [], issues)


def _data_block(html):
    m = re.search(r'<script type="application/json" id="findings-data">(.*?)</script>', html, re.S)
    assert m, "findings data block missing"
    blob = json.loads(m.group(1))
    rows = [dict(zip(blob["fields"], a, strict=True)) for a in blob["rows"]]
    for r in rows:
        r["n"] = blob["names"][r["c"]]
    return rows


# --- summary card ---------------------------------------------------------------------------


def test_overview_counts_samples_by_their_most_severe_finding():
    res = _mixed()
    ov = overview_view(res)
    seg = {s["key"]: s["n"] for s in ov["segments"]}
    assert (ov["n"], ov["flagged"], ov["clean"]) == (6, 5, 1)
    assert seg == {"ERROR": 1, "WARNING": 1, "INFO": 3, "CLEAN": 1}
    assert ov["dataset_level"] == 1  # T002 is about a split, not a scanned sample
    html, _ = render_report(res, Config(), "ds")
    assert "5 of 6 samples have at least one suspicious finding (83.3%)" in html
    assert "INFO</strong>: 3 (50.0%)" in html and "clean</strong>: 1 (16.7%)" in html
    assert 'id="dataset-level"' in html
    # severity is never shown by colour alone: every badge carries its name
    for name in ("ERROR", "WARNING", "INFO"):
        assert re.search(rf'class="badge {name}">[^<]*{name}', html)


def test_overview_percentages_and_meta_line():
    res = _mixed()
    cfg = Config()
    apply_sensitivity(cfg, "strict")
    html, _ = render_report(res, cfg, "mydata", budget={"budget": 7, "rows": [], "returned": 0})
    assert "dataset: mydata " in html and "6 samples" in html and "splits: train" in html
    assert "sensitivity: strict (k = 2.5)" in html and "budget: 7" in html
    plain, _ = render_report(res, Config(), "mydata")
    assert "sensitivity: balanced (k = 3.5)" in plain and "budget: not set" in plain


# --- where to start -------------------------------------------------------------------------


def test_where_to_start_puts_leakage_then_definite_then_review():
    res = _mixed()
    val = Sample("val/v0", "val", None, None)
    res.samples.append(val)
    res.issues.append(_pair("L003", Severity.ERROR, res.samples[5], val))
    st = start_view(res, None)
    texts = [i["text"] for i in st["items"]]
    assert len(texts) == 3  # at most three sentences
    assert "across splits" in texts[0] and st["items"][0]["link"] == "pairs"
    assert texts[1].startswith("Definite defects in 1 sample(s): 1 size mismatch (S003)")
    assert texts[2].startswith("2 sample(s) to review")  # s1 and s2; duplicates are apart
    assert [g["check"] for g in st["definite"]] == ["S003"]
    assert {g["check"] for g in st["uncertain"]} == {"G001", "G002", "G003"}  # T002: no sample
    html, _ = render_report(res, Config(), "ds")
    assert 'id="leak-alert"' in html and html.index('id="start"') < html.index('id="checks"')
    assert html.count('id="pairs"') == 1


def test_majority_notice_is_shown_in_where_to_start():
    res = _mixed()
    w = [{"kind": "majority", "message": "R002 flagged 54% of the samples."}]
    html, _ = render_report(res, Config(), "ds", warnings=w)
    i = html.index('id="majority-warning"')
    assert html.index('id="start"') < i < html.index('id="checks"')
    assert TEXT["start_majority_title"].replace("'", "&#39;") in html and "R002 flagged 54%" in html


# --- check table ----------------------------------------------------------------------------


def test_every_check_has_a_description_and_valid_settings():
    load_builtin_checks()
    missing = (set(_REGISTRY) | {"R000"}) - set(CHECK_INFO)
    assert not missing, f"checks without a description in checks/catalog.py: {sorted(missing)}"
    keys = {k for k, _, _ in effective_values(Config())}
    for cid, info in CHECK_INFO.items():
        for field in ("name", "looks_for", "means", "weakness"):
            assert getattr(info, field).strip(), (cid, field)
        assert set(info.settings) <= keys, (cid, set(info.settings) - keys)
        assert info.kind in KIND_LABELS, (cid, info.kind)


def test_catalog_and_docs_list_the_same_checks():
    if not (ROOT / "docs" / "checks.md").exists():  # docs/ is not in the source archive
        pytest.skip("needs the repository's docs/ folder")
    docs = (ROOT / "docs" / "checks.md").read_text(encoding="utf-8")
    headed = {
        c
        for line in docs.splitlines()
        if line.startswith("#")
        for c in re.findall(r"\b([STGRLM]\d{3})\b", line)
    }
    out_of_scope = {"M001"}  # documented, not implemented (v0.1 scope)
    assert headed - out_of_scope - set(CHECK_INFO) == set(), "documented but not in catalog"
    for cid in set(CHECK_INFO) - headed:
        assert cid in docs, f"{cid} is in the catalog but not in docs/checks.md"


def test_check_table_shows_name_threshold_source_and_details():
    res = _mixed()
    cfg = config_from_dict({"thresholds": {"max_components_per_class": 7}})
    apply_sensitivity(cfg, "relaxed")
    html, _ = render_report(res, cfg, "ds", checks_run=["G001", "R001", "S003"])
    assert "Fragmented mask" in html and "<code>G001</code>" in html
    assert "<code>max_components_per_class</code> = 7" in html
    assert "&middot; your config" in html
    assert "<code>relative_k</code> = 5" in html and "command line (--sensitivity relaxed)" in html
    assert "<code>split_drift_z</code>" not in html  # T004 neither ran nor reported...
    html2, _ = render_report(res, Config(), "ds", checks_run=["T004"])
    assert '<code>split_drift_z</code> = 5 <span class="note">&middot; default' in html2
    # the plain-language description: looks for / means / setting key / weak spot
    info = CHECK_INFO["G001"]
    for text in (info.looks_for, info.means, "thresholds.max_components_per_class"):
        assert text.replace("'", "&#39;") in html
    assert 'id="d-G001"' in html and 'aria-controls="d-G001"' in html
    assert "Raise the limit per class" not in html  # weak spot comes from the catalog verbatim
    assert info.weakness in html


def test_per_class_override_is_marked():
    cfg = config_from_dict(
        {"thresholds": {"per_class": {"2": {"small_hole_warn_area_frac": 0.01}}}}
    )
    html, _ = render_report(_mixed(), cfg, "ds", checks_run=["G003"])
    assert TEXT["per_class_note"] in html


# --- findings list --------------------------------------------------------------------------


def test_findings_list_has_every_finding_ordered_and_filterable():
    res = _mixed()
    html, info = render_report(res, Config(), "ds", max_examples=1)
    rows = _data_block(html)
    assert len(rows) == len(res.issues)
    sev_rank = {"ERROR": 2, "WARNING": 1, "INFO": 0}
    ranks = [sev_rank[r["s"]] for r in rows]
    assert ranks == sorted(ranks, reverse=True)
    g1 = next(r for r in rows if r["c"] == "G001")
    assert (g1["n"], g1["cl"], g1["sp"]) == ("Fragmented mask", "1", "train")
    pair = next(r for r in rows if r["c"] == "L002")
    assert pair["b"] == "train/s4" and pair["sp"] == "train train"
    assert all(r["a"] for r in rows if r["c"] in {"S003", "G001"})  # cards exist -> linked
    for marker in ('id="f-class"', 'class="more gmore"', 'class="ftable"', "<option>1</option>"):
        assert marker in html
    assert "g.limit += PAGE" in html  # paged per group, so a long list does not freeze the page


def test_findings_payload_is_compact_without_losing_text():
    s = _samples(2)
    rel = {"measure": "area_frac", "value": 0.9, "median": 0.1, "normal_range": [0.05, 0.2],
           "k": 3.5, "z": 9.0, "stats_source": "class", "class": 1}  # fmt: skip
    t6 = {"foreground_frac": 0.994, "threshold": 0.95, "warn_threshold": 0.99}
    res = PipelineResult(s, [], [
        Issue("R001", Severity.WARNING, s[0].id, "train", "area 90% is extreme", 1.0, rel),
        Issue("T006", Severity.WARNING, s[1].id, "train", "mask covers 99.4%", 1.0, t6),
    ])  # fmt: skip
    html, _ = render_report(res, Config(), "ds")
    blob = json.loads(re.search(r'id="findings-data">(.*?)</script>', html, re.S).group(1))
    assert blob["names"] == {"R001": CHECK_INFO["R001"].name, "T006": CHECK_INFO["T006"].name}
    assert all(isinstance(r, list) for r in blob["rows"])  # field names are not repeated
    rows = {r["c"]: r for r in _data_block(html)}
    # a relative finding's message already holds value, median and range: no second sentence
    assert rows["R001"]["m"] == "area 90% is extreme" and rows["R001"]["w"] == ""
    assert rows["T006"]["w"].startswith("covers 99.4% of the image")


def test_findings_data_cannot_break_out_of_its_script_tag():
    s = Sample("x</script><b>bad", None, None, None)
    res = PipelineResult([s], [], [Issue("T001", Severity.WARNING, s.id, None, "<i>m</i>", 1.0)])
    html, _ = render_report(res, Config(), "ds")
    assert "</script><b>bad" not in html
    assert _data_block(html)[0]["id"] == "x</script><b>bad"


# --- empty and clean datasets ---------------------------------------------------------------


def test_report_without_findings_or_samples_renders():
    for samples in (_samples(3), []):
        res = PipelineResult(samples, [], [])
        html, info = render_report(res, Config(), "ds", checks_run=["S001", "G003"])
        n = len(samples)
        assert f"No suspicious findings in {n} samples" in html
        assert TEXT["start_clean"] in html
        assert _data_block(html) == [] and info["cards"] == 0
        assert 'id="pairs"' not in html and 'id="examples"' not in html
        assert html.count("<section") == html.count("</section>")
        assert html.count("<table") == html.count("</table>")
        assert "clean</strong>: " + str(n) in html


# --- duplicates and footer ------------------------------------------------------------------


def test_duplicates_section_explains_tiers_and_marks_leakage():
    s = _samples(2)
    v = Sample("val/v", "val", None, None)
    res = PipelineResult([*s, v], [], [_pair("L003", Severity.ERROR, s[0], v)])
    html, _ = render_report(res, Config(), "ds")
    assert 'id="leak-alert"' in html and TEXT["dup_tiers"] in html
    res2 = PipelineResult(s, [], [_pair("L002", Severity.INFO, s[0], s[1], "similar")])
    html2, _ = render_report(res2, Config(), "ds")
    assert 'id="leak-alert"' not in html2 and TEXT["dup_none_across"] in html2


def test_footer_has_command_config_hint_and_limits():
    html, _ = render_report(_mixed(), Config(), "mydata")
    assert '<code id="command">seglint check mydata --report report.html</code>' in html
    assert "--explain-config" in html and "seglint.toml" in html
    assert 'id="limits"' in html and "seglint judges the masks, not the image content" in html
    html, _ = render_report(_mixed(), Config(), "mydata", command="seglint check x -q")
    assert '<code id="command">seglint check x -q</code>' in html


def test_cli_command_in_footer_hides_local_folders(tmp_path):
    p = tmp_path / "private_user" / "mydata"
    img, msk = p / "images", p / "masks"
    for k in range(3):
        write_pair(img, msk, f"s{k}", size=(16, 16))
    rep = tmp_path / "out" / "r.html"
    r = runner.invoke(app, ["check", str(p), "--report", str(rep), "--budget", "2", "-q"])
    assert r.exit_code in (0, 1), r.output
    html = rep.read_text(encoding="utf-8")
    cmd = re.search(r'<code id="command">([^<]*)</code>', html).group(1)
    assert cmd == "seglint check mydata --report r.html --budget 2 -q"
    assert "private_user" not in html


# --- size -----------------------------------------------------------------------------------


def test_report_size_stays_small_for_10000_samples():
    """10 000 samples and 3 000 findings without image files: the text part of the report (no
    thumbnails) stays well under the 20 MB image budget. Measured on this test's data: about
    0.31 MB (the before/after on a real 10 000-sample run is in the commit message)."""
    samples = _samples(10_000)
    issues = []
    for k in range(3000):
        sid = samples[k * 3].id
        issues.append(Issue("G003" if k % 2 else "R002", Severity.WARNING if k % 5 else
                            Severity.INFO, sid, "train", f"finding {k}", k / 3000,
                            {"cls": 1}))  # fmt: skip
    html, info = render_report(PipelineResult(samples, [], issues), Config(), "ds")
    size = len(html.encode("utf-8"))
    assert len(_data_block(html)) == 3000
    assert size < 2_000_000, size
    assert info["cards"] <= 2 * 50  # example cards stay capped per check


def test_duplicate_items_show_the_severity_the_findings_carry():
    s = _samples(6)
    t = _samples(2, "test")
    issues = [
        _pair("L002", Severity.WARNING, s[0], s[1], tier="near_identical"),
        _pair("L002", Severity.INFO, s[2], s[3], tier="similar"),
        _pair("L002", Severity.INFO, s[4], s[5], tier="similar"),
        _pair("L003", Severity.WARNING, s[0], t[0], tier="similar"),
    ]
    res = PipelineResult(s + t, [], issues)
    items = start_view(res, None)["items"]
    leak = next(i for i in items if "across splits" in i["text"])
    hyg = next(i for i in items if "inside a split" in i["text"])
    assert leak["level"] == "WARNING" and "1 similar (WARNING)" in leak["text"]
    assert hyg["level"] == "WARNING"
    assert "1 near-identical (WARNING), 2 similar (INFO)" in hyg["text"]
    html, _ = render_report(res, Config(), "ds")
    assert re.search(r'id="leak-alert"><span class="badge WARNING">', html)


def test_definite_box_lists_the_clean_definite_checks_that_ran():
    s = _samples(3)
    res = PipelineResult(
        s, [], [Issue("T005", Severity.INFO, s[0].id, "train", "tiny", 0.1, {"cls": 1})]
    )
    ran = [f"S00{k}" for k in range(1, 9)] + ["T001", "T005", "T006", "G001"]
    view = start_view(res, None, ran)
    assert view["definite_clean"] == "No structural problems found (S001–S008, T001, T006 clean)."
    html, _ = render_report(res, Config(), "ds", checks_run=ran)
    assert 'id="definite-clean">No structural problems found (S001–S008, T001, T006 clean).' in html
    html2, _ = render_report(res, Config(), "ds", checks_run=["G001"])
    assert 'id="definite-clean">No structural problems found.<' in html2


def test_split_and_class_filters_are_hidden_when_they_cannot_filter():
    s = [Sample("a", None, None, None), Sample("b", None, None, None)]
    res = PipelineResult(
        s, [], [Issue("G001", Severity.WARNING, "a", None, "frag", 0.5, {"cls": 1})]
    )
    html, _ = render_report(res, Config(), "ds")
    assert '<label hidden>split <select id="f-split">' in html
    assert '<label hidden>class <select id="f-class">' in html
    html2, _ = render_report(_mixed(), Config(), "ds")  # one split, classes 1 and 2
    assert "<label hidden>split" in html2  # a single split cannot filter anything either
    assert '<label>class <select id="f-class">' in html2
    s3 = _samples(2) + _samples(2, "val")
    res3 = PipelineResult(s3, [], [Issue("G001", Severity.WARNING, s3[2].id, "val", "f", 0.5)])
    html3, _ = render_report(res3, Config(), "ds")
    assert '<label>split <select id="f-split">' in html3


def test_strength_slider_is_explained():
    s = _samples(2)
    rel = {"measure": "area_frac", "value": 0.9, "median": 0.1, "normal_range": [0.05, 0.2],
           "k": 3.5, "z": 9.0, "stats_source": "class", "class": 1}  # fmt: skip
    res = PipelineResult(s, [], [Issue("R001", Severity.WARNING, s[0].id, "train", "x", 0.9, rel)])
    html, _ = render_report(res, Config(), "ds")
    assert TEXT["filter_strength"] in html and TEXT["filter_strength_help"] in html
    assert "stricter than" not in html
    assert 'title="Hides relative findings' in html


def test_zero_per_check_k_is_shown_with_the_k_it_falls_back_to():
    cfg = Config()
    res = PipelineResult(_samples(1), [], [])
    html, _ = render_report(res, cfg, "ds", checks_run=["G003"], provenance=effective_values(cfg))
    assert "<code>relative_k_holes</code> = 0 (uses relative_k = 3.5)" in html
    assert "<td>thresholds.relative_k_holes</td><td>0 (uses relative_k = 3.5)</td>" in html
    assert cfg.thresholds.relative_k_holes == 0.0  # the value itself is unchanged
    strict = Config()
    apply_sensitivity(strict, "strict")
    html2, _ = render_report(res, strict, "ds", checks_run=["G003"])
    assert "relative_k_holes</code> = 0 (uses relative_k = 2.5)" in html2


def test_severity_labels_and_merged_sample_column():
    s = _samples(3)
    issues = [
        Issue("G001", Severity.WARNING, s[0].id, "train", "a", 0.5, {"cls": 1}),
        Issue("G001", Severity.WARNING, s[0].id, "train", "b", 0.5, {"cls": 2}),
        Issue("G001", Severity.WARNING, s[1].id, "train", "c", 0.5, {"cls": 1}),
        Issue("G002", Severity.INFO, s[2].id, "train", "d", 0.2, {"cls": 1}),
    ]
    html, _ = render_report(PipelineResult(s, [], issues), Config(), "ds")
    assert "(no ERROR)" not in html and "INFO only" not in html
    assert "<strong>WARNING</strong>: 2" in html and TEXT["overview_bar_help"] in html
    assert 'aria-label="Samples by their highest severity: ERROR 0, WARNING 2, INFO 1' in html
    assert '<td class="num">2 samples (3 findings)</td>' in html  # G001: one sample twice
    assert '<td class="num">1</td>' in html  # G002: same number, shown once


def test_pair_checks_count_pairs_and_samples():
    html, _ = render_report(_mixed(), Config(), "ds")
    assert '<td class="num">1 pair(s) (2 samples)</td>' in html  # L002: one pair, two samples
