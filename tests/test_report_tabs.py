"""The tabbed report: severity tabs, overview-only first page, sections that still work without
JavaScript, the S004 entry in the checks that ran and the 0/255 note."""

import re

import numpy as np
from typer.testing import CliRunner

import seglint
from seglint.cli import app
from seglint.config import Config
from seglint.models import Issue, Sample, Severity
from seglint.pipeline import PipelineResult
from seglint.report.html import render_report, severity_counts
from seglint.report.text import TEXT

from .conftest import write_pair
from .test_report_ui import _data_block, _mixed, _samples

runner = CliRunner()
PANELS = ("overview", "review", "error", "warning", "info", "duplicates", "normal", "checks",
          "reproduce")  # fmt: skip


def _panel(html, key):
    """The markup of one tab panel (up to the next panel)."""
    start = html.index(f'<section id="tab-{key}"')
    nxt = [html.index(f'<section id="tab-{k}"') for k in PANELS if f'id="tab-{k}"' in html]
    after = [i for i in nxt if i > start]
    end = min(after) if after else html.index("</main>")
    return html[start:end]


def _tab_counts(html):
    return {
        m.group(1): int(m.group(2))
        for m in re.finditer(
            r'id="tab-btn-[a-z]+"[^>]*>[^<]*?(ERROR|WARNING|INFO) \((\d+)\)</a>', html
        )
    }


def test_severity_buttons_match_the_findings_and_the_overview():
    res = _mixed()
    html, _ = render_report(res, Config(), "ds")
    tabs = _tab_counts(html)
    rows = _data_block(html)
    listed = {s: sum(1 for r in rows if r["s"] == s) for s in ("ERROR", "WARNING", "INFO")}
    assert tabs == listed == severity_counts(res.issues) == {"ERROR": 1, "WARNING": 2, "INFO": 3}
    for sev, n in tabs.items():  # the overview counters show the same numbers
        assert f'<span class="{sev}">' in html and f"{sev} {n}</span>" in html


def test_overview_holds_only_summary_and_where_to_start():
    html, _ = render_report(_mixed(), Config(), "ds", review_checks=["G001"])
    ov = _panel(html, "overview")
    assert 'id="overview"' in ov and 'id="start"' in ov and 'id="group-definite"' in ov
    for marker in ('class="card', "<table", 'id="filters"', "<footer", 'class="fgroup"',
                   'id="summary"', 'id="pairs"'):  # fmt: skip
        assert marker not in ov, marker


def test_every_section_is_in_the_markup_without_javascript():
    res = _mixed()
    html, _ = render_report(res, Config(), "ds", review_checks=["G001"])
    for key in PANELS:
        tag = re.search(rf'<section id="tab-{key}"[^>]*>', html).group(0)
        assert 'role="tabpanel"' in tag and " hidden" not in tag
        assert f'aria-labelledby="tab-btn-{key}"' in tag
        assert re.search(rf'role="tab" id="tab-btn-{key}" href="#tab-{key}"', html)
    # panels are hidden only once the script has marked the page, and all are printed
    assert ".js-tabs .tabpanel{display:none}" in html
    assert 'classList.add("js-tabs")' in html
    assert re.search(r"@media print\{[^\n]*\.tabpanel\{display:block !important\}", html)
    assert 'role="tablist"' in html and 'aria-selected="true"' in html
    assert '"ArrowRight"' in html and '"ArrowLeft"' in html and "hashchange" in html
    assert '"#tab=" + tb.dataset.tab' in html  # the selected tab is written to the URL hash
    # the findings and their cards sit in their severity tab
    assert 'id="check-S003"' in _panel(html, "error")
    assert 'id="check-G001"' in _panel(html, "warning")
    assert 'data-key="INFO:L002"' in _panel(html, "info") and 'id="pairs"' in _panel(
        html, "duplicates"
    )
    assert 'id="summary"' in _panel(html, "checks") and 'id="command"' in _panel(html, "reproduce")


def test_error_tab_is_positive_when_there_is_no_error():
    s = _samples(3)
    res = PipelineResult(s, [], [Issue("G001", Severity.WARNING, s[0].id, "train", "f", 0.5)])
    ran = ["S001", "S002", "S003", "S004", "S005", "G001", "T001"]
    html, _ = render_report(res, Config(), "ds", checks_run=ran)
    err = _panel(html, "error")
    assert "No ERROR findings. Structural checks that ran: S001–S005." in err
    assert 'class="fgroup"' not in err
    assert "No INFO findings. Checks that ran: S001–S005, T001, G001." in _panel(html, "info")
    assert 'tab sev ERROR zero"' in html  # dimmed but still a link


def test_report_without_findings_keeps_every_tab():
    for samples in (_samples(2), []):
        html, info = render_report(PipelineResult(samples, [], []), Config(), "ds")
        assert _tab_counts(html) == {"ERROR": 0, "WARNING": 0, "INFO": 0}
        for key in ("error", "warning", "info"):
            assert TEXT["tab_empty_none"].format(sev=key.upper()) in _panel(html, key)
        assert TEXT["review_none"] in html and TEXT["dup_empty"] in html
        assert html.count("<section") == html.count("</section>") and info["cards"] == 0


def test_cards_show_the_split_only_when_known(tmp_path):
    img = tmp_path / "a.png"
    from PIL import Image

    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(img)
    s = [Sample("a", None, img, None), Sample("b", "val", img, None)]
    res = PipelineResult(
        s,
        [],
        [Issue("G001", Severity.WARNING, "a", None, "x", 0.9),
         Issue("G001", Severity.WARNING, "b", "val", "y", 0.8)],
    )  # fmt: skip
    html, _ = render_report(res, Config(), "ds")
    assert "split -" not in html and "<span>split val</span>" in html


def test_images_note_counts_cards_and_findings(tmp_path):
    s = _samples(40)
    issues = [Issue("G003", Severity.INFO, x.id, "train", "h", k / 100) for k, x in enumerate(s)]
    html, info = render_report(PipelineResult(s, [], issues), Config(), "ds", max_examples=5)
    note = TEXT["images_note"].format(n=5, m=40)
    assert note in _panel(html, "info")
    assert "showing the 5 highest-scoring of 40 suspicious findings" in html


def test_report_size_grows_less_than_3_percent(tmp_path):
    """`seglint demo` (seed 0) wrote a 460 751-byte report before the tabs (commit 31b5441) and
    474 051 bytes with them (commit 998044e). Later layout changes get 3% on top of the latter."""
    r = runner.invoke(app, ["demo", "--out", str(tmp_path / "d")])
    assert r.exit_code == 0, r.output
    size = (tmp_path / "d" / "report.html").stat().st_size
    assert size <= 474_051 * 1.03, size


# --- S004 is listed with the checks that ran ------------------------------------------------


def _dataset(tmp_path, masks):
    for k, m in enumerate(masks):
        write_pair(tmp_path / "images", tmp_path / "masks", f"s{k}", mask=m, size=m.shape)
    return tmp_path


def _square(fg):
    m = np.zeros((16, 16), np.uint8)
    m[4:10, 4:10] = fg
    return m


def test_s004_runs_and_is_listed_with_the_checks_that_ran(tmp_path):
    root = _dataset(tmp_path, [_square(1), _square(1)])
    (root / "masks" / "s1.png").write_bytes(b"not a png")
    res = seglint.check(root)
    assert "S004" in res.checks_run
    assert [i.check_id for i in res.findings if i.check_id == "S004"] == ["S004"]
    clean = seglint.check(_dataset(tmp_path / "c", [_square(1)] * 2))
    assert "S004" in clean.checks_run and not any(i.check_id == "S004" for i in clean.findings)
    html_path = tmp_path / "r.html"
    clean.write_report(html_path)
    assert "S001–S008" in html_path.read_text(encoding="utf-8")  # S004 no longer missing
    off = seglint.check(_dataset(tmp_path / "o", [_square(1)] * 2), ignore=["S004"])
    assert "S004" not in off.checks_run


# --- 0/255 masks without --binary ------------------------------------------------------------


def test_note_for_0_255_masks_without_binary(tmp_path):
    root = _dataset(tmp_path, [_square(255), _square(255), np.zeros((16, 16), np.uint8)])
    res = seglint.check(root)
    notes = [w for w in res.warnings if w["kind"] == "binary_hint"]
    assert len(notes) == 1 and notes[0]["n_with_255"] == 2
    assert "run with --binary" in notes[0]["message"]
    # the note is not a finding: it is in no severity count, tab or findings list
    assert not any("--binary" in i.message for i in res.findings)
    assert sum(res.summary["by_severity"].values()) == len(res.findings)
    out = tmp_path / "r.html"
    res.write_report(out)
    html = out.read_text(encoding="utf-8")
    assert sum(_tab_counts(html).values()) == len(res.findings) == len(_data_block(html))
    ov = _panel(html, "overview")
    assert 'id="binary-hint"' in ov and ov.index('id="binary-hint"') < ov.index('id="overview"')
    assert 'id="majority-warning"' not in html
    cli = runner.invoke(app, ["check", str(root), "-q"])
    assert "note:" in cli.output and "--binary" in cli.output


def test_no_note_with_binary_explicit_ignore_index_or_other_classes(tmp_path):
    root = _dataset(tmp_path, [_square(255), _square(255)])
    assert not [w for w in seglint.check(root, binary=True).warnings if w["kind"] == "binary_hint"]
    assert not [
        w for w in seglint.check(root, ignore_index=255).warnings if w["kind"] == "binary_hint"
    ]
    other = _dataset(tmp_path / "o", [_square(255), _square(1)])  # a real class 1 is present
    assert not [w for w in seglint.check(other).warnings if w["kind"] == "binary_hint"]
    empty = _dataset(tmp_path / "e", [np.zeros((16, 16), np.uint8)] * 2)  # no 255 at all
    assert not [w for w in seglint.check(empty).warnings if w["kind"] == "binary_hint"]


def test_review_tab_label_and_hidden_filter_bar():
    res = _mixed()
    html, _ = render_report(res, Config(), "ds")
    assert re.search(r'id="tab-btn-review"[^>]*>Review list</a>', html)  # no "()"
    html2, _ = render_report(res, Config(), "ds", review_checks=["G001", "G003"], review_limit=1)
    assert re.search(r'id="tab-btn-review"[^>]*>Review list \(2\)</a>', html2)  # s1 and s2
    budget = {"budget": 3, "returned": 3, "rows": [], "summary": "s"}
    html3, _ = render_report(res, Config(), "ds", budget=budget)
    assert re.search(r'id="tab-btn-review"[^>]*>Review list \(3\)</a>', html3)
    # the bar starts hidden: author CSS must not override the hidden attribute
    assert '<div class="filters js-only" id="filters" hidden' in html
    assert ".filters[hidden]{display:none !important}" in html


def test_group_shows_cards_first_and_the_table_closed(tmp_path):
    s = _samples(40)
    issues = [Issue("G003", Severity.INFO, x.id, "train", "h", k / 100) for k, x in enumerate(s)]
    html, _ = render_report(PipelineResult(s, [], issues), Config(), "ds", max_examples=5)
    group = _panel(html, "info")
    group = group[group.index('class="fgroup"') :]
    assert "40 findings, 5 with images" in group
    table = group.index('<details class="ftable-wrap js-only">')
    assert group.rindex('class="card item finding"') < table  # every card comes before the table
    assert "<summary>Show all 40 findings as a table</summary>" in group
    assert '<details class="ftable-wrap js-only" open' not in group  # closed by default
    assert group.index('class="more cmore"') < table < group.index('class="more gmore"')
    one = [Issue("G003", Severity.INFO, s[0].id, "train", "h", 0.5)]
    html, _ = render_report(PipelineResult(s, [], one), Config(), "ds")
    assert "1 finding, 1 with images" in html


def test_view_links_highlight_and_filters_fold_on_narrow_screens():
    html, _ = render_report(_mixed(), Config(), "ds")
    assert '<details id="f-det" open><summary>Filters</summary>' in html
    assert 'matchMedia("(max-width:700px)").matches) byId("f-det").open = false' in html
    assert ".panels{flex-direction:column}" in html  # image panels stack on narrow screens
    assert 'el.classList.add("flash")' in html and ".card.flash{animation" in html
    assert "g.climit += PAGE" in html and "g.limit += PAGE" in html  # cards and rows page apart


def test_t006_in_definite_box_carries_a_caveat_and_keeps_its_severity():
    s = _samples(3)
    issues = [
        Issue("T006", Severity.WARNING, s[0].id, "train", "mask fills 99.5% of the image", 1.0),
        Issue("T001", Severity.WARNING, s[1].id, "train", "empty mask", 1.0),
    ]
    html, _ = render_report(PipelineResult(s, [], issues), Config(), "ds")
    box = html[html.index('id="group-definite"') : html.index('id="group-uncertain"')]
    note = "(an object can legitimately fill the image)"
    t006 = next(li for li in box.split("<li>") if "<code>T006</code>" in li)
    t001 = next(li for li in box.split("<li>") if "<code>T001</code>" in li)
    assert note in t006 and note not in t001
    assert _tab_counts(html)["WARNING"] == 2  # still WARNING findings
    html, _ = render_report(PipelineResult(s, [], issues[1:]), Config(), "ds")
    assert note not in html
