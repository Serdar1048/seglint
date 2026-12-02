import re
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

import seglint
from seglint.cli import app
from seglint.config import Config
from seglint.models import Issue, Sample, Severity
from seglint.pipeline import PipelineResult
from seglint.report.html import (
    build_review_list,
    export_examples,
    render_report,
    safe_name,
    select_examples,
)

from .conftest import write_pair
from .fixtures.make_dataset import make_dataset

runner = CliRunner()


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("rep") / "ds"
    make_dataset(root, seed=0)
    return root


def _result(tmp_path, n=6):
    """Small hand-made result: n samples, issues from two checks (G002 on all, G003 on 3)."""
    img, msk = tmp_path / "images", tmp_path / "masks"
    samples, issues = [], []
    for k in range(n):
        name = f"s{k}"
        write_pair(img, msk, name, size=(20, 30))
        split = "train" if k % 2 else "val"
        samples.append(Sample(f"{split}/{name}", split, img / f"{name}.png", msk / f"{name}.png"))
        issues.append(
            Issue("G002", Severity.WARNING, samples[-1].id, split, f"speckle {k}", k / 10)
        )
        if k < 3:
            issues.append(
                Issue("G003", Severity.ERROR, samples[-1].id, split, "hole", 0.5 + k / 10)
            )
    return PipelineResult(samples, [], issues)


def test_report_has_three_panels_per_example_and_controls(tmp_path):
    res = _result(tmp_path)
    html, info = render_report(res, Config(), "ds", max_examples=50)
    assert info["cards"] == len(res.issues)
    assert html.count('<figure class="panel">') == 3 * info["cards"]
    assert html.count("data:image/jpeg;base64,") == 2 * info["cards"]  # image + overlay
    assert html.count("data:image/png;base64,") == info["cards"]  # mask
    for marker in ('id="f-check"', 'id="f-sev"', 'id="f-split"', 'id="f-text"', "<script>"):
        assert marker in html
    assert 'id="summary"' in html and "suspicious" in html


def test_report_has_no_external_references(tmp_path):
    res = _result(tmp_path)
    html, _ = render_report(res, Config(), "ds", review_checks=["G002"])
    assert not re.search(r"https?://", html)
    assert not re.search(r"""(src|href)\s*=\s*["'](?!data:|#)""", html)
    assert "@import" not in html and "url(" not in html
    tpl = Path(seglint.__file__).parent / "report" / "templates"
    for f in tpl.iterdir():
        assert not re.search(r"https?://", f.read_text(encoding="utf-8")), f.name


def test_max_examples_keeps_highest_scores(tmp_path):
    res = _result(tmp_path)
    chosen = select_examples(res.issues, 2)
    assert [i.sample_id for i in chosen["G002"]] == ["train/s5", "val/s4"]
    assert len(chosen["G003"]) == 2
    html, info = render_report(res, Config(), "ds", max_examples=2)
    assert info["cards"] == 4
    assert "showing the 2 highest-scoring" in html
    assert "6 suspicious findings" in html  # full count kept in the heading


def test_size_budget_omits_examples(tmp_path):
    res = _result(tmp_path)
    html, info = render_report(res, Config(), "ds", max_bytes=1)
    assert info["cards"] == 1 and info["omitted_by_budget"] == len(res.issues) - 1
    assert "left out" in html


def test_review_list_dedups_and_merges(tmp_path):
    res = _result(tmp_path)
    rows = build_review_list(res.issues, ["g002", "G003"])
    assert len(rows) == 6  # one row per sample, not per issue
    top = rows[0]
    assert top.sample_id == "val/s0" or top.max_score == max(r.max_score for r in rows)
    both = [r for r in rows if len(r.checks) == 2]
    assert len(both) == 3 and all(r.checks == ["G002", "G003"] for r in both)
    s2 = next(r for r in rows if r.sample_id == "val/s2")
    assert s2.max_score == pytest.approx(0.7) and s2.severity == Severity.ERROR
    assert len(build_review_list(res.issues, ["G003"])) == 3
    assert build_review_list(res.issues, []) == []
    html, info = render_report(res, Config(), "ds", review_checks=["G002", "G003"])
    assert info["review_rows"] == 6
    assert html.index('id="review"') < html.index('id="check-G002"')
    assert 'href="#rv0"' in html and 'id="rv0"' in html


def test_export_naming_and_content(tmp_path):
    res = _result(tmp_path)
    res.samples.append(Sample("a/b" + chr(92) + "c:d", None, None, None))
    res.issues.append(Issue("G002", Severity.INFO, "a/b" + chr(92) + "c:d", None, "x", 0.99))
    out = tmp_path / "out" / "ex"
    files = export_examples(res, Config(), out, max_examples=2)
    assert len(files) == 4
    names = sorted(p.name for p in out.iterdir())
    assert all(n.endswith(".png") and "/" not in n and "\\" not in n for n in names)
    assert "G002__a_b_c_d.png" in names  # separators sanitized, check id and sample id present
    assert any(n.startswith("G003__val_s") for n in names)
    with Image.open(out / "G003__val_s2.png") as im:
        assert im.size[0] > 3 * im.size[1] / 2  # three panels side by side
    assert safe_name("../../etc/passwd") == "etc_passwd"
    assert safe_name("") == "sample"


def test_export_name_collisions_are_resolved(tmp_path):
    res = _result(tmp_path, n=2)
    for sid in ("x/y", "x_y"):
        res.samples.append(Sample(sid, None, None, None))
        res.issues.append(Issue("G009", Severity.INFO, sid, None, "m", 0.1))
    files = export_examples(res, Config(), tmp_path / "ex")
    assert len({p.name.lower() for p in files}) == len(files)


def test_cli_report_and_export(synth, tmp_path):
    rep, ex = tmp_path / "r" / "report.html", tmp_path / "ex"
    r = runner.invoke(
        app,
        ["check", str(synth), "--report", str(rep), "--export-examples", str(ex),
         "--max-examples", "2", "--review-checks", "S001,S003"],
    )  # fmt: skip
    assert r.exit_code in (0, 1), r.output
    html = rep.read_text(encoding="utf-8")
    assert 'id="review"' in html and not re.search(r"https?://", html)
    assert rep.stat().st_size < 20 * 1024 * 1024
    pngs = list(ex.glob("*.png"))
    assert pngs and all(re.match(r"[A-Z]\d{3}__", p.name) for p in pngs)
    # at most 2 per check
    per_check: dict[str, int] = {}
    for p in pngs:
        per_check[p.name[:4]] = per_check.get(p.name[:4], 0) + 1
    assert max(per_check.values()) <= 2
