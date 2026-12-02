import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

import seglint
from seglint.cli import app
from seglint.config import Config
from seglint.models import Issue, Sample, Severity
from seglint.pipeline import PipelineResult
from seglint.report.html import (
    build_pair_panels,
    build_review_list,
    dataset_label,
    export_examples,
    render_report,
    safe_name,
    select_cards,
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
    assert top.severity == Severity.ERROR and top.sample_id == "val/s2"  # severity, then score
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


@pytest.mark.slow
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


def _pair_result(tmp_path, transform=1, name="flipH", with_iou=False):
    """A and B = mirrored A with a mirrored mask; one L002 (or L004) pair finding."""
    img, msk = tmp_path / "images", tmp_path / "masks"
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (20, 30, 3), dtype=np.uint8)
    ma = np.zeros((20, 30), np.uint8)
    ma[3:10, 4:12] = 1
    img.mkdir(parents=True)
    msk.mkdir(parents=True)
    Image.fromarray(a).save(img / "a.png")
    Image.fromarray(ma).save(msk / "a.png")
    Image.fromarray(a[:, ::-1].copy()).save(img / "b.png")
    Image.fromarray(ma[:, ::-1].copy()).save(msk / "b.png")
    sa = Sample("train/a", "train", img / "a.png", msk / "a.png")
    sb = Sample("val/b", "val", img / "b.png", msk / "b.png")
    data = {
        "sample_a": sa.id, "sample_b": sb.id, "split_a": "train", "split_b": "val",
        "phash_distance": 2, "dhash_distance": 3, "transform": name, "transform_id": transform,
        "exact": False,
    }  # fmt: skip
    if with_iou:
        data.update(iou=0.4, class_iou={"1": 0.4}, iou_threshold=0.9)
    cid = "L004" if with_iou else "L003"
    issue = Issue(cid, Severity.ERROR, sa.id, "train", "pair", 0.8, data)
    return PipelineResult([sa, sb], [], [issue]), sa, sb


def test_pair_card_has_five_panels_transform_and_distances(tmp_path):
    res, sa, sb = _pair_result(tmp_path, with_iou=True)
    html, info = render_report(res, Config(), "ds")
    assert info["pair_cards"] == 1
    assert html.count('<figure class="panel">') == 5
    for label in ("image A", "image B (aligned)", "mask A", "mask B", "mask difference"):
        assert f"<figcaption>{label}" in html
    assert "transform of B: flipH" in html and "pHash distance 2, dHash distance 3" in html
    assert "mask IoU 0.40" in html
    assert 'data-split="train val"' in html  # filterable by either split
    pp = build_pair_panels(sa, sb, 1, Config())
    assert pp.diff is not None and not (pp.diff == (220, 40, 40)).all(axis=-1).any()  # B aligned
    assert (pp.diff == (150, 150, 150)).all(axis=-1).any()
    # without alignment the same masks disagree
    raw = build_pair_panels(sa, sb, 0, Config())
    assert (raw.diff == (220, 40, 40)).all(axis=-1).any()
    html0, _ = render_report(_pair_result(tmp_path / "x", 0, "identity")[0], Config(), "ds")
    assert "transform of B" not in html0 and "(aligned)" not in html0


def test_pair_export_png_has_five_panels_and_both_ids(tmp_path):
    res, _, _ = _pair_result(tmp_path)
    (f,) = export_examples(res, Config(), tmp_path / "ex")
    assert f.name == "L003__train_a__val_b.png"
    with Image.open(f) as im:
        assert im.size[0] > 4 * im.size[1]  # five panels in a row


def test_counter_counts_only_findings_not_review_rows_or_duplicates(tmp_path):
    res = _result(tmp_path)
    html, info = render_report(res, Config(), "ds", review_checks=["G002", "G003"], review_limit=0)
    n_finding = len(re.findall(r'class="card item finding"', html))
    assert n_finding == info["cards"] == len(res.issues)
    assert info["review_rows"] == 6  # rows + review cards exist but are not "finding"
    assert html.count('class="card item"') == 6 and html.count('<tr class="item"') == 6
    # the script counts findings only, over the filtered set
    assert 'el.classList.contains("finding")) shown++' in html
    assert "findings.length" in html and "items.length" not in html


def test_header_shows_last_folder_by_default(tmp_path):
    p = tmp_path / "private_user" / "mydata"
    p.mkdir(parents=True)
    assert dataset_label(p, None) == "mydata"
    assert dataset_label(None, p / "images") == "mydata"
    assert dataset_label(p, None, full=True) == str(p)
    img, msk = p / "images", p / "masks"
    for k in range(3):
        write_pair(img, msk, f"s{k}", size=(16, 16))
    rep, rep2 = tmp_path / "r.html", tmp_path / "r2.html"
    assert runner.invoke(app, ["check", str(p), "--report", str(rep)]).exit_code in (0, 1)
    assert runner.invoke(
        app, ["check", str(p), "--report", str(rep2), "--report-full-path"]
    ).exit_code in (0, 1)
    html, full = rep.read_text(encoding="utf-8"), rep2.read_text(encoding="utf-8")
    assert "dataset: mydata " in html and "private_user" not in html
    assert "private_user" in full


def test_clean_checks_listed_at_bottom(tmp_path):
    res = _result(tmp_path)
    html, _ = render_report(res, Config(), "ds", checks_run=["G002", "G003", "G009", "S001"])
    assert "Checks that ran with 0 findings: G009: 0 findings, S001: 0 findings" in html
    html, _ = render_report(res, Config(), "ds", checks_run=["G002"])
    assert "Checks that ran with 0 findings" not in html


def test_review_limit_default_and_full_list(tmp_path):
    res = _result(tmp_path, n=8)
    html, info = render_report(res, Config(), "ds", review_checks=["G002"], review_limit=3)
    assert (info["review_rows"], info["review_rows_total"]) == (3, 8)
    assert "top 3 of 8" in html and "--review-all" in html
    html, info = render_report(res, Config(), "ds", review_checks=["G002"], review_limit=None)
    assert info["review_rows"] == 8 and "--review-all" not in html
    from seglint.report.html import DEFAULT_REVIEW_LIMIT

    assert DEFAULT_REVIEW_LIMIT == 30


@pytest.mark.parametrize("tid", range(8))
def test_pair_panels_align_every_dihedral_transform_on_rgb_images(tmp_path, tid):
    from seglint.hashing import DIHEDRAL_INVERSE, DIHEDRAL_NAMES, apply_dihedral

    rng = np.random.default_rng(1)
    a = rng.integers(0, 255, (20, 30, 3), dtype=np.uint8)
    ma = np.zeros((20, 30), np.uint8)
    ma[2:9, 3:15] = 1
    # B = T(A); aligning B with the inverse transform id must reproduce A's mask exactly
    t = DIHEDRAL_INVERSE[tid]
    d = tmp_path / str(tid)
    d.mkdir()
    Image.fromarray(np.ascontiguousarray(apply_dihedral(a, tid))).save(d / "b.png")
    Image.fromarray(np.ascontiguousarray(apply_dihedral(ma, tid))).save(d / "bm.png")
    Image.fromarray(a).save(d / "a.png")
    Image.fromarray(ma).save(d / "am.png")
    sa = Sample("a", None, d / "a.png", d / "am.png")
    sb = Sample("b", None, d / "b.png", d / "bm.png")
    pp = build_pair_panels(sa, sb, t, Config())
    assert DIHEDRAL_NAMES[tid]
    assert pp.image_b.shape == pp.image_a.shape and pp.diff.shape[:2] == pp.image_a.shape[:2]
    assert not (pp.diff == (220, 40, 40)).all(axis=-1).any()  # masks agree after alignment
    assert not (pp.diff == (40, 80, 220)).all(axis=-1).any()


def _merged_pair_result(tmp_path):
    """One pair with an L002 (INFO, similar) and an L004 (WARNING, near-identical) finding, a second
    pair with only L002, and one sample finding."""
    res, sa, sb = _pair_result(tmp_path / "p1", with_iou=True)
    l004 = res.issues[0]
    l004.data.update(tier="near_identical")
    l002 = Issue("L002", Severity.INFO, sa.id, "train", "similar pair", 0.3, dict(l004.data))
    l002.data.update(tier="similar")
    l002.data.pop("iou")
    res2, sc, sd = _pair_result(tmp_path / "p2")
    for s in (sc, sd):
        res.samples.append(Sample("x_" + s.id, s.split, s.image_path, s.mask_path))
    other = Issue(
        "L002", Severity.WARNING, "x_" + sc.id, "train", "pair2", 0.9, dict(res2.issues[0].data)
    )
    other.data.update(tier="near_identical", sample_a="x_" + sc.id, sample_b="x_" + sd.id)
    other.data["transform"], other.data["transform_id"] = "identity", 0
    res.issues = [l004, l002, other, Issue("G002", Severity.INFO, sa.id, "train", "speck", 0.5)]
    return res


def test_one_card_per_pair_with_all_badges_and_tiers(tmp_path):
    res = _merged_pair_result(tmp_path)
    html, info = render_report(res, Config(), "ds")
    assert info["pair_cards"] == 2 and info["pair_cards_multi_badge"] == 1
    assert html.count('class="card item finding pair-card"') == 2
    assert html.count('<figure class="panel">') == 5 * 2 + 3  # 2 pair cards + 1 sample card
    assert 'data-badges="L002:INFO L004:ERROR"' in html
    assert "transform of B: flipH" in html and "transform of B: identity" not in html
    assert html.count('id="pairs"') == 1 and 'href="#pairs"' in html
    # every finding of the pair is on the card although the pair is listed once
    assert "similar pair" in html and "pair2" in html
    # the counter counts pairs once, review rows/duplicates not at all
    assert len(re.findall(r"item finding", html)) == info["cards"] == 3


def test_export_one_png_per_pair_named_with_both_ids_and_checks(tmp_path):
    res = _merged_pair_result(tmp_path)
    files = export_examples(res, Config(), tmp_path / "ex")
    names = sorted(p.name for p in files)
    assert len(files) == 3
    assert "L002-L004__train_a__val_b.png" in names  # both checks, both ids
    assert any(n.startswith("L002__x_train_a__x_val_b") for n in names)
    assert "G002__train_a.png" in names


def test_max_examples_applies_per_check_to_merged_pairs(tmp_path):
    res = _merged_pair_result(tmp_path)
    html, info = render_report(res, Config(), "ds", max_examples=1)
    # L002 top-1 is the x_ pair (0.9); L004 top-1 is the train/a pair: both pairs are shown
    assert info["pair_cards"] == 2
    _, groups = select_cards(res.issues, 1)
    assert [len(g.issues) for g in groups].count(2) == 1


# --- image-independent scope: what is normal, why flagged, budget, provenance ---------------


_ST = {"n": 120, "median": 0.12, "normal_range": [0.03, 0.38]}


def _dn(frozen=False):
    return {
        "k": 3.5, "k_source": "default", "sensitivity": None, "budget": None,
        "n_valid_samples": 120, "relative_skipped": None,
        "reference": {"n_samples": 500} if frozen else None,
        "measures": {
            "area_frac": {
                "label": "area fraction", "group": "area_frac",
                "classes": {
                    "all": {**_ST, "source": "global"},
                    "1": {**_ST, "source": "class"},
                },
            },
            "object_count": {
                "label": "object count", "group": "object_count",
                "classes": {
                    "1": {"n": 120, "median": 1.0, "normal_range": [1.0, 2.0], "source": "class"}
                },
            },
        },
    }  # fmt: skip


def _rel_issue(sid="a"):
    d = {
        "measure": "area_frac", "value": 0.91, "median": 0.12, "normal_range": [0.03, 0.38],
        "k": 3.5, "z": 7.0, "stats_source": "class", "class": 1,
    }  # fmt: skip
    return Issue("R001", Severity.WARNING, sid, None, "extreme", 1.0, d)


def test_why_sentences_from_data():
    from seglint.report.html import finding_ratio, why_sentence

    w = why_sentence(_rel_issue())
    assert "area fraction 91.0%" in w and "dataset median 12.0%" in w
    assert "normal range 3.0%–38.0%" in w and "extreme relative to this dataset" in w
    assert finding_ratio(_rel_issue()) == pytest.approx(2.0)
    t6 = Issue("T006", Severity.WARNING, "a", None, "m", 1.0,
               {"foreground_frac": 0.994, "threshold": 0.95, "warn_threshold": 0.99})  # fmt: skip
    assert why_sentence(t6) == "covers 99.4% of the image (threshold 95%, WARNING from 99%)"
    d5 = {"foreground_frac": 0.0005, "threshold": 0.001, "warn_threshold": 0.0001}
    t5 = Issue("T005", Severity.INFO, "a", None, "m", 1.0, d5)
    assert why_sentence(t5) == "covers 0.05% of the image (threshold 0.1%, WARNING below 0.01%)"
    assert finding_ratio(t6) is None
    assert why_sentence(Issue("S001", Severity.ERROR, "a", None, "m")) is None


def test_report_has_normal_panel_why_lines_slider_and_provenance(tmp_path):
    res = _result(tmp_path)
    res.issues = [_rel_issue(res.samples[0].id), res.issues[0]]
    prov = [("thresholds.relative_k", 3.5, "default"), ("binary", True, "cli")]
    html, _ = render_report(
        res, Config(), "ds", dataset_normal=_dn(), provenance=prov, checks_run=["R001"]
    )
    assert 'id="normal"' in html and "What is normal in this dataset" in html
    assert "Statistics computed from this dataset (120 usable samples)" in html
    assert "k = 3.5" in html and "balanced sensitivity" in html
    assert "<td>area fraction</td><td>1</td>" in html and "3.0%–38.0%" in html
    assert "<td>object count</td>" in html and "<td>all</td>" not in html  # class rows win
    assert "why flagged: class 1 area fraction 91.0%" in html
    assert 'data-ratio="2.000"' in html  # relative card carries its ratio for the slider
    assert html.count("data-ratio=") == 1  # the absolute-style G002 card has none
    assert 'id="f-ratio"' in html and "parseFloat(el.dataset.ratio) >= tr" in html
    assert (
        '<details id="provenance">' in html and "<td>binary</td><td>True</td><td>cli</td>" in html
    )
    assert not re.search(r"https?://", html)
    frozen, _ = render_report(res, Config(), "ds", dataset_normal=_dn(frozen=True))
    assert "frozen calibration statistics (500 reference samples)" in frozen
    none, _ = render_report(res, Config(), "ds")
    assert 'id="normal"' not in none and 'id="provenance"' not in none and "f-ratio" in none


def test_budget_section_marks_below_threshold_rows_and_override(tmp_path):
    res = _result(tmp_path, n=3)
    ids = [s.id for s in res.samples]
    why = {"class": 1, "measure": "area_frac", "value": 0.2, "median": 0.12,
           "normal_range": [0.03, 0.38], "k": 3.5, "stats_source": "class"}  # fmt: skip
    rows = [
        {"rank": 1, "sample_id": ids[0], "below_threshold": False, "max_severity": "WARNING",
         "checks": ["G002"], "ratio": 1.4, "message": "m", "why": None},
        {"rank": 2, "sample_id": ids[1], "below_threshold": True, "max_severity": None,
         "checks": [], "ratio": 0.57, "message": None, "why": why},
    ]  # fmt: skip
    budget = {"budget": 2, "returned": 2, "n_below_threshold": 1,
              "overrides_sensitivity": "strict", "rows": rows}  # fmt: skip
    html, info = render_report(
        res, Config(), "ds", budget=budget, dataset_normal={**_dn(), "budget": 2}
    )
    assert 'id="budget"' in html and "the 2 most suspicious samples (budget 2)" in html
    assert "1 of 2 rows crossed a threshold" in html
    assert html.count('<span class="tag">below threshold</span>') >= 2  # table row + card
    assert '<tr class="below">' in html
    assert "--sensitivity strict was ignored because --budget wins" in html
    assert "why listed: class 1 area fraction 20.0%; dataset median 12.0%" in html
    assert "0.57x the distance that counts as extreme" in html
    assert "Budget: the 2 most suspicious samples" in html
    # budget cards are not findings: they are never counted or filtered
    assert 'class="card below"' in html and info["cards"] == len(res.issues)
    assert len(re.findall(r"item finding", html)) == info["cards"]
    plain, _ = render_report(res, Config(), "ds")
    assert 'id="budget"' not in plain


@pytest.mark.slow
def test_cli_passes_normal_budget_and_provenance_to_the_report(synth, tmp_path):
    rep = tmp_path / "b.html"
    r = runner.invoke(
        app,
        ["check", str(synth), "--report", str(rep), "--budget", "5", "--sensitivity", "strict"],
    )
    assert r.exit_code in (0, 1), r.output
    html = rep.read_text(encoding="utf-8")
    assert 'id="normal"' in html and 'id="budget"' in html and 'id="provenance"' in html
    assert "--sensitivity strict was ignored because --budget wins" in html
    assert "<td>thresholds.relative_k</td>" in html
    rep2 = tmp_path / "s.html"
    r = runner.invoke(app, ["check", str(synth), "--report", str(rep2), "--sensitivity", "strict"])
    assert r.exit_code in (0, 1), r.output
    html2 = rep2.read_text(encoding="utf-8")
    assert "strict sensitivity" in html2 and "k = 2.5" in html2 and 'id="budget"' not in html2
