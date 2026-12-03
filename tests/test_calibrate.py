"""calibrate, sensitivity, budget, precedence and --explain-config (synthetic data only)."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from seglint._toml import tomllib
from seglint.calibrate import MARKER, split_head
from seglint.checks.base import get_checks
from seglint.cli import app
from seglint.config import (
    SENSITIVITY_K,
    Config,
    ConfigError,
    apply_sensitivity,
    config_from_dict,
    load_config,
)
from seglint.loaders.png_masks import discover
from seglint.pipeline import run_pipeline
from seglint.relative import dataset_stats, measure_stats, skip_reason

from .fixtures.make_relative import H, W, _ellipse, make_relative_dataset

runner = CliRunner()


def make_ds(root: Path, n: int, n_cls2: int = 0, seed: int = 0) -> None:
    """n masks with a class-1 ellipse; the first n_cls2 also carry a class-2 disc on the right."""
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir(parents=True)
    for i in range(n):
        m = _ellipse(
            H, W, 0.4 + rng.uniform(-0.05, 0.05), 0.5, rng.uniform(0.08, 0.2),
            rng.uniform(1.0, 1.6), rng.uniform(0, 180),
        )  # fmt: skip
        if i < n_cls2:
            cv2.circle(m, (100, 48), int(rng.integers(6, 10)), 2, -1)
        cv2.imwrite(str(root / "masks" / f"s{i:03d}.png"), m)
        cv2.imwrite(
            str(root / "images" / f"s{i:03d}.png"), rng.integers(0, 255, (H, W, 3), np.uint8)
        )


def ds_args(root: Path) -> list[str]:
    return ["--images", str(root / "images"), "--masks", str(root / "masks")]


@pytest.fixture(scope="module")
def rel_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("rel")
    make_relative_dataset(root, seed=3)
    return root


@pytest.fixture(scope="module")
def calibrated(rel_root, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("cal") / "seglint.toml"
    r = runner.invoke(app, ["calibrate", *ds_args(rel_root), "-o", str(out)])
    assert r.exit_code == 0, r.output
    return out


# --- calibrate output ------------------------------------------------------------------------


@pytest.mark.slow
def test_calibrate_writes_valid_toml_with_comments(calibrated):
    text = calibrated.read_text(encoding="utf-8")
    data = tomllib.loads(text)
    cal = data["calibrated"]
    assert cal["n_valid"] == 174 and cal["sensitivity"] == "balanced"
    assert data["calibrated"]["thresholds"]["relative_k"] == 3.5
    assert "area_frac" in cal["stats"] and "global" in cal["stats"]["area_frac"]
    # plain-English comments with real numbers sit above the thresholds
    assert "Object-count threshold (R004)" in text
    assert "extreme relative to this dataset" in text
    assert "Raise k to flag fewer" in text
    assert "fixed, not calibrated" in text
    assert "near_empty_info_frac" in cal["thresholds"]  # absolute checks are written too
    assert text.index("Absolute checks: fixed") < text.index("near_empty_info_frac = ")


@pytest.mark.slow
def test_calibrate_roundtrip_reads_back_exact_statistics(calibrated, rel_root):
    cfg = load_config(None, calibrated)
    assert cfg.reference is not None and cfg.reference.n_samples == 174
    assert cfg.sources["thresholds.relative_k"] == "calibrated"
    found = discover(None, None, rel_root / "images", rel_root / "masks")
    res = run_pipeline(found.samples, [], Config())
    fresh = dataset_stats([r for r in res.records if r.valid_labels], Config())
    for measure, per in fresh.items():
        for cls, st in per.items():
            if cls is not None and st.source != "class":
                continue
            ref = cfg.reference.stats[measure][cls]
            assert (ref.n, ref.median, ref.scale, ref.scale_rule) == (
                st.n, st.median, st.scale, st.scale_rule,
            )  # fmt: skip


def test_check_with_calibration_matches_self_statistics(calibrated, rel_root, tmp_path):
    """Judging a dataset against its own frozen statistics equals judging it against itself."""
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for cfgargs, out in (([], a), (["--config", str(calibrated)], b)):
        r = runner.invoke(app, ["check", *ds_args(rel_root), *cfgargs, "--json", str(out), "-q"])
        assert r.exit_code in (0, 1), r.output
    ia, ib = (json.loads(p.read_text())["issues"] for p in (a, b))
    key = lambda i: (i["check_id"], i["sample_id"], i["severity"])  # noqa: E731
    assert sorted(map(key, ia)) == sorted(map(key, ib))
    assert any(i["check_id"].startswith("R") for i in ib)
    assert json.loads(b.read_text())["dataset_normal"]["reference"] == {"n_samples": 174}


def test_reference_judges_a_new_small_batch(calibrated, tmp_path):
    """A 12-sample batch has no statistics of its own but is judged against the reference."""
    batch = tmp_path / "batch"
    make_ds(batch, 12, seed=5)
    big = np.zeros((H, W), np.uint8)
    big[4:-4, 6:-6] = 1  # ~85% of the image: extreme against the reference
    cv2.imwrite(str(batch / "masks" / "s000.png"), big)
    out = tmp_path / "o.json"
    r = runner.invoke(
        app, ["check", *ds_args(batch), "--config", str(calibrated), "--json", str(out), "-q"]
    )
    assert r.exit_code in (0, 1), r.output
    issues = json.loads(out.read_text())["issues"]
    assert not any(i["check_id"] == "R000" for i in issues)
    r001 = [i for i in issues if i["check_id"] == "R001"]
    assert [i["sample_id"] for i in r001] == ["s000"]
    assert r001[0]["data"]["stats_source"] == "class" and r001[0]["data"]["n_stats"] == 174


def test_recalibrate_keeps_user_part_and_refuses_foreign_file(calibrated, rel_root, tmp_path):
    out = tmp_path / "seglint.toml"
    out.write_text(
        calibrated.read_text().replace("# [thresholds]", "[thresholds]\nrelative_k = 4.5\n#")
    )
    assert split_head(out) is not None
    r = runner.invoke(
        app, ["calibrate", *ds_args(rel_root), "-o", str(out), "--sensitivity", "strict"]
    )
    assert r.exit_code == 0, r.output
    text = out.read_text()
    assert "relative_k = 4.5" in text and text.count(MARKER) == 1
    assert tomllib.loads(text)["calibrated"]["thresholds"]["relative_k"] == 2.5
    foreign = tmp_path / "other.toml"
    foreign.write_text("ignore_index = 7\n")
    r = runner.invoke(app, ["calibrate", *ds_args(rel_root), "-o", str(foreign)])
    assert r.exit_code == 2 and foreign.read_text() == "ignore_index = 7\n"
    r = runner.invoke(app, ["calibrate", *ds_args(rel_root), "-o", str(foreign), "--force"])
    assert r.exit_code == 0 and MARKER in foreign.read_text()


# --- small datasets ---------------------------------------------------------------------------


def test_small_dataset_calibrate_and_check_fall_back_safely(tmp_path):
    root = tmp_path / "tiny"
    make_ds(root, 20)
    out = tmp_path / "seglint.toml"
    r = runner.invoke(app, ["calibrate", *ds_args(root), "-o", str(out)])
    assert r.exit_code == 0 and "no statistics written" in r.output.replace("\n", " ")
    cfg = load_config(None, out)
    assert cfg.reference is None  # nothing frozen: check computes (and skips) by itself
    j = tmp_path / "o.json"
    r = runner.invoke(app, ["check", *ds_args(root), "--config", str(out), "--json", str(j), "-q"])
    assert r.exit_code in (0, 1)
    data = json.loads(j.read_text())
    assert [i["check_id"] for i in data["issues"] if i["check_id"] == "R000"] == ["R000"]
    assert data["dataset_normal"]["relative_skipped"]


@pytest.mark.slow
def test_reference_below_min_relative_samples_says_so(tmp_path):
    ref_root, new_root = tmp_path / "ref", tmp_path / "new"
    make_ds(ref_root, 40)  # >= 30 for statistics, < 50 for relative checks
    make_ds(new_root, 80, seed=2)
    out = tmp_path / "seglint.toml"
    r = runner.invoke(app, ["calibrate", *ds_args(ref_root), "-o", str(out)])
    assert r.exit_code == 0 and "skips" in r.output.replace("\n", " ")
    cfg = load_config(None, out)
    assert cfg.reference is not None and "calibrated reference has only 40" in skip_reason(cfg, 80)
    j = tmp_path / "o.json"
    runner.invoke(app, ["check", *ds_args(new_root), "--config", str(out), "--json", str(j), "-q"])
    msgs = [i["message"] for i in json.loads(j.read_text())["issues"] if i["check_id"] == "R000"]
    assert msgs and "reference has only 40" in msgs[0]


# --- per-class statistics ---------------------------------------------------------------------


@pytest.mark.slow
def test_per_class_stats_with_global_fallback(tmp_path):
    root = tmp_path / "two"
    make_ds(root, 80, n_cls2=12)  # class 2 has 12 < 30 samples
    found = discover(None, None, root / "images", root / "masks")
    res = run_pipeline(found.samples, [], Config())
    st = measure_stats(res.records, Config(), "area_frac")
    assert st[1].source == "class" and st[1].n == 80
    assert st[2].source == "global_fallback" and st[2].n == st[None].n == 92
    out = tmp_path / "seglint.toml"
    r = runner.invoke(app, ["calibrate", *ds_args(root), "-o", str(out)])
    assert r.exit_code == 0, r.output
    text = out.read_text()
    assert "[calibrated.stats.area_frac.class_1]" in text
    assert "class_2]" not in text and "class(es) 2 have fewer than 30" in text
    cfg = load_config(None, out)
    ref = measure_stats(res.records, cfg, "area_frac")  # via the frozen reference
    assert ref[1].source == "class" and ref[2].source == "global_fallback"
    assert ref[2].median == st[None].median


# --- sensitivity ------------------------------------------------------------------------------


def test_sensitivity_mapping_and_per_check_override_reset():
    assert SENSITIVITY_K == {"strict": 2.5, "balanced": 3.5, "relaxed": 5.0}
    cfg = config_from_dict({"thresholds": {"relative_k": 9.0, "relative_k_shape": 2.0}})
    apply_sensitivity(cfg, "relaxed")
    assert cfg.thresholds.relative_k == 5.0 and cfg.thresholds.relative_k_shape == 0.0
    assert "cli" in cfg.sources["thresholds.relative_k"]
    with pytest.raises(ConfigError):
        apply_sensitivity(cfg, "paranoid")


def test_sensitivity_changes_flag_counts_and_bad_value_exits_2(rel_root, tmp_path):
    counts = {}
    for s in ("strict", "balanced", "relaxed"):
        j = tmp_path / f"{s}.json"
        r = runner.invoke(
            app, ["check", *ds_args(rel_root), "--sensitivity", s, "--json", str(j), "-q"]
        )
        assert r.exit_code in (0, 1), r.output
        data = json.loads(j.read_text())
        counts[s] = sum(
            1 for i in data["issues"] if i["check_id"] in ("R001", "R002", "R003", "R004")
        )
        assert data["dataset_normal"]["sensitivity"] == s
        assert data["dataset_normal"]["k"] == SENSITIVITY_K[s]
    assert counts["strict"] > counts["balanced"] >= counts["relaxed"]
    r = runner.invoke(app, ["check", *ds_args(rel_root), "--sensitivity", "wild"])
    assert r.exit_code == 2


# --- budget -----------------------------------------------------------------------------------


def _budget_run(root, tmp_path, n, extra=()):
    j = tmp_path / f"b{n}.json"
    r = runner.invoke(app, ["check", *ds_args(root), "--budget", str(n), "--json", str(j), *extra])
    assert r.exit_code in (0, 1), r.output
    return json.loads(j.read_text()), r


def test_budget_returns_exactly_n_flagged_first(rel_root, tmp_path):
    # all absolute rows + exactly `budget` relative/geometric rows (absolute ones are never cut)
    data, r = _budget_run(rel_root, tmp_path, 10)
    b = data["budget"]
    assert b["n_absolute"] == len(b["absolute_rows"]) > 0
    assert all(x["tier"] == "absolute" for x in b["absolute_rows"])
    assert b["returned"] == len(b["rows"]) == 10 and b["n_below_threshold"] == 0
    assert [x["rank"] for x in b["rows"]] == list(range(1, 11))
    assert all(not x["below_threshold"] and x["checks"] for x in b["rows"])
    assert all(x["tier"] != "absolute" for x in b["rows"])
    assert "Review list" in r.output


def test_budget_fills_with_below_threshold_rows(rel_root, tmp_path):
    base = tmp_path / "base.json"
    runner.invoke(app, ["check", *ds_args(rel_root), "--json", str(base), "-q"])
    flagged = {i["sample_id"] for i in json.loads(base.read_text())["issues"]}
    # the relative/geometric part: flagged samples that are not in the absolute list
    first, _ = _budget_run(rel_root, tmp_path, 1)
    absolute = {x["sample_id"] for x in first["budget"]["absolute_rows"]}
    others = flagged - absolute
    n = len(others) + 15
    data, r = _budget_run(rel_root, tmp_path, n)
    b = data["budget"]
    assert {x["sample_id"] for x in b["absolute_rows"]} == absolute  # all, never cut
    rows = b["rows"]
    assert len(rows) == n and b["n_below_threshold"] == 15
    assert {x["sample_id"] for x in rows[: len(others)]} == others  # flagged ones first
    tail = rows[len(others) :]
    assert all(x["below_threshold"] and x["checks"] == [] for x in tail)
    assert all(x["why"] is not None and x["ratio"] < 1.0 for x in tail)
    assert [x["ratio"] for x in tail] == sorted((x["ratio"] for x in tail), reverse=True)
    assert "below threshold" in r.output
    assert b["absolute_rows"][0]["tier"] == "absolute"  # absolute findings are listed apart


def test_budget_wins_over_sensitivity(rel_root, tmp_path):
    data, r = _budget_run(rel_root, tmp_path, 5, ("--sensitivity", "strict"))
    assert data["budget"]["overrides_sensitivity"] == "strict"
    assert data["dataset_normal"]["sensitivity"] is None and data["dataset_normal"]["k"] == 3.5
    assert "ignored" in r.output.replace("\n", " ")


def test_budget_larger_than_dataset_returns_all(tmp_path):
    root = tmp_path / "s"
    make_ds(root, 20)
    data, _ = _budget_run(root, tmp_path, 100)
    assert data["budget"]["returned"] == 20


# --- precedence and --explain-config ----------------------------------------------------------


def test_precedence_layers(tmp_path):
    cal_only = config_from_dict({"calibrated": {"thresholds": {"relative_k": 3.0}}})
    assert cal_only.thresholds.relative_k == 3.0
    assert cal_only.sources["thresholds.relative_k"] == "calibrated"
    both = config_from_dict(
        {"thresholds": {"relative_k": 4.0}, "calibrated": {"thresholds": {"relative_k": 3.0}}}
    )
    assert both.thresholds.relative_k == 4.0
    assert both.sources["thresholds.relative_k"] == "user config"
    apply_sensitivity(both, "strict")  # CLI on top
    assert both.thresholds.relative_k == 2.5 and both.sources["thresholds.relative_k"].startswith(
        "cli"
    )
    assert Config().sources.get("thresholds.relative_k", "default") == "default"
    with pytest.raises(ConfigError):
        config_from_dict({"calibrated": {"stats": {"nope": {"global": {}}}}})


def test_explain_config_shows_every_layer_and_does_not_scan(tmp_path):
    f = tmp_path / "seglint.toml"
    f.write_text(
        "mask_suffix = '_m'\n[thresholds]\nrelative_k_shape = 6.0\n\n" + MARKER + "\n"
        "[calibrated.options]\nignore_index = 7\nbinary = true\n"
        "[calibrated.thresholds]\nrelative_k = 3.0\nnear_empty_info_frac = 0.002\n"
    )
    r = runner.invoke(
        app,
        ["check", str(tmp_path / "does-not-exist"), "--config", str(f), "--explain-config",
         "--binary", "--background", "3", "--budget", "7"],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    rows = {}
    for line in r.output.splitlines():
        cells = [c.strip() for c in line.split("│") if c.strip()]
        if len(cells) == 3:
            rows[cells[0]] = (cells[1], cells[2])
    assert rows["mask_suffix"] == ("_m", "user config")
    assert rows["ignore_index"] == ("7", "calibrated")
    assert rows["binary"][1] == "cli" and rows["background_index"] == ("3", "cli")
    assert rows["thresholds.relative_k"] == ("3.0", "calibrated")
    assert rows["thresholds.relative_k_shape"] == ("6.0", "user config")
    assert rows["thresholds.near_empty_info_frac"] == ("0.002", "calibrated")
    assert rows["thresholds.relative_k_holes"][1] == "default"
    assert "budget: 7" in r.output


# --- JSON data for the report -----------------------------------------------------------------


def test_json_has_normal_provenance_and_absolute_thresholds(rel_root, tmp_path):
    j = tmp_path / "o.json"
    r = runner.invoke(app, ["check", *ds_args(rel_root), "--json", str(j), "-q"])
    assert r.exit_code in (0, 1)
    data = json.loads(j.read_text())
    normal = data["dataset_normal"]
    assert normal["k"] == 3.5 and normal["budget"] is None and normal["reference"] is None
    area = normal["measures"]["area_frac"]["classes"]["1"]
    lo, hi = area["normal_range"]
    assert lo < area["median"] < hi and area["source"] == "class" and area["n"] > 100
    assert "all" in normal["measures"]["object_count"]["classes"]
    assert data["config"]["provenance"]["thresholds.relative_k"] == "default"
    by = {}
    for i in data["issues"]:
        by.setdefault(i["check_id"], i)
    assert by["T005"]["data"]["threshold"] == 0.001 and by["T006"]["data"]["threshold"] == 0.95
    for rid in ("R001", "R002", "R003", "R004"):  # why-flagged data of relative findings
        d = by[rid]["data"]
        assert {"value", "median", "normal_range", "k"} <= set(d)
        assert "extreme relative to this dataset" in by[rid]["message"]
    assert "reference" in data["config"]


def test_cli_summary_notes_relative_wording(rel_root):
    r = runner.invoke(app, ["check", *ds_args(rel_root)])
    assert "extreme relative to this dataset" in r.output.replace("\n", " ")


def test_get_checks_unchanged_by_reference():
    assert [c.id for c in get_checks(select=["R"])] == ["R001", "R002", "R003", "R004"]


def test_budget_report_lists_every_absolute_finding_apart(rel_root, tmp_path):
    rep, j = tmp_path / "b.html", tmp_path / "b.json"
    r = runner.invoke(app, ["check", *ds_args(rel_root), "--budget", "3", "--report", str(rep),
                            "--json", str(j)])  # fmt: skip
    assert r.exit_code in (0, 1), r.output
    b = json.loads(j.read_text())["budget"]
    html = rep.read_text(encoding="utf-8")
    assert 'id="absolute-list"' in html and "never cut by --budget" in html
    assert f"Absolute findings: all {b['n_absolute']} samples" in html
    assert 'id="absolute-kinds"' in html  # per-kind counts at the top of the report
    assert "absolute findings by kind" in r.output and "limits only the second part" in r.output
