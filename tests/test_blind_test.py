"""scripts/blind_test.py: prepare + analyze end to end on a tiny synthetic set, and the same
result from key.csv / labels.csv files written in the old format (Turkish column names, labels
and yes/no values).

Repository-only: skipped when scripts/ is missing (the sdist does not ship it).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "blind_test.py"
if not SCRIPT.is_file():
    pytest.skip("scripts/ not available (sdist)", allow_module_level=True)


def _module():
    spec = importlib.util.spec_from_file_location("blind_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dataset(tmp: Path, n: int = 8) -> tuple[Path, Path, Path]:
    images, masks = tmp / "images", tmp / "masks"
    images.mkdir()
    masks.mkdir()
    rng = np.random.default_rng(0)
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (40, 50, 3), dtype=np.uint8)).save(
            images / f"s{i}.jpg"
        )
        m = np.zeros((40, 50), np.uint8)
        m[5 : 20 + i, 5:30] = 255
        Image.fromarray(m).save(masks / f"s{i}.png")
    issues = [
        {"check_id": "G003", "severity": "WARNING", "sample_id": "s0", "score": 0.9, "data": {}},
        {"check_id": "G003", "severity": "INFO", "sample_id": "s1", "score": 0.5, "data": {}},
        {"check_id": "R002", "severity": "INFO", "sample_id": "s2", "score": 0.7, "data": {}},
        {"check_id": "L002", "severity": "WARNING", "sample_id": "s3", "score": 1.0,
         "data": {"sample_a": "s3", "sample_b": "s4"}},
    ]  # fmt: skip
    run = tmp / "run.json"
    run.write_text(
        json.dumps({"seglint_version": "test", "summary": {"n_samples": n}, "issues": issues}),
        encoding="utf-8",
    )
    return images, masks, run


def _label(out: Path, verdicts: dict[str, str]) -> None:
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "verdict", "note"])
        for item, v in verdicts.items():
            w.writerow([item, v, "n" + item])


def _write_old_format(src: Path, dst: Path) -> None:
    """Rewrite key.csv / labels.csv with the old Turkish names, as older script versions did."""
    dst.mkdir()
    old_cols = {"item": "no", "sample_id": "gercek_id", "flagged": "isaretli_mi",
                "check": "kontrol", "score": "skor", "severity": "siddet",
                "all_checks": "tum_kontroller", "verdict": "karar", "note": "not"}  # fmt: skip
    old_vals = {"yes": "evet", "no": "hayir", "PROBLEM": "SORUNLU", "UNSURE": "EMIN_DEGILIM"}
    for name in ("key.csv", "labels.csv"):
        with open(src / name, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        rows[0] = [old_cols[c] for c in rows[0]]
        body = [[old_vals.get(v, v) if j > 0 else v for j, v in enumerate(r)] for r in rows[1:]]
        with open(dst / name, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([rows[0], *body])


def test_prepare_and_analyze_end_to_end_and_old_files(tmp_path):
    bt = _module()
    images, masks, run = _dataset(tmp_path)
    out = tmp_path / "out"
    bt.prepare(
        argparse.Namespace(run=str(run), images=str(images), masks=str(masks), mask_suffix="",
                           out=str(out), n=2, seed=1, force=False)
    )  # fmt: skip
    with open(out / "key.csv", encoding="utf-8") as f:
        key = list(csv.DictReader(f))
    assert list(key[0]) == bt.KEY_COLUMNS
    assert sorted(r["flagged"] for r in key) == ["no", "no", "yes", "yes"]
    flagged = {r["sample_id"] for r in key if r["flagged"] == "yes"}
    assert flagged == {"s0", "s2"}  # the two highest scores; L002 (pair check) is not eligible
    unflagged = {r["sample_id"] for r in key if r["flagged"] == "no"}
    assert not unflagged & {"s0", "s1", "s2", "s3", "s4"}  # never mentioned by any check
    assert len(list((out / "review").glob("*.png"))) == 4

    by_sample = {r["sample_id"]: r["item"] for r in key}
    verdicts = {by_sample["s0"]: "PROBLEM", by_sample["s2"]: "OK"}
    u1, u2 = sorted(unflagged)
    verdicts[by_sample[u1]] = "problem"  # case does not matter
    verdicts[by_sample[u2]] = "UNSURE"
    _label(out, dict(sorted(verdicts.items())))
    bt.analyze(argparse.Namespace(out=str(out)))
    result = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert result["unsure"] == {"total": 1, "flagged": 0, "unflagged": 1}
    assert result["flagged_problem_rate"]["problem"] == 1
    assert result["flagged_problem_rate"]["n"] == 2
    assert result["unflagged_problem_rate"]["problem"] == 1
    assert result["unflagged_problem_rate"]["n"] == 1
    assert [r["sample_id"] for r in result["flagged_but_ok"]] == ["s2"]
    assert [r["sample_id"] for r in result["missed"]] == [u1]

    old = tmp_path / "old"
    _write_old_format(out, old)
    assert "gercek_id" in (old / "key.csv").read_text(encoding="utf-8")
    assert bt.analyze_files(old) == result


def test_invalid_and_missing_labels_stop(tmp_path):
    bt = _module()
    images, masks, run = _dataset(tmp_path)
    out = tmp_path / "out"
    bt.prepare(
        argparse.Namespace(run=str(run), images=str(images), masks=str(masks), mask_suffix="",
                           out=str(out), n=2, seed=1, force=False)
    )  # fmt: skip
    _label(out, {"001": "OK", "002": "MAYBE", "003": "OK"})
    with pytest.raises(SystemExit, match="MAYBE"):
        bt.analyze_files(out)
