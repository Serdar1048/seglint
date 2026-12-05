"""Blind test of seglint findings against a human reviewer (optional, not run in CI).

Two subcommands:

  prepare  Pick the top-N flagged samples and N random unflagged samples from a seglint JSON
           result, shuffle them, renumber 001..2N and write anonymous review panels
           (image | mask | overlay, no ids or check names), an empty labels.csv and a hidden
           key.csv.
  analyze  Join the reviewer's labels.csv with key.csv and print precision / miss rate with
           Wilson 95% intervals, overall and per check.

Only sample-scope mask checks are eligible for the flagged pool. Pair checks (L001-L004) are
left out: a single image|mask panel cannot show whether two images are duplicates. A sample
counts as unflagged only if no check of any kind mentions it (including as the second sample of
a pair).

Example:
  python scripts/blind_test.py prepare --run run.json --images IMG_DIR --masks MASK_DIR \
      --mask-suffix _segmentation --out bench_out/blind
  python scripts/blind_test.py analyze --out bench_out/blind
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PAIR_CHECKS = {"L001", "L002", "L003", "L004"}
LABELS = {"OK", "PROBLEM", "UNSURE"}
KEY_COLUMNS = ["item", "sample_id", "flagged", "check", "score", "severity", "all_checks"]
LABEL_COLUMNS = ["item", "verdict", "note"]

# Old-file compatibility only: earlier versions of this script wrote Turkish column names, labels
# and yes/no values. analyze() still reads such key.csv / labels.csv files; nothing new is
# written with these names.
OLD_COLUMNS = {
    "no": "item", "gercek_id": "sample_id", "isaretli_mi": "flagged", "kontrol": "check",
    "skor": "score", "siddet": "severity", "tum_kontroller": "all_checks", "karar": "verdict",
    "not": "note",
}  # fmt: skip
OLD_VERDICTS = {"SORUNLU": "PROBLEM", "EMIN_DEGILIM": "UNSURE"}
OLD_FLAGGED = {"evet": "yes", "hayir": "no"}
OLD_LETTERS = {"\u0130": "I", "\u011e": "G"}  # dotted capital I, G with breve (Turkish keyboard)
OLD_ENCODING = "cp1254"  # labels saved by a spreadsheet program with a Turkish locale
PANEL_H = 480


def _all_mentioned(issues: list[dict]) -> set[str]:
    ids: set[str] = set()
    for i in issues:
        ids.add(i["sample_id"])
        data = i.get("data") or {}
        for key in ("sample_a", "sample_b"):
            if data.get(key):
                ids.add(data[key])
        for dup in data.get("duplicates") or []:
            ids.add(dup)
    return ids


def select(run: dict, all_ids: list[str], n: int, seed: int) -> tuple[list[dict], list[dict], dict]:
    issues = run["issues"]
    rng = random.Random(seed)

    by_sample: dict[str, list[dict]] = defaultdict(list)
    for i in issues:
        if i["check_id"] not in PAIR_CHECKS:
            by_sample[i["sample_id"]].append(i)

    # One candidate per sample: its highest-scoring eligible finding (ties: random but seeded).
    cands = []
    for sid, found in by_sample.items():
        top = max(found, key=lambda i: (i["score"], rng.random()))
        cands.append(
            {
                "id": sid,
                "check": top["check_id"],
                "severity": top["severity"],
                "score": top["score"],
                "all_checks": sorted({i["check_id"] for i in found}),
            }
        )
    rng.shuffle(cands)  # seeded tie-break before the stable sort
    cands.sort(key=lambda c: c["score"], reverse=True)

    cap = n // 2
    picked, per_check, skipped_by_cap = [], Counter(), Counter()
    for c in cands:
        if len(picked) == n:
            break
        if per_check[c["check"]] >= cap:
            skipped_by_cap[c["check"]] += 1
            continue
        picked.append(c)
        per_check[c["check"]] += 1

    mentioned = _all_mentioned(issues)
    if len(all_ids) != run["summary"]["n_samples"]:
        raise SystemExit(
            f"{len(all_ids)} masks found but the run scanned {run['summary']['n_samples']}"
        )
    clean = [s for s in all_ids if s not in mentioned]
    unflagged = [
        {"id": s, "check": "", "severity": "", "score": "", "all_checks": []}
        for s in rng.sample(clean, n)
    ]
    info = {
        "eligible_flagged_samples": len(cands),
        "picked_per_check": dict(per_check),
        "skipped_by_cap": dict(skipped_by_cap),
        "cap": cap,
        "unflagged_pool": len(clean),
        "excluded_pair_checks": sorted(PAIR_CHECKS),
        "score_range_picked": [picked[-1]["score"], picked[0]["score"]] if picked else None,
    }
    return picked, unflagged, info


def _fit(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    new_w = max(1, round(w * PANEL_H / h))
    interp = cv2.INTER_AREA if arr.ndim == 3 else cv2.INTER_NEAREST
    return cv2.resize(arr, (new_w, PANEL_H), interpolation=interp)


def panel(image_path: Path, mask_path: Path) -> Image.Image:
    img = cv2.cvtColor(cv2.imread(str(image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = np.array(Image.open(mask_path).convert("L")) > 0
    if mask.shape != img.shape[:2]:
        mask = cv2.resize(
            mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    img_s = _fit(img)
    mask_s = _fit(mask.astype(np.uint8)) > 0
    mask_rgb = np.where(mask_s[..., None], 255, 0).astype(np.uint8).repeat(3, axis=2)
    overlay = img_s.astype(np.float32)
    red = np.array([255, 0, 0], np.float32)
    overlay[mask_s] = overlay[mask_s] * 0.55 + red * 0.45
    edges = cv2.Canny(mask_s.astype(np.uint8) * 255, 50, 150) > 0
    overlay[edges] = (255, 255, 0)
    gap = np.full((PANEL_H, 8, 3), 255, np.uint8)
    row = np.concatenate([img_s, gap, mask_rgb, gap, overlay.astype(np.uint8)], axis=1)
    return Image.fromarray(row)


def prepare(args: argparse.Namespace) -> None:
    run = json.loads(Path(args.run).read_text(encoding="utf-8"))
    suffix = f"{args.mask_suffix}.png"
    all_ids = sorted(p.name[: -len(suffix)] for p in Path(args.masks).glob(f"*{suffix}"))
    picked, unflagged, info = select(run, all_ids, args.n, args.seed)
    rows = [dict(c, flagged="yes") for c in picked] + [dict(c, flagged="no") for c in unflagged]
    random.Random(args.seed).shuffle(rows)

    out = Path(args.out)
    review = out / "review"
    review.mkdir(parents=True, exist_ok=True)
    for old in review.glob("*.png"):
        old.unlink()

    images, masks = Path(args.images), Path(args.masks)
    for k, r in enumerate(rows, start=1):
        r["item"] = f"{k:03d}"
        img_path = next(images.glob(f"{r['id']}.*"))
        mask_path = masks / f"{r['id']}{args.mask_suffix}.png"
        panel(img_path, mask_path).save(review / f"{r['item']}.png")

    with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(KEY_COLUMNS)
        for r in rows:
            score = f"{r['score']:.4f}" if r["score"] != "" else ""
            w.writerow(
                [r["item"], r["id"], r["flagged"], r["check"], score, r["severity"],
                 " ".join(r["all_checks"])]
            )  # fmt: skip
    labels = out / "labels.csv"
    if labels.exists() and not args.force:
        raise SystemExit(f"{labels} exists; refusing to overwrite labels (use --force)")
    with open(labels, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(LABEL_COLUMNS)
        for r in rows:
            w.writerow([r["item"], "", ""])
    info.update(
        seed=args.seed,
        n_each=args.n,
        run_file=Path(args.run).name,
        seglint_version=run.get("seglint_version"),
    )
    (out / "selection_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def _rows(text: str) -> list[dict]:
    """CSV rows with the current column names (old column names are renamed)."""
    lines = text.splitlines()
    dialect = csv.Sniffer().sniff(lines[0], delimiters=",;\t")
    rows = []
    for r in csv.DictReader(lines, dialect=dialect):
        rows.append(
            {OLD_COLUMNS.get(k.strip(), k.strip()): (v or "").strip() for k, v in r.items()}
        )
    return rows


def _read_text(path: Path) -> str:
    for enc in ("utf-8-sig", OLD_ENCODING):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"cannot decode {path}")


def read_key(path: Path) -> dict[str, dict]:
    """item -> key row (sample_id, flagged yes/no, check, score, severity, all_checks)."""
    out = {}
    for r in _rows(_read_text(path)):
        r["flagged"] = OLD_FLAGGED.get(r.get("flagged", ""), r.get("flagged", ""))
        out[r["item"].zfill(3)] = r
    return out


def read_labels(path: Path) -> dict[str, dict]:
    """item -> {"verdict": OK | PROBLEM | UNSURE | "" | other, "note": text}."""
    out = {}
    for r in _rows(_read_text(path)):
        verdict = r.get("verdict", "").upper()
        for old, new in OLD_LETTERS.items():
            verdict = verdict.replace(old, new)
        verdict = OLD_VERDICTS.get(verdict, verdict)
        out[r["item"].zfill(3)] = {"verdict": verdict, "note": r.get("note", "")}
    return out


def analyze_files(out: Path) -> dict:
    labels = read_labels(out / "labels.csv")
    key = read_key(out / "key.csv")

    missing = [item for item in key if labels.get(item, {}).get("verdict", "") == ""]
    given = {v["verdict"] for v in labels.values() if v["verdict"]}
    bad = sorted(given - LABELS)
    if missing or bad:
        raise SystemExit(f"unlabelled: {missing}  invalid values: {bad}")

    rows = [dict(key[item], **labels[item]) for item in sorted(key)]
    unsure = [r for r in rows if r["verdict"] == "UNSURE"]
    decided = [r for r in rows if r["verdict"] != "UNSURE"]

    def frac(group: list[dict]) -> dict:
        k = sum(r["verdict"] == "PROBLEM" for r in group)
        lo, hi = wilson(k, len(group))
        return {"problem": k, "n": len(group), "rate": k / len(group) if group else None,
                "wilson95": [lo, hi]}  # fmt: skip

    flagged = [r for r in decided if r["flagged"] == "yes"]
    unflagged = [r for r in decided if r["flagged"] == "no"]
    per_check = {}
    for check in sorted({r["check"] for r in flagged}):
        per_check[check] = frac([r for r in flagged if r["check"] == check])

    return {
        "unsure": {
            "total": len(unsure),
            "flagged": sum(r["flagged"] == "yes" for r in unsure),
            "unflagged": sum(r["flagged"] == "no" for r in unsure),
        },
        "flagged_problem_rate": frac(flagged),
        "unflagged_problem_rate": frac(unflagged),
        "flagged_problem_rate_per_check": per_check,
        "flagged_but_ok": [
            {
                k: r[k]
                for k in ("item", "sample_id", "check", "score", "severity", "all_checks", "note")
            }
            for r in sorted(flagged, key=lambda r: -float(r["score"] or 0))
            if r["verdict"] == "OK"
        ],  # fmt: skip
        "missed": [
            {k: r[k] for k in ("item", "sample_id", "note")}
            for r in unflagged
            if r["verdict"] == "PROBLEM"
        ],
    }


def analyze(args: argparse.Namespace) -> None:
    out = Path(args.out)
    result = analyze_files(out)
    (out / "analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--run", required=True, help="seglint JSON result (--json output)")
    pp.add_argument("--images", required=True)
    pp.add_argument("--masks", required=True)
    pp.add_argument("--mask-suffix", default="")
    pp.add_argument("--out", required=True, help="output dir (keep it gitignored)")
    pp.add_argument("--n", type=int, default=30, help="samples per group")
    pp.add_argument("--seed", type=int, default=42)
    pp.add_argument("--force", action="store_true", help="overwrite an existing labels.csv")
    pa = sub.add_parser("analyze")
    pa.add_argument("--out", required=True)
    args = p.parse_args()
    prepare(args) if args.cmd == "prepare" else analyze(args)


if __name__ == "__main__":
    main()
