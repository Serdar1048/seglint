#!/usr/bin/env python
"""Benchmark seglint on a real segmentation dataset (not part of CI, not imported by tests).

Runs the full pipeline, reports per-check flag rates and a short list of suspicious samples for
manual review, and optionally: a threshold sensitivity sweep (--sweep), an injection-recall
experiment on samples no check flags (--inject), and a timing comparison with and without the
mask-downscaling optimisation (--time-downscale N). Nothing is written next to the data; the
dataset is only read. Results go to --out (summary.json, suspicious.csv).

Example (see docs/benchmarks.md for how to get the data):

    python scripts/benchmark_real.py --images <IMAGES_DIR> --masks <MASKS_DIR> \
        --mask-suffix _segmentation --binary --workers 8 --out bench_out/isic \
        --sweep --inject --time-downscale 200

A dataset with other labels (e.g. trimaps with values 1/2/3) needs no code change, e.g.
`--background 2 --ignore-index 3` or `--classes classes.json`.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from seglint.checks import geometric, statistical
from seglint.checks.base import CheckContext, get_checks
from seglint.config import Config, parse_classes
from seglint.hashing import image_hash_set
from seglint.loaders.png_masks import discover, load_image, load_mask
from seglint.pipeline import build_record, downscale_mask, run_pipeline

REPO = Path(__file__).resolve().parent.parent
TG_CHECKS = ("T001", "T002", "T003", "T004", "G001", "G002", "G003", "G004", "G005")


# --- arguments / config ----------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--root", type=Path, help="dataset root (layout A/B/C is auto-detected)")
    p.add_argument("--images", type=Path, help="images directory (use with --masks)")
    p.add_argument("--masks", type=Path, help="masks directory (use with --images)")
    p.add_argument("--mask-suffix", default="", help="e.g. _segmentation")
    p.add_argument("--binary", action="store_true", help="masks are 0/255: normalise to 0/1")
    p.add_argument("--classes", type=Path, help="classes.json (id -> name), as for the CLI")
    p.add_argument("--ignore-index", type=int, default=255)
    p.add_argument("--background", type=int, default=0, help="background class id (-1: none)")
    p.add_argument("--analysis-max-side", type=int, default=None, help="default: Config default")
    p.add_argument("--threshold", action="append", default=[], metavar="NAME=VALUE",
                   help="override a threshold, e.g. jagged_mad_z=8 (repeatable)")  # fmt: skip
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, help="only the first N samples (quick tests)")
    p.add_argument("--out", type=Path, required=True,
                   help="output dir; must be outside the repo or git-ignored")  # fmt: skip
    p.add_argument("--top", type=int, default=10, help="suspicious samples listed per check")
    p.add_argument("--sweep", action="store_true", help="threshold sensitivity tables")
    p.add_argument("--inject", action="store_true", help="injection-recall experiment")
    p.add_argument("--inject-n", type=int, default=200, help="clean samples per check")
    p.add_argument("--time-downscale", type=int, default=0, metavar="N",
                   help="time the first N samples with and without downscaling")  # fmt: skip
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def check_out_dir(out: Path) -> Path:
    out = out.resolve()
    try:
        out.relative_to(REPO)
    except ValueError:
        return out  # outside the repo
    probe = out / "x"
    ignored = subprocess.run(["git", "check-ignore", "-q", str(probe)], cwd=REPO).returncode == 0
    if not ignored:
        sys.exit(f"--out must be outside the repository or git-ignored (got {out})")
    return out


def build_config(args) -> Config:
    cfg = Config(binary=args.binary, ignore_index=args.ignore_index)
    cfg.background_index = args.background
    if args.analysis_max_side is not None:
        cfg.analysis_max_side = args.analysis_max_side
    if args.classes:
        cfg.classes = parse_classes(json.loads(args.classes.read_text(encoding="utf-8")))
    for item in args.threshold:
        name, _, value = item.partition("=")
        if not hasattr(cfg.thresholds, name):
            sys.exit(f"unknown threshold {name!r}")
        setattr(cfg.thresholds, name, type(getattr(cfg.thresholds, name))(value))
    return cfg


def machine_info() -> dict:
    return {
        "cpu_count": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
    }


# --- flag rates and the suspicious list ---------------------------------------------------------


def flag_rates(result, n_samples: int) -> dict:
    per_check: dict[str, set[str]] = {}
    for i in result.issues:
        per_check.setdefault(i.check_id, set()).add(i.sample_id)
    return {
        c: {"flagged": len(s), "rate": round(len(s) / max(n_samples, 1), 5)}
        for c, s in sorted(per_check.items())
    }


def write_suspicious(result, out: Path, top: int) -> int:
    """Short list: top `top` issues by score for every check (id, check, score, reason)."""
    by_check: dict[str, list] = {}
    for i in result.issues:
        by_check.setdefault(i.check_id, []).append(i)
    rows = []
    for c, issues in sorted(by_check.items()):
        for i in sorted(issues, key=lambda i: -i.score)[:top]:
            rows.append((i.sample_id, c, i.severity.name, f"{i.score:.3f}", i.message[:160]))
    with (out / "suspicious.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "check", "severity", "score", "reason"])
        w.writerows(rows)
    return len(rows)


# --- threshold sensitivity sweep ----------------------------------------------------------------


def _rate_of(check, cfg, records, per_record=True) -> float:
    ctx = CheckContext(cfg)
    if per_record:
        n = sum(1 for r in records if r.valid_labels and check.run_record(ctx, r))
    else:
        n = len({i.sample_id for i in check.run_dataset(ctx, records)})
    return round(n / max(len(records), 1), 5)


def sweep(records, cfg: Config, seed: int) -> dict:
    out: dict = {}

    def variant(**kw):
        c = dataclasses.replace(cfg, thresholds=dataclasses.replace(cfg.thresholds, **kw))
        return c

    out["G002_speckle_max_area_frac"] = {
        str(v): _rate_of(geometric.G002(), variant(speckle_max_area_frac=v), records)
        for v in (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
    }
    out["G003_small_hole_max_area_frac"] = {
        str(v): _rate_of(geometric.G003(), variant(small_hole_max_area_frac=v), records)
        for v in (1e-5, 1e-4, 5e-4, 1e-3, 5e-3)
    }
    out["G001_max_components_per_class"] = {
        str(v): _rate_of(geometric.G001(), variant(max_components_per_class=v), records)
        for v in (1, 2, 3, 5, 10)
    }
    out["G005_jagged_mad_z"] = {
        str(v): _rate_of(geometric.G005(), variant(jagged_mad_z=v), records, per_record=False)
        for v in (3.5, 5, 7, 10, 15)
    }
    out["G004_no_threshold"] = _rate_of(geometric.G004(), cfg, records)
    out["T003_resolution_z_x_min_rel_dev"] = {
        f"z={z},rel={rel}": _rate_of(
            statistical.T003(),
            variant(resolution_mad_z=z, resolution_min_rel_dev=rel),
            records,
            per_record=False,
        )
        for z in (3.5, 5, 10)
        for rel in (0.1, 0.25, 0.5, 1.0)
    }
    fg = [
        1
        - r.class_pixel_counts.get(cfg.background_index, 0)
        / max(sum(r.class_pixel_counts.values()), 1)
        for r in records
    ]
    out["foreground_fraction_percentiles"] = {
        str(q): round(float(np.percentile(fg, q)), 5) for q in (0, 1, 5, 50, 95, 99, 100)
    }
    out["T002_rare_class_pixel_frac"] = {
        str(v): _rate_of(
            statistical.T002(), variant(rare_class_pixel_frac=v), records, per_record=False
        )
        for v in (1e-4, 1e-3, 1e-2)
    }
    out["T004_null_random_splits"] = t004_null(records, cfg, seed)
    return out


def t004_null(records, cfg: Config, seed: int, reps: int = 300) -> dict:
    """z / total-variation of random splits (no real drift): calibrates split_drift_z."""
    rng = np.random.default_rng(seed)
    ctx_cfg = dataclasses.replace(
        cfg,
        thresholds=dataclasses.replace(
            cfg.thresholds, split_drift_z=1e-9, split_drift_min_tv=0.0, min_split_samples=5
        ),
    )
    ctx = CheckContext(ctx_cfg)
    n = len(records)
    res = {}
    for m in (10, 20, 30, 50, 100, n // 4):
        if m + 5 > n:
            continue
        zs, tvs = [], []
        for _ in range(reps):
            perm = rng.permutation(n)
            rs = [dataclasses.replace(records[i], split="test") for i in perm[:m]] + [
                dataclasses.replace(records[i], split="train") for i in perm[m:]
            ]
            iss = statistical.T004().run_dataset(ctx, rs)
            if iss:
                zs.append(iss[0].data["z"])
                tvs.append(iss[0].data["tv"])
        if zs:
            res[str(m)] = {
                "z_p99": round(float(np.percentile(zs, 99)), 2),
                "z_max": round(float(max(zs)), 2),
                "tv_p99": round(float(np.percentile(tvs, 99)), 4),
                "tv_max": round(float(max(tvs)), 4),
                "frac_z_above_threshold": round(
                    float(np.mean(np.array(zs) > cfg.thresholds.split_drift_z)), 4
                ),
            }
    return res


# --- injection-recall experiment ----------------------------------------------------------------


def _fg_class(mask, cfg) -> int | None:
    vals, counts = np.unique(mask, return_counts=True)
    best = [
        (c, int(v))
        for v, c in zip(vals, counts, strict=True)
        if int(v) not in (cfg.background_index, cfg.ignore_index)
    ]
    return max(best)[1] if best else None


def _spots(mask, bg, k, clearance, rng, margin):
    """k centres on background at least `clearance` px from foreground and `margin` from edges."""
    h, w = mask.shape
    free = (mask == bg).astype(np.uint8)
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 3)
    ok = dist >= clearance
    ok[:margin] = ok[-margin:] = False
    ok[:, :margin] = ok[:, -margin:] = False
    ys, xs = np.nonzero(ok)
    centres: list[tuple[int, int]] = []
    for idx in rng.permutation(len(ys)):
        y, x = int(ys[idx]), int(xs[idx])
        if all((x - cx) ** 2 + (y - cy) ** 2 >= (3 * clearance) ** 2 for cx, cy in centres):
            centres.append((x, y))
            if len(centres) == k:
                break
    return centres


def inject_mask(kind: str, mask: np.ndarray, cfg: Config, rng) -> np.ndarray | None:
    """Return a modified copy of `mask` carrying one known problem, or None if it does not fit."""
    fg, bg = _fg_class(mask, cfg), cfg.background_index
    if fg is None:
        return None
    out = mask.copy()
    h, w = mask.shape
    s = min(h, w)
    if kind == "T001":
        out[(mask != cfg.ignore_index)] = bg
        return out
    if kind == "G001":  # 12 separate disks of 2% of the short side
        r = max(3, round(0.02 * s))
        c = _spots(mask, bg, 12, 2 * r, rng, 3 * r)
        if len(c) < 12:
            return None
        for x, y in c:
            cv2.circle(out, (x, y), r, int(fg), -1)
        return out
    if kind in ("G002", "G002px"):
        # G002: 5 specks whose area is 3e-5 of the image (below the 1e-4 default limit);
        # G002px: 5 specks of 2x2 px at the true resolution (stress test for downscaling)
        side = 2 if kind == "G002px" else max(1, round(math.sqrt(3e-5 * h * w)))
        c = _spots(mask, bg, 5, 3 * side + 2, rng, 3 * side + 2)
        if len(c) < 5:
            return None
        for x, y in c:
            out[y : y + side, x : x + side] = fg
        return out
    if kind == "G003":  # 3 holes of 1.5e-4 of the image inside the object
        side = max(1, round(math.sqrt(1.5e-4 * h * w)))
        inner = cv2.distanceTransform((mask == fg).astype(np.uint8), cv2.DIST_L2, 3)
        ys, xs = np.nonzero(inner >= 2 * side + 2)
        if len(ys) == 0:
            return None
        pts: list[tuple[int, int]] = []
        for idx in rng.permutation(len(ys)):
            y, x = int(ys[idx]), int(xs[idx])
            if all(abs(x - px) > 4 * side or abs(y - py) > 4 * side for px, py in pts):
                pts.append((x, y))
                if len(pts) == 3:
                    break
        for x, y in pts:
            out[y : y + side, x : x + side] = bg
        return out
    if kind == "G004":  # a disk centred on a random border point, away from the object
        r = max(4, round(0.04 * s))
        for edge in rng.permutation(4):
            x = int(rng.integers(r, w - r)) if edge < 2 else (0 if edge == 2 else w - 1)
            y = (0 if edge == 0 else h - 1) if edge < 2 else int(rng.integers(r, h - r))
            if not (mask[max(0, y - 2 * r) : y + 2 * r, max(0, x - 2 * r) : x + 2 * r] == fg).any():
                cv2.circle(out, (x, y), r, int(fg), -1)
                return out
        return None
    if kind.startswith("G005"):  # "G005@a": per-pixel boundary noise of +-a * short side
        m = (mask == fg).astype(np.uint8)
        sd = cv2.distanceTransform(m, cv2.DIST_L2, 3) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
        amp = float(kind.split("@")[1]) * s
        noisy = (sd + rng.uniform(-amp, amp, sd.shape).astype(np.float32)) > 0
        out[mask == fg] = bg
        out[noisy] = fg
        return out
    raise ValueError(kind)


def _inject_task(task):
    """Worker: load a mask, inject, extract the record (module level: spawn-safe)."""
    sample, kind, seed, cfg, work_side = task
    rng = np.random.default_rng(seed)
    mask = load_mask(sample.mask_path, cfg.binary, cfg.palette or None, cfg.ignore_index)
    if mask.ndim != 2:
        return kind, sample.id, None
    if kind != "G002px":  # all but the stress test are injected on the analysis grid
        mask = downscale_mask(mask, work_side)
    new = inject_mask(kind, mask, cfg, rng)
    if new is None:
        return kind, sample.id, None
    rec = build_record(dataclasses.replace(sample, image_path=None), new, cfg)
    return kind, sample.id, rec


def _crop(img: np.ndarray, frac: float) -> np.ndarray:
    h, w = img.shape[:2]
    dy, dx = max(1, round(frac * h)), max(1, round(frac * w))
    return cv2.resize(img[dy : h - dy, dx : w - dx], (w, h), interpolation=cv2.INTER_AREA)


# duplicate injections: name -> (image modification, transform id a checker should report for B
# = copy, i.e. the inverse of the one applied; None = identity)
DUP_KINDS = {
    "D@jpeg65": lambda im: cv2.cvtColor(
        cv2.imdecode(
            cv2.imencode(
                ".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 65]
            )[1],
            1,
        ),
        cv2.COLOR_BGR2RGB,
    ),
    "D@mirror": lambda im: im[:, ::-1],
    "D@rot90": lambda im: np.rot90(im),
    "D@crop1%": lambda im: _crop(im, 0.01),
    "D@crop2%": lambda im: _crop(im, 0.02),
}


def _dup_task(task):
    """Worker: hashes of a modified copy of the sample's image."""
    sample, kind = task
    img = load_image(sample.image_path)
    mod = np.ascontiguousarray(DUP_KINDS[kind](img))
    ph, dh, variants = image_hash_set(mod)
    return kind, sample.id, (ph, dh, variants)


def _pool(unflagged: list[str], n: int, rng) -> list[str]:
    return [unflagged[i] for i in rng.permutation(len(unflagged))[:n]]


def injection_experiment(samples, records, issues, cfg: Config, args) -> dict:
    """Known problems injected in memory into `inject_n` clean samples per check.

    "Clean" is per check: a random sample (fixed seed) of the masks that this check does not flag
    on the real data. `other_checks_on_pool` lists the share of the same samples that OTHER checks
    flag without any injection (flag rates on the clean pool).
    """
    by_id = {s.id: s for s in samples}
    rec_by_id = {r.sample_id: r for r in records}
    ids_of: dict[str, set[str]] = {}
    for i in issues:
        ids_of.setdefault(i.check_id, set()).add(i.sample_id)
        if "sample_b" in i.data:
            ids_of[i.check_id].add(i.data["sample_b"])
    rng = np.random.default_rng(args.seed)
    all_ids = [r.sample_id for r in records]

    def unflagged(*checks: str) -> list[str]:
        bad = set().union(*(ids_of.get(c, set()) for c in checks)) if checks else set()
        return [s for s in all_ids if s not in bad]

    target = {"T001": "T001", "G001": "G001", "G002": "G002", "G002px": "G002", "G003": "G003",
              "G004": "G004", "G005": "G005", "S003": "S003"}  # fmt: skip
    pools = {c: _pool(unflagged(c), args.inject_n, rng) for c in sorted(set(target.values()))}
    pools["L"] = _pool(unflagged("L001", "L002", "L003", "L004"), args.inject_n, rng)
    n_pool = {k: len(v) for k, v in pools.items()}
    g5 = ["G005@0.005", "G005@0.01", "G005@0.02", "G005@0.04"]
    kinds = ["T001", "G001", "G002", "G002px", "G003", "G004", *g5]
    work_side = cfg.analysis_max_side or 1024
    cfg_off = dataclasses.replace(cfg, analysis_max_side=0)
    tasks = [
        (by_id[sid], k, int(rng.integers(2**31)), cfg, work_side)
        for k in kinds
        for sid in pools[target[k.split("@")[0]]]
    ]
    off_tasks = [(t[0], "G002px", t[2], cfg_off, work_side) for t in tasks if t[1] == "G002px"]
    dup_tasks = [(by_id[sid], k) for k in DUP_KINDS for sid in pools["L"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        done = list(pool.map(_inject_task, tasks, chunksize=4))
        done_off = list(pool.map(_inject_task, off_tasks, chunksize=4))
        dup_done = list(pool.map(_dup_task, dup_tasks, chunksize=4))
    base = {r.sample_id: i for i, r in enumerate(records)}
    ctx = CheckContext(cfg)
    ctx_off = CheckContext(cfg_off)
    checks = {c.id: c for c in get_checks(select=["T001", "G"])}
    results: dict = {}
    cross: dict[str, dict[str, int]] = {}

    def evaluate(rows, label, target_id, the_ctx):
        hit = tried = 0
        other: dict[str, int] = {}
        for _kind, sid, rec in rows:
            if rec is None:
                continue
            tried += 1
            if checks[target_id].scope == "dataset":
                recs = list(records)
                recs[base[sid]] = rec
                got = checks[target_id].run_dataset(the_ctx, recs)
                hit += any(i.sample_id == sid for i in got)
            else:
                hit += bool(checks[target_id].run_record(the_ctx, rec))
            for cid, chk in checks.items():  # other record-level checks on the injected record
                if cid != target_id and chk.scope == "sample" and chk.run_record(the_ctx, rec):
                    other[cid] = other.get(cid, 0) + 1
        results[label] = {
            "injected": tried,
            "skipped_no_room": len(rows) - tried,
            "flagged": hit,
            "recall": round(hit / tried, 4) if tried else None,
        }
        if other:
            results[label]["other_checks_also_fired"] = dict(sorted(other.items()))
        cross[label] = other

    for k in kinds:
        if k.startswith("G005"):  # recall depends on the threshold: report several
            for z in (5, 7, 10):
                th = dataclasses.replace(cfg.thresholds, jagged_mad_z=z)
                zctx = CheckContext(dataclasses.replace(cfg, thresholds=th))
                evaluate([r for r in done if r[0] == k], f"{k}/jagged_mad_z={z}", "G005", zctx)
        else:
            evaluate([r for r in done if r[0] == k], k, k[:4], ctx)
    evaluate(done_off, "G002px_no_downscale", "G002", ctx_off)

    # S003: the mask is resized to half size (the image keeps its size)
    s3 = get_checks(select=["S003"])[0]
    hit = 0
    for sid in pools["S003"]:
        r = rec_by_id[sid]
        small = np.zeros((max(1, r.height // 2), max(1, r.width // 2)), np.uint8)
        hit += bool(
            s3.run_sample(ctx, by_id[sid], np.zeros((r.height, r.width, 3), np.uint8), small)
        )
    n_s3 = max(len(pools["S003"]), 1)
    results["S003_mask_half_size"] = {
        "injected": len(pools["S003"]), "flagged": hit, "recall": round(hit / n_s3, 4),
    }  # fmt: skip

    # duplicates: every record of the real data is put in "train", the copies in "test"
    l_checks = {c.id: c for c in get_checks(select=["L"])}
    expected_t = {"D@jpeg65": 0, "D@mirror": 1, "D@rot90": 5, "D@crop1%": 0, "D@crop2%": 0}
    for k in DUP_KINDS:
        recs = [dataclasses.replace(r, split="train") for r in records]
        copies = {}
        for kind, sid, (ph, dh, variants) in dup_done:
            if kind != k:
                continue
            o = rec_by_id[sid]
            cid = f"zcopy::{sid}"  # sorts after the original: A = original, B = copy
            copies[sid] = cid
            recs.append(
                dataclasses.replace(
                    o, sample_id=cid, split="test", sha256=f"copy-{sid}",
                    phash=ph, dhash=dh, hash_variants=variants,
                )
            )  # fmt: skip
        cctx = CheckContext(cfg)
        got = {}
        for cid in ("L002", "L003"):
            for i in l_checks[cid].run_dataset(cctx, recs):
                got[(i.data["sample_a"], i.data["sample_b"])] = i
        found = [got.get((sid, c)) for sid, c in copies.items()]
        hits = [i for i in found if i is not None]
        results[k] = {
            "injected": len(copies),
            "flagged_as_L003": len(hits),
            "recall": round(len(hits) / max(len(copies), 1), 4),
            "tier_near_identical": sum(i.data["tier"] == "near_identical" for i in hits),
            "transform_as_expected": sum(i.data["transform_id"] == expected_t[k] for i in hits),
            "other_pairs_in_dataset": len(got) - len(hits),
        }
    # share of the clean pools that OTHER checks flag without injection
    pool_flags = {}
    for name, pool_ids in pools.items():
        s = set(pool_ids)
        pool_flags[name] = {
            c: round(len(s & v) / len(s), 4)
            for c, v in sorted(ids_of.items())
            if len(s & v) and c != name
        }
    results["_clean_pool_flag_rates"] = pool_flags
    results["_baseline"] = {"pool_sizes": n_pool, "samples": len(records)}
    return results


# --- downscale timing ----------------------------------------------------------------------------


def time_downscale(samples, cfg: Config, n: int, workers: int, seed: int) -> dict:
    pick = np.random.default_rng(seed).choice(len(samples), min(n, len(samples)), replace=False)
    sub = [samples[i] for i in sorted(pick)]  # random subset: ids are not size-uniform
    out = {"n_samples": len(sub), "workers": workers}
    checks = get_checks()
    for label, side in (("with_downscale", cfg.analysis_max_side), ("without_downscale", 0)):
        c = dataclasses.replace(cfg, analysis_max_side=side)
        t = time.perf_counter()
        run_pipeline(sub, checks, c, workers=workers)
        out[label] = {
            "analysis_max_side": side,
            "pipeline_seconds": round(time.perf_counter() - t, 2),
        }
    # feature extraction only (masks preloaded), single process
    masks = [
        (s, load_mask(s.mask_path, cfg.binary, cfg.palette or None, cfg.ignore_index))
        for s in sub
        if s.mask_path is not None
    ]
    for label, side in (("with_downscale", cfg.analysis_max_side), ("without_downscale", 0)):
        c = dataclasses.replace(cfg, analysis_max_side=side)
        t = time.perf_counter()
        for s, m in masks:
            build_record(dataclasses.replace(s, image_path=None), m, c)
        out[label]["feature_extraction_seconds_1proc"] = round(time.perf_counter() - t, 2)
    return out


# --- main ----------------------------------------------------------------------------------------


def main(argv=None) -> None:
    args = parse_args(argv)
    out = check_out_dir(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = build_config(args)
    if args.images or args.masks:
        found = discover(None, images=args.images, masks=args.masks, mask_suffix=args.mask_suffix)
    else:
        found = discover(args.root, mask_suffix=args.mask_suffix)
    samples = found.samples[: args.limit] if args.limit else found.samples
    checks = get_checks()
    t0 = time.perf_counter()
    result = run_pipeline(samples, checks, cfg, workers=args.workers)
    wall = time.perf_counter() - t0
    n = len(samples)
    summary = {
        "machine": machine_info(),
        "n_samples": n,
        "n_records": len(result.records),
        "workers": args.workers,
        "pipeline_seconds": round(wall, 2),
        "analysis_max_side": cfg.analysis_max_side,
        "thresholds": dataclasses.asdict(cfg.thresholds),
        "flag_rates": flag_rates(result, n),
        "issues_by_check": dict(sorted(Counter(i.check_id for i in result.issues).items())),
    }
    summary["suspicious_list_rows"] = write_suspicious(result, out, args.top)
    if args.sweep:
        summary["sweep"] = sweep(result.records, cfg, args.seed)
    if args.inject:
        summary["injection_recall"] = injection_experiment(
            samples, result.records, result.issues, cfg, args
        )
    if args.time_downscale:
        summary["downscale_timing"] = time_downscale(
            samples, cfg, args.time_downscale, args.workers, args.seed
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{n} samples, {len(result.issues)} suspicious findings, {wall:.1f}s; wrote {out}")


if __name__ == "__main__":
    main()
