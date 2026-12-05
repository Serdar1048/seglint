"""Controlled perturbation benchmark for seglint (optional, not run in CI).

Measures how well seglint ranks masks that were damaged on purpose, with known kind and severity.
Measurement only: no check, threshold or test is tuned on these results.

Subcommands
  build    pick N samples (seed 1234), write a baseline dataset (originals only) and one dataset
           per (perturbation, level) holding the N originals plus their perturbed copies
           (perturbation seed 5678). Images are hard links, never copies.
  run      run seglint on every dataset with the same configuration; record the commit.
  analyze  detection rates, AUROC with bootstrap CI, fixed-budget precision, which check fired,
           baseline flag rate; tables (JSON + Markdown) and plots.

Example (paths are arguments, nothing local is stored in the repo):
  python scripts/perturb_benchmark.py build --images IMG_DIR --masks MASK_DIR \
      --mask-suffix _segmentation --out bench_out/perturb [--blind-key bench_out/blind/key.csv]
  python scripts/perturb_benchmark.py run --out bench_out/perturb --workers 16
  python scripts/perturb_benchmark.py analyze --out bench_out/perturb --plots docs/img
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SELECT_SEED = 1234
PERTURB_SEED = 5678
BOOTSTRAP_SEED = 2468
N_BOOT = 1000
PREFIX = "P__"
LEVELS = ("light", "medium", "heavy")

# Fixed once (step 2). Fractions are of the lesion size L = long side of the mask's bounding box.
PARAMS: dict[str, tuple] = {
    "shift": (0.02, 0.05, 0.10),  # translation distance / L, random direction
    "dilate": (0.02, 0.05, 0.10),  # Euclidean growth radius / L
    "erode": (0.02, 0.05, 0.10),  # Euclidean shrink radius / L
    "simplify": (20, 10, 5),  # target vertex count per outer contour (approxPolyDP)
    "relocate": (0.25, 0.50, 1.00),  # translation distance / L, cropped at the image border
    "holes": (3, 10, 30),  # number of holes, radius uniform in [0.01, 0.02] * L
    "specks": (3, 10, 30),  # number of specks outside the mask, same radius
    # v2: smooth radial displacement along the outer contour, peak amplitude / L (see _roughen)
    "rough_boundary": (0.005, 0.01, 0.02),
    "wrong_mask": (None,),  # mask of another sample, resized to this image (single level)
    # --- final benchmark kinds (fixed before any run; perturbation seed NEW_KINDS_SEED) ---
    "empty": (None,),  # mask deleted (the perturbation itself is the empty mask: always valid)
    "full": (None,),  # mask fills the whole image
    "fragment": (5, 15, 40),  # cut by thin random lines until at least that many pieces
    "dilate_heavy": (0.25, 0.50),  # Euclidean growth radius / L
    "erode_heavy": (0.25, 0.50),  # Euclidean shrink radius / L (empty result -> invalid)
    "relocate_far": (1.50,),  # translation distance / L, cropped at the image border
}
KINDS = list(PARAMS)
NEW_KINDS = {"empty", "full", "fragment", "dilate_heavy", "erode_heavy", "relocate_far"}
NEW_KINDS_SEED = 5679
# fragment: cut width = max(2, FRAGMENT_GAP_FRAC * L) px; at most FRAGMENT_MAX_CUTS cuts
FRAGMENT_GAP_FRAC = 0.01
FRAGMENT_MAX_CUTS = 300
# rough_boundary v2: the white noise along the contour is smoothed with a circular Gaussian whose
# sigma is this fraction of the contour length (in contour points, at least 2 points).
ROUGH_SIGMA_FRAC = 0.005
# realistic mode: this many of the N samples are perturbed, the rest stay original.
REALISTIC_N_PERTURBED = 30
REALISTIC_SEED = PERTURB_SEED + 1
SEV_RANK = {"": 0, "INFO": 1, "WARNING": 2, "ERROR": 3}
SAMPLE_SCOPE_EXCLUDED = {"L001", "L002", "L003", "L004"}


# --------------------------------------------------------------------------- perturbations
def lesion_size(mask: np.ndarray) -> int:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0
    return int(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))


def _translate(mask: np.ndarray, dx: float, dy: float) -> np.ndarray:
    h, w = mask.shape
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    out = cv2.warpAffine(mask.astype(np.uint8), m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return out > 0


def _dist_inside(mask: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)


def _dist_outside(mask: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def _outer_contours(mask: np.ndarray, approx=cv2.CHAIN_APPROX_SIMPLE) -> list[np.ndarray]:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, approx)
    return list(cs)


def _fill(shape, contours) -> np.ndarray:
    out = np.zeros(shape, np.uint8)
    if contours:
        cv2.fillPoly(out, [c.astype(np.int32) for c in contours], 1)
    return out > 0


def _holes_of(mask: np.ndarray) -> np.ndarray:
    return _fill(mask.shape, _outer_contours(mask)) & ~mask


def _simplify(mask: np.ndarray, target: int) -> np.ndarray:
    cs = _outer_contours(mask, cv2.CHAIN_APPROX_NONE)
    largest = max(cs, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    lo, hi = 0.0, peri
    for _ in range(40):  # smallest epsilon whose polygon has <= target vertices
        mid = (lo + hi) / 2
        if len(cv2.approxPolyDP(largest, mid, True)) > target:
            lo = mid
        else:
            hi = mid
    polys = [cv2.approxPolyDP(c, hi, True) for c in cs]
    return _fill(mask.shape, [p for p in polys if len(p) >= 3])


def _smooth_circular(x: np.ndarray, sigma: float) -> np.ndarray:
    n = len(x)
    k = np.fft.fftfreq(n)
    return np.real(np.fft.ifft(np.fft.fft(x) * np.exp(-2 * (np.pi * k * sigma) ** 2)))


def _roughen(mask: np.ndarray, amp: float, rng: np.random.Generator) -> np.ndarray:
    """Displace each outer contour along its normal by smooth noise with peak |amp| px.

    Any hole the new outline would create (self-touching outline) is filled, and the original
    holes are kept, so the number of holes never grows.
    """
    holes = _holes_of(mask)
    new_contours = []
    for c in _outer_contours(mask, cv2.CHAIN_APPROX_NONE):
        pts = c[:, 0, :].astype(np.float64)
        n = len(pts)
        if n < 8:
            new_contours.append(c)
            continue
        sigma = max(2.0, ROUGH_SIGMA_FRAC * n)
        noise = _smooth_circular(rng.normal(size=n), sigma)
        noise *= amp / max(np.abs(noise).max(), 1e-12)
        step = max(1, round(sigma / 2))
        tangent = np.roll(pts, -step, axis=0) - np.roll(pts, step, axis=0)
        normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        new_contours.append(np.round(pts + normal * noise[:, None]).reshape(-1, 1, 2))
    filled = _fill(mask.shape, new_contours)
    return _fill(mask.shape, _outer_contours(filled)) & ~holes


def _discs(shape, centres, radii, value_mask: np.ndarray, value: int) -> np.ndarray:
    out = value_mask.astype(np.uint8).copy()
    for (y, x), r in zip(centres, radii, strict=True):
        cv2.circle(out, (int(x), int(y)), int(r), value, -1)
    return out > 0


def _pick(candidates: np.ndarray, n: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    ys, xs = np.nonzero(candidates)
    if len(ys) == 0:
        return []
    idx = rng.choice(len(ys), size=min(n, len(ys)), replace=len(ys) < n)
    return [(int(ys[i]), int(xs[i])) for i in idx]


def n_pieces(mask: np.ndarray) -> int:
    """8-connected foreground components."""
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1


def _fragment(mask: np.ndarray, target: int, rng: np.random.Generator, L: int) -> np.ndarray:
    """Cut the mask with straight lines (width ~1% of L) through random foreground points until
    it has at least `target` pieces. Each line crosses the whole image."""
    gap = max(2, round(FRAGMENT_GAP_FRAC * L))
    h, w = mask.shape
    reach = float(h + w)
    out = mask.astype(np.uint8).copy()
    for _ in range(FRAGMENT_MAX_CUTS):
        if n_pieces(out) >= target:
            break
        ys, xs = np.nonzero(out)
        if len(ys) == 0:
            break
        i = int(rng.integers(len(ys)))
        a = rng.uniform(0, np.pi)
        dx, dy = np.cos(a) * reach, np.sin(a) * reach
        p1 = (int(xs[i] - dx), int(ys[i] - dy))
        p2 = (int(xs[i] + dx), int(ys[i] + dy))
        cv2.line(out, p1, p2, 0, thickness=gap)
    return out > 0


def perturb(
    mask: np.ndarray,
    kind: str,
    level: int,
    rng: np.random.Generator,
    donor: np.ndarray | None = None,
) -> tuple[np.ndarray, bool, dict]:
    """Return (perturbed boolean mask, valid, info). `valid` is False when the result is empty."""
    mask = mask.astype(bool)
    L = lesion_size(mask)
    p = PARAMS[kind][level]
    info: dict = {"L": L}
    if kind == "empty":
        out = np.zeros_like(mask)
    elif kind == "full":
        out = np.ones_like(mask)
    elif kind == "fragment":
        out = _fragment(mask, p, rng, L) if L else mask.copy()
        info["pieces"] = n_pieces(out)
    elif kind in ("shift", "relocate", "relocate_far"):
        d = p * L
        a = rng.uniform(0, 2 * np.pi)
        out = _translate(mask, d * np.cos(a), d * np.sin(a))
        info.update(dist_px=round(d, 1), kept_frac=round(out.sum() / max(mask.sum(), 1), 4))
    elif kind in ("dilate", "dilate_heavy"):
        r = max(1.0, p * L)
        out = mask | (_dist_outside(mask) <= r)
        info["radius_px"] = round(r, 1)
    elif kind in ("erode", "erode_heavy"):
        r = max(1.0, p * L)
        out = _dist_inside(mask) > r
        info["radius_px"] = round(r, 1)
    elif kind == "simplify":
        out = _simplify(mask, p)
    elif kind in ("holes", "specks"):
        radii = [max(1, round(rng.uniform(0.01, 0.02) * L)) for _ in range(p)]
        rmax = max(radii)
        if kind == "holes":
            cand = _dist_inside(mask) > rmax + 1
            if not cand.any():
                cand = mask
            out = _discs(mask.shape, _pick(cand, p, rng), radii, mask, 0)
        else:
            cand = _dist_outside(mask) > rmax + 2
            h, w = mask.shape
            cand[: rmax + 1, :] = cand[h - rmax - 1 :, :] = False
            cand[:, : rmax + 1] = cand[:, w - rmax - 1 :] = False
            out = _discs(mask.shape, _pick(cand, p, rng), radii, mask, 1)
        info["n"] = p
    elif kind == "rough_boundary":
        amp = p * L
        out = _roughen(mask, amp, rng)
        info["amp_px"] = round(amp, 2)
    elif kind == "wrong_mask":
        assert donor is not None
        h, w = mask.shape
        out = cv2.resize(donor.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    else:
        raise ValueError(kind)
    valid = bool(out.any()) or kind == "empty"  # an empty result is the point of "empty"
    inter = np.logical_and(out, mask).sum()
    union = np.logical_or(out, mask).sum()
    info["iou_vs_original"] = round(float(inter / union), 4) if union else 1.0
    return out, valid, info


# --------------------------------------------------------------------------- build
def _variants() -> list[tuple[str, int]]:
    return [(k, i) for k in KINDS for i in range(len(PARAMS[k]))]


def _variant_name(kind: str, level: int) -> str:
    n = len(PARAMS[kind])
    if n == 1:
        return kind
    if n == 3:
        return f"{kind}_{LEVELS[level]}"
    return f"{kind}_{round(100 * PARAMS[kind][level])}"  # e.g. dilate_heavy_25


def _read_mask(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise OSError(f"cannot read {path}")
    return m > 127


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    os.link(src, dst)


def _build_one(task: tuple) -> list[dict]:
    idx, sid, donor_sid, img_path, masks_dir, suffix, out, realistic, kinds = task
    out = Path(out)
    mask = _read_mask(Path(masks_dir) / f"{sid}{suffix}.png")
    donor = _read_mask(Path(masks_dir) / f"{donor_sid}{suffix}.png")
    rows = []
    for vi, (kind, level) in enumerate(_variants()):
        if kind not in kinds:
            continue
        seed = NEW_KINDS_SEED if kind in NEW_KINDS else PERTURB_SEED
        rng = np.random.default_rng([seed, vi, idx])
        pm, valid, info = perturb(mask, kind, level, rng, donor=donor)
        vdir = out / "datasets" / _variant_name(kind, level)
        if valid:
            ok = cv2.imwrite(
                str(vdir / "masks" / f"{PREFIX}{sid}{suffix}.png"), pm.astype(np.uint8) * 255
            )
            if not ok:
                raise OSError("imwrite failed")
            _link(Path(img_path), vdir / "images" / f"{PREFIX}{sid}{Path(img_path).suffix}")
        if realistic:  # realistic set: the perturbed mask replaces the original (or stays original)
            rdst = out / "datasets_realistic" / _variant_name(kind, level) / "masks"
            rpath = rdst / f"{sid}{suffix}.png"
            if valid:
                if rpath.exists():
                    rpath.unlink()
                if not cv2.imwrite(str(rpath), pm.astype(np.uint8) * 255):
                    raise OSError("imwrite failed")
            else:
                _link(Path(masks_dir) / f"{sid}{suffix}.png", rpath)
        rows.append({"variant": _variant_name(kind, level), "kind": kind, "level": level,
                     "sample": sid, "valid": valid,
                     **({"donor": donor_sid} if kind == "wrong_mask" else {}), **info})  # fmt: skip
    return rows


def build(args: argparse.Namespace) -> None:
    images, masks, out = Path(args.images), Path(args.masks), Path(args.out)
    suffix = args.mask_suffix
    kinds = {k for k, _ in _selected(args.only)}
    names = [_variant_name(k, i) for k, i in _variants() if k in kinds]
    tail = f"{suffix}.png"
    all_ids = sorted(p.name[: -len(tail)] for p in masks.glob(f"*{tail}"))
    ids = sorted(random.Random(SELECT_SEED).sample(all_ids, args.n))
    img_of = {}
    for sid in ids:
        found = sorted(images.glob(f"{sid}.*"))
        if not found:
            raise SystemExit(f"no image for {sid}")
        img_of[sid] = found[0]

    # wrong_mask donors: a derangement of the selected samples (perturbation seed)
    rng = random.Random(PERTURB_SEED)
    donors = ids[:]
    while any(a == b for a, b in zip(ids, donors, strict=True)):
        rng.shuffle(donors)

    overlap = []
    if args.blind_key:
        from blind_test import read_key  # same folder; also reads old key.csv files

        blind = {r["sample_id"]: r for r in read_key(Path(args.blind_key)).values()}
        overlap = [
            {"sample": s, "blind_no": blind[s]["item"], "blind_flagged": blind[s]["flagged"]}
            for s in ids
            if s in blind
        ]

    dsets = out / "datasets"
    for name in ["baseline", *names]:
        for sub in ("images", "masks"):
            d = dsets / name / sub
            d.mkdir(parents=True, exist_ok=True)
            for old in d.iterdir():
                old.unlink()
    for name in ["baseline", *names]:
        for sid in ids:
            _link(img_of[sid], dsets / name / "images" / img_of[sid].name)
            _link(masks / f"{sid}{tail}", dsets / name / "masks" / f"{sid}{tail}")

    # realistic mode: REALISTIC_N_PERTURBED samples get perturbed, the others stay original,
    # and no sample appears twice.
    realistic_set = set(random.Random(REALISTIC_SEED).sample(ids, REALISTIC_N_PERTURBED))
    rsets = out / "datasets_realistic"
    for name in names:
        for sub in ("images", "masks"):
            d = rsets / name / sub
            d.mkdir(parents=True, exist_ok=True)
            for old in d.iterdir():
                old.unlink()
        for sid in ids:
            _link(img_of[sid], rsets / name / "images" / img_of[sid].name)
            if sid not in realistic_set:
                _link(masks / f"{sid}{tail}", rsets / name / "masks" / f"{sid}{tail}")

    tasks = [(i, sid, donors[i], str(img_of[sid]), str(masks), suffix, str(out),
              sid in realistic_set, kinds)
             for i, sid in enumerate(ids)]  # fmt: skip
    rows: list[dict] = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_build_one, tasks, chunksize=2):
            rows.extend(r)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("variant", "sample"), k))
    with open(out / "perturbations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    meta = {
        "n": len(ids), "select_seed": SELECT_SEED, "perturb_seed": PERTURB_SEED,
        "params": {k: list(v) for k, v in PARAMS.items()}, "samples": ids,
        "blind_overlap": overlap, "build_seconds": round(time.time() - t0, 1),
        "realistic_perturbed": sorted(realistic_set), "realistic_seed": REALISTIC_SEED,
        "rough_sigma_frac": ROUGH_SIGMA_FRAC, "perturbation_version": 3,
        "new_kinds_seed": NEW_KINDS_SEED, "kinds": sorted(kinds), "variants": names,
        "fragment_gap_frac": FRAGMENT_GAP_FRAC,
        "mask_suffix": suffix,
    }  # fmt: skip
    (out / "selection.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with open(out / "blind_overlap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sample", "blind_no", "blind_flagged"])
        w.writeheader()
        w.writerows(overlap)
    invalid = sum(not r["valid"] for r in rows)
    print(f"built {len(rows)} perturbed masks ({invalid} invalid) for {len(ids)} samples; "
          f"blind-test overlap {len(overlap)}; {meta['build_seconds']} s")  # fmt: skip


# --------------------------------------------------------------------------- run
def _git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True, check=False).stdout.strip()


def _selected(only: str | None) -> list[tuple[str, int]]:
    kinds = set(only.split(",")) if only else set(KINDS)
    unknown = kinds - set(KINDS)
    if unknown:
        raise SystemExit(f"unknown perturbation kinds: {sorted(unknown)}")
    return [(k, i) for k, i in _variants() if k in kinds]


def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    paired = args.mode == "paired"
    runs = out / ("runs" if paired else "runs_realistic")
    dsets = out / ("datasets" if paired else "datasets_realistic")
    runs.mkdir(exist_ok=True)
    names = [_variant_name(k, i) for k, i in _selected(args.only)]
    if paired and (args.with_baseline or not (out / "runs" / "baseline.json").exists()):
        names = ["baseline", *names]
    meta_path = out / f"run_meta_{args.mode}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"runs": {}}
    meta["commit"] = _git("rev-parse", "HEAD")
    meta["src_dirty"] = bool(_git("status", "--porcelain", "--", "src"))
    meta["python"] = sys.version.split()[0]
    meta["workers"] = args.workers
    from seglint import __version__

    meta["seglint_version"] = __version__
    for name in names:
        d = (out / "datasets" / name) if name == "baseline" else dsets / name
        cmd = [sys.executable, "-c", "from seglint.cli import app; app()", "check",
               "--images", str(d / "images"), "--masks", str(d / "masks"),
               "--mask-suffix", sel["mask_suffix"], "--binary", "--workers", str(args.workers),
               "--json", str(runs / f"{name}.json"), "--quiet"]  # fmt: skip
        # Variant datasets hold byte-identical image copies, so every pair would be a leakage
        # finding; leakage checks are turned off there (they are not mask checks).
        if name != "baseline":
            cmd += ["--ignore", "L"]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        secs = round(time.time() - t0, 1)
        if proc.returncode not in (0, 1):
            raise SystemExit(f"{name}: seglint exit {proc.returncode}\n{proc.stderr[-2000:]}")
        meta["runs"][name] = {
            "seconds": secs,
            "exit": proc.returncode,
            "commit": meta["commit"],
            "src_dirty": meta["src_dirty"],
            "leakage_checks": name == "baseline",
        }
        print(f"{name}: {secs} s, exit {proc.returncode}", flush=True)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- analyze
def _per_sample(run_json: Path) -> dict[str, dict[str, tuple[float, int]]]:
    """sample id -> check id -> (max score, max severity rank), sample-level checks only."""
    data = json.loads(run_json.read_text(encoding="utf-8"))
    res: dict[str, dict[str, tuple[float, int]]] = {}
    for i in data["issues"]:
        if i["check_id"] in SAMPLE_SCOPE_EXCLUDED:
            continue
        cur = res.setdefault(i["sample_id"], {}).get(i["check_id"], (0.0, 0))
        res[i["sample_id"]][i["check_id"]] = (
            max(cur[0], float(i["score"])),
            max(cur[1], SEV_RANK[i["severity"]]),
        )
    return res


def _combined(checks: dict[str, tuple[float, int]]) -> float:
    return max((s for s, _ in checks.values()), default=0.0)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5 P(equal) (Mann-Whitney, ties count half)."""
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bootstrap_auroc(pos: np.ndarray, neg: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(N_BOOT)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def budget_fraction(pos: np.ndarray, neg: np.ndarray, k: int) -> float:
    """Expected share of perturbed samples in the top k, ties broken uniformly at random."""
    scores = np.concatenate([pos, neg])
    is_pos = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    k = min(k, len(scores))
    taken, expected = 0, 0.0
    for v in sorted(set(scores.tolist()), reverse=True):
        grp = scores == v
        n = int(grp.sum())
        if taken + n <= k:
            expected += is_pos[grp].sum()
            taken += n
        else:
            expected += is_pos[grp].mean() * (k - taken)
            taken = k
        if taken >= k:
            break
    return expected / k


def analyze(args: argparse.Namespace) -> None:
    out = Path(args.out)
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    if args.mode == "realistic":
        return analyze_realistic(args, sel)
    meta = json.loads((out / "run_meta_paired.json").read_text(encoding="utf-8"))
    ids = sel["samples"]
    with open(out / "perturbations.csv", encoding="utf-8") as f:
        prow = list(csv.DictReader(f))
    valid = {(r["variant"], r["sample"]): r["valid"] == "True" for r in prow}

    base = _per_sample(out / "runs" / "baseline.json")
    base_comb = {s: _combined(base.get(s, {})) for s in ids}
    base_any = sum(bool(base.get(s)) for s in ids)
    base_warn = sum(any(v[1] >= 2 for v in base.get(s, {}).values()) for s in ids)
    base_by_check: dict[str, int] = {}
    for s in ids:
        for c in base.get(s, {}):
            base_by_check[c] = base_by_check.get(c, 0) + 1

    results = []
    context_diff = []
    chosen = _selected(args.only)
    for vi, (kind, level) in enumerate(_variants()):
        name = _variant_name(kind, level)
        if (kind, level) not in chosen or not (out / "runs" / f"{name}.json").exists():
            continue
        ps = _per_sample(out / "runs" / f"{name}.json")
        good = [s for s in ids if valid[(name, s)]]
        orig = np.array([_combined(ps.get(s, {})) for s in ids])
        pert = np.array([_combined(ps.get(PREFIX + s, {})) for s in good])
        caught_i = caught_ii = 0
        new_warn = 0
        top_check: dict[str, int] = {}
        for s in good:
            o, p = ps.get(s, {}), ps.get(PREFIX + s, {})
            if any(p[c][1] > o.get(c, (0.0, 0))[1] for c in p):
                caught_i += 1
            if any(p[c][1] >= 2 and o.get(c, (0.0, 0))[1] < 2 for c in p):
                new_warn += 1
            if _combined(p) > _combined(o) + 1e-9:
                caught_ii += 1
                best = max(p, key=lambda c: p[c][0])
                top_check[best] = top_check.get(best, 0) + 1
        context_diff.append(sum(abs(_combined(ps.get(s, {})) - base_comb[s]) > 1e-9 for s in ids))
        n = len(good)
        lo, hi = bootstrap_auroc(pert, orig, BOOTSTRAP_SEED + vi) if n else (float("nan"),) * 2
        results.append({
            "variant": name, "kind": kind, "level": LEVELS[level] if len(PARAMS[kind]) > 1 else "-",
            "param": PARAMS[kind][level], "n_valid": n, "n_invalid": len(ids) - n,
            "detect_rule_i": caught_i / n if n else None,
            "detect_rule_ii": caught_ii / n if n else None,
            "new_warning_or_higher": new_warn / n if n else None,
            "auroc": auroc(pert, orig) if n else None, "auroc_ci95": [lo, hi],
            "top30_perturbed": budget_fraction(pert, orig, 30) if n else None,
            "top60_perturbed": budget_fraction(pert, orig, 60) if n else None,
            "top_check_when_caught": dict(sorted(top_check.items(), key=lambda kv: -kv[1])),
            "g005_on_perturbed": (sum("G005" in ps.get(PREFIX + s, {}) for s in good) / n
                                  if n else None),
            "g005_on_originals": sum("G005" in ps.get(s, {}) for s in ids) / len(ids),
            "commit": meta["runs"].get(name, {}).get("commit", meta["commit"]),
            "median_iou_vs_original": float(np.median(
                [float(r["iou_vs_original"]) for r in prow
                 if r["variant"] == name and r["valid"] == "True"])),
        })  # fmt: skip

    summary = {
        "commit": meta["commit"], "src_dirty": meta["src_dirty"],
        "seglint_version": meta["seglint_version"], "n_samples": len(ids),
        "select_seed": SELECT_SEED, "perturb_seed": PERTURB_SEED,
        "bootstrap": {"n": N_BOOT, "seed_base": BOOTSTRAP_SEED},
        "blind_overlap": len(sel["blind_overlap"]),
        "baseline": {"flagged_any": base_any, "flagged_warning_or_higher": base_warn,
                     "by_check": base_by_check, "n": len(ids)},
        "originals_whose_score_changed_with_context": {
            "min": min(context_diff), "max": max(context_diff)},
        "run_seconds": {k: v["seconds"] for k, v in meta["runs"].items()},
        "results": results,
    }  # fmt: skip
    tag = f"_{args.tag}" if args.tag else ""
    (out / f"results_paired{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _markdown(summary, out / f"results_paired{tag}.md")
    if args.plots:
        _plots(results, Path(args.plots))
    print((out / f"results_paired{tag}.md").read_text(encoding="utf-8"))


def analyze_realistic(args: argparse.Namespace, sel: dict) -> None:
    """REALISTIC_N_PERTURBED perturbed samples vs the untouched originals in one dataset.

    No sample appears twice. Detection compares a perturbed sample with its own score in the
    paired baseline run (the same originals scanned alone)."""
    out = Path(args.out)
    meta = json.loads((out / "run_meta_realistic.json").read_text(encoding="utf-8"))
    ids = sel["samples"]
    pert_ids = set(sel["realistic_perturbed"])
    with open(out / "perturbations.csv", encoding="utf-8") as f:
        valid = {(r["variant"], r["sample"]): r["valid"] == "True" for r in csv.DictReader(f)}
    base = _per_sample(out / "runs" / "baseline.json")
    results = []
    for vi, (kind, level) in enumerate(_selected(args.only)):
        name = _variant_name(kind, level)
        path = out / "runs_realistic" / f"{name}.json"
        if not path.exists():
            continue
        ps = _per_sample(path)
        good = [s for s in ids if s in pert_ids and valid[(name, s)]]
        originals = [s for s in ids if s not in pert_ids]
        pos = np.array([_combined(ps.get(s, {})) for s in good])
        neg = np.array([_combined(ps.get(s, {})) for s in originals])

        def raised(s: str, ps: dict = ps) -> bool:
            b = base.get(s, {})
            return any(v[1] > b.get(c, (0.0, 0))[1] for c, v in ps.get(s, {}).items())

        caught_i = sum(raised(s) for s in good)
        caught_ii = sum(_combined(ps.get(s, {})) > _combined(base.get(s, {})) + 1e-9 for s in good)
        lo, hi = bootstrap_auroc(pos, neg, BOOTSTRAP_SEED + 100 + vi)
        results.append(
            {
                "variant": name,
                "kind": kind,
                "level": LEVELS[level] if len(PARAMS[kind]) > 1 else "-",
                "param": PARAMS[kind][level],
                "n_perturbed": len(good),
                "n_original": len(originals),
                "detect_rule_i": caught_i / len(good),
                "detect_rule_ii": caught_ii / len(good),
                "auroc": auroc(pos, neg),
                "auroc_ci95": [lo, hi],
                "top30_perturbed": budget_fraction(pos, neg, 30),
                "g005_on_perturbed": sum("G005" in ps.get(s, {}) for s in good) / len(good),
                "g005_on_originals": sum("G005" in ps.get(s, {}) for s in originals)
                / len(originals),
                "g005_on_same_samples_in_baseline": sum("G005" in base.get(s, {}) for s in good)
                / len(good),
                "commit": meta["runs"][name]["commit"],
            }
        )
    summary = {
        "mode": "realistic",
        "n_perturbed": len(pert_ids),
        "realistic_seed": sel["realistic_seed"],
        "bootstrap": {"n": N_BOOT, "seed_base": BOOTSTRAP_SEED + 100},
        "seglint_version": meta["seglint_version"],
        "results": results,
    }
    tag = f"_{args.tag}" if args.tag else ""
    (out / f"results_realistic{tag}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    lines = [
        "| Perturbation | Level | Perturbed / originals | Rule (i) | Rule (ii) "
        "| AUROC [95% CI] | Top-30 share | G005 on perturbed | G005 on originals |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lo, hi = r["auroc_ci95"]
        lines.append(
            f"| {r['kind']} | {r['level']} | {r['n_perturbed']} / {r['n_original']} "
            f"| {_pct(r['detect_rule_i'])} | {_pct(r['detect_rule_ii'])} "
            f"| {r['auroc']:.2f} [{lo:.2f}, {hi:.2f}] | {_pct(r['top30_perturbed'])} "
            f"| {_pct(r['g005_on_perturbed'])} | {_pct(r['g005_on_originals'])} |"
        )
    text = "\n".join(lines) + "\n"
    (out / f"results_realistic{tag}.md").write_text(text, encoding="utf-8")
    print(text)


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _markdown(s: dict, path: Path) -> None:
    lines = [
        "| Perturbation | Level | Param | Valid | Rule (i) | Rule (ii) | New WARNING+ "
        "| AUROC [95% CI] | Top-30 | Top-60 | Check giving the top score when caught |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in s["results"]:
        lo, hi = r["auroc_ci95"]
        checks = ", ".join(f"{c} {n}" for c, n in r["top_check_when_caught"].items()) or "-"
        lines.append(
            f"| {r['kind']} | {r['level']} | {r['param'] if r['param'] is not None else '-'} "
            f"| {r['n_valid']}/{r['n_valid'] + r['n_invalid']} | {_pct(r['detect_rule_i'])} "
            f"| {_pct(r['detect_rule_ii'])} | {_pct(r['new_warning_or_higher'])} "
            f"| {r['auroc']:.2f} [{lo:.2f}, {hi:.2f}] | {_pct(r['top30_perturbed'])} "
            f"| {_pct(r['top60_perturbed'])} | {checks} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plots(results: list[dict], plot_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)
    multi = [k for k in KINDS if len(PARAMS[k]) > 1]
    x = np.arange(3)
    for metric, fname, ylabel in (
        ("detect_rule_ii", "perturb_detection.png", "Detection rate, rule (ii)"),
        ("auroc", "perturb_auroc.png", "AUROC (original vs perturbed)"),
    ):
        fig, ax = plt.subplots(figsize=(9, 4.5), dpi=120)
        for k in multi:
            rs = [r for r in results if r["kind"] == k]
            y = [r[metric] for r in rs]
            ax.plot(x, y, marker="o", label=k)
            if metric == "auroc":
                lo = [r[metric] - r["auroc_ci95"][0] for r in rs]
                hi = [r["auroc_ci95"][1] - r[metric] for r in rs]
                ax.errorbar(x, y, yerr=[lo, hi], fmt="none", capsize=3, alpha=0.4,
                            color=ax.lines[-1].get_color())  # fmt: skip
        wm = next(r for r in results if r["kind"] == "wrong_mask")
        ax.axhline(wm[metric], color="black", linestyle=":", label="wrong_mask (single level)")
        if metric == "auroc":
            ax.axhline(0.5, color="grey", linewidth=0.8)
        ax.set_xticks(x, LEVELS)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Severity level")
        ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_dir / fname)
        plt.close(fig)


# --------------------------------------------------------------------------- final benchmark
# Expectations as pre-registered in docs/benchmarks.md ("Final perturbation benchmark:
# pre-registered expectations"), commit da9a976. Values: sets of acceptable verdicts.
PREREG: dict[str, tuple[str, set[str]]] = {
    "empty": ("in", {"catches"}),
    "full": ("in", {"catches"}),
    **{f"holes_{lv}": ("in", {"catches"}) for lv in LEVELS},
    "specks_light": ("in", {"partly"}),
    "specks_medium": ("in", {"catches"}),
    "specks_heavy": ("in", {"catches"}),
    **{f"fragment_{lv}": ("in", {"catches"}) for lv in LEVELS},
    "dilate_heavy_25": ("in", {"partly", "does not catch"}),
    "dilate_heavy_50": ("in", {"partly", "does not catch"}),
    "erode_heavy_25": ("in", {"does not catch"}),
    "erode_heavy_50": ("in", {"partly"}),
    "relocate_light": ("borderline", {"does not catch"}),
    "relocate_medium": ("borderline", {"partly"}),
    "relocate_heavy": ("in", {"partly"}),
    "relocate_far": ("in", {"catches", "partly"}),
    **{f"{k}_{lv}": ("out", {"does not catch"})
       for k in ("shift", "dilate", "erode", "simplify", "rough_boundary") for lv in LEVELS},
    "wrong_mask": ("out", {"does not catch"}),
}  # fmt: skip
SEV_ORDER = {"INFO": 0, "WARNING": 1, "ERROR": 2}
NOT_SCORED = {"R000", "L001", "L002", "L003", "L004"}


def binarize(args: argparse.Namespace) -> None:
    """Write class `--class` of every mask as a 0/255 binary mask, images as hard links."""
    from PIL import Image

    from seglint.loaders.png_masks import is_junk_name

    images, masks, out = Path(args.images), Path(args.masks), Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    img_of = {q.stem: q for q in images.iterdir() if q.is_file() and not is_junk_name(q.name)
              and q.suffix.lower() in (".jpg", ".jpeg", ".png")}  # fmt: skip
    n = skipped = 0
    for m in sorted(masks.iterdir()):
        if not m.is_file() or is_junk_name(m.name) or m.suffix.lower() != ".png":
            continue
        stem = m.stem[: -len(args.mask_suffix)] if args.mask_suffix else m.stem
        if stem not in img_of:
            skipped += 1
            continue
        arr = np.asarray(Image.open(m))
        cv2.imwrite(str(out / "masks" / f"{stem}.png"), (arr == args.cls).astype(np.uint8) * 255)
        _link(img_of[stem], out / "images" / img_of[stem].name)
        n += 1
    print(f"binarized {n} masks (class {args.cls} -> 255, everything else 0); "
          f"{skipped} masks without an image skipped")  # fmt: skip


def run_final(args: argparse.Namespace) -> None:
    """calibrate (realistic) + check --budget 30 on every selected dataset, several in parallel."""
    import shlex
    from concurrent.futures import ThreadPoolExecutor, as_completed

    out = Path(args.out)
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    realistic = args.layout == "realistic"
    dsets = out / ("datasets_realistic" if realistic else "datasets")
    runs = out / f"runs_final_{args.layout}_{args.tag}"
    runs.mkdir(parents=True, exist_ok=True)
    names = [n for n in (_variant_name(k, i) for k, i in _selected(args.only))
             if n in sel["variants"]]  # fmt: skip
    extra = shlex.split(args.extra) if args.extra else []
    base = [sys.executable, "-c", "from seglint.cli import app; app()"]
    from seglint import __version__

    meta = {
        "commit": _git("rev-parse", "HEAD"),
        "src_dirty": bool(_git("status", "--porcelain", "--", "src")),
        "seglint_version": __version__, "python": sys.version.split()[0],
        "layout": args.layout, "tag": args.tag, "ignore": args.ignore, "extra": extra,
        "calibrate": realistic and not args.no_calibrate, "workers": args.workers,
        "jobs": args.jobs, "runs": {},
    }  # fmt: skip

    def show(cmd: list[str]) -> str:
        return " ".join(["seglint", *cmd[3:]])

    def one(name: str) -> tuple[str, dict]:
        d = dsets / name
        common = ["--images", str(d / "images"), "--masks", str(d / "masks"),
                  "--mask-suffix", sel["mask_suffix"], "--binary",
                  "--workers", str(args.workers)]  # fmt: skip
        cmds, t0 = [], time.time()
        cfg = None
        if meta["calibrate"]:
            cfg = runs / f"{name}.toml"
            c = [*base, "calibrate", *common, "-o", str(cfg), "--force"]
            cmds.append(show(c))
            r = subprocess.run(c, capture_output=True, text=True, check=False)
            if r.returncode != 0:
                raise SystemExit(f"{name}: calibrate exit {r.returncode}\n{r.stderr[-2000:]}")
        c = [*base, "check", *common, "--ignore", args.ignore, "--budget", "30",
             "--json", str(runs / f"{name}.json"), "--quiet",
             *(["--config", str(cfg)] if cfg else []), *extra]  # fmt: skip
        cmds.append(show(c))
        r = subprocess.run(c, capture_output=True, text=True, check=False)
        if r.returncode not in (0, 1):
            raise SystemExit(f"{name}: check exit {r.returncode}\n{r.stderr[-2000:]}")
        return name, {"seconds": round(time.time() - t0, 1), "exit": r.returncode,
                      "commands": cmds}  # fmt: skip

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(one, n) for n in names]
        for k, f in enumerate(as_completed(futs), 1):
            name, info = f.result()
            meta["runs"][name] = info
            print(f"[{k}/{len(names)}] {name}: {info['seconds']} s", flush=True)
    meta["total_seconds"] = round(time.time() - t0, 1)
    (runs / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _sample_scores(issues: list[dict], universe: list[str]) -> dict[str, tuple[float, int, str]]:
    """sample id -> (ranking score, max severity order, top check). Ranking score = severity
    order + 1 + percentile suspicion (as in --budget), so it orders samples like the budget."""
    from seglint.models import Issue, Severity
    from seglint.review import suspicion_scores

    use = [Issue(i["check_id"], Severity[i["severity"]], i["sample_id"], i.get("split"),
                 i["message"], float(i["score"]), i.get("data") or {})
           for i in issues if i["check_id"] not in NOT_SCORED]  # fmt: skip
    pct = suspicion_scores(universe, use)  # percentiles over ALL scanned samples, as --budget
    best: dict[str, tuple[float, int, str]] = {}
    for i in use:
        sev = SEV_ORDER[i.severity.name]
        key = (sev, pct[i.sample_id][i.check_id])
        cur = best.get(i.sample_id)
        if cur is None or key > (cur[1], cur[0] - cur[1] - 1):
            best[i.sample_id] = (sev + 1 + pct[i.sample_id][i.check_id], sev, i.check_id)
    return best


def _verdict(lo: float) -> str:
    return "catches" if lo >= 0.80 else ("partly" if lo >= 0.60 else "does not catch")


def analyze_final(args: argparse.Namespace) -> None:
    out = Path(args.out)
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    realistic = args.layout == "realistic"
    runs = out / f"runs_final_{args.layout}_{args.tag}"
    meta = json.loads((runs / "run_meta.json").read_text(encoding="utf-8"))
    with open(out / "perturbations.csv", encoding="utf-8") as f:
        valid = {(r["variant"], r["sample"]): r["valid"] == "True" for r in csv.DictReader(f)}
    ids = sel["samples"]
    chosen = set(sel["realistic_perturbed"]) if realistic else set(ids)
    results = []
    for vi, name in enumerate(n for n in sel["variants"] if (runs / f"{n}.json").exists()):
        data = json.loads((runs / f"{name}.json").read_text(encoding="utf-8"))
        good = [s for s in ids if s in chosen and valid[(name, s)]]
        universe = list(ids) if realistic else [*ids, *(PREFIX + s for s in good)]
        sc = _sample_scores(data["issues"], universe)
        pos_ids = good if realistic else [PREFIX + s for s in good]
        neg_ids = [s for s in ids if s not in chosen] if realistic else list(ids)
        pos = np.array([sc.get(s, (0.0, -1, ""))[0] for s in pos_ids])
        neg = np.array([sc.get(s, (0.0, -1, ""))[0] for s in neg_ids])
        n = len(pos_ids)
        warn = lambda xs, sc=sc: sum(sc.get(s, (0, -1, ""))[1] >= 1 for s in xs)  # noqa: E731
        anyf = lambda xs, sc=sc: sum(s in sc for s in xs)  # noqa: E731
        lo, hi = bootstrap_auroc(pos, neg, BOOTSTRAP_SEED + 300 + vi) if n else (np.nan,) * 2
        a = auroc(pos, neg) if n else float("nan")
        top: dict[str, int] = {}
        for s in pos_ids:
            if s in sc:
                top[sc[s][2]] = top.get(sc[s][2], 0) + 1
        bud = data.get("budget") or {}
        rows = bud.get("rows", [])
        absolute_rows = bud.get("absolute_rows", [])  # never cut by the budget
        pos_set = set(pos_ids)
        # P@30: share of perturbed samples among the budget-limited rows (the whole list before the
        # post-hoc budget change; since then the uncertain part only)
        prec30 = sum(r["sample_id"] in pos_set for r in rows) / len(rows) if rows else None
        listed = {r["sample_id"] for r in rows} | {r["sample_id"] for r in absolute_rows}
        r001 = {i["sample_id"] for i in data["issues"] if i["check_id"] == "R001"}
        scope, expected = PREREG.get(name, ("?", set()))
        verdict = _verdict(lo) if n else "n/a"
        results.append({
            "variant": name, "scope": scope, "n_perturbed": n,
            "n_invalid": sum(1 for s in ids if s in chosen and not valid[(name, s)]),
            "n_original": len(neg_ids),
            "caught_warning": warn(pos_ids) / n if n else None,
            "caught_any": anyf(pos_ids) / n if n else None,
            "auroc": a, "auroc_ci95": [float(lo), float(hi)], "verdict": verdict,
            "expected": sorted(expected), "held": (verdict in expected) if n else None,
            "precision_at_30": prec30,
            "list_size": len(listed), "n_absolute_rows": len(absolute_rows),
            "list_recall": len(pos_set & listed) / n if n else None,
            "list_precision": len(pos_set & listed) / len(listed) if listed else None,
            "r001_perturbed": len(pos_set & r001) / n if n else None,
            "r001_originals": len(set(neg_ids) & r001) / len(neg_ids),
            "warnings": [{"check": w["check"], "fraction": w["fraction"]}
                         for w in data.get("warnings", [])],
            "originals_warning": warn(neg_ids) / len(neg_ids),
            "originals_any": anyf(neg_ids) / len(neg_ids),
            "top_check": dict(sorted(top.items(), key=lambda kv: -kv[1])),
            "commit": meta["commit"],
        })  # fmt: skip
    summary = {k: meta[k] for k in ("commit", "src_dirty", "seglint_version", "layout", "tag",
                                    "ignore", "extra", "calibrate")}  # fmt: skip
    summary.update(n_samples=len(ids), bootstrap={"n": N_BOOT, "seed_base": BOOTSTRAP_SEED + 300},
                   example_commands=next(iter(meta["runs"].values()))["commands"],
                   results=results)  # fmt: skip
    stem = f"results_final_{args.layout}_{args.tag}"
    (out / f"{stem}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "| Perturbation | Scope | Pert. (invalid) | WARNING+ | Any | AUROC [95% CI] | Verdict "
        "| Expected | Held | P@30 | Top check (caught) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lo, hi = r["auroc_ci95"]
        top = ", ".join(f"{c} {k}" for c, k in r["top_check"].items()) or "-"
        held = "n/a (not measurable)" if r["held"] is None else ("yes" if r["held"] else "**no**")
        lines.append(
            f"| {r['variant']} | {r['scope']} | {r['n_perturbed']} ({r['n_invalid']}) "
            f"| {_pct(r['caught_warning'])} | {_pct(r['caught_any'])} "
            f"| {r['auroc']:.2f} [{lo:.2f}, {hi:.2f}] | {r['verdict']} "
            f"| {' / '.join(r['expected'])} | {held} "
            f"| {_pct(r['precision_at_30'])} | {top} |"
        )
    o = results[0] if results else None
    if o:
        lines.append("")
        lines.append(f"Originals (n = {o['n_original']}): WARNING+ "
                     f"{_pct(min(r['originals_warning'] for r in results))}-"
                     f"{_pct(max(r['originals_warning'] for r in results))}, any finding "
                     f"{_pct(min(r['originals_any'] for r in results))}-"
                     f"{_pct(max(r['originals_any'] for r in results))} across runs.")  # fmt: skip
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if args.plots:
        _final_plot(results, Path(args.plots), args.plot_name or f"{stem}.png", args.plot_title)


def _final_plot(results: list[dict], plot_dir: Path, name: str, title: str | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)
    rs = [r for r in results if r["n_perturbed"]]
    colors = {"in": "#1f77b4", "borderline": "#9467bd", "out": "#7f7f7f"}
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(rs) + 1.2), dpi=120)
    y = np.arange(len(rs))[::-1]
    for yy, r in zip(y, rs, strict=True):
        lo, hi = r["auroc_ci95"]
        c = colors.get(r["scope"], "black")
        ax.plot([lo, hi], [yy, yy], color=c, linewidth=2)
        ax.plot(r["auroc"], yy, "o", color=c)
    for x, ls in ((0.5, ":"), (0.6, "--"), (0.8, "--")):
        ax.axvline(x, color="grey", linestyle=ls, linewidth=0.8)
    ax.set_yticks(y, [r["variant"] for r in rs], fontsize=7)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("AUROC, perturbed vs original (95% bootstrap interval)")
    handles = [plt.Line2D([], [], color=c, marker="o", label=k) for k, c in colors.items()]
    ax.legend(handles=handles, title="scope", fontsize=7, loc="lower left")
    if title:
        ax.set_title(title, fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / name)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--images", required=True)
    b.add_argument("--masks", required=True)
    b.add_argument("--mask-suffix", default="")
    b.add_argument("--out", required=True)
    b.add_argument("--n", type=int, default=300)
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--blind-key", help="key.csv of the blind test, to list overlapping samples")
    b.add_argument("--only", help="comma-separated perturbation kinds (default: all)")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--mode", choices=["paired", "realistic"], default="paired")
    r.add_argument("--only", help="comma-separated perturbation kinds (default: all)")
    r.add_argument("--with-baseline", action="store_true", help="re-run the baseline too")
    a = sub.add_parser("analyze")
    a.add_argument("--out", required=True)
    a.add_argument("--mode", choices=["paired", "realistic"], default="paired")
    a.add_argument("--only", help="comma-separated perturbation kinds (default: all)")
    a.add_argument("--tag", help="suffix for the result files")
    a.add_argument("--plots", help="directory for the PNG plots")
    bz = sub.add_parser("binarize")
    bz.add_argument("--images", required=True)
    bz.add_argument("--masks", required=True)
    bz.add_argument("--mask-suffix", default="")
    bz.add_argument("--class", dest="cls", type=int, required=True)
    bz.add_argument("--out", required=True)
    rf = sub.add_parser("run-final")
    rf.add_argument("--out", required=True)
    rf.add_argument("--layout", choices=["realistic", "paired"], default="realistic")
    rf.add_argument("--only", help="comma-separated perturbation kinds (default: all)")
    rf.add_argument("--tag", default="default")
    rf.add_argument("--ignore", default="L", help="check ids passed to --ignore")
    rf.add_argument("--extra", help="extra check flags, e.g. '--experimental'")
    rf.add_argument("--no-calibrate", action="store_true")
    rf.add_argument("--workers", type=int, default=5)
    rf.add_argument("--jobs", type=int, default=4)
    af = sub.add_parser("analyze-final")
    af.add_argument("--out", required=True)
    af.add_argument("--layout", choices=["realistic", "paired"], default="realistic")
    af.add_argument("--tag", default="default")
    af.add_argument("--plots")
    af.add_argument("--plot-name")
    af.add_argument("--plot-title")
    args = p.parse_args()
    {"build": build, "run": run, "analyze": analyze, "binarize": binarize,
     "run-final": run_final, "analyze-final": analyze_final}[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    main()
