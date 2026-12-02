"""Leakage and duplicate checks L001-L004 (dataset scope, records only, no disk access).

L001 groups samples by the sha256 of the image file (one finding per sample).
L002/L003 report near duplicates PER PAIR (one finding per unordered pair, primary sample_id =
the lexicographically smaller id): pHash Hamming <= `near_dup_hamming` (banded index over the
original hashes, queried with the hashes of all 8 dihedral variants, so mirrored and rotated
copies are found) and dHash Hamming <= `near_dup_dhash_hamming` for the same variant (the second
hash removes pairs that merely share a composition); mirrored/rotated matches must pass the
tighter `near_dup_dihedral_*` limits. Byte-identical files are left to L001.
L004 compares the masks of duplicate pairs (exact and near) and reports pairs whose masks
disagree.

Pair `data` keys (L002, L003, L004): sample_a, sample_b, split_a, split_b, phash_distance,
dhash_distance, transform (name) and transform_id: the dihedral transform to apply to image or
mask B to align it with A, exact (bytes identical), tier ("near_identical", "similar" or, for
byte-identical pairs in L004, "exact"). L004 adds iou, class_iou, iou_warn, iou_info and
iou_threshold (= iou_info).
A pair is "same split" when the splits are equal or either sample has no split; it is "across
splits" when both have a split and the names differ.
"""

from __future__ import annotations

from dataclasses import dataclass

from seglint.checks.base import BaseCheck, register
from seglint.hashing import (
    DIHEDRAL_INVERSE,
    DIHEDRAL_NAMES,
    apply_dihedral,
    find_near_pairs_dihedral,
    hamming,
)
from seglint.maskthumb import load_thumb, mask_iou
from seglint.models import Severity

MAX_LISTED = 10  # duplicates named in an L001 finding


def _has_hash(r) -> bool:
    return bool(r.phash or r.dhash)


def _cross(a, b) -> bool:
    return bool(a.split and b.split and a.split != b.split)


@dataclass(frozen=True)
class Pair:
    a: object  # SampleRecord with the smaller sample_id
    b: object
    transform: int  # apply to B (image or mask) to align it with A
    phash_distance: int
    dhash_distance: int
    exact: bool = False
    tier: str = "similar"  # near_identical | similar | exact

    @property
    def cross(self) -> bool:
        return _cross(self.a, self.b)

    def data(self) -> dict:
        return {
            "sample_a": self.a.sample_id,
            "sample_b": self.b.sample_id,
            "split_a": self.a.split,
            "split_b": self.b.split,
            "phash_distance": self.phash_distance,
            "dhash_distance": self.dhash_distance,
            "transform": DIHEDRAL_NAMES[self.transform],
            "transform_id": self.transform,
            "exact": self.exact,
            "tier": self.tier,
        }


def _near_pairs(ctx, records) -> list[Pair]:
    """Near-duplicate pairs (not byte-identical), best match per unordered pair, sorted by id."""
    recs = sorted((r for r in records if _has_hash(r)), key=lambda r: r.sample_id)
    th = ctx.config.thresholds
    key = (
        "near", len(recs), id(recs[0]) if recs else 0, id(recs[-1]) if recs else 0,
        th.near_dup_hamming, th.near_dup_dhash_hamming,
        th.near_dup_dihedral_hamming, th.near_dup_dihedral_dhash_hamming,
        th.near_identical_hamming, th.near_identical_dhash_hamming,
        th.near_identical_dihedral_hamming, th.near_identical_dihedral_dhash_hamming,
    )  # fmt: skip
    if key in ctx.cache:
        return ctx.cache[key]
    variants = [tuple(v[0] for v in r.hash_variants) for r in recs]
    hashes = [r.phash for r in recs]
    best: dict[tuple[int, int], tuple[tuple[int, int], Pair]] = {}
    for i, j, t, dp in find_near_pairs_dihedral(hashes, variants, th.near_dup_hamming):
        a, b = recs[i], recs[j]
        if a.sha256 and a.sha256 == b.sha256:
            continue
        dd = hamming(a.dhash if t == 0 else a.hash_variants[t - 1][1], b.dhash)
        # a mirrored/rotated match has 7 more chances to be a coincidence: tighter limits
        kp = th.near_dup_hamming if t == 0 else th.near_dup_dihedral_hamming
        kd = th.near_dup_dhash_hamming if t == 0 else th.near_dup_dihedral_dhash_hamming
        if dp > kp or dd > kd:
            continue
        # recs is sorted by id. Query side i with variant t: B_j ~ T_t(A_i) when i < j, so B is
        # aligned with A by the inverse of t; when i > j the query side is B and A ~ T_t(B).
        lo, hi = (i, j) if i < j else (j, i)
        # tight limits give the "near_identical" tier, the rest of the pairs are "similar"
        tp = min(kp, th.near_identical_hamming if t == 0 else th.near_identical_dihedral_hamming)
        td = min(
            kd,
            th.near_identical_dhash_hamming if t == 0 else th.near_identical_dihedral_dhash_hamming,
        )
        tier = "near_identical" if dp <= tp and dd <= td else "similar"
        pair = Pair(recs[lo], recs[hi], DIHEDRAL_INVERSE[t] if i < j else t, dp, dd, False, tier)
        rank = (dp + dd, t != 0)
        if (lo, hi) not in best or rank < best[(lo, hi)][0]:
            best[(lo, hi)] = (rank, pair)
    out = [best[k][1] for k in sorted(best)]
    ctx.cache[key] = out
    return out


def _exact_pairs(records) -> list[Pair]:
    """Byte-identical images: every group member paired with the group's smallest id."""
    groups: dict[str, list] = {}
    for r in records:
        if r.sha256:
            groups.setdefault(r.sha256, []).append(r)
    out = []
    for members in groups.values():
        members.sort(key=lambda r: r.sample_id)
        out += [Pair(members[0], m, 0, 0, 0, True, "exact") for m in members[1:]]
    return sorted(out, key=lambda p: (p.a.sample_id, p.b.sample_id))


@register
class L001(BaseCheck):
    id = "L001"
    default_severity = Severity.WARNING
    scope = "dataset"

    def run_dataset(self, ctx, records):
        groups: dict[str, list] = {}
        for r in records:
            if r.sha256:
                groups.setdefault(r.sha256, []).append(r)
        out = []
        for members in groups.values():
            if len(members) < 2:
                continue
            for r in members:
                others = [o for o in members if o is not r]
                cross = [o for o in others if _cross(r, o)]
                out.append(
                    self.issue(
                        r,
                        f"image is byte-identical to {len(others)} other sample(s) "
                        + (
                            f"including {len(cross)} in another split (possible leakage)"
                            if cross
                            else "in the same split (duplicate)"
                        ),
                        1.0,
                        severity=Severity.ERROR if cross else Severity.WARNING,
                        duplicates=sorted(o.sample_id for o in others)[:MAX_LISTED],
                        n_duplicates=len(others),
                    )
                )
        return out


class _NearDup(BaseCheck):
    scope = "dataset"
    across = False
    # severity by tier: tight ("near_identical") limits are the serious tier
    tier_severity: dict[str, Severity] = {}

    def run_dataset(self, ctx, records):
        out = []
        for p in _near_pairs(ctx, records):
            if p.cross != self.across:
                continue
            where = "another split (possible leakage)" if self.across else "the same split"
            tr = f"; B is {DIHEDRAL_NAMES[p.transform]}-transformed" if p.transform else ""
            kind = "near-identical" if p.tier == "near_identical" else "similar"
            out.append(
                self.issue(
                    p.a,
                    f"{kind} image pair: {p.b.sample_id} in {where} (pHash Hamming "
                    f"{p.phash_distance}, dHash {p.dhash_distance}{tr}) (suspicious)",
                    1.0 - p.phash_distance / (ctx.config.thresholds.near_dup_hamming + 1),
                    severity=self.tier_severity[p.tier],
                    **p.data(),
                )
            )
        return out


@register
class L002(_NearDup):
    id = "L002"
    default_severity = Severity.WARNING
    across = False
    tier_severity = {"near_identical": Severity.WARNING, "similar": Severity.INFO}


@register
class L003(_NearDup):
    id = "L003"
    default_severity = Severity.ERROR
    across = True
    tier_severity = {"near_identical": Severity.ERROR, "similar": Severity.WARNING}


@register
class L004(BaseCheck):
    """Duplicate pair whose masks disagree.

    Runs on byte-identical pairs and on near-identical-tier pairs only (a merely similar image
    pair has no reason to share a mask). IoU of the two mask thumbnails (nearest-neighbour
    sampled on a common 128x128 grid, mask B first aligned with the pair's dihedral transform).
    IoU = sum over the foreground classes (all but the background and ignore classes) of
    |A and B| divided by the sum of |A or B|, i.e. the ordinary IoU for one foreground class.
    IoU < `mask_iou_warn` is a WARNING, IoU in [`mask_iou_warn`, `mask_iou_info`) an INFO, IoU
    >= `mask_iou_info` nothing. Score = 1 - IoU. Pairs where neither mask has foreground are
    skipped (that is T001's business).
    """

    id = "L004"
    default_severity = Severity.WARNING
    scope = "dataset"

    def run_dataset(self, ctx, records):
        cfg = ctx.config
        warn, info = cfg.thresholds.mask_iou_warn, cfg.thresholds.mask_iou_info
        pairs = [
            *_exact_pairs(records),
            *(p for p in _near_pairs(ctx, records) if p.tier == "near_identical"),
        ]
        out = []
        for p in sorted(pairs, key=lambda p: (p.a.sample_id, p.b.sample_id)):
            ta, tb = load_thumb(p.a.mask_thumb), load_thumb(p.b.mask_thumb)
            if ta is None or tb is None:
                continue
            iou, per_class = mask_iou(
                ta, apply_dihedral(tb, p.transform), cfg.background_index, cfg.ignore_index
            )
            if iou is None or iou >= info:
                continue
            kind = "byte-identical" if p.exact else "near-identical"
            out.append(
                self.issue(
                    p.a,
                    f"{kind} images {p.a.sample_id} and {p.b.sample_id} have different masks "
                    f"(IoU {iou:.2f}) (suspicious)",
                    1.0 - iou,
                    severity=Severity.WARNING if iou < warn else Severity.INFO,
                    iou=iou,
                    class_iou={str(c): v for c, v in per_class.items()},
                    iou_threshold=info,
                    iou_warn=warn,
                    iou_info=info,
                    **p.data(),
                )
            )
        return out
