"""Leakage and duplicate checks L001-L003 (dataset scope, records only, no disk access).

L001 groups samples by the sha256 of the image file. L002/L003 look for near duplicates: pHash
Hamming <= `near_dup_hamming` (found with the banded index of `seglint.hashing`, no O(n^2)
scan) and dHash Hamming <= `near_dup_dhash_hamming` (both computed in pass 1; the second hash
removes pairs that merely share a composition). Pairs of byte-identical files are left to L001.
A pair is "same split" when the splits are equal or either sample has no split; it is "across
splits" when both have a split and the names differ.
"""

from __future__ import annotations

from functools import lru_cache

from seglint.checks.base import BaseCheck, register
from seglint.hashing import find_near_pairs, hamming
from seglint.models import Severity

MAX_LISTED = 10  # partners named in `data`


def _has_hash(r) -> bool:
    return bool(r.phash or r.dhash)


@lru_cache(maxsize=4)
def _pairs(hashes: tuple[int, ...], k: int) -> tuple[tuple[int, int, int], ...]:
    return tuple(find_near_pairs(list(hashes), k))


def _cross(a, b) -> bool:
    return bool(a.split and b.split and a.split != b.split)


def _near_pairs(ctx, records):
    """(record_i, record_j, pHash distance, dHash distance) for near-duplicate pairs that are not
    byte-identical."""
    recs = [r for r in records if _has_hash(r)]
    th = ctx.config.thresholds
    for i, j, d in _pairs(tuple(r.phash for r in recs), th.near_dup_hamming):
        a, b = recs[i], recs[j]
        if a.sha256 and a.sha256 == b.sha256:
            continue
        dd = hamming(a.dhash, b.dhash)
        if dd <= th.near_dup_dhash_hamming:
            yield a, b, d, dd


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

    def run_dataset(self, ctx, records):
        partners: dict[str, list[tuple[int, str, int]]] = {}
        by_id = {}
        for a, b, d, dd in _near_pairs(ctx, records):
            if _cross(a, b) != self.across:
                continue
            partners.setdefault(a.sample_id, []).append((d, b.sample_id, dd))
            partners.setdefault(b.sample_id, []).append((d, a.sample_id, dd))
            by_id[a.sample_id], by_id[b.sample_id] = a, b
        out = []
        for sid in sorted(partners):
            near = sorted(partners[sid])
            d0, other, dd0 = near[0]
            where = "another split (possible leakage)" if self.across else "the same split"
            out.append(
                self.issue(
                    by_id[sid],
                    f"image is a near duplicate of {len(near)} sample(s) in {where}; closest: "
                    f"{other} (pHash Hamming {d0}, dHash {dd0}) (suspicious)",
                    1.0 - d0 / (ctx.config.thresholds.near_dup_hamming + 1),
                    partners=[
                        {"id": o, "phash_distance": d, "dhash_distance": e}
                        for d, o, e in near[:MAX_LISTED]
                    ],
                    n_partners=len(near),
                    min_distance=d0,
                )
            )
        return out


@register
class L002(_NearDup):
    id = "L002"
    default_severity = Severity.WARNING
    across = False


@register
class L003(_NearDup):
    id = "L003"
    default_severity = Severity.ERROR
    across = True
