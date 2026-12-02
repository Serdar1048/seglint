"""Perceptual image hashes (dHash, pHash) and a banded index for near-duplicate search.

Both hashes are 64 bit integers computed from a tiny grayscale version of the image (the image is
reduced with area averaging, so the cost is one pass over the pixels). pHash is the sign of the
8x8 low-frequency block of a 32x32 DCT against its median (robust to resizing, re-encoding and
small brightness changes); dHash compares horizontally adjacent cells of a 9x8 version (cheaper,
sensitive to local structure). No third-party hashing library is used.
"""

from __future__ import annotations

import cv2
import numpy as np

HASH_BITS = 64
PHASH_SIZE = 32  # DCT input side; the 8x8 low-frequency corner gives 64 bits


REDUCED_SIDE = 64  # both hashes are derived from one 64x64 area-averaged copy of the image


def _bits_to_int(bits: np.ndarray) -> int:
    """Row-major bit array (len 64) -> int, first element is the most significant bit."""
    v = 0
    for b in bits.ravel().tolist():
        v = (v << 1) | int(b)
    return v


def _reduced_gray(image: np.ndarray) -> np.ndarray:
    """64x64 uint8 grayscale of the image. The single pass over the full-size pixels is one
    area-averaging resize (averaging is linear, so doing it before the gray conversion gives the
    same result as after it, at a fraction of the cost on large images)."""
    img = np.ascontiguousarray(image)
    if img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    small = cv2.resize(img, (REDUCED_SIDE, REDUCED_SIDE), interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.shape[2] >= 3 else small[..., 0]
    return small


def _phash_from(gray64: np.ndarray) -> int:
    small = cv2.resize(gray64, (PHASH_SIZE, PHASH_SIZE), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small.astype(np.float32))[:8, :8]
    return _bits_to_int(low > np.median(low))


def _dhash_from(gray64: np.ndarray) -> int:
    small = cv2.resize(gray64, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return _bits_to_int(small[:, 1:] > small[:, :-1])


def phash(image: np.ndarray) -> int:
    """64-bit DCT perceptual hash of an HxW or HxWx3 image."""
    return _phash_from(_reduced_gray(image))


def dhash(image: np.ndarray) -> int:
    """64-bit difference hash: is each cell of a 9x8 version darker than its right neighbour."""
    return _dhash_from(_reduced_gray(image))


def image_hashes(image: np.ndarray) -> tuple[int, int]:
    """(pHash, dHash) with one pass over the full-size image."""
    g = _reduced_gray(image)
    return _phash_from(g), _dhash_from(g)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def band_masks(k: int) -> list[tuple[int, int]]:
    """(shift, mask) of the k+1 bands (as equal as possible) that split a 64-bit hash."""
    n = max(1, min(k + 1, HASH_BITS))
    base, extra = divmod(HASH_BITS, n)
    out, shift = [], 0
    for i in range(n):
        width = base + (1 if i < extra else 0)
        out.append((shift, (1 << width) - 1))
        shift += width
    return out


def find_near_pairs(hashes: list[int], k: int) -> list[tuple[int, int, int]]:
    """All pairs (i, j, distance), i < j, with Hamming distance <= k, sorted by (i, j).

    Pigeonhole: split the hash into k+1 bands; two hashes that differ in at most k bits agree
    exactly on at least one band. Hashes sharing a band value are candidates and only those are
    compared in full, so no O(n^2) scan over all pairs. Identical hashes are collapsed first.
    """
    if k < 0 or len(hashes) < 2:
        return []
    groups: dict[int, list[int]] = {}
    for i, h in enumerate(hashes):
        groups.setdefault(h, []).append(i)
    uniq = list(groups)
    cand: set[tuple[int, int]] = set()
    for shift, mask in band_masks(k):
        buckets: dict[int, list[int]] = {}
        for u, h in enumerate(uniq):
            buckets.setdefault((h >> shift) & mask, []).append(u)
        for members in buckets.values():
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    cand.add((members[a], members[b]))
    pairs: list[tuple[int, int, int]] = []
    for members in groups.values():  # exact copies of one hash value: distance 0
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                pairs.append((members[a], members[b], 0))
    for ua, ub in cand:
        d = hamming(uniq[ua], uniq[ub])
        if d <= k:
            for i in groups[uniq[ua]]:
                for j in groups[uniq[ub]]:
                    pairs.append((min(i, j), max(i, j), d))
    pairs.sort()
    return pairs


def brute_force_pairs(hashes: list[int], k: int) -> list[tuple[int, int, int]]:
    """Reference O(n^2) implementation (tests only)."""
    return [
        (i, j, d)
        for i in range(len(hashes))
        for j in range(i + 1, len(hashes))
        if (d := hamming(hashes[i], hashes[j])) <= k
    ]


# --- dihedral transforms -----------------------------------------------------------------------
# The 8 symmetries of the square. `apply_dihedral(a, t)` on an array a: B ~ T_t(A) means that B
# looks like A mirrored/rotated by t. Hashes of all 8 variants of an image come from its 64x64
# reduction (area averaging commutes with these symmetries), so mirrored/rotated copies are found
# without touching the pixels again.
DIHEDRAL_NAMES = (
    "identity", "flipH", "flipV", "rot90", "rot180", "rot270", "transpose", "antitranspose",
)  # fmt: skip
DIHEDRAL_INVERSE = (0, 1, 2, 5, 4, 3, 6, 7)


def apply_dihedral(a: np.ndarray, t: int) -> np.ndarray:
    """Symmetry `t` (0..7) of an HxW or HxWxC array: only the first two axes are moved."""
    if t == 0:
        return a
    if t == 1:
        return a[:, ::-1]
    if t == 2:
        return a[::-1]
    if t == 3:
        return np.rot90(a, 1)
    if t == 4:
        return a[::-1, ::-1]
    if t == 5:
        return np.rot90(a, 3)
    if t == 6:
        return a.swapaxes(0, 1)
    if t == 7:
        return a[::-1, ::-1].swapaxes(0, 1)
    raise ValueError(f"dihedral transform id must be 0..7, got {t}")


def image_hash_set(image: np.ndarray) -> tuple[int, int, tuple[tuple[int, int], ...]]:
    """(pHash, dHash, ((pHash, dHash) of the 7 non-identity dihedral variants))."""
    g = _reduced_gray(image)
    variants = tuple(
        (_phash_from(v), _dhash_from(v))
        for v in (np.ascontiguousarray(apply_dihedral(g, t)) for t in range(1, 8))
    )
    return _phash_from(g), _dhash_from(g), variants


class BandedIndex:
    """Banded pHash index over `hashes`; `query(h)` returns every (index, distance <= k)."""

    def __init__(self, hashes: list[int], k: int):
        self.k = k
        self.groups: dict[int, list[int]] = {}
        for i, h in enumerate(hashes):
            self.groups.setdefault(h, []).append(i)
        self.bands = band_masks(k)
        self.tables: list[dict[int, list[int]]] = [{} for _ in self.bands]
        for h in self.groups:
            for (shift, mask), table in zip(self.bands, self.tables, strict=True):
                table.setdefault((h >> shift) & mask, []).append(h)

    def query(self, h: int) -> list[tuple[int, int]]:
        if self.k < 0:
            return []
        seen: set[int] = set()
        out: list[tuple[int, int]] = []
        for (shift, mask), table in zip(self.bands, self.tables, strict=True):
            for cand in table.get((h >> shift) & mask, ()):
                if cand in seen:
                    continue
                seen.add(cand)
                d = hamming(h, cand)
                if d <= self.k:
                    out.extend((i, d) for i in self.groups[cand])
        return out


def find_near_pairs_dihedral(
    hashes: list[int], variants: list[tuple[int, ...]], k: int
) -> list[tuple[int, int, int, int]]:
    """(i, j, t, distance): the pHash of variant t of sample i is within k bits of sample j's own
    pHash (i != j, t in 0..7). The index holds only the original hashes; each sample is queried
    with its 8 variant hashes (`variants[i]` = the 7 non-identity ones). Sorted."""
    index = BandedIndex(hashes, k)
    out = []
    for i, h in enumerate(hashes):
        for t, vh in enumerate((h, *variants[i])):
            for j, d in index.query(vh):
                if j != i:
                    out.append((i, j, t, d))
    out.sort()
    return out


def brute_force_dihedral(
    hashes: list[int], variants: list[tuple[int, ...]], k: int
) -> list[tuple[int, int, int, int]]:
    """Reference O(n^2 * 8) implementation (tests only)."""
    return sorted(
        (i, j, t, d)
        for i in range(len(hashes))
        for t, vh in enumerate((hashes[i], *variants[i]))
        for j in range(len(hashes))
        if j != i and (d := hamming(vh, hashes[j])) <= k
    )
