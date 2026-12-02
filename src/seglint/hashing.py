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
