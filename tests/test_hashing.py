import cv2
import numpy as np
import pytest

from seglint.hashing import (
    band_masks,
    brute_force_pairs,
    dhash,
    find_near_pairs,
    hamming,
    phash,
)


def smooth(seed, h=120, w=160):
    rng = np.random.default_rng(seed)
    return cv2.resize(rng.integers(0, 256, (6, 8, 3), dtype=np.uint8), (w, h))


def test_hash_is_64_bit_and_deterministic():
    img = smooth(1)
    for fn in (phash, dhash):
        assert 0 <= fn(img) < 1 << 64
        assert fn(img) == fn(img.copy())


def test_known_dhash_of_a_horizontal_gradient():
    ramp = np.tile(np.linspace(0, 255, 90).astype(np.uint8), (80, 1))
    assert dhash(ramp) == (1 << 64) - 1  # brightness grows to the right: every cell < its right
    assert dhash(ramp[:, ::-1]) == 0  # mirrored: no cell is darker than its right neighbour


def test_known_phash_bit_balance_and_uniform_image():
    # the median split gives (almost) exactly half ones for a natural image
    assert 28 <= phash(smooth(3)).bit_count() <= 36
    assert phash(np.full((50, 70, 3), 128, np.uint8)) != phash(smooth(3))


def test_hamming_known_pairs():
    assert hamming(0, 0) == 0 and hamming(0b1011, 0b0001) == 2 and hamming(0, (1 << 64) - 1) == 64


@pytest.mark.parametrize("fn", [phash, dhash])
def test_light_modifications_stay_close_and_unrelated_images_far(fn):
    img = smooth(5)
    resized = cv2.resize(cv2.resize(img, (80, 60)), (160, 120))
    bright = np.clip(img.astype(np.int16) + 12, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])
    jpeg = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert ok
    for variant in (resized, bright, jpeg):
        assert hamming(fn(img), fn(variant)) <= 8
    assert min(hamming(fn(img), fn(smooth(s))) for s in range(10, 30)) > 8


def test_grayscale_and_float_inputs_work():
    g = cv2.cvtColor(smooth(7), cv2.COLOR_RGB2GRAY)
    assert phash(g) and dhash(g.astype(np.float32))


def test_band_masks_cover_all_bits_exactly_once():
    for k in range(0, 12):
        bands = band_masks(k)
        assert len(bands) == k + 1
        covered = 0
        for shift, mask in bands:
            assert covered & (mask << shift) == 0
            covered |= mask << shift
        assert covered == (1 << 64) - 1


def random_hashes(rng, n, n_planted, k):
    hs = [int(v) for v in rng.integers(0, 2**64, n, dtype=np.uint64)]
    for _ in range(n_planted):  # near copies at distance 0..k+3, so the boundary is exercised
        base = hs[int(rng.integers(len(hs)))]
        flips = rng.choice(64, int(rng.integers(0, k + 4)), replace=False)
        v = base
        for b in flips:
            v ^= 1 << int(b)
        hs.append(v)
    hs += hs[: n_planted // 4]  # exact duplicates
    return hs


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("k", [0, 1, 4, 8, 16])
def test_banded_index_equals_brute_force(seed, k):
    rng = np.random.default_rng(seed * 100 + k)
    hs = random_hashes(rng, 300, 60, k)
    got = find_near_pairs(hs, k)
    assert got == brute_force_pairs(hs, k)
    assert len(got) >= 15  # the planted pairs are really found, the test is not vacuous


def test_index_handles_degenerate_inputs():
    assert find_near_pairs([], 4) == [] and find_near_pairs([5], 4) == []
    assert find_near_pairs([7, 7, 7], 4) == [(0, 1, 0), (0, 2, 0), (1, 2, 0)]
    assert find_near_pairs([1, 2], -1) == []
