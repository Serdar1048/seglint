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


# --- dihedral variants -------------------------------------------------------------------------


def test_dihedral_ops_are_the_eight_symmetries_with_the_right_inverses():
    a = np.arange(12).reshape(3, 4)
    from seglint.hashing import DIHEDRAL_INVERSE, DIHEDRAL_NAMES, apply_dihedral

    assert len(DIHEDRAL_NAMES) == 8
    assert len({apply_dihedral(np.arange(9).reshape(3, 3), t).tobytes() for t in range(8)}) == 8
    for t in range(8):
        back = apply_dihedral(np.ascontiguousarray(apply_dihedral(a, t)), DIHEDRAL_INVERSE[t])
        assert np.array_equal(back, a), t
    with pytest.raises(ValueError):
        apply_dihedral(a, 8)


def test_variant_hashes_equal_hashes_of_the_transformed_image():
    from seglint.hashing import apply_dihedral, image_hash_set

    img = smooth(11, h=128, w=192)  # sides divisible by 64: the reduction commutes exactly
    ph, dh, variants = image_hash_set(img)
    assert (ph, dh) == (phash(img), dhash(img)) and len(variants) == 7
    for t in range(1, 8):
        moved = np.dstack([apply_dihedral(img[..., c], t) for c in range(3)])  # per channel
        moved = np.ascontiguousarray(moved)
        assert variants[t - 1] == (phash(moved), dhash(moved)), t


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("k", [0, 4, 6, 12])
def test_dihedral_banded_index_equals_brute_force(seed, k):
    from seglint.hashing import brute_force_dihedral, find_near_pairs_dihedral

    rng = np.random.default_rng(seed * 10 + k)
    hs = random_hashes(rng, 120, 30, k)
    variants = [tuple(int(v) for v in rng.integers(0, 2**64, 7, dtype=np.uint64)) for _ in hs]
    for i in range(0, len(hs), 5):  # plant variant matches: variant t of i is near hash j
        j = int(rng.integers(len(hs)))
        t = int(rng.integers(7))
        v = list(variants[i])
        v[t] = hs[j] ^ (1 << int(rng.integers(64)))
        variants[i] = tuple(v)
    got = find_near_pairs_dihedral(hs, variants, k)
    assert got == brute_force_dihedral(hs, variants, k)
    assert any(t > 0 for _, _, t, _ in got) or k == 0


@pytest.mark.parametrize("shape", [(5, 7), (5, 7, 3), (6, 4, 1)])
def test_apply_dihedral_on_hxwxc_arrays_moves_only_the_first_two_axes(shape):
    from seglint.hashing import DIHEDRAL_INVERSE, apply_dihedral

    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, shape, dtype=np.uint8)
    seen = set()
    for t in range(8):
        b = apply_dihedral(a, t)
        # the channel axis is never touched: every pixel keeps its channel values
        assert b.shape[2:] == a.shape[2:]
        if t in (3, 5, 6, 7):
            assert b.shape[:2] == a.shape[:2][::-1]
        else:
            assert b.shape == a.shape
        # per-channel application gives the same result as on the whole array
        if a.ndim == 3:
            per = np.dstack([apply_dihedral(a[..., c], t) for c in range(a.shape[2])])
            assert np.array_equal(b, per), t
        back = apply_dihedral(np.ascontiguousarray(b), DIHEDRAL_INVERSE[t])
        assert np.array_equal(back, a), t  # the inverse maps back
        seen.add(np.ascontiguousarray(b).tobytes())
    assert len(seen) == 8  # eight distinct results
    # known values: transpose swaps rows and columns, antitranspose mirrors along the other diagonal
    assert np.array_equal(apply_dihedral(a, 6)[2, 1], a[1, 2])
    assert np.array_equal(apply_dihedral(a, 7)[2, 1], a[-1 - 1, -1 - 2])
