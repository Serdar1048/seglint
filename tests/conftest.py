"""Shared helpers: tiny on-disk datasets built with numpy + Pillow."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False, help="also run tests marked slow"
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: slow accuracy/integration test (run with --runslow; CI runs them all)"
    )


# Module-scoped fixtures that build a multi-second synthetic dataset per seed: every test that
# uses one counts as slow, so the default run never builds them.
SLOW_FIXTURES = {
    "test_leakage.py": {"leak"},
    "test_tg_checks.py": {"synthetic"},
    "test_relative.py": {"synthetic"},
    "test_calibrate.py": {"rel_root", "calibrated"},
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        heavy = SLOW_FIXTURES.get(item.path.name, set())
        if heavy & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.slow)
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow test: run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def write_pair(
    img_dir: Path,
    mask_dir: Path,
    name: str,
    mask: np.ndarray | bool | None = None,
    mask_name: str | None = None,
    size: tuple[int, int] = (16, 16),
    image: bool = True,
) -> None:
    """Write `name`.png image and a mask (default: class 1 square on 0 background).

    Pass mask=False to skip the mask file, image=False to skip the image file.
    """
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    h, w = size
    if image:
        rng = np.random.default_rng(sum(map(ord, name)))
        arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{name}.png")
    if mask is not False:
        if mask is None or mask is True:
            mask = np.zeros((h, w), np.uint8)
            mask[4:10, 4:10] = 1
        Image.fromarray(mask).save(mask_dir / f"{mask_name or name}.png")
