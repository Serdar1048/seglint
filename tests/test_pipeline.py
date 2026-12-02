import numpy as np
import pytest

from seglint.checks import base
from seglint.checks.base import BaseCheck, get_checks, unregister
from seglint.config import Config
from seglint.loaders.png_masks import discover
from seglint.models import Severity
from seglint.pipeline import extract_components, run_pipeline

from .conftest import write_pair


class _Probe(BaseCheck):
    id = "X900"
    default_severity = Severity.WARNING

    def __init__(self):
        self.seen = []

    def run_sample(self, ctx, sample, image, mask):
        self.seen.append(sample.id)
        return [self.issue(sample, "probe", score=0.5, shape=list(mask.shape))]


class _Incomplete(BaseCheck):
    id = "X901"
    default_severity = Severity.ERROR
    run_on_incomplete = True

    def run_sample(self, ctx, sample, image, mask):
        return [self.issue(sample, "no mask", 2.0)] if mask is None else []


class _Dataset(BaseCheck):
    id = "X902"
    scope = "dataset"
    default_severity = Severity.INFO

    def run_dataset(self, ctx, records):
        return [self.issue(records[0], f"{len(records)} records")]


@pytest.fixture
def probe():
    p = _Probe()
    for c in (p, _Incomplete(), _Dataset()):
        base._REGISTRY[c.id] = c
    yield p
    for cid in ("X900", "X901", "X902"):
        unregister(cid)


def _ids(**kw):
    return [c.id for c in get_checks(**kw)]


def test_registry_select_ignore_and_experimental(probe):
    assert {"X900", "X901", "X902"} <= set(_ids())
    assert _ids(select=["x900"]) == ["X900"]
    assert _ids(select=["X90"], ignore=["X901"]) == ["X900", "X902"]
    probe.experimental = True
    assert "X900" not in _ids()
    assert "X900" in _ids(experimental=True)


def test_register_decorator():
    @base.register
    class X903(BaseCheck):
        id = "X903"

    try:
        assert "X903" in _ids()
    finally:
        unregister("X903")
    with pytest.raises(ValueError):
        base.register(type("NoId", (BaseCheck,), {}))


def test_pipeline_runs_checks_and_orders_issues(tmp_path, probe):
    img, msk = tmp_path / "images", tmp_path / "masks"
    write_pair(img, msk, "a")
    write_pair(img, msk, "b", mask=False)
    res = run_pipeline(discover(tmp_path).samples, get_checks(select=["X9"]), Config())
    assert probe.seen == ["a"]  # incomplete sample skipped for ordinary checks
    assert [r.sample_id for r in res.records] == ["a"]
    assert [i.check_id for i in res.issues] == ["X901", "X900", "X902"]  # severity desc
    assert res.issues[0].score == 1.0  # clamped
    assert res.issues[1].data["shape"] == [16, 16]


def test_corrupt_files_do_not_stop_scan(tmp_path, probe):
    img, msk = tmp_path / "images", tmp_path / "masks"
    write_pair(img, msk, "good")
    write_pair(img, msk, "bad")
    (img / "bad.png").write_bytes(b"not a png")
    samples = discover(tmp_path).samples
    res = run_pipeline(samples, get_checks(select=["X900"]), Config())
    s4 = [i for i in res.issues if i.check_id == "S004"]
    assert [i.sample_id for i in s4] == ["bad"] and s4[0].severity == Severity.ERROR
    assert probe.seen == ["good"]
    res = run_pipeline(samples, [], Config(), report_load_errors=False)
    assert res.issues == []


def test_record_features(tmp_path):
    write_pair(tmp_path / "images", tmp_path / "masks", "a")
    res = run_pipeline(discover(tmp_path).samples, [], Config())
    r = res.records[0]
    assert (r.height, r.width) == (16, 16)
    assert r.class_pixel_counts == {0: 256 - 36, 1: 36}
    assert len(r.sha256) == 64 and len(r.components[1]) == 1


def test_extract_components_area_holes_perimeter():
    m = np.zeros((20, 20), np.uint8)
    m[2:12, 2:12] = 1
    m[5:7, 5:7] = 0  # hole
    m[15, 15] = 1  # speckle
    m[0, 19] = 255
    comps = extract_components(m, 255)
    assert 255 not in comps and 0 in comps
    big, small = sorted(comps[1], key=lambda c: -c.area)
    assert big.area == 100 - 4 and big.n_holes == 1 and big.bbox == (2, 2, 10, 10)
    assert small.area == 1
    assert big.perimeter > 30
