"""The TOML reader works on both paths: stdlib tomllib (3.11+) and the tomli backport (3.10)."""

import importlib
import sys

import pytest


def test_compat_module_uses_stdlib_when_available():
    from seglint._toml import tomllib

    assert tomllib.loads('a = 1\n[t]\nb = "x"\n') == {"a": 1, "t": {"b": "x"}}


def test_compat_module_falls_back_to_tomli_without_tomllib(monkeypatch):
    pytest.importorskip("tomli")  # a core dependency on Python 3.10; optional elsewhere
    monkeypatch.setitem(sys.modules, "tomllib", None)  # import tomllib -> ModuleNotFoundError
    monkeypatch.delitem(sys.modules, "seglint._toml", raising=False)
    mod = importlib.import_module("seglint._toml")
    try:
        assert mod.tomllib.__name__ == "tomli"
        assert mod.tomllib.loads("relative_k = 2.5\n") == {"relative_k": 2.5}
        with pytest.raises(mod.tomllib.TOMLDecodeError):
            mod.tomllib.loads("not = = toml")
    finally:
        monkeypatch.delitem(sys.modules, "seglint._toml", raising=False)
        monkeypatch.undo()
        importlib.import_module("seglint._toml")  # restore the normal module for other tests


def test_nothing_imports_tomllib_directly_except_the_compat_module():
    # Python 3.10 has no tomllib: a direct import broke CI once (tests/test_calibrate.py)
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    offenders = [
        p.relative_to(root).as_posix()
        for folder in ("src", "tests", "scripts")
        for p in (root / folder).rglob("*.py")
        if p.name != "_toml.py"
        and any(line.strip() in ("import tomllib", "import tomllib as toml")
                for line in p.read_text(encoding="utf-8").splitlines())
    ]  # fmt: skip
    assert offenders == []
