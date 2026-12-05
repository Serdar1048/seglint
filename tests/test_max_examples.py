"""--max-examples / max_examples in seglint.toml, and the hint for a large report."""

import pytest
from typer.testing import CliRunner

import seglint
from seglint import cli
from seglint.cli import app
from seglint.config import ConfigError, config_from_dict
from seglint.demo import build_dataset

runner = CliRunner()
CARD = 'class="card item finding"'


@pytest.fixture(scope="module")
def demo_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("maxex") / "data"
    build_dataset(root, seed=0)
    return root


def _cards(path):
    return path.read_text(encoding="utf-8").count(CARD)


def test_default_is_unchanged_and_the_flag_limits_cards(demo_root, tmp_path):
    assert config_from_dict({}).max_examples == 50
    r = runner.invoke(app, ["check", str(demo_root), "--report", str(tmp_path / "a.html")])
    assert r.exit_code in (0, 1), r.output
    r = runner.invoke(
        app, ["check", str(demo_root), "--max-examples", "1", "--report", str(tmp_path / "b.html")]
    )
    assert r.exit_code in (0, 1), r.output
    full, one = _cards(tmp_path / "a.html"), _cards(tmp_path / "b.html")
    n_checks = len({i.check_id for i in seglint.check(demo_root).findings})
    assert one < full and one <= n_checks


def test_toml_key_and_flag_precedence(demo_root, tmp_path):
    toml = tmp_path / "seglint.toml"
    toml.write_text("max_examples = 1\n", encoding="utf-8")
    cfg = seglint.check(demo_root, config=toml).config
    assert cfg.max_examples == 1 and cfg.sources["max_examples"] == "user config"
    base = ["check", str(demo_root), "--config", str(toml)]
    runner.invoke(app, [*base, "--report", str(tmp_path / "t.html")])
    runner.invoke(app, [*base, "--max-examples", "3", "--report", str(tmp_path / "c.html")])
    assert _cards(tmp_path / "t.html") < _cards(tmp_path / "c.html")
    with pytest.raises(ConfigError):
        config_from_dict({"max_examples": "many"})


def test_large_report_prints_one_hint_unless_quiet(demo_root, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "REPORT_HINT_BYTES", 1000)
    r = runner.invoke(app, ["check", str(demo_root), "--report", str(tmp_path / "r.html")])
    hints = [x for x in r.output.splitlines() if x.startswith("hint: report is ")]
    assert len(hints) == 1 and hints[0].endswith("MB; use --max-examples or --budget to shrink it")
    q = runner.invoke(app, ["check", str(demo_root), "-q", "--report", str(tmp_path / "q.html")])
    assert "hint:" not in q.output
    assert cli.size_hint(12_345_678) == (
        "hint: report is 12.3 MB; use --max-examples or --budget to shrink it"
    )
    monkeypatch.undo()
    r = runner.invoke(app, ["check", str(demo_root), "--report", str(tmp_path / "s.html")])
    assert "hint:" not in r.output  # the demo report is far below 10 MB
