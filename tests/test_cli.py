from typer.testing import CliRunner

from seglint import __version__
from seglint.cli import app

runner = CliRunner()


def test_version_command_prints_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"seglint {__version__}"
