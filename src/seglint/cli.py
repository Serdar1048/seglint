"""Command-line interface for seglint."""

import typer

from seglint import __version__

app = typer.Typer(
    name="seglint",
    help="Model-free linter for image segmentation datasets.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def main() -> None:
    """Model-free linter for image segmentation datasets."""


@app.command()
def version() -> None:
    """Print the installed seglint version."""
    typer.echo(f"seglint {__version__}")
