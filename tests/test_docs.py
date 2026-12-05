"""The documentation stays true to the code.

- docs/cli.md and the key tables of docs/configuration.md are generated from the code and must be
  up to date;
- every `seglint ...` command written in README.md and docs/*.md names a real command, and every
  option in it exists for that command;
- every relative link and heading anchor in those files resolves.

Repository-only: skipped when docs/ or scripts/ are missing (the sdist ships neither).
"""

from __future__ import annotations

import importlib.util
import re
import shlex
from pathlib import Path

import pytest
import typer

from seglint.cli import app

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
if not DOCS.is_dir() or not (ROOT / "scripts").is_dir():
    pytest.skip("docs/ or scripts/ not available (sdist)", allow_module_level=True)

MD_FILES = [ROOT / "README.md", *sorted(DOCS.glob("*.md"))]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_reference_is_up_to_date():
    gen = _script("gen_cli_docs")
    assert gen.OUT.read_text(encoding="utf-8") == gen.render(), (
        "docs/cli.md is out of date: python scripts/gen_cli_docs.py"
    )


def test_configuration_tables_are_up_to_date():
    gen = _script("gen_config_docs")
    current = gen.OUT.read_text(encoding="utf-8")
    assert current == gen.render(current), (
        "docs/configuration.md is out of date: python scripts/gen_config_docs.py"
    )


def test_every_config_key_has_a_when_to_change_note():
    from dataclasses import fields

    from seglint.config import _TOP_KEYS, Thresholds

    gen = _script("gen_config_docs")
    keys = (_TOP_KEYS - {"thresholds"}) | {f.name for f in fields(Thresholds)}
    assert keys == set(gen.WHEN), keys ^ set(gen.WHEN)


# --- commands and options written in the docs --------------------------------------------------

_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
_INLINE = re.compile(r"`(seglint [^`]+)`")


def _commands(text: str) -> list[str]:
    found = []
    for block in _FENCE.findall(text):
        found += [ln.strip() for ln in block.splitlines() if ln.strip().startswith("seglint ")]
    found += _INLINE.findall(_FENCE.sub("", text))
    return found


def _options() -> tuple[dict[str, set[str]], set[str]]:
    group = typer.main.get_command(app)
    per_cmd = {
        name: {o for p in cmd.params for o in [*p.opts, *p.secondary_opts] if o.startswith("-")}
        | {"--help"}
        for name, cmd in group.commands.items()
    }
    top = {o for p in group.params for o in p.opts if o.startswith("-")} | {"--help"}
    return per_cmd, top


def _check_command(line: str, per_cmd, top) -> str | None:
    line = re.split(r"\s[|#]\s|\s\|$", line)[0]
    line = line.replace("...", " ")
    try:
        tokens = shlex.split(line, posix=True)
    except ValueError:
        tokens = line.split()
    rest = tokens[1:]
    if not rest:
        return None
    if rest[0].startswith("-"):
        bad = [t for t in rest if t.startswith("-") and t.split("=")[0] not in top]
        return f"unknown top-level option(s) {bad} in: {line}" if bad else None
    name = rest[0]
    if name.startswith("<"):
        return None  # a placeholder such as `seglint <command> --help`
    if name not in per_cmd:
        return f"unknown command {name!r} in: {line}"
    opts = [t for t in rest[1:] if re.match(r"^--?[a-z]", t)]
    bad = [t for t in opts if t.split("=")[0] not in per_cmd[name]]
    return f"unknown option(s) {bad} for `seglint {name}` in: {line}" if bad else None


@pytest.mark.parametrize("path", MD_FILES, ids=lambda p: p.name)
def test_documented_commands_and_options_exist(path):
    per_cmd, top = _options()
    found = [_check_command(c, per_cmd, top) for c in _commands(path.read_text(encoding="utf-8"))]
    problems = [p for p in found if p]
    assert not problems, "\n".join(problems)


def test_the_command_checker_catches_mistakes():
    per_cmd, top = _options()
    assert _check_command("seglint check data --binary --budget 30", per_cmd, top) is None
    assert _check_command("seglint check data --no-such-flag", per_cmd, top)
    assert _check_command("seglint serve data", per_cmd, top)
    assert _check_command("seglint --version", per_cmd, top) is None
    assert _check_command("seglint check data | head -1", per_cmd, top) is None


# --- links -----------------------------------------------------------------------------------

_LINK = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)\s]+)\)|!\[[^\]]*\]\(([^)\s]+)\)")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$", re.M)
_ANCHOR = re.compile(r"<a id=\"([^\"]+)\"")


def github_slug(heading: str) -> str:
    """GitHub's heading anchor: lowercase, markup and punctuation dropped, spaces to hyphens."""
    text = re.sub(r"`|\*\*|\*|\[([^\]]*)\]\([^)]*\)", lambda m: m.group(1) or "", heading)
    text = text.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def anchors(path: Path) -> set[str]:
    text = _FENCE.sub("", path.read_text(encoding="utf-8"))
    out: set[str] = set(_ANCHOR.findall(text))
    seen: dict[str, int] = {}
    for _, title in _HEADING.findall(text):
        slug = github_slug(title)
        n = seen.get(slug, 0)
        out.add(slug if n == 0 else f"{slug}-{n}")
        seen[slug] = n + 1
    return out


def _links(path: Path) -> list[str]:
    text = _FENCE.sub("", path.read_text(encoding="utf-8"))
    text = re.sub(r"`[^`\n]*`", "", text)
    return [a or b for a, b in _LINK.findall(text)]


@pytest.mark.parametrize("path", MD_FILES, ids=lambda p: p.name)
def test_relative_links_and_anchors_resolve(path):
    problems = []
    for link in _links(path):
        if re.match(r"^[a-z]+:", link):
            continue  # http(s), mailto
        target, _, frag = link.partition("#")
        dest = (path.parent / target).resolve() if target else path
        if not dest.exists():
            problems.append(f"{link}: {dest} does not exist")
            continue
        if frag and dest.suffix == ".md" and frag not in anchors(dest):
            problems.append(f"{link}: no heading '#{frag}' in {dest.name}")
    assert not problems, "\n".join(problems)


def test_slug_rules():
    assert github_slug("Where to start: definite defects and samples to review") == (
        "where-to-start-definite-defects-and-samples-to-review"
    )
    assert github_slug("`--max-examples` and `seglint.toml`") == "--max-examples-and-seglinttoml"
    assert github_slug("Every sample is S001 / S002") == "every-sample-is-s001--s002"
