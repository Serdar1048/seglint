"""Closing stdout early (`seglint check ... | head -1`) ends quietly; files are still written."""

import errno
import subprocess
import sys

import pytest

from seglint import cli
from seglint.demo import build_dataset

ENTRY = "from seglint.cli import run; run()"


@pytest.fixture(scope="module")
def demo_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipe") / "data"
    build_dataset(root, seed=0)
    return root


def _run_with_closed_stdout(args):
    """Start the CLI, close the read end of its stdout at once, return (exit code, stderr)."""
    p = subprocess.Popen(
        [sys.executable, "-c", ENTRY, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    p.stdout.close()  # the reader goes away before the first line is printed
    err = p.stderr.read().decode(errors="replace")
    return p.wait(timeout=120), err


def test_closed_stdout_exits_quietly_and_files_are_written(demo_root, tmp_path):
    report, js = tmp_path / "r.html", tmp_path / "r.json"
    code, err = _run_with_closed_stdout(
        ["check", str(demo_root), "--report", str(report), "--json", str(js)]
    )
    assert code == 141, err  # 128 + SIGPIPE; 1 stays reserved for findings
    assert "Traceback" not in err and "Exception ignored" not in err, err
    assert "Errno" not in err and "BrokenPipe" not in err, err
    assert report.is_file() and report.stat().st_size > 0
    assert js.is_file() and js.stat().st_size > 0


def test_open_stdout_keeps_the_exit_code_contract(demo_root):
    full = subprocess.run(
        [sys.executable, "-c", ENTRY, "check", str(demo_root)], capture_output=True, timeout=120
    )
    assert full.returncode == 1  # the demo data has ERROR findings
    only_r = subprocess.run(
        [sys.executable, "-c", ENTRY, "check", str(demo_root), "--select", "R"],
        capture_output=True,
        timeout=120,
    )
    assert only_r.returncode == 0
    missing = subprocess.run(
        [sys.executable, "-c", ENTRY, "check", str(demo_root / "nope")],
        capture_output=True,
        timeout=120,
    )
    assert missing.returncode == 2


@pytest.mark.parametrize("code", [errno.ENOENT, errno.EACCES])
def test_other_os_errors_are_not_hidden(monkeypatch, code):
    def boom():
        raise OSError(code, "not a pipe problem")

    monkeypatch.setattr(cli, "app", boom)
    with pytest.raises(OSError) as e:
        cli.run()
    assert e.value.errno == code


def test_einval_with_a_working_stdout_is_not_hidden(monkeypatch):
    def boom():
        raise OSError(errno.EINVAL, "invalid argument, but stdout is fine")

    monkeypatch.setattr(cli, "app", boom)
    with pytest.raises(OSError):
        cli.run()


def test_pipe_errors_are_recognised():
    assert cli._stdout_pipe_closed(BrokenPipeError(errno.EPIPE, "broken pipe"))
    assert not cli._stdout_pipe_closed(OSError(errno.ENOENT, "missing"))
