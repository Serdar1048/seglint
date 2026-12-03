"""Closing stdout early (`seglint check ... | head -1`) ends quietly; files are still written."""

import errno
import os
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
    """Run the CLI with a stdout pipe whose read end is closed before the child starts.

    No timing is involved: the child's first write to stdout fails (POSIX: EPIPE, raised as
    BrokenPipeError since Python ignores SIGPIPE; Windows: OSError EINVAL). Returns
    (exit code, stderr).
    """
    r, w = os.pipe()
    os.close(r)
    try:
        p = subprocess.run(
            [sys.executable, "-c", ENTRY, *args], stdout=w, stderr=subprocess.PIPE, timeout=120
        )
    finally:
        os.close(w)
    return p.returncode, p.stderr.decode(errors="replace")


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


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipeline with head(1)")
def test_real_head_pipeline_shows_no_traceback(demo_root):
    """`seglint check ... | head -1`: quiet, whatever wins the race.

    If the whole output fits into the pipe buffer before head exits, seglint ends normally
    (0 or 1); otherwise it gets a closed pipe (141). A traceback is wrong in every case.
    """
    p1 = subprocess.Popen(
        [sys.executable, "-c", ENTRY, "check", str(demo_root)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    p2 = subprocess.Popen(["head", "-1"], stdin=p1.stdout, stdout=subprocess.DEVNULL)
    p1.stdout.close()  # head is now the only reader
    p2.wait(timeout=120)
    err = p1.stderr.read().decode(errors="replace")
    code = p1.wait(timeout=120)
    assert code in {0, 1, 141}, (code, err)
    assert err == "", err


def test_rich_broken_pipe_hook_exits_with_141(monkeypatch):
    """Recent rich catches BrokenPipeError itself and calls on_broken_pipe (exit 1 by default)."""

    class ClosedPipe:
        def write(self, text):
            raise BrokenPipeError(errno.EPIPE, "broken pipe")

        def flush(self):
            raise BrokenPipeError(errno.EPIPE, "broken pipe")

        def isatty(self):
            return False

    dup2 = []
    monkeypatch.setattr(cli.os, "open", lambda *a: -1)
    monkeypatch.setattr(cli.os, "dup2", lambda *a: dup2.append(a))  # keep pytest's stdout
    c = cli._Console(file=ClosedPipe())
    with pytest.raises((SystemExit, BrokenPipeError)) as e:
        c.print("line")
    if isinstance(e.value, SystemExit):  # rich called the hook
        assert e.value.code == cli.PIPE_CLOSED_EXIT == 141 and c.quiet and dup2
    else:  # an older rich raised it; run() turns it into 141
        assert cli._stdout_pipe_closed(e.value)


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
