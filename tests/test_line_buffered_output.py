"""Line-buffered stdout/stderr when piped or redirected (issue #1355)."""

from __future__ import annotations

import os
import select
import subprocess
import sys

from ablator import cli


def test_cli_flushes_stdout_line_by_line_over_a_pipe():
    # Without line buffering, a short line printed to a pipe stays in Python's 8 KiB block buffer until exit.
    code = (
        "import time\n"
        "from ablator import cli\n"
        "def _cmd(args):\n"
        "    print('progress-line-ready')\n"
        "    time.sleep(300)\n"
        "    return 0\n"
        "cli.cmd_report = _cmd\n"
        "cli.main(['report', '--from-run', 'r'])\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None
        # The child imports the CLI before it prints, which took past ten seconds on a loaded four-core CI runner,
        # so the wait is long enough for a slow import; the line still arrives while the child sleeps, and the test
        # ends as soon as it does (issue #1426).
        ready, _, _ = select.select([proc.stdout], [], [], 120.0)
        assert ready, (
            "stdout line was not flushed before process exit"
            if proc.poll() is not None else "the child printed nothing within 120 s"
        )
        line = proc.stdout.readline().strip()
        assert line == "progress-line-ready"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_enable_line_buffered_stdio_respects_pythonunbuffered_zero(monkeypatch):
    calls = []

    class _FakeStream:
        def reconfigure(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(sys, "stdout", _FakeStream())
    monkeypatch.setattr(sys, "stderr", _FakeStream())
    monkeypatch.setenv("PYTHONUNBUFFERED", "0")
    cli._enable_line_buffered_stdio()
    assert calls == []

    monkeypatch.delenv("PYTHONUNBUFFERED")
    cli._enable_line_buffered_stdio()
    assert calls == [{"line_buffering": True}, {"line_buffering": True}]


def test_run_sh_exports_pythonunbuffered_by_default_and_respects_override(tmp_path):
    from tests.test_run_sh import MODEL, run_sh

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    fake = bin_dir / "uv"
    fake.write_text(
        '#!/bin/sh\ncase "$*" in\n'
        '  *"pip install --help"*) echo "--torch-backend" ;;\n'
        '  *"python find"*) command -v python3 ;;\n'
        '  *"python -c"*) exit 0 ;;\n'
        '  *"ablator provenance"*)\n'
        f'    echo "unbuf=${{PYTHONUNBUFFERED:-}}" >> {log} ;;\n'
        'esac\nexit 0\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    base_env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}
    base_env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"

    p1 = run_sh(MODEL, "--only", "provenance", "--run-dir", str(tmp_path / "r1"), env=base_env)
    assert p1.returncode == 0, p1.stdout + p1.stderr
    p2 = run_sh(MODEL, "--only", "provenance", "--run-dir", str(tmp_path / "r2"),
                env={**base_env, "PYTHONUNBUFFERED": "0"})
    assert p2.returncode == 0, p2.stdout + p2.stderr
    assert log.read_text(encoding="utf-8").splitlines() == ["unbuf=1", "unbuf=0"]
