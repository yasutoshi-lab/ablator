"""issue #197: run.sh runs the phase command as an array, not by `eval` of the printed line, and times it on a
monotonic clock with subsecond precision.

A stand-in `uv` on the PATH records the arguments it was called with, so nothing is installed or loaded and no card
is weighed."""
from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_SH = PROJECT_ROOT / "run.sh"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

FAKE_UV = r"""#!/bin/bash
if [ "$1" = run ] && [ "$3" = ablator ]; then
  shift 3
  printf '%s\0' "$@" >> "$UV_LOG"
  exit 0
fi
if [ "$1" = pip ]; then echo "--torch-backend"; exit 0; fi
if [ "$1" = python ] && [ "$2" = find ]; then command -v python3; exit 0; fi
if [ "$1" = run ]; then exit 1; fi
echo "uv 0.0.0-test"
"""


def _run(tmp_path, *args):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(FAKE_UV, encoding="utf-8")
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "uv.log"
    run_dir = tmp_path / "r"
    run_dir.mkdir()
    (run_dir / "manifest.yaml").write_text(
        "".join(f"{n}:\n  recorded: yes\n" for n in ("provenance", "contrast_set", "edit", "eval")), encoding="utf-8")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "UV_LOG": str(log)}
    proc = subprocess.run(["bash", str(RUN_SH), MODEL, "--only", "report", "--run-dir", str(run_dir), *args],
                          cwd=str(PROJECT_ROOT), capture_output=True, text=True, env=env, check=False)
    words = log.read_text(encoding="utf-8").split("\0")[:-1] if log.exists() else []
    return proc, words


def test_a_phase_argument_reaches_the_command_as_written_and_is_not_evaluated(tmp_path):
    marker = tmp_path / "evaluated"
    proc, words = _run(tmp_path, "--report-args", f"--title 'a  b' $(touch {marker}) *")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert words[:1] == ["report"]
    assert "a  b" in words and f"$(touch {marker})" in words and "*" in words
    assert not marker.exists()


def test_the_summary_names_the_duration_below_a_second(tmp_path):
    proc, _ = _run(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert re.search(r"report: ok \(\d+\.\d{3}s\)", proc.stdout), proc.stdout
