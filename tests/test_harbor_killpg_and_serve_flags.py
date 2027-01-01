"""Regression tests for Harbor process-group SIGKILL and serve.py last-wins flag parsing (#1283)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ablator.evaluate.capability import run_letting_harbor_stop
from ablator.serve import _flag_float, _flag_int, _replace_flag_value


def test_flag_int_and_float_use_last_wins_semantics():
    """#1283: duplicate --max-num-seqs must use last value (matching vLLM/argparse) to prevent guard bypass."""
    args = ["--max-num-seqs", "4", "--max-num-seqs", "64"]
    assert _flag_int(args, "--max-num-seqs") == 64

    args_eq = ["--max-num-seqs=4", "--max-num-seqs=32"]
    assert _flag_int(args_eq, "--max-num-seqs") == 32

    args_mixed = ["--max-num-seqs=4", "--max-num-seqs", "16"]
    assert _flag_int(args_mixed, "--max-num-seqs") == 16

    clamped = _replace_flag_value(args, "--max-num-seqs", "8")
    assert clamped == ["--max-num-seqs", "8"]
    assert _flag_int(clamped, "--max-num-seqs") == 8

    # #1502: mixed hyphen/underscore and attached `=` duplicates also use last-wins and collapse to one canonical flag
    for dup_args in (
        ["--max_num_seqs", "256"],
        ["--max_num_seqs=256"],
        ["--max-num-seqs", "16", "--max_num_seqs", "256"],
        ["--max-num-seqs", "16", "--max-num-seqs=256"],
        ["--max_num_seqs=16", "--max-num-seqs=256"],
    ):
        assert _flag_int(dup_args, "--max-num-seqs") == 256
        collapsed = _replace_flag_value(dup_args, "--max-num-seqs", "8")
        assert collapsed == ["--max-num-seqs", "8"]
        assert _flag_int(collapsed, "--max-num-seqs") == 8

    f_args = ["--gpu-memory-utilization", "0.5", "--gpu-memory-utilization=0.9"]
    assert _flag_float(f_args, "--gpu-memory-utilization") == pytest.approx(0.9)


def test_run_letting_harbor_stop_kills_entire_process_group_on_timeout(tmp_path: Path, monkeypatch):
    """#1283: when harbor ignores SIGTERM and grace expires, SIGKILL must terminate child workers too."""
    child_pid_file = tmp_path / "child.pid"
    # Parent ignores SIGTERM and spawns a grandchild sleep process in the same process group.
    script = (
        "import signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )

    real_popen = subprocess.Popen
    captured: dict[str, subprocess.Popen] = {}

    class _InterruptingPopen(real_popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["proc"] = self
            self._first_communicate = True

        def communicate(self, input=None, timeout=None):
            if self._first_communicate:
                self._first_communicate = False
                # Wait until grandchild PID file is written before simulating Ctrl-C
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if child_pid_file.is_file() and child_pid_file.read_text().strip():
                        break
                    time.sleep(0.05)
                raise KeyboardInterrupt
            return super().communicate(input=input, timeout=timeout)

    monkeypatch.setattr(subprocess, "Popen", _InterruptingPopen)

    with pytest.raises(KeyboardInterrupt):
        run_letting_harbor_stop([sys.executable, "-c", script], grace=0.1)

    child_pid = int(child_pid_file.read_text().strip())
    # Give kernel a brief moment to reap the killed grandchild
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)

    if alive:
        try:
            os.kill(child_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert not alive, f"grandchild process {child_pid} survived run_letting_harbor_stop timeout kill"
