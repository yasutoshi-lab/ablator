"""A trial that times out ends its whole process group, grandchildren included (issue #283).

`subprocess.run(timeout=)` kills the direct child only, and a vLLM engine's core and workers are that child's own
children. The child here is a Python process that starts a sleeping grandchild and then sleeps itself, so the test
runs no engine and weighs no card.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from ablator import backend

CHILD = """
import subprocess, sys, time
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(sys.argv[1], "w").write(str(grandchild.pid))
time.sleep(60)
"""

LEAVES = """
import subprocess, sys
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
open(sys.argv[1], "w").write(str(grandchild.pid))
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A process that was killed but not yet reaped by init still answers; read its state where the host names it.
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as handle:
            return handle.read().split()[2] != "Z"
    except OSError:
        return False


def _wait_gone(pid: int, seconds: float = 5.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="the host has no process groups")
def test_a_timeout_ends_the_grandchild_too(tmp_path):
    pid_file = tmp_path / "pid"
    with pytest.raises(subprocess.TimeoutExpired):
        backend.run_child_command([sys.executable, "-c", CHILD, str(pid_file)], timeout=2)
    assert _wait_gone(int(pid_file.read_text()))


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="the host has no process groups")
def test_a_worker_the_child_left_behind_is_ended_after_it_exits(tmp_path):
    pid_file = tmp_path / "pid"
    done = backend.run_child_command([sys.executable, "-c", LEAVES, str(pid_file)], timeout=30)
    assert done.returncode == 0
    assert _wait_gone(int(pid_file.read_text()))


def test_the_trial_runner_reads_a_timeout_as_a_failed_trial(monkeypatch):
    def times_out(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

    monkeypatch.setattr(backend, "run_child_command", times_out)
    monkeypatch.setattr(backend, "card_free", lambda idx: 0)
    record = backend.run_trial_child("m", {}, ["p"], 8, timeout=3)
    assert record["status"] == "failed" and "timed out after 3 s" in record["reason"]


INHERITS = """
import subprocess, sys
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(sys.argv[1], "w").write(str(grandchild.pid))
print("record", flush=True)
"""


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="the host has no process groups")
def test_a_worker_holding_the_pipes_does_not_hold_the_call(tmp_path):
    """The call is decided on the child's exit, not on its pipes closing, and the group is gone when it returns
    (PR #350 review round 1)."""
    pid_file = tmp_path / "pid"
    started = time.monotonic()
    done = backend.run_child_command([sys.executable, "-c", INHERITS, str(pid_file)], timeout=30)
    assert time.monotonic() - started < 20
    assert done.returncode == 0 and "record" in done.stdout and done.group_ended is True
    assert not _alive(int(pid_file.read_text()))
