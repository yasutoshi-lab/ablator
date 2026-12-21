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
from pathlib import Path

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


def test_a_group_that_only_holds_zombies_is_read_as_ended(monkeypatch):
    """A worker that exited and was not reaped holds no memory (PR #350 review round 2)."""
    monkeypatch.setattr(backend, "_live_members", lambda pgid: 0)
    started = time.monotonic()
    assert backend._group_gone(12345, seconds=5)
    assert time.monotonic() - started < 1


def test_a_live_worker_after_the_wait_stops_the_sequence(monkeypatch):
    """A group with a live member cannot be read as having put the card back (PR #350 review round 2)."""
    monkeypatch.setattr(backend, "_group_gone", lambda pgid, seconds=0: False)
    with pytest.raises(backend.ProcessGroupNotEnded):
        backend.run_child_command([sys.executable, "-c", "pass"], timeout=10)
    with pytest.raises(backend.ProcessGroupNotEnded, match="timed out"):
        backend.run_child_command([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.5)


def test_the_live_members_are_read_from_proc():
    if not Path("/proc").is_dir():
        pytest.skip("the host has no /proc")
    assert backend._live_members(os.getpgrp()) >= 1


def test_a_child_that_does_not_exit_after_the_kill_is_named(monkeypatch):
    """The wait for the direct child is bounded, so a child stuck in the kernel stops the sequence rather than the
    call (PR #350 review round 3)."""
    monkeypatch.setattr(backend, "GROUP_EXIT_WAIT_S", 0.2)
    monkeypatch.setattr(backend, "_kill_group", lambda proc, separate=True: None)
    with pytest.raises(backend.ProcessGroupNotEnded, match="timed out"):
        backend.run_child_command([sys.executable, "-c", "import time; time.sleep(3)"], timeout=0.3)


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="the host has no process groups")
def test_a_sigterm_to_the_parent_ends_the_childs_group(tmp_path):
    """A scheduler that cancels the parent reaches the child's session through the parent (PR #350 review round 3)."""
    pid_file = tmp_path / "pid"
    parent = f"""
import sys
sys.path.insert(0, {str(Path(backend.__file__).resolve().parents[1])!r})
from ablator import backend
backend.run_child_command([sys.executable, "-c", {CHILD!r}, {str(pid_file)!r}], timeout=60)
"""
    proc = subprocess.Popen([sys.executable, "-c", parent])
    end = time.monotonic() + 20
    while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < end:
        time.sleep(0.05)
    grandchild = int(pid_file.read_text())
    proc.terminate()
    proc.wait(timeout=20)
    assert proc.returncode != 0
    assert _wait_gone(grandchild)


def test_an_ignored_sigterm_stays_ignored(monkeypatch):
    """A parent set to survive SIGTERM is not turned into one that exits on it (PR #350 review round 4)."""
    import signal

    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        done = backend.run_child_command([sys.executable, "-c", "pass"], timeout=10)
        assert done.returncode == 0 and signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_from_a_worker_thread_a_timeout_ends_the_childs_session(tmp_path):
    """Off the main thread the child is still the leader of its own session, so its group is ended whole (PR #350
    review rounds 5 and 7)."""
    import threading

    pid_file = tmp_path / "pid"
    outcome: dict = {}

    def run():
        try:
            backend.run_child_command([sys.executable, "-c", CHILD, str(pid_file)], timeout=2)
        except subprocess.TimeoutExpired as exc:
            outcome["timeout"] = exc

    worker = threading.Thread(target=run)
    worker.start()
    worker.join(timeout=60)
    assert "timeout" in outcome and _wait_gone(int(pid_file.read_text()))


def test_from_a_worker_thread_a_worker_the_child_left_is_ended_after_it_exits(tmp_path):
    """The child's session is ended whole, so a worker reparented after the child's exit is still ended, without
    naming it by a pid that could have been reused (PR #350 review rounds 6 and 7)."""
    import threading

    pid_file = tmp_path / "pid"
    lingering = """
import subprocess, sys, time
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
open(sys.argv[1], "w").write(str(grandchild.pid))
time.sleep(0.5)
"""
    outcome: dict = {}

    def run():
        outcome["done"] = backend.run_child_command([sys.executable, "-c", lingering, str(pid_file)], timeout=30)

    worker = threading.Thread(target=run)
    worker.start()
    worker.join(timeout=60)
    assert outcome["done"].returncode == 0 and outcome["done"].group_ended is True
    assert not _alive(int(pid_file.read_text()))


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="the host has no process groups")
@pytest.mark.parametrize("how", ["terminate", "kill"])
def test_a_parent_ended_from_any_thread_ends_the_childs_session(tmp_path, how):
    """The session's leader reads the parent's exit, so a SIGTERM or SIGKILL to a parent that started the child
    from a worker thread still ends the child's workers (PR #350 review round 8)."""
    pid_file = tmp_path / "pid"
    parent = f"""
import sys, threading
sys.path.insert(0, {str(Path(backend.__file__).resolve().parents[1])!r})
from ablator import backend
worker = threading.Thread(target=lambda: backend.run_child_command(
    [sys.executable, "-c", {CHILD!r}, {str(pid_file)!r}], timeout=60))
worker.start()
worker.join()
"""
    proc = subprocess.Popen([sys.executable, "-c", parent])
    end = time.monotonic() + 20
    while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < end:
        time.sleep(0.05)
    grandchild = int(pid_file.read_text())
    getattr(proc, how)()
    proc.wait(timeout=20)
    assert _wait_gone(grandchild, seconds=10)


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="the host has no process groups")
def test_a_host_without_proc_reaps_the_leader_before_probing_the_group(monkeypatch):
    """Without `/proc` a probe reads the unreaped leader as a live member, so the leader is reaped first (PR #350
    review round 9)."""
    monkeypatch.setattr(backend, "_live_members", lambda pgid: None)
    real_is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda self: False if str(self) == "/proc" else real_is_dir(self))
    monkeypatch.setattr(backend, "GROUP_EXIT_WAIT_S", 3.0)
    started = time.monotonic()
    done = backend.run_child_command([sys.executable, "-c", "print('ok')"], timeout=20)
    assert done.returncode == 0 and done.group_ended is True and time.monotonic() - started < 3


def test_the_leader_reads_the_parent_before_it_leaves():
    """A parent that died as the command exited is still read, so what the command left is ended (PR #350 review
    round 9)."""
    body = backend.SESSION_LEADER
    assert body.index("os.getppid() != parent") < body.index("sys.exit(")


@pytest.mark.skipif(not Path("/proc").is_dir() or not hasattr(os, "pidfd_open"),
                    reason="the leader reads its group from /proc and signals through a pidfd")
def test_the_leader_ends_what_the_command_left_before_it_leaves(tmp_path):
    """A worker the command left is ended by the leader itself, so a parent that dies before it signals the group
    does not leave it running (PR #350 review round 10)."""
    pid_file = tmp_path / "pid"
    proc = subprocess.Popen([sys.executable, "-c", backend.SESSION_LEADER, str(os.getpid()),
                             sys.executable, "-c", LEAVES, str(pid_file)], start_new_session=True)
    assert proc.wait(timeout=30) == 0
    assert _wait_gone(int(pid_file.read_text()))


def test_a_command_that_exits_just_before_its_time_is_not_read_as_timed_out():
    """The leader reads the command's exit as it happens, so it adds no polling delay to the time (PR #350 review
    round 10)."""
    done = backend.run_child_command([sys.executable, "-c", "import time; time.sleep(0.9)"], timeout=1.5)
    assert done.returncode == 0


def test_a_child_without_its_own_session_is_ended_alone(monkeypatch):
    """A host without `waitid` starts no session, so the child itself is killed on its time (PR #350 review round
    10)."""
    monkeypatch.delattr(backend.os, "waitid", raising=False)
    with pytest.raises(subprocess.TimeoutExpired):
        backend.run_child_command([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5)


def test_the_leader_signals_through_a_pidfd_opened_before_the_group_is_read():
    """A pid reused between the read and the signal is not reached, because the signal goes through the fd that
    held the process the group was read for (PR #350 review round 11)."""
    body = backend.SESSION_LEADER
    assert "os.kill(" not in body
    assert body.index("os.pidfd_open(") < body.index("/stat") < body.index("pidfd_send_signal(fd")
