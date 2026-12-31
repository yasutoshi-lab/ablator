"""Detached Jupyter-kernel runner, Drive backup, and attach/pull/stop lifecycle tests for Colab."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

import pytest

from ablator import colab
from tests.test_colab import PROJECT_ROOT, RUN_COLAB_SH, _FakeRunner


def test_compute_effective_max_wall_seconds():
    assert colab.compute_effective_max_wall_seconds(
        max_wall_hours=None, cu_budget=None, rate_cu_per_hour=None, detach=True
    ) == pytest.approx(20.0 * 3600.0)

    assert colab.compute_effective_max_wall_seconds(
        max_wall_hours=None, cu_budget=None, rate_cu_per_hour=10.0, detach=False
    ) is None

    # 100 CU / 10 CU/hr * 0.95 = 34200s; minus 200s reserve = 34000s.
    assert colab.compute_effective_max_wall_seconds(
        max_wall_hours=None, cu_budget=100.0, rate_cu_per_hour=10.0, detach=True,
        strict_budget=True, reserve_seconds=200.0,
    ) == pytest.approx(34000.0)

    for bad_rate in (None, 0.0):
        with pytest.raises(RuntimeError, match="Cannot enforce --cu-budget"):
            colab.compute_effective_max_wall_seconds(
                max_wall_hours=None, cu_budget=100.0, rate_cu_per_hour=bad_rate,
                detach=True, strict_budget=True,
            )

    assert colab.compute_effective_max_wall_seconds(
        max_wall_hours=4.0, cu_budget=1000.0, rate_cu_per_hour=10.0, detach=True
    ) == pytest.approx(4.0 * 3600.0)

    with pytest.raises(ValueError, match="max-wall-hours"):
        colab.compute_effective_max_wall_seconds(
            max_wall_hours=0.0, cu_budget=None, rate_cu_per_hour=None, detach=True
        )


def test_validate_drive_backup_dir():
    assert colab.validate_drive_backup_dir("/content/drive/MyDrive/ablator-runs") == "/content/drive/MyDrive/ablator-runs"
    for bad in (
        "",
        "MyDrive/runs",
        "/content/drive",
        "/content/drive2/runs",
        "/content/local/runs",
        "/content/drive/MyDrive/../escape",
    ):
        with pytest.raises(ValueError, match="drive-backup-dir"):
            colab.validate_drive_backup_dir(bad)


def _install_fake_colab_pkgs(
    pkg_root: Path,
    unassign_marker: Path,
    *,
    flush_marker: Path | None = None,
    unassign_mode: str = "ok",
) -> None:
    rt_dir = pkg_root / "google" / "colab"
    rt_dir.mkdir(parents=True, exist_ok=True)
    (pkg_root / "google" / "__init__.py").write_text("", encoding="utf-8")
    (rt_dir / "__init__.py").write_text("", encoding="utf-8")
    if unassign_mode == "raise":
        rt_code = "def unassign():\n    raise RuntimeError('simulated unassign error')\n"
    elif unassign_mode == "hang":
        rt_code = "import time\ndef unassign():\n    time.sleep(30)\n"
    else:
        rt_code = (
            f"from pathlib import Path\n"
            f"def unassign():\n"
            f"    Path({str(unassign_marker)!r}).write_text('unassigned\\n', encoding='utf-8')\n"
        )
    (rt_dir / "runtime.py").write_text(rt_code, encoding="utf-8")
    if flush_marker is not None:
        (rt_dir / "drive.py").write_text(
            f"from pathlib import Path\n"
            f"def flush_and_unmount():\n"
            f"    Path({str(flush_marker)!r}).write_text('flushed\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )


def test_remote_kernel_runner_executes_backs_up_scrubs_env_and_self_unassigns(tmp_path):
    import os
    import sys

    fake_pkg = tmp_path / "fake_site"
    unassign_marker = tmp_path / "unassigned.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    remote_run_dir = tmp_path / "remote_run"
    drive_backup = tmp_path / "drive_backup"
    env_file = tmp_path / ".env"
    env_file.write_text("export HF_TOKEN=hf_secret_123\n", encoding="utf-8")
    driver = tmp_path / "driver.sh"
    driver.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"mkdir -p {str(remote_run_dir / 'artifacts')!r} {str(remote_run_dir / 'reports')!r}\n"
        f"echo 'run: ok' > {str(remote_run_dir / 'manifest.yaml')!r}\n"
        f"echo 'report' > {str(remote_run_dir / 'reports' / 'REPORT.md')!r}\n"
        f"echo 'huge-weights' > {str(remote_run_dir / 'artifacts' / 'model.safetensors')!r}\n"
        "echo 'driver completed cleanly'\n",
        encoding="utf-8",
    )
    driver.chmod(0o700)

    log_file = tmp_path / "job.log"
    rc_file = tmp_path / "job.rc"
    pid_file = tmp_path / "job.pid"
    status_file = tmp_path / "job_status.json"

    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-kernel-ok",
        driver_script_path=str(driver),
        log_file=str(log_file),
        rc_file=str(rc_file),
        pid_file=str(pid_file),
        env_file=str(env_file),
        status_file=str(status_file),
        pull_in_progress_file=str(tmp_path / "pull_in_progress"),
        pull_done_file=str(tmp_path / "pull_done"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        max_wall_seconds=60.0,
        drive_backup_dir=str(drive_backup),
    )
    runner_py = tmp_path / "runner.py"
    runner_py.write_text(script, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, str(runner_py)], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr
    assert colab.KERNEL_LAUNCH_MARKER in proc.stdout
    assert not env_file.exists()
    assert rc_file.read_text(encoding="utf-8").strip() == "0"
    assert unassign_marker.is_file()

    st = json.loads(status_file.read_text(encoding="utf-8"))
    assert st["state"] == "finished"
    assert st["exit_code"] == 0
    assert st["reason"] == "completed"
    assert isinstance(st["runner_pid"], int)
    assert st["updated_at"]
    assert st["drive_backup_ok"] is True

    backed_up = drive_backup / "sess-kernel-ok"
    assert (backed_up / "manifest.yaml").is_file()
    assert (backed_up / "reports" / "REPORT.md").is_file()
    assert (backed_up / "job.log").is_file()
    assert (backed_up / "job_status.json").is_file()
    backed_status = json.loads((backed_up / "job_status.json").read_text(encoding="utf-8"))
    assert backed_status["state"] == "finished"
    assert backed_status["drive_backup_ok"] is True
    assert not (backed_up / "artifacts" / "model.safetensors").exists()


def test_remote_kernel_runner_survives_enospc_in_finally_and_still_unassigns(tmp_path):
    import os
    import sys

    fake_pkg = tmp_path / "fake_site"
    unassign_marker = tmp_path / "unassigned.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    env_file = tmp_path / ".env"
    env_file.write_text("export HF_TOKEN=hf_enospc_secret\n", encoding="utf-8")
    driver = tmp_path / "driver_ok.sh"
    driver.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver.chmod(0o700)

    # Point status_file into a read-only directory AFTER starting (or make status_file a directory)
    # so _write_json_atomic raises OSError inside finally; env_file cleanup and unassign() MUST still run!
    status_dir = tmp_path / "ro_status_dir"
    status_dir.mkdir()
    status_file = status_dir / "status.json"
    driver_make_ro = tmp_path / "driver_ro.sh"
    driver_make_ro.write_text(
        f"#!/usr/bin/env bash\nchmod 500 {str(status_dir)!r}\necho done\n",
        encoding="utf-8",
    )
    driver_make_ro.chmod(0o700)

    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(tmp_path / "run"),
        session_name="sess-enospc",
        driver_script_path=str(driver_make_ro),
        log_file=str(tmp_path / "job.log"),
        rc_file=str(tmp_path / "job.rc"),
        pid_file=str(tmp_path / "job.pid"),
        env_file=str(env_file),
        status_file=str(status_file),
        pull_in_progress_file=str(tmp_path / "pull_in_progress"),
        pull_done_file=str(tmp_path / "pull_done"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
    )
    runner_py = tmp_path / "runner_enospc.py"
    runner_py.write_text(script, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    try:
        proc = subprocess.run([sys.executable, str(runner_py)], capture_output=True, text=True, env=env, check=False)
        assert proc.returncode == 0, proc.stderr
        assert not env_file.exists(), "HF_TOKEN env file must still be removed despite status write OSError"
        assert (tmp_path / "job.rc").read_text(encoding="utf-8").strip() == "0"
        assert unassign_marker.is_file(), "runtime.unassign() MUST still run despite status write OSError"
    finally:
        status_dir.chmod(0o700)


def test_remote_kernel_runner_enforces_max_wall_seconds_and_still_unassigns(tmp_path):
    import os
    import sys

    fake_pkg = tmp_path / "fake_site"
    unassign_marker = tmp_path / "unassigned.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    env_file = tmp_path / ".env"
    env_file.write_text("export HF_TOKEN=hf_secret_timeout\n", encoding="utf-8")
    driver = tmp_path / "driver_slow.sh"
    driver.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    driver.chmod(0o700)

    log_file = tmp_path / "job.log"
    rc_file = tmp_path / "job.rc"
    pid_file = tmp_path / "job.pid"
    status_file = tmp_path / "job_status.json"

    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(tmp_path / "run"),
        session_name="sess-timeout",
        driver_script_path=str(driver),
        log_file=str(log_file),
        rc_file=str(rc_file),
        pid_file=str(pid_file),
        env_file=str(env_file),
        status_file=str(status_file),
        pull_in_progress_file=str(tmp_path / "pull_in_progress"),
        pull_done_file=str(tmp_path / "pull_done"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        max_wall_seconds=0.3,
    )
    runner_py = tmp_path / "runner_timeout.py"
    runner_py.write_text(script, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, str(runner_py)], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr
    assert not env_file.exists()
    assert rc_file.read_text(encoding="utf-8").strip() == "124"
    st = json.loads(status_file.read_text(encoding="utf-8"))
    assert st["reason"] == "max_wall_seconds_exceeded"
    assert st["exit_code"] == 124
    assert unassign_marker.is_file()


def test_remote_kernel_runner_pull_in_progress_extends_grace_and_pull_done_exits_early(tmp_path):
    import os
    import sys
    import time

    fake_pkg = tmp_path / "fake_site"
    unassign_marker = tmp_path / "unassigned.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    driver = tmp_path / "driver_fast.sh"
    driver.write_text("#!/usr/bin/env bash\necho fast\n", encoding="utf-8")
    driver.chmod(0o700)

    pull_in_progress = tmp_path / "pull_in_progress"
    pull_done = tmp_path / "pull_done"
    rc_file = tmp_path / "job.rc"
    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(tmp_path / "run"),
        session_name="sess-grace",
        driver_script_path=str(driver),
        log_file=str(tmp_path / "job.log"),
        rc_file=str(rc_file),
        pid_file=str(tmp_path / "job.pid"),
        env_file=str(tmp_path / ".env"),
        status_file=str(tmp_path / "status.json"),
        pull_in_progress_file=str(pull_in_progress),
        pull_done_file=str(pull_done),
        self_unassign=True,
        self_unassign_grace_seconds=1,
        pull_in_progress_max_seconds=30,
    )
    runner_py = tmp_path / "runner_grace.py"
    runner_py.write_text(script, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.Popen([sys.executable, str(runner_py)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        deadline = time.monotonic() + 10.0
        while not rc_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert rc_file.is_file()
        pull_in_progress.write_text("1", encoding="utf-8")
        time.sleep(1.5)
        assert proc.poll() is None
        assert not unassign_marker.is_file()
        pull_done.write_text("1", encoding="utf-8")
        proc.wait(timeout=10.0)
        assert proc.returncode == 0
        assert unassign_marker.is_file()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.parametrize("mode", ["raise", "hang"])
def test_remote_kernel_runner_unassign_failure_or_hang_records_unconfirmed_and_exits(tmp_path, mode: str):
    import os
    import sys

    fake_pkg = tmp_path / "fake_site"
    unassign_marker = tmp_path / "unassigned.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker, unassign_mode=mode)

    driver = tmp_path / "driver_ok.sh"
    driver.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver.chmod(0o700)
    status_file = tmp_path / "status.json"
    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(tmp_path / "run"),
        session_name=f"sess-u-{mode}",
        driver_script_path=str(driver),
        log_file=str(tmp_path / "job.log"),
        rc_file=str(tmp_path / "job.rc"),
        pid_file=str(tmp_path / "job.pid"),
        env_file=str(tmp_path / ".env"),
        status_file=str(status_file),
        pull_in_progress_file=str(tmp_path / "pull_in_progress"),
        pull_done_file=str(tmp_path / "pull_done"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        unassign_timeout_seconds=1.0,
    )
    runner_py = tmp_path / f"runner_{mode}.py"
    runner_py.write_text(script, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, str(runner_py)], capture_output=True, text=True, env=env, timeout=10, check=False)
    assert proc.returncode == 0, proc.stderr
    st = json.loads(status_file.read_text(encoding="utf-8"))
    assert st["self_unassign_unconfirmed"] is True
    assert st["self_unassign_error"]


def test_monitor_remote_job_waits_for_kernel_finalization_drive_backup(tmp_path):
    from datetime import datetime, timezone

    class _FinalizingRunner:
        def __init__(self):
            self.recheck_calls = 0

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            # Driver exited (alive=0) and RC is not published yet while Drive backup runs.
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            self.recheck_calls += 1
            if self.recheck_calls <= 7:
                # More than 5 polls of finalizing state — must keep waiting instead of failing at 5!
                st = {
                    "execution_mode": "kernel",
                    "state": "finalizing",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                return subprocess.CompletedProcess(
                    args=[], returncode=0, stdout=f"__ST__:{json.dumps(st)}\n", stderr=""
                )
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="__RC__:0\n", stderr="")

    fin = _FinalizingRunner()
    rc, exceeded = colab.monitor_remote_job(
        fin, "sess-fin", local_log_path=tmp_path / "fin.log", poll_seconds=0.0, stream_to_stdout=False
    )
    assert (rc, exceeded) == (0, False)
    assert fin.recheck_calls == 8


def test_colab_cli_runner_launch_kernel_runner_parses_handshake_and_sets_timeout():
    seen: list[tuple[list[str], dict]] = []

    def fake_subproc(cmd, **kwargs):
        seen.append((list(cmd), dict(kwargs)))
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout=f"{colab.KERNEL_LAUNCH_MARKER} pid=7777\n",
            stderr="TimeoutError: Timeout waiting for output\n",
        )

    runner = colab.ColabCliRunner(run_subprocess=fake_subproc)
    pid = runner.launch_kernel_runner("sess-k", handshake_timeout=5.0)
    assert pid == 7777
    assert seen[0][0][:5] == ["colab", "exec", "-s", "sess-k", "--timeout"]
    assert seen[0][1]["timeout"] >= 50.0

    def fake_fail(cmd, **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="SyntaxError")

    runner_bad = colab.ColabCliRunner(run_subprocess=fake_fail)
    with pytest.raises(RuntimeError, match=colab.KERNEL_LAUNCH_MARKER):
        runner_bad.launch_kernel_runner("sess-k")


class _DetachFakeRunner(_FakeRunner):
    def __init__(
        self,
        *,
        fail_kernel_launch: bool = False,
        fail_pull: bool = False,
        interrupt_during_pull: bool = False,
        drive_mounted: bool = False,
        probe_state: dict | None = None,
        remote_status_json: dict | None = None,
        interrupt_on_poll: bool = False,
        extra_sessions: list[colab.ColabSessionInfo] | None = None,
        active_before_alloc: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.fail_kernel_launch = fail_kernel_launch
        self.fail_pull = fail_pull
        self.interrupt_during_pull = interrupt_during_pull
        self.drive_mounted = drive_mounted
        self.extra_sessions = extra_sessions or []
        self.active_before_alloc = active_before_alloc
        self.remote_status_json = remote_status_json or {
            "state": "finished",
            "exit_code": 0,
            "remote_run_dir": "/content/ablator/runs/discovered/r9",
        }
        self.probe_state = probe_state or {
            "alive": True,
            "pid": 4321,
            "runner_alive": True,
            "runner_pid": 4300,
            "heartbeat_age_seconds": 3.0,
            "exit_code": None,
            "status": {"state": "running", "execution_mode": "kernel"},
            "log_bytes": 128,
            "log_tail": "extracting...",
        }
        self.interrupt_on_poll = interrupt_on_poll
        self.written_driver: str | None = None
        self.written_kernel_runner: str | None = None
        self.drivemount_calls: list[tuple[str, str]] = []
        self.seen_poll_offsets: list[int] = []

    def sessions(self) -> list[colab.ColabSessionInfo]:
        self.calls.append(("sessions",))
        out = list(self.preexisting_sessions)
        if self.session_info and (self.active_before_alloc or self._session_created):
            out.append(self.session_info)
        return [*out, *self.extra_sessions]

    def drivemount(self, session_name: str, mount_path: str = "/content/drive") -> None:
        self.drivemount_calls.append((session_name, mount_path))
        self.calls.append(("drivemount", session_name, mount_path))

    def launch_kernel_runner(
        self,
        session_name: str,
        *,
        runner_path: str = colab.REMOTE_KERNEL_RUNNER,
        handshake_timeout: float = colab.DEFAULT_KERNEL_HANDSHAKE_TIMEOUT,
    ) -> int:
        self.calls.append(("launch_kernel_runner", session_name, runner_path))
        if self.fail_kernel_launch:
            raise RuntimeError("kernel failed to start")
        return 4321

    def pull_run_dir(self, remote_run_dir: str, local_run_dir: Path, session_name: str, *, pull_artifacts: bool = False):
        self.calls.append(("pull_run_dir", remote_run_dir, str(local_run_dir), pull_artifacts))
        if self.interrupt_during_pull:
            raise KeyboardInterrupt("interrupted mid-pull")
        if self.fail_pull:
            raise RuntimeError("simulated rsync pull failure")

    def ssh_run(self, session_name: str, remote_cmd: str, *, stdin_text=None, force=False, timeout=None):
        self.calls.append(("ssh_run", session_name, remote_cmd))
        if colab.REMOTE_ENV_FILE in remote_cmd and stdin_text is not None:
            self.written_env = stdin_text
        if colab.REMOTE_DRIVER_SCRIPT in remote_cmd and stdin_text is not None:
            self.written_driver = stdin_text
        if colab.REMOTE_KERNEL_RUNNER in remote_cmd and stdin_text is not None:
            self.written_kernel_runner = stdin_text
        if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout='__ABLATOR_REAP_CLEAN__ {"reaped": [], "other_new": []}\n', stderr=""
            )
        if "__ABLATOR_NO_ARTIFACTS__" in remote_cmd:
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="__ABLATOR_HAS_ARTIFACTS__\n", stderr="")
        if "test -d /content/drive/MyDrive" in remote_cmd:
            return subprocess.CompletedProcess(args=[], returncode=0 if self.drive_mounted else 1, stdout="", stderr="")
        if "heartbeat_age_seconds" in (stdin_text or "") or "log_tail" in (stdin_text or ""):
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=json.dumps(self.probe_state) + "\n", stderr=""
            )
        if colab.REMOTE_STATUS_FILE in remote_cmd:
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=json.dumps(self.remote_status_json) + "\n", stderr=""
            )
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    def ssh_run_bytes(self, session_name: str, remote_cmd: str, *, force=False, timeout=None):
        if self.interrupt_on_poll:
            raise KeyboardInterrupt("user pressed Ctrl-C")
        if remote_cmd.startswith("OFF="):
            off = int(remote_cmd.split(";", 1)[0].split("=", 1)[1])
            self.seen_poll_offsets.append(off)
            chunk = b"new-bytes\n"
            total = off + len(chunk)
            payload = f"__ABLATOR_META__:{total}:0:{self.remote_rc}\n".encode() + chunk
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=payload, stderr=b"")
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"full-remote-log\n", stderr=b"")


def _good_a100_session_and_hw(sess_name: str):
    return (
        colab.ColabSessionInfo(
            name=sess_name, endpoint="ep-a100", hardware="A100", shape="High-RAM", variant="GPU"
        ),
        colab.RemoteHardwareInfo(
            gpu_name="NVIDIA A100-SXM4-80GB",
            vram_mib=81920,
            driver_version="580.82.07",
            ram_bytes=167 * 1024**3,
            disk_avail_gib=235.0,
            python_version="3.13.18",
            uv_path="/usr/local/bin/uv",
        ),
    )


def test_detach_validation_rejects_non_detach_flags_and_ephemeral_unattended_outputs(tmp_path, monkeypatch):
    for kw in (
        {"max_wall_hours": 10.0},
        {"self_unassign": False},
        {"self_unassign_grace_seconds": 10},
        {"drive_backup_dir": "/content/drive/MyDrive/runs"},
        {"kernel_handshake_timeout": 8.0},
    ):
        with pytest.raises(ValueError, match="can only be used with --detach"):
            colab.run_colab_pipeline(model="org/m", detach=False, dry_run=True, repo_root=tmp_path, **kw)

    # --detach + --no-publish + self_unassign MUST be rejected even WITH --drive-backup-dir
    # because Drive backup excludes large model weights!
    with pytest.raises(ValueError, match="destroy exported model weights"):
        colab.run_colab_pipeline(
            model="org/m",
            detach=True,
            no_publish=True,
            drive_backup_dir="/content/drive/MyDrive/runs",
            dry_run=True,
            repo_root=tmp_path,
        )

    # --detach with [7] publish MUST require explicit --hf-token-all-phases opt-in so token isolation
    # is never silently weakened compared to foreground two-phase late token delivery.
    with pytest.raises(ValueError, match="hf-token-all-phases"):
        colab.run_colab_pipeline(
            model="org/m",
            detach=True,
            dry_run=True,
            repo_root=tmp_path,
        )

    # --max-wall-hours > 23.0 must be rejected to keep headroom inside Colab's 24h cap.
    with pytest.raises(ValueError, match="max-wall-hours"):
        colab.run_colab_pipeline(
            model="org/m",
            detach=True,
            hf_token_all_phases=True,
            max_wall_hours=23.5,
            dry_run=True,
            repo_root=tmp_path,
        )

    # --detach live run without HF_TOKEN MUST be rejected before allocating even with --drive-backup-dir.
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(colab, "read_local_hf_token", lambda: None)
    fake = _DetachFakeRunner()
    with pytest.raises(RuntimeError, match="requires HF_TOKEN"):
        colab.run_colab_pipeline(
            model="org/m",
            detach=True,
            hf_token_all_phases=True,
            drive_backup_dir="/content/drive/MyDrive/runs",
            repo_root=tmp_path,
            runner=fake,
        )
    assert not any(c[0] == "new_session" for c in fake.calls)


def test_detach_mode_launches_kernel_keeps_session_hides_token_and_mounts_drive(tmp_path, monkeypatch, capsys):
    secret = "hf_detach_secret_98765"
    monkeypatch.setenv("HF_TOKEN", secret)
    sess_info, hw = _good_a100_session_and_hw("sess-det")
    fake = _DetachFakeRunner(session_info=sess_info, hw=hw, drive_mounted=False, active_before_alloc=False)

    rc = colab.run_colab_pipeline(
        model="meta-models/Muse-Glimmer-1.5-30B",
        gpu=None,
        run_dir="runs/test/detach-ok",
        session_name="sess-det",
        detach=True,
        hf_token_all_phases=True,
        cu_budget=200.0,
        drive_backup_dir="/content/drive/MyDrive/ablator-runs",
        repo_root=tmp_path,
        runner=fake,
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err
    assert fake.written_env is not None and secret in fake.written_env
    assert fake.written_kernel_runner is not None and secret not in fake.written_kernel_runner
    assert fake.written_driver is not None and 'mv -f "${RC_FILE}.tmp"' not in fake.written_driver
    assert fake.drivemount_calls == [("sess-det", "/content/drive")]
    assert ("launch_kernel_runner", "sess-det", colab.REMOTE_KERNEL_RUNNER) in fake.calls
    assert not any(c[0] == "stop_session" for c in fake.calls)

    rec = json.loads((tmp_path / "runs/test/detach-ok/colab_session.json").read_text(encoding="utf-8"))
    assert secret not in json.dumps(rec)
    assert rec["detached"] is True
    assert rec["execution_mode"] == "kernel"
    assert rec["remote_pid"] == 4321
    assert rec["self_unassign"] is True
    assert rec["session_stopped"] is False
    # Budget 200 CU / 10 CU/hr * 0.95 = 68400s minus reserve (~1920s including pull_in_progress_max) -> ~66480s.
    assert 65000.0 < rec["max_wall_seconds"] < 67000.0


def test_detach_mode_stops_session_if_kernel_launch_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    sess_info, hw = _good_a100_session_and_hw("sess-det-fail")
    fake = _DetachFakeRunner(session_info=sess_info, hw=hw, fail_kernel_launch=True, active_before_alloc=False)

    rc = colab.run_colab_pipeline(
        model="meta-models/Muse-Glimmer-1.5-30B",
        run_dir="runs/test/detach-fail",
        session_name="sess-det-fail",
        detach=True,
        hf_token_all_phases=True,
        repo_root=tmp_path,
        runner=fake,
    )
    assert rc == 1
    assert ("stop_session", "sess-det-fail") in fake.calls


def test_status_attach_pull_and_stop_lifecycle(tmp_path, capsys):
    sess_info, hw = _good_a100_session_and_hw("sess-life")
    other_sess = colab.ColabSessionInfo(
        name="my-personal-notebook", endpoint="ep-other", hardware="T4", shape="Standard", variant="GPU"
    )
    run_dir = tmp_path / "runs/m/r1"
    run_dir.mkdir(parents=True)
    (run_dir / "colab_job.log").write_bytes(b"already-have-")
    (run_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-life",
                "model": "org/m",
                "run_dir": "runs/m/r1",
                "detached": True,
                "self_unassign": True,
                "keep_session": False,
                "pull_artifacts": True,
                "usage_before": {"balance_cu": 1000.0},
            }
        ),
        encoding="utf-8",
    )

    # 1. status (specific session, stale heartbeat warning, and skipping non-ablator session SSH probe)
    stale_probe = {
        "alive": True,
        "pid": 4321,
        "runner_alive": True,
        "runner_pid": 4300,
        "heartbeat_age_seconds": 250.0,
        "exit_code": None,
        "status": {"state": "running", "execution_mode": "kernel"},
        "log_bytes": 128,
        "log_tail": "extracting...",
    }
    fake_stale = _DetachFakeRunner(session_info=sess_info, hw=hw, probe_state=stale_probe)
    assert colab.colab_status(session_name="sess-life", repo_root=tmp_path, runner=fake_stale) == 0
    captured_stale = capsys.readouterr()
    assert "heartbeat_age=250.0s" in captured_stale.out
    assert "appears dead/stale" in captured_stale.err

    fake_list = _DetachFakeRunner(session_info=sess_info, hw=hw, extra_sessions=[other_sess])
    assert colab.colab_status(repo_root=tmp_path, runner=fake_list) == 0
    list_out = capsys.readouterr().out
    assert "non-ablator session; skipping SSH probe" in list_out
    assert not any(c[0] == "ssh_run" and c[1] == "my-personal-notebook" for c in fake_list.calls)

    # 2. --run-dir without colab_session.json must NEVER guess an unrelated active session!
    empty_dir = tmp_path / "runs/m/no-record"
    empty_dir.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="refusing to guess"):
        colab.colab_stop(run_dir=str(empty_dir), repo_root=tmp_path, runner=_DetachFakeRunner(session_info=sess_info, hw=hw))

    with pytest.raises(ValueError, match="does not match"):
        colab.colab_stop(session_name="wrong-sess", run_dir=str(run_dir), repo_root=tmp_path, runner=fake_stale)

    # 3. attach interrupted mid-poll detaches WITHOUT stopping session
    fake_int = _DetachFakeRunner(session_info=sess_info, hw=hw, interrupt_on_poll=True)
    assert colab.colab_attach(session_name="sess-life", poll_seconds=0.01, repo_root=tmp_path, runner=fake_int) == 0
    assert not any(c[0] == "stop_session" for c in fake_int.calls)
    capsys.readouterr()

    # 3b. attach interrupted MID-PULL clears per-pull marker AND returns 130 (not 0)!
    fake_int_pull = _DetachFakeRunner(session_info=sess_info, hw=hw, interrupt_during_pull=True)
    assert colab.colab_attach(session_name="sess-life", poll_seconds=0.01, repo_root=tmp_path, runner=fake_int_pull) == 130
    int_pull_err = capsys.readouterr().err
    assert "Interrupted during artifact pull" in int_pull_err
    assert "continues running" not in int_pull_err
    assert any(c[0] == "ssh_run" and f"rm -f {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_int_pull.calls)
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_int_pull.calls)

    # 4. attach with FAILED pull must NOT touch pull_done, clears per-pull marker, and returns non-zero!
    fake_pull_fail = _DetachFakeRunner(session_info=sess_info, hw=hw, remote_rc=0, fail_pull=True)
    assert colab.colab_attach(session_name="sess-life", poll_seconds=0.01, repo_root=tmp_path, runner=fake_pull_fail) == 1
    assert any(c[0] == "ssh_run" and f"touch {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_pull_fail.calls)
    assert any(c[0] == "ssh_run" and f"rm -f {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_pull_fail.calls)
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_pull_fail.calls)

    # 5. attach with pull_artifacts=None MUST inherit rec["pull_artifacts"]=True, resume offset, and touch pull_done!
    fake_done = _DetachFakeRunner(session_info=sess_info, hw=hw, remote_rc=0)
    assert colab.colab_attach(session_name="sess-life", poll_seconds=0.01, repo_root=tmp_path, runner=fake_done) == 0
    pull_calls = [c for c in fake_done.calls if c[0] == "pull_run_dir"]
    assert pull_calls and pull_calls[-1][3] is True
    assert any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_done.calls)
    assert not any(c[0] == "stop_session" for c in fake_done.calls)
    assert (run_dir / "colab_remote_status.json").is_file()

    # 6. attach on a --detach --keep-session record must NOT stop the session automatically!
    keep_dir = tmp_path / "runs/m/keep"
    keep_dir.mkdir(parents=True)
    (keep_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-keep",
                "model": "org/m",
                "run_dir": "runs/m/keep",
                "detached": True,
                "self_unassign": False,
                "keep_session": True,
            }
        ),
        encoding="utf-8",
    )
    keep_sess, keep_hw = _good_a100_session_and_hw("sess-keep")
    fake_keep = _DetachFakeRunner(session_info=keep_sess, hw=keep_hw, remote_rc=0)
    assert colab.colab_attach(session_name="sess-keep", poll_seconds=0.01, repo_root=tmp_path, runner=fake_keep) == 0
    assert not any(c[0] == "stop_session" for c in fake_keep.calls)

    # 7. standalone pull uses per-pull marker AND discovers remote_run_dir from remote status JSON when no record
    no_rec_sess, no_rec_hw = _good_a100_session_and_hw("sess-norec")
    fake_pull = _DetachFakeRunner(session_info=no_rec_sess, hw=no_rec_hw)
    assert colab.colab_pull(session_name="sess-norec", repo_root=tmp_path, runner=fake_pull) == 0
    assert any(c[0] == "ssh_run" and f"touch {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_pull.calls)
    assert any(c[0] == "ssh_run" and f"rm -f {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_pull.calls)
    pull_discovered = [c for c in fake_pull.calls if c[0] == "pull_run_dir"]
    assert pull_discovered and pull_discovered[0][1] == "/content/ablator/runs/discovered/r9"

    # 8. stop (active and already-inactive both update local record)
    fake_stop = _DetachFakeRunner(session_info=sess_info, hw=hw)
    assert colab.colab_stop(session_name="sess-life", repo_root=tmp_path, runner=fake_stop) == 0
    assert ("stop_session", "sess-life") in fake_stop.calls
    updated = json.loads((run_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert updated["session_stopped"] is True

    fake_stop_gone = _DetachFakeRunner(session_info=None, hw=hw)
    assert colab.colab_stop(session_name="sess-life", repo_root=tmp_path, runner=fake_stop_gone) == 0


def test_run_colab_sh_detach_dry_run_and_subcommands():
    proc = subprocess.run(
        [
            "bash", str(RUN_COLAB_SH), "meta-models/Muse-Glimmer-1.5-30B",
            "--detach",
            "--hf-token-all-phases",
            "--reasoning-effort", "low",
            "--capability-tasks", "leaderboard_mmlu_pro",
            "--capability-limit", "500",
            "--drive-backup-dir", "/content/drive/MyDrive/ablator-runs",
            "--cu-budget", "1000",
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "detached Jupyter kernel (--detach)" in proc.stdout
    assert "Remote self-unassign: True" in proc.stdout
    assert "Drive backup target: /content/drive/MyDrive/ablator-runs/" in proc.stdout

    for subcmd in ("status", "attach", "pull", "stop"):
        p_help = subprocess.run(
            ["bash", str(RUN_COLAB_SH), subcmd, "--help"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_help.returncode == 0, p_help.stderr


def test_remote_kernel_runner_preserves_vm_on_publish_failure_and_respects_cu_budget(tmp_path):
    import os
    import sys

    # 1. Without --cu-budget: publish failure with exported weights skips self-unassign and records recovery state.
    fake_pkg = tmp_path / "fake_site_1"
    unassign_marker = tmp_path / "unassigned_1.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    remote_run_dir = tmp_path / "run_pubfail"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    driver_fail = tmp_path / "driver_pubfail.sh"
    driver_fail.write_text("#!/usr/bin/env bash\necho 'publish 403'\nexit 2\n", encoding="utf-8")
    driver_fail.chmod(0o700)

    drive_backup = tmp_path / "drive_pubfail"
    status_file = tmp_path / "status_1.json"
    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-pubfail-det",
        driver_script_path=str(driver_fail),
        log_file=str(tmp_path / "job_1.log"),
        rc_file=str(tmp_path / "job_1.rc"),
        pid_file=str(tmp_path / "job_1.pid"),
        env_file=str(tmp_path / ".env_1"),
        status_file=str(status_file),
        pull_in_progress_file=str(tmp_path / "pip_1"),
        pull_done_file=str(tmp_path / "pd_1"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        drive_backup_dir=str(drive_backup),
        will_publish=True,
        discard_artifacts=False,
        cu_budget_enforced=False,
    )
    runner_py = tmp_path / "runner_pubfail.py"
    runner_py.write_text(script, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, str(runner_py)], capture_output=True, text=True, env=env, timeout=15, check=False)
    assert proc.returncode == 0, proc.stderr
    assert not unassign_marker.is_file(), "VM must be preserved when publish fails with exported weights"
    st = json.loads(status_file.read_text(encoding="utf-8"))
    assert st["state"] == "preserved_for_publish_recovery"
    assert st["preserved_for_publish_recovery"] is True
    backed_st = json.loads((drive_backup / "sess-pubfail-det" / "status_1.json").read_text(encoding="utf-8"))
    assert backed_st["state"] == "preserved_for_publish_recovery"
    assert backed_st["drive_backup_ok"] is True

    # 2. With --cu-budget enforced: holds VM until budget deadline (or pull_done), then unassigns cleanly.
    fake_pkg2 = tmp_path / "fake_site_2"
    unassign_marker2 = tmp_path / "unassigned_2.flag"
    _install_fake_colab_pkgs(fake_pkg2, unassign_marker2)
    script2 = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-pubfail-budget",
        driver_script_path=str(driver_fail),
        log_file=str(tmp_path / "job_2.log"),
        rc_file=str(tmp_path / "job_2.rc"),
        pid_file=str(tmp_path / "job_2.pid"),
        env_file=str(tmp_path / ".env_2"),
        status_file=str(tmp_path / "status_2.json"),
        pull_in_progress_file=str(tmp_path / "pip_2"),
        pull_done_file=str(tmp_path / "pd_2"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        max_wall_seconds=0.8,
        will_publish=True,
        discard_artifacts=False,
        cu_budget_enforced=True,
    )
    runner_py2 = tmp_path / "runner_pubfail_budget.py"
    runner_py2.write_text(script2, encoding="utf-8")
    env2 = dict(os.environ)
    env2["PYTHONPATH"] = f"{fake_pkg2}:{env2.get('PYTHONPATH', '')}"
    proc2 = subprocess.run([sys.executable, str(runner_py2)], capture_output=True, text=True, env=env2, timeout=15, check=False)
    assert proc2.returncode == 0, proc2.stderr
    assert unassign_marker2.is_file(), "Budget-enforced recovery wait must unassign once budget deadline hits"


def test_launch_kernel_runner_streams_and_detaches_immediately_on_handshake(tmp_path):
    import sys
    import time

    # Spawn a real Python process simulating `colab exec` that prints the handshake line immediately
    # and then stays open (as `colab exec` does while waiting on a long-running kernel cell) until SIGINT.
    sim_exec = tmp_path / "sim_colab.py"
    sigint_flag = tmp_path / "got_sigint.flag"
    sim_exec.write_text(
        "import signal, sys, time\n"
        f"FLAG = {str(sigint_flag)!r}\n"
        "def _h(s, f):\n"
        "    open(FLAG, 'w').write('sigint\\n')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGINT, _h)\n"
        "sys.stdin.read()\n"
        f"print('{colab.KERNEL_LAUNCH_MARKER} pid=91234', flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )

    def _fake_popen(cmd, **kwargs):
        return subprocess.Popen([sys.executable, str(sim_exec)], **kwargs)

    runner = colab.ColabCliRunner(popen_subprocess=_fake_popen)
    t0 = time.monotonic()
    pid = runner.launch_kernel_runner("sess-stream", handshake_timeout=30.0)
    elapsed = time.monotonic() - t0
    assert pid == 91234
    assert elapsed < 5.0, f"Expected immediate detach on handshake, took {elapsed:.2f}s"
    assert sigint_flag.is_file(), "launch_kernel_runner should send SIGINT for clean colab exec teardown"


def test_attach_no_self_unassign_preserves_vm_on_pull_failure_and_finalization_tolerates_ssh_errors(tmp_path, capsys):
    from datetime import datetime, timezone

    # 1. attach on --no-self-unassign with failed pull must retry 3x and NOT stop the VM (protect unpublished weights!).
    sess_info, hw = _good_a100_session_and_hw("sess-noself")
    run_dir = tmp_path / "runs/m/noself"
    run_dir.mkdir(parents=True)
    (run_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-noself",
                "model": "org/m",
                "run_dir": "runs/m/noself",
                "detached": True,
                "self_unassign": False,
                "keep_session": False,
                "will_publish": False,
                "pull_artifacts": True,
            }
        ),
        encoding="utf-8",
    )
    fake_fail = _DetachFakeRunner(session_info=sess_info, hw=hw, remote_rc=0, fail_pull=True)
    rc = colab.colab_attach(session_name="sess-noself", poll_seconds=0.0, repo_root=tmp_path, runner=fake_fail)
    assert rc == 1
    pull_calls = [c for c in fake_fail.calls if c[0] == "pull_run_dir"]
    assert len(pull_calls) == 3
    assert not any(c[0] == "stop_session" for c in fake_fail.calls)
    rec = json.loads((run_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec["session_preserved_for_pull_recovery"] is True

    # 2. standalone colab_pull inherits rec["pull_artifacts"]=True when pull_artifacts=None.
    fake_pull_inh = _DetachFakeRunner(session_info=sess_info, hw=hw)
    assert colab.colab_pull(session_name="sess-noself", repo_root=tmp_path, runner=fake_pull_inh) == 0
    inh_calls = [c for c in fake_pull_inh.calls if c[0] == "pull_run_dir"]
    assert inh_calls and inh_calls[0][3] is True

    # 3. colab_status list mode also emits stale/dead kernel runner WARNING.
    stale_probe = {
        "alive": True,
        "pid": 4321,
        "runner_alive": False,
        "runner_pid": 4300,
        "heartbeat_age_seconds": 300.0,
        "exit_code": None,
        "status": {"state": "running", "execution_mode": "kernel"},
        "log_bytes": 128,
        "log_tail": "running...",
    }
    fake_list_stale = _DetachFakeRunner(session_info=sess_info, hw=hw, probe_state=stale_probe)
    assert colab.colab_status(repo_root=tmp_path, runner=fake_list_stale) == 0
    assert "appears dead/stale" in capsys.readouterr().err

    # 4. monitor_remote_job finalization wait tolerates transient SSH timeouts & failures without counting misses,
    # refreshes proxy tokens via sessions(), and triggers on_finalizing callback.
    class _FlakyFinalizingRunner:
        def __init__(self):
            self.calls = 0
            self.refreshes = 0

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def sessions(self):
            self.refreshes += 1
            return [sess_info]

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(cmd=["ssh"], timeout=30)
            if self.calls <= 6:
                return subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="proxy 401")
            if self.calls == 7:
                st = {
                    "execution_mode": "kernel",
                    "state": "finalizing",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                return subprocess.CompletedProcess(args=[], returncode=0, stdout=f"__ST__:{json.dumps(st)}\n", stderr="")
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="__RC__:0\n", stderr="")

    flaky = _FlakyFinalizingRunner()
    finalizing_callbacks: list[bool] = []
    rc_f, exc_f = colab.monitor_remote_job(
        flaky,
        "sess-noself",
        local_log_path=tmp_path / "flaky_fin.log",
        poll_seconds=0.0,
        stream_to_stdout=False,
        on_finalizing=lambda: finalizing_callbacks.append(True),
    )
    assert (rc_f, exc_f) == (0, False)
    assert flaky.refreshes == 6
    assert finalizing_callbacks == [True]


def test_detach_budget_self_unassign_guard_attach_grace_none_no_pull_recovery_and_timeouts(
    tmp_path, monkeypatch, capsys
):
    import os
    import signal
    import sys
    import time

    # 1. --detach --cu-budget combined with --no-self-unassign or --keep-session is rejected upfront.
    for kw in ({"self_unassign": False}, {"keep_session": True}):
        with pytest.raises(ValueError, match="cannot be combined with --no-self-unassign or --keep-session"):
            colab.run_colab_pipeline(
                model="org/m",
                detach=True,
                no_publish=True,
                cu_budget=100.0,
                dry_run=True,
                repo_root=tmp_path,
                **kw,
            )

    # 2. --max-wall-hours with large reserve_seconds is capped inside 24h ceiling.
    assert colab.compute_effective_max_wall_seconds(
        max_wall_hours=23.0, cu_budget=None, rate_cu_per_hour=None, detach=True, reserve_seconds=7200.0
    ) == pytest.approx(22.0 * 3600.0)

    # 3. attach on a non-detach (ssh) record with self_unassign_grace_seconds=None does NOT raise TypeError,
    # and attach clamps poll_seconds > grace/3 for self-unassigning sessions.
    sess_info, hw = _good_a100_session_and_hw("sess-r4-att")
    ssh_rec_dir = tmp_path / "runs/m/ssh_rec"
    ssh_rec_dir.mkdir(parents=True)
    (ssh_rec_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r4-att",
                "model": "org/m",
                "run_dir": "runs/m/ssh_rec",
                "detached": False,
                "self_unassign": False,
                "self_unassign_grace_seconds": None,
                "pull_artifacts": False,
            }
        ),
        encoding="utf-8",
    )
    fake_ssh_att = _DetachFakeRunner(session_info=sess_info, hw=hw, remote_rc=0)
    assert colab.colab_attach(session_name="sess-r4-att", poll_seconds=60.0, repo_root=tmp_path, runner=fake_ssh_att) == 0

    # Clamp check when self_unassign=True and poll_seconds=60 > grace/3 (15s).
    clamp_dir = tmp_path / "runs/m/clamp"
    clamp_dir.mkdir(parents=True)
    (clamp_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r4-clamp",
                "model": "org/m",
                "run_dir": "runs/m/clamp",
                "detached": True,
                "self_unassign": True,
                "self_unassign_grace_seconds": 45,
            }
        ),
        encoding="utf-8",
    )
    clamp_sess, clamp_hw = _good_a100_session_and_hw("sess-r4-clamp")
    capsys.readouterr()
    assert (
        colab.colab_attach(
            session_name="sess-r4-clamp",
            poll_seconds=60.0,
            repo_root=tmp_path,
            runner=_DetachFakeRunner(session_info=clamp_sess, hw=clamp_hw, remote_rc=0),
        )
        == 0
    )
    assert "Clamping attach poll interval from 60s to 15s" in capsys.readouterr().err

    # 4. attach with --no-pull-artifacts on a preserved publish-failure VM MUST NOT touch pull_done or stop VM!
    pub_rec_dir = tmp_path / "runs/m/pub_rec"
    pub_rec_dir.mkdir(parents=True)
    (pub_rec_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-pub-rec",
                "model": "org/m",
                "run_dir": "runs/m/pub_rec",
                "detached": True,
                "self_unassign": True,
                "will_publish": True,
                "pull_artifacts": False,
            }
        ),
        encoding="utf-8",
    )
    pub_sess, pub_hw = _good_a100_session_and_hw("sess-pub-rec")
    fake_nopull = _DetachFakeRunner(
        session_info=pub_sess,
        hw=pub_hw,
        remote_rc=2,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "exit_code": 2,
            "remote_run_dir": "/content/ablator/runs/m/pub_rec",
        },
    )
    rc_np = colab.colab_attach(
        session_name="sess-pub-rec",
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=fake_nopull,
    )
    assert rc_np == 2
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_nopull.calls)
    assert not any(c[0] == "stop_session" for c in fake_nopull.calls)

    # 5. Standalone colab_pull interrupted by SIGTERM cleans up pull_in_progress and returns 143.
    class _SigtermPullRunner(_DetachFakeRunner):
        def pull_run_dir(self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False):
            os.kill(os.getpid(), signal.SIGTERM)

    fake_sig = _SigtermPullRunner(session_info=pub_sess, hw=pub_hw)
    rc_sig = colab.colab_pull(session_name="sess-pub-rec", repo_root=tmp_path, runner=fake_sig)
    assert rc_sig == 128 + int(signal.SIGTERM)
    assert any(c[0] == "ssh_run" and f"rm -f {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_sig.calls)

    # 6. Budgeted publish-failure recovery uses budget_hard_wall_seconds (not reduced max_wall_seconds)
    # and exits early when pull_done arrives!
    fake_pkg = tmp_path / "fake_site_r4"
    unassign_marker = tmp_path / "unassigned_r4.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    remote_run_dir = tmp_path / "run_r4"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    driver_fail = tmp_path / "driver_r4_fail.sh"
    driver_fail.write_text("#!/usr/bin/env bash\nsleep 0.5\nexit 2\n", encoding="utf-8")
    driver_fail.chmod(0o700)

    pull_done_f = tmp_path / "pd_r4"
    rc_f = tmp_path / "rc_r4"
    status_f = tmp_path / "st_r4.json"
    # Driver takes ~0.5s, max_wall=0.7s, but budget_hard_wall=10.0s -> runner MUST hold past 0.7s until pull_done!
    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-r4-hard",
        driver_script_path=str(driver_fail),
        log_file=str(tmp_path / "job_r4.log"),
        rc_file=str(rc_f),
        pid_file=str(tmp_path / "pid_r4"),
        env_file=str(tmp_path / "env_r4"),
        status_file=str(status_f),
        pull_in_progress_file=str(tmp_path / "pip_r4"),
        pull_done_file=str(pull_done_f),
        budget_stop_file=str(tmp_path / "bs_r4"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        drive_backup_timeout_seconds=1.0,
        max_wall_seconds=0.7,
        budget_hard_wall_seconds=10.0,
        drive_backup_dir=str(tmp_path / "drv_r4"),
        will_publish=True,
        discard_artifacts=False,
        cu_budget_enforced=True,
    )
    runner_py = tmp_path / "runner_r4.py"
    runner_py.write_text(script, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.Popen([sys.executable, str(runner_py)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        dl = time.monotonic() + 10.0
        while not rc_f.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_f.is_file()
        # Still alive well past max_wall=0.7s because budget_hard_wall=10.0s preserves recovery window!
        time.sleep(0.8)
        assert proc.poll() is None
        assert not unassign_marker.is_file()
        pull_done_f.write_text("1", encoding="utf-8")
        proc.wait(timeout=10.0)
        assert proc.returncode == 0
        assert unassign_marker.is_file()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # 7. Hung Drive flush_and_unmount() times out via drive_backup_timeout_seconds, preserves drive_backup_ok=True
    # while recording drive_flushed=False + drive_flush_error, and still unassigns!
    unassign_marker_drv = tmp_path / "unassigned_drv.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker_drv)
    (fake_pkg / "google" / "colab" / "drive.py").write_text(
        "import time\ndef flush_and_unmount():\n    time.sleep(30)\n",
        encoding="utf-8",
    )
    driver_ok = tmp_path / "driver_ok_r4.sh"
    driver_ok.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver_ok.chmod(0o700)
    st_drv = tmp_path / "st_drv.json"
    script_drv = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-drv-hang",
        driver_script_path=str(driver_ok),
        log_file=str(tmp_path / "job_drv.log"),
        rc_file=str(tmp_path / "rc_drv"),
        pid_file=str(tmp_path / "pid_drv"),
        env_file=str(tmp_path / "env_drv"),
        status_file=str(st_drv),
        pull_in_progress_file=str(tmp_path / "pip_drv"),
        pull_done_file=str(tmp_path / "pd_drv"),
        budget_stop_file=str(tmp_path / "bs_drv"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        drive_backup_timeout_seconds=1.0,
        drive_flush_timeout_seconds=1.0,
        drive_backup_dir=str(tmp_path / "drv_hang"),
    )
    # Force the /content/drive/ flush path inside the generated test script to exercise hung flush_and_unmount().
    script_drv = script_drv.replace('str(drive_dir).startswith("/content/drive/")', "True")
    runner_drv = tmp_path / "runner_drv.py"
    runner_drv.write_text(script_drv, encoding="utf-8")
    t0 = time.monotonic()
    p_drv = subprocess.run([sys.executable, str(runner_drv)], capture_output=True, text=True, env=env, timeout=10, check=False)
    assert p_drv.returncode == 0, p_drv.stderr
    assert time.monotonic() - t0 < 5.0
    assert unassign_marker_drv.is_file(), "runtime.unassign() must still run after Drive flush timeout"
    st_drv_obj = json.loads(st_drv.read_text(encoding="utf-8"))
    assert st_drv_obj["drive_backup_ok"] is True
    assert st_drv_obj["drive_flushed"] is False
    assert "timed out" in st_drv_obj["drive_flush_error"]


def test_external_budget_stop_pgid_kill_no_pull_preserve_recovery_hold_and_pull_marker(tmp_path, capsys):
    import os
    import signal
    import sys
    import time

    fake_pkg = tmp_path / "fake_site_r5"
    remote_run_dir = tmp_path / "run_r5"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"

    # 1. External attach --cu-budget stop (REMOTE_BUDGET_STOP_FILE + SIGTERM) MUST trigger forced unassign
    # instead of being misclassified as a publish failure!
    u_ext = tmp_path / "unassigned_ext.flag"
    _install_fake_colab_pkgs(fake_pkg, u_ext)
    driver_sleep = tmp_path / "driver_sleep_r5.sh"
    driver_sleep.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    driver_sleep.chmod(0o700)
    bs_f = tmp_path / "budget_stop_r5"
    pid_f = tmp_path / "pid_ext_r5"
    st_ext = tmp_path / "st_ext_r5.json"
    script_ext = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-ext-bud",
        driver_script_path=str(driver_sleep),
        log_file=str(tmp_path / "job_ext.log"),
        rc_file=str(tmp_path / "rc_ext"),
        pid_file=str(pid_f),
        env_file=str(tmp_path / "env_ext"),
        status_file=str(st_ext),
        pull_in_progress_file=str(tmp_path / "pip_ext"),
        pull_done_file=str(tmp_path / "pd_ext"),
        budget_stop_file=str(bs_f),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        recovery_hold_seconds=30.0,
        will_publish=True,
        cu_budget_enforced=False,
    )
    runner_ext = tmp_path / "runner_ext.py"
    runner_ext.write_text(script_ext, encoding="utf-8")
    p_ext = subprocess.Popen([sys.executable, str(runner_ext)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        dl = time.monotonic() + 10.0
        while not pid_f.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        drv_pid = int(pid_f.read_text(encoding="utf-8").strip())
        bs_f.write_text("1", encoding="utf-8")
        os.killpg(drv_pid, signal.SIGTERM)
        p_ext.wait(timeout=10.0)
        assert p_ext.returncode == 0
        assert u_ext.is_file(), "External budget stop MUST unassign immediately instead of preserving VM"
        st_ext_obj = json.loads(st_ext.read_text(encoding="utf-8"))
        assert st_ext_obj["reason"] == "budget_exceeded_external"
        assert st_ext_obj.get("preserved_for_publish_recovery") is not True
    finally:
        if p_ext.poll() is None:
            p_ext.kill()
            p_ext.wait(timeout=5)

    # 2. _terminate_proc_group kills a surviving child in the process group even after bash exits early!
    u_pg = tmp_path / "unassigned_pg.flag"
    _install_fake_colab_pkgs(fake_pkg, u_pg)
    stubborn_pid_file = tmp_path / "stubborn.pid"
    driver_stubborn = tmp_path / "driver_stubborn.sh"
    driver_stubborn.write_text(
        "#!/usr/bin/env bash\n"
        f"{shlex.quote(sys.executable)} -c \"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)\" &\n"
        f"echo $! > {shlex.quote(str(stubborn_pid_file))}\n"
        "exit 0\n",
        encoding="utf-8",
    )
    driver_stubborn.chmod(0o700)
    script_pg = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-pg-kill",
        driver_script_path=str(driver_stubborn),
        log_file=str(tmp_path / "job_pg.log"),
        rc_file=str(tmp_path / "rc_pg"),
        pid_file=str(tmp_path / "pid_pg"),
        env_file=str(tmp_path / "env_pg"),
        status_file=str(tmp_path / "st_pg.json"),
        pull_in_progress_file=str(tmp_path / "pip_pg"),
        pull_done_file=str(tmp_path / "pd_pg"),
        budget_stop_file=str(tmp_path / "bs_pg"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
    ).replace("grace_sec=15.0", "grace_sec=0.5")
    runner_pg = tmp_path / "runner_pg.py"
    runner_pg.write_text(script_pg, encoding="utf-8")
    p_pg = subprocess.run([sys.executable, str(runner_pg)], capture_output=True, text=True, env=env, timeout=15, check=False)
    assert p_pg.returncode == 0, p_pg.stderr
    stubborn_pid = int(stubborn_pid_file.read_text(encoding="utf-8").strip())
    try:
        deadline_st = time.monotonic() + 2.0
        dead_or_z = False
        while time.monotonic() < deadline_st:
            try:
                os.kill(stubborn_pid, 0)
            except ProcessLookupError:
                dead_or_z = True
                break
            try:
                raw_st = Path(f"/proc/{stubborn_pid}/stat").read_text(encoding="utf-8", errors="replace")
                rp_st = raw_st.rfind(")")
                if rp_st != -1 and raw_st[rp_st + 2 :].split()[0] == "Z":
                    dead_or_z = True
                    break
            except OSError:
                dead_or_z = True
                break
            time.sleep(0.05)
        assert dead_or_z, f"stubborn child pid={stubborn_pid} survived PGID termination"
    finally:
        try:
            os.kill(stubborn_pid, 9)
        except OSError:
            pass

    # 3. recovery_hold_seconds holds for --no-self-unassign with unpublished weights until pull_done,
    #    AND does NOT hold when will_publish=True succeeded (rc=0)!
    u_hold = tmp_path / "unassigned_hold.flag"
    _install_fake_colab_pkgs(fake_pkg, u_hold)
    driver_ok = tmp_path / "driver_ok_r5.sh"
    driver_ok.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver_ok.chmod(0o700)
    pd_hold = tmp_path / "pd_hold"
    rc_hold = tmp_path / "rc_hold"
    script_hold = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-hold",
        driver_script_path=str(driver_ok),
        log_file=str(tmp_path / "job_hold.log"),
        rc_file=str(rc_hold),
        pid_file=str(tmp_path / "pid_hold"),
        env_file=str(tmp_path / "env_hold"),
        status_file=str(tmp_path / "st_hold.json"),
        pull_in_progress_file=str(tmp_path / "pip_hold"),
        pull_done_file=str(pd_hold),
        budget_stop_file=str(tmp_path / "bs_hold"),
        self_unassign=False,
        recovery_hold_seconds=15.0,
        will_publish=False,
    )
    runner_hold = tmp_path / "runner_hold.py"
    runner_hold.write_text(script_hold, encoding="utf-8")
    p_hold = subprocess.Popen([sys.executable, str(runner_hold)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        dl = time.monotonic() + 10.0
        while not rc_hold.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        time.sleep(0.5)
        assert p_hold.poll() is None, "Expected recovery hold to keep kernel cell alive until pull_done"
        pd_hold.write_text("1", encoding="utf-8")
        p_hold.wait(timeout=10.0)
        assert p_hold.returncode == 0
        assert not u_hold.is_file()
    finally:
        if p_hold.poll() is None:
            p_hold.kill()
            p_hold.wait(timeout=5)

    # When publish succeeded (will_publish=True, rc=0), --no-self-unassign does NOT hold unnecessarily!
    script_nohold = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-nohold",
        driver_script_path=str(driver_ok),
        log_file=str(tmp_path / "job_nh.log"),
        rc_file=str(tmp_path / "rc_nh"),
        pid_file=str(tmp_path / "pid_nh"),
        env_file=str(tmp_path / "env_nh"),
        status_file=str(tmp_path / "st_nh.json"),
        pull_in_progress_file=str(tmp_path / "pip_nh"),
        pull_done_file=str(tmp_path / "pd_nh"),
        budget_stop_file=str(tmp_path / "bs_nh"),
        self_unassign=False,
        recovery_hold_seconds=15.0,
        will_publish=True,
    )
    runner_nh = tmp_path / "runner_nh.py"
    runner_nh.write_text(script_nohold, encoding="utf-8")
    t0 = time.monotonic()
    p_nh = subprocess.run([sys.executable, str(runner_nh)], capture_output=True, text=True, env=env, timeout=10, check=False)
    assert p_nh.returncode == 0 and (time.monotonic() - t0) < 4.0

    # 4. Budgeted max_wall_seconds_exceeded forces unassign even when self_unassign=False (defense-in-depth).
    u_force = tmp_path / "unassigned_force.flag"
    _install_fake_colab_pkgs(fake_pkg, u_force)
    script_force = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-force",
        driver_script_path=str(driver_sleep),
        log_file=str(tmp_path / "job_f.log"),
        rc_file=str(tmp_path / "rc_f"),
        pid_file=str(tmp_path / "pid_f"),
        env_file=str(tmp_path / "env_f"),
        status_file=str(tmp_path / "st_f.json"),
        pull_in_progress_file=str(tmp_path / "pip_f"),
        pull_done_file=str(tmp_path / "pd_f"),
        budget_stop_file=str(tmp_path / "bs_f"),
        self_unassign=False,
        max_wall_seconds=0.3,
        cu_budget_enforced=True,
    )
    runner_f = tmp_path / "runner_force.py"
    runner_f.write_text(script_force, encoding="utf-8")
    p_f = subprocess.run([sys.executable, str(runner_f)], capture_output=True, text=True, env=env, timeout=15, check=False)
    assert p_f.returncode == 0
    assert u_force.is_file()

    # 5. attach with --no-pull-artifacts on --no-publish --no-self-unassign preserves VM (does NOT stop/destroy weights)!
    noself_sess, noself_hw = _good_a100_session_and_hw("sess-noself-np")
    noself_dir = tmp_path / "runs/m/noself-np"
    noself_dir.mkdir(parents=True)
    (noself_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-noself-np",
                "model": "org/m",
                "run_dir": "runs/m/noself-np",
                "detached": True,
                "self_unassign": False,
                "will_publish": False,
                "pull_artifacts": True,
            }
        ),
        encoding="utf-8",
    )
    fake_np_ns = _DetachFakeRunner(session_info=noself_sess, hw=noself_hw, remote_rc=0)
    assert colab.colab_attach(
        session_name="sess-noself-np", pull_artifacts=False, poll_seconds=0.0, repo_root=tmp_path, runner=fake_np_ns
    ) == 0
    assert not any(c[0] == "stop_session" for c in fake_np_ns.calls)
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_np_ns.calls)

    # 6. Already-inactive attach reads local colab_remote_status.json exit_code=0 -> returns 0!
    done_dir = tmp_path / "runs/m/done-local"
    done_dir.mkdir(parents=True)
    (done_dir / "colab_session.json").write_text(
        json.dumps({"session_name": "sess-done-loc", "model": "org/m", "run_dir": "runs/m/done-local", "detached": True}),
        encoding="utf-8",
    )
    (done_dir / "colab_remote_status.json").write_text(json.dumps({"exit_code": 0, "state": "finished"}), encoding="utf-8")
    assert colab.colab_attach(
        session_name="sess-done-loc", repo_root=tmp_path, runner=_DetachFakeRunner(session_info=None, hw=noself_hw)
    ) == 0

    # 7. Standalone colab_pull on a preserved_for_publish_recovery VM pulls artifacts AND touches pull_done!
    pres_sess, pres_hw = _good_a100_session_and_hw("sess-pres-pull")
    fake_pres_pull = _DetachFakeRunner(
        session_info=pres_sess,
        hw=pres_hw,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "remote_run_dir": "/content/ablator/runs/m/pres",
        },
    )
    assert colab.colab_pull(session_name="sess-pres-pull", repo_root=tmp_path, runner=fake_pres_pull) == 0
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in fake_pres_pull.calls)
    assert any(c[0] == "ssh_run" and f"touch {colab.REMOTE_PULL_DONE_FILE}" in c[2] for c in fake_pres_pull.calls)

    # 8. _touch_pull_in_progress_marker creates a unique per-pull marker inside REMOTE_PULL_IN_PROGRESS_DIR,
    #    checks returncode, refreshes sessions(), and retries once!
    class _RetryMarkerRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.marker_attempts = 0

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if f"touch {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in remote_cmd:
                self.marker_attempts += 1
                rc_m = 255 if self.marker_attempts == 1 else 0
                return subprocess.CompletedProcess(args=[], returncode=rc_m, stdout="", stderr="401" if rc_m else "")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_mk = _RetryMarkerRunner(session_info=pres_sess, hw=pres_hw)
    mk1 = colab._touch_pull_in_progress_marker(r_mk, "sess-pres-pull")
    assert mk1 is not None and mk1.startswith(f"{colab.REMOTE_PULL_IN_PROGRESS_DIR}/")
    assert r_mk.marker_attempts == 2
    assert any(c[0] == "sessions" for c in r_mk.calls)
    mk2 = colab._touch_pull_in_progress_marker(r_mk, "sess-pres-pull")
    assert mk2 is not None and mk2 != mk1


def test_inflight_pull_done_concurrent_markers_attach_rate_drive_split_and_clean_budget_race(tmp_path, monkeypatch):
    import os
    import sys
    import time
    from datetime import datetime, timedelta, timezone

    fake_pkg = tmp_path / "fake_site_r6"
    remote_run_dir = tmp_path / "run_r6"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"

    # 1. In-flight colab_pull on a --no-self-unassign session MUST NOT touch REMOTE_PULL_DONE_FILE while job runs!
    inflight_dir = tmp_path / "runs/m/inflight-pull"
    inflight_dir.mkdir(parents=True)
    (inflight_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-inflight-pull",
                "model": "org/m",
                "run_dir": "runs/m/inflight-pull",
                "detached": True,
                "self_unassign": False,
                "pull_artifacts": True,
            }
        ),
        encoding="utf-8",
    )
    inf_sess, inf_hw = _good_a100_session_and_hw("sess-inflight-pull")
    fake_inf_pull = _DetachFakeRunner(
        session_info=inf_sess,
        hw=inf_hw,
        remote_status_json={"state": "running", "remote_run_dir": "/content/ablator/runs/m/inflight-pull"},
    )
    assert colab.colab_pull(session_name="sess-inflight-pull", repo_root=tmp_path, runner=fake_inf_pull) == 0
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_inf_pull.calls)

    # 1b. Kernel runner deletes/ignores a stale pull_done touched while the job was still running and holds
    #     until a fresh post-completion pull_done arrives!
    u_stale = tmp_path / "unassigned_stale.flag"
    _install_fake_colab_pkgs(fake_pkg, u_stale)
    pd_stale = tmp_path / "pd_stale"
    rc_stale = tmp_path / "rc_stale"
    driver_touches_stale = tmp_path / "driver_stale_pd.sh"
    driver_touches_stale.write_text(
        f"#!/usr/bin/env bash\ntouch {shlex.quote(str(pd_stale))}\nsleep 0.2\nexit 0\n",
        encoding="utf-8",
    )
    driver_touches_stale.chmod(0o700)
    script_stale = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-stale-pd",
        driver_script_path=str(driver_touches_stale),
        log_file=str(tmp_path / "job_stale.log"),
        rc_file=str(rc_stale),
        pid_file=str(tmp_path / "pid_stale"),
        env_file=str(tmp_path / "env_stale"),
        status_file=str(tmp_path / "st_stale.json"),
        pull_in_progress_file=str(tmp_path / "pip_stale"),
        pull_in_progress_dir=str(tmp_path / "pip_stale.d"),
        pull_done_file=str(pd_stale),
        budget_stop_file=str(tmp_path / "bs_stale"),
        self_unassign=False,
        recovery_hold_seconds=15.0,
        will_publish=False,
    )
    runner_stale = tmp_path / "runner_stale.py"
    runner_stale.write_text(script_stale, encoding="utf-8")
    p_stale = subprocess.Popen(
        [sys.executable, str(runner_stale)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_stale.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_stale.is_file()
        # Stale pull_done created during job execution MUST have been cleared; runner MUST stay alive in hold!
        time.sleep(0.8)
        assert p_stale.poll() is None, "Runner exited hold due to stale pre-completion pull_done!"
        # Even a backdated pull_done (older than completion_ready_mtime) MUST be ignored!
        pd_stale.write_text("old", encoding="utf-8")
        old_t = os.path.getmtime(rc_stale) - 60.0
        os.utime(pd_stale, (old_t, old_t))
        time.sleep(0.8)
        assert p_stale.poll() is None, "Runner accepted backdated stale pull_done!"
        # Fresh post-completion pull_done releases hold cleanly!
        pd_stale.write_text("fresh", encoding="utf-8")
        p_stale.wait(timeout=8.0)
        assert p_stale.returncode == 0
    finally:
        if p_stale.poll() is None:
            p_stale.kill()
            p_stale.wait(timeout=5)

    # 2. Concurrent pulls: per-pull markers inside pull_in_progress_dir keep VM protected until ALL pulls clear,
    #    even after pull A clears its marker and touches pull_done!
    u_conc = tmp_path / "unassigned_conc.flag"
    _install_fake_colab_pkgs(fake_pkg, u_conc)
    pip_dir = tmp_path / "pip_conc.d"
    rc_conc = tmp_path / "rc_conc"
    pd_conc = tmp_path / "pd_conc"
    driver_conc = tmp_path / "driver_conc.sh"
    driver_conc.write_text(
        f"#!/usr/bin/env bash\nmkdir -p {shlex.quote(str(pip_dir))}\n"
        f"touch {shlex.quote(str(pip_dir / 'pullA'))} {shlex.quote(str(pip_dir / 'pullB'))}\n"
        "exit 0\n",
        encoding="utf-8",
    )
    driver_conc.chmod(0o700)
    script_conc = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-conc",
        driver_script_path=str(driver_conc),
        log_file=str(tmp_path / "job_conc.log"),
        rc_file=str(rc_conc),
        pid_file=str(tmp_path / "pid_conc"),
        env_file=str(tmp_path / "env_conc"),
        status_file=str(tmp_path / "st_conc.json"),
        pull_in_progress_file=str(tmp_path / "pip_conc_legacy"),
        pull_in_progress_dir=str(pip_dir),
        pull_done_file=str(pd_conc),
        budget_stop_file=str(tmp_path / "bs_conc"),
        self_unassign=True,
        self_unassign_grace_seconds=1,
        pull_in_progress_max_seconds=20,
    )
    runner_conc = tmp_path / "runner_conc.py"
    runner_conc.write_text(script_conc, encoding="utf-8")
    p_conc = subprocess.Popen(
        [sys.executable, str(runner_conc)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_conc.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_conc.is_file()
        # Pull A finishes, removes ONLY pullA, and touches pull_done while pullB is STILL active!
        (pip_dir / "pullA").unlink()
        pd_conc.write_text("1", encoding="utf-8")
        time.sleep(2.2)
        assert not u_conc.exists(), "VM self-unassigned while concurrent pullB was still active!"
        assert p_conc.poll() is None
        # Now pullB finishes and removes its marker -> runner immediately unassigns!
        (pip_dir / "pullB").unlink()
        p_conc.wait(timeout=8.0)
        assert p_conc.returncode == 0
        assert u_conc.is_file()
    finally:
        if p_conc.poll() is None:
            p_conc.kill()
            p_conc.wait(timeout=5)

    # 3. colab_attach passes rate_cu_per_hour and started_mono from saved record so transient `colab usage`
    #    failures use rate estimation instead of fail-closing a healthy within-budget job!
    att_dir = tmp_path / "runs/m/att-rate"
    att_dir.mkdir(parents=True)
    started_30m_ago = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
    (att_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-att-rate",
                "model": "org/m",
                "run_dir": "runs/m/att-rate",
                "detached": True,
                "self_unassign": True,
                "cu_budget": 100.0,
                "started_at": started_30m_ago,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    att_sess, att_hw = _good_a100_session_and_hw("sess-att-rate")

    class _TransientUsageFailAttachRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.poll_step = 0
            self.term_sent = False

        def usage(self):
            raise RuntimeError("transient 503 on colab usage")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if (
                colab.REMOTE_BUDGET_STOP_FILE in remote_cmd
                or colab.REMOTE_BUDGET_STOP_FILE in (stdin_text or "")
                or "signal.SIGTERM" in (stdin_text or "")
                or "kill -TERM" in remote_cmd
            ):
                self.term_sent = True
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self.poll_step += 1
            if self.poll_step <= 4:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:1:\n", stderr=b"")
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:0\n", stderr=b"")

    r_att_rate = _TransientUsageFailAttachRunner(session_info=att_sess, hw=att_hw)
    captured_mon_kwargs: dict[str, object] = {}
    orig_monitor = colab.monitor_remote_job

    def _spy_monitor(*args, **kwargs):
        captured_mon_kwargs.update(kwargs)
        kwargs["usage_poll_seconds"] = 0.0
        return orig_monitor(*args, **kwargs)

    monkeypatch.setattr(colab, "monitor_remote_job", _spy_monitor)
    rc_att_rate = colab.colab_attach(
        session_name="sess-att-rate",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_att_rate,
    )
    assert rc_att_rate == 0
    assert captured_mon_kwargs.get("rate_cu_per_hour") == pytest.approx(10.0)
    assert isinstance(captured_mon_kwargs.get("started_mono"), float)
    assert 1700.0 <= (time.monotonic() - float(captured_mon_kwargs["started_mono"])) <= 1900.0
    assert r_att_rate.term_sent is False, "attach killed healthy within-budget job when usage() failed transiently!"

    # 4. Separate Drive copy vs flush timeouts: a slow copy (~1.2s of 2.0s copy timeout) STILL gets the full
    #    flush timeout (~2.0s) so a 1.2s flush succeeds (total 2.4s > copy_timeout 2.0s)!
    u_split = tmp_path / "unassigned_split.flag"
    _install_fake_colab_pkgs(fake_pkg, u_split)
    (fake_pkg / "google" / "colab" / "drive.py").write_text(
        "import time\ndef flush_and_unmount():\n    time.sleep(1.5)\n",
        encoding="utf-8",
    )
    driver_ok_s = tmp_path / "driver_ok_split.sh"
    driver_ok_s.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver_ok_s.chmod(0o700)
    st_split = tmp_path / "st_split.json"
    script_split_raw = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-drv-split",
        driver_script_path=str(driver_ok_s),
        log_file=str(tmp_path / "job_split.log"),
        rc_file=str(tmp_path / "rc_split"),
        pid_file=str(tmp_path / "pid_split"),
        env_file=str(tmp_path / "env_split"),
        status_file=str(st_split),
        pull_in_progress_file=str(tmp_path / "pip_split"),
        pull_in_progress_dir=str(tmp_path / "pip_split.d"),
        pull_done_file=str(tmp_path / "pd_split"),
        budget_stop_file=str(tmp_path / "bs_split"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        drive_backup_timeout_seconds=2.5,
        drive_flush_timeout_seconds=2.5,
        drive_backup_dir=str(tmp_path / "drv_split"),
    )
    assert script_split_raw.count("os.sync()") == 2
    script_split = (
        script_split_raw.replace('str(drive_dir).startswith("/content/drive/")', "True")
        .replace("os.sync()", "pass")
        .replace(
            "_backup_lightweight_artifacts(src_dir, target, excludes, log_file)",
            "time.sleep(1.5); _backup_lightweight_artifacts(src_dir, target, excludes, log_file)",
        )
    )
    runner_split = tmp_path / "runner_split.py"
    runner_split.write_text(script_split, encoding="utf-8")
    p_split = subprocess.run([sys.executable, str(runner_split)], capture_output=True, text=True, env=env, timeout=15, check=False)
    assert p_split.returncode == 0, p_split.stderr
    assert u_split.is_file()
    st_split_obj = json.loads(st_split.read_text(encoding="utf-8"))
    assert st_split_obj["drive_backup_ok"] is True
    assert st_split_obj["drive_flushed"] is True

    # 5. Clean completion (exit_code=0) racing with budget_stop_file preserves reason="completed" and exit_code=0,
    #    records budget_stop_observed=True, AND still forces unassign!
    u_race = tmp_path / "unassigned_race.flag"
    _install_fake_colab_pkgs(fake_pkg, u_race)
    bs_race = tmp_path / "bs_race"
    st_race = tmp_path / "st_race.json"
    driver_race = tmp_path / "driver_race.sh"
    driver_race.write_text(f"#!/usr/bin/env bash\ntouch {shlex.quote(str(bs_race))}\nexit 0\n", encoding="utf-8")
    driver_race.chmod(0o700)
    script_race = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-bud-race",
        driver_script_path=str(driver_race),
        log_file=str(tmp_path / "job_race.log"),
        rc_file=str(tmp_path / "rc_race"),
        pid_file=str(tmp_path / "pid_race"),
        env_file=str(tmp_path / "env_race"),
        status_file=str(st_race),
        pull_in_progress_file=str(tmp_path / "pip_race"),
        pull_in_progress_dir=str(tmp_path / "pip_race.d"),
        pull_done_file=str(tmp_path / "pd_race"),
        budget_stop_file=str(bs_race),
        self_unassign=False,
        recovery_hold_seconds=30.0,
    )
    runner_race = tmp_path / "runner_race.py"
    runner_race.write_text(script_race, encoding="utf-8")
    p_race = subprocess.run([sys.executable, str(runner_race)], capture_output=True, text=True, env=env, timeout=15, check=False)
    assert p_race.returncode == 0, p_race.stderr
    assert u_race.is_file(), "budget_stop_file must still force unassign even on exit_code=0"
    st_race_obj = json.loads(st_race.read_text(encoding="utf-8"))
    assert st_race_obj["exit_code"] == 0
    assert st_race_obj["reason"] == "completed"
    assert st_race_obj["budget_stop_observed"] is True


def test_overlap_pull_repeat_marker_retries_ttl_and_dynamic_finalize_timeout(tmp_path, monkeypatch, capsys):
    import os
    import sys
    import time

    fake_pkg = tmp_path / "fake_site_r7"
    remote_run_dir = tmp_path / "run_r7"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"

    # 1. If the remote job finishes DURING an in-flight colab_pull transfer, colab_pull MUST run a second
    #    post-completion incremental pull pass BEFORE touching REMOTE_PULL_DONE_FILE!
    ov_dir = tmp_path / "runs/m/overlap"
    ov_dir.mkdir(parents=True)
    (ov_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-overlap",
                "model": "org/m",
                "run_dir": "runs/m/overlap",
                "detached": True,
                "self_unassign": False,
                "pull_artifacts": True,
            }
        ),
        encoding="utf-8",
    )
    ov_sess, ov_hw = _good_a100_session_and_hw("sess-overlap")

    class _OverlapPullRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.pull_count = 0

        def pull_run_dir(self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False):
            self.pull_count += 1
            super().pull_run_dir(remote_run_dir, local_run_dir, session_name, pull_artifacts=pull_artifacts)
            # Simulate remote job completing during the first in-flight transfer!
            if self.pull_count == 1:
                self.remote_status_json = {
                    "state": "finished",
                    "exit_code": 0,
                    "remote_run_dir": "/content/ablator/runs/m/overlap",
                }

    r_ov = _OverlapPullRunner(
        session_info=ov_sess,
        hw=ov_hw,
        remote_status_json={"state": "running", "remote_run_dir": "/content/ablator/runs/m/overlap"},
    )
    assert colab.colab_pull(session_name="sess-overlap", repo_root=tmp_path, runner=r_ov) == 0
    assert r_ov.pull_count == 2, "Must repeat pull after observing mid-transfer completion before touching pull_done"
    # Verify pull_done was touched ONLY AFTER the second pull_run_dir!
    pull_idxs = [i for i, c in enumerate(r_ov.calls) if c[0] == "pull_run_dir"]
    done_idxs = [i for i, c in enumerate(r_ov.calls) if c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2]]
    assert len(pull_idxs) == 2 and len(done_idxs) == 1 and done_idxs[0] > pull_idxs[1]

    # 2. _clear_pull_in_progress_marker and _touch_pull_done_marker check returncode, refresh sessions(),
    #    retry once with force=True, and emit WARNING with stop instructions when retries fail!
    class _FlakyMarkerRunner(_DetachFakeRunner):
        def __init__(self, *, fail_always: bool = False, **kw):
            super().__init__(**kw)
            self.fail_always = fail_always
            self.attempts: list[tuple[str, bool]] = []

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if colab.REMOTE_PULL_IN_PROGRESS_DIR in remote_cmd or colab.REMOTE_PULL_DONE_FILE in remote_cmd:
                self.attempts.append((remote_cmd, force))
                should_fail = self.fail_always or (len(self.attempts) == 1)
                return subprocess.CompletedProcess(
                    args=[], returncode=255 if should_fail else 0, stdout="", stderr="401 expired" if should_fail else ""
                )
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_clr = _FlakyMarkerRunner(session_info=ov_sess, hw=ov_hw)
    assert colab._clear_pull_in_progress_marker(r_clr, "sess-overlap", f"{colab.REMOTE_PULL_IN_PROGRESS_DIR}/abc") is True
    assert len(r_clr.attempts) == 2 and r_clr.attempts[1][1] is True
    assert any(c[0] == "sessions" for c in r_clr.calls)

    r_done_fail = _FlakyMarkerRunner(session_info=ov_sess, hw=ov_hw, fail_always=True)
    capsys.readouterr()
    assert colab._touch_pull_done_marker(r_done_fail, "sess-overlap") is False
    assert len(r_done_fail.attempts) == 2
    assert "stop --session sess-overlap" in capsys.readouterr().err

    # 3. Kernel runner marker TTL is anchored to max(marker_mtime, completion_ready_mtime):
    #    (a) a marker created BEFORE job completion (backdated 120s with 60s TTL) is NOT prematurely expired
    #        when grace wait starts (runner waits instead of unassigning after 1s grace!), AND
    #    (b) an orphaned marker whose post-completion age exceeds marker_ttl_seconds IS expired!
    u_pre = tmp_path / "unassigned_pre_ttl.flag"
    _install_fake_colab_pkgs(fake_pkg, u_pre)
    pip_pre_dir = tmp_path / "pip_pre_ttl.d"
    rc_pre = tmp_path / "rc_pre_ttl"
    pd_pre = tmp_path / "pd_pre_ttl"
    driver_pre = tmp_path / "driver_pre_ttl.sh"
    driver_pre.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver_pre.chmod(0o700)
    script_pre = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-pre-ttl",
        driver_script_path=str(driver_pre),
        log_file=str(tmp_path / "job_pre_ttl.log"),
        rc_file=str(rc_pre),
        pid_file=str(tmp_path / "pid_pre_ttl"),
        pid_meta_file=str(tmp_path / "pid_meta_pre_ttl.json"),
        env_file=str(tmp_path / "env_pre_ttl"),
        status_file=str(tmp_path / "st_pre_ttl.json"),
        pull_in_progress_file=str(tmp_path / "pip_pre_legacy"),
        pull_in_progress_dir=str(pip_pre_dir),
        pull_done_file=str(pd_pre),
        budget_stop_file=str(tmp_path / "bs_pre_ttl"),
        self_unassign=True,
        self_unassign_grace_seconds=1,
        pull_in_progress_max_seconds=60,
    )
    runner_pre = tmp_path / "runner_pre_ttl.py"
    runner_pre.write_text(script_pre, encoding="utf-8")
    p_pre = subprocess.Popen(
        [sys.executable, str(runner_pre)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_pre.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_pre.is_file()
        # Plant a marker with mtime 120s BEFORE completion_ready_mtime (simulating an in-flight pull or
        # Drive-finalization marker created before completion): TTL must NOT expire it prematurely!
        pip_pre_dir.mkdir(parents=True, exist_ok=True)
        pre_marker = pip_pre_dir / "inflight_client"
        pre_marker.write_text("active", encoding="utf-8")
        pre_t = os.path.getmtime(rc_pre) - 120.0
        os.utime(pre_marker, (pre_t, pre_t))
        time.sleep(2.2)
        assert not u_pre.exists(), "Pre-completion pull marker was prematurely expired during grace wait!"
        assert p_pre.poll() is None
        pre_marker.unlink()
        pd_pre.write_text("1", encoding="utf-8")
        p_pre.wait(timeout=8.0)
        assert p_pre.returncode == 0
        assert u_pre.is_file()
    finally:
        if p_pre.poll() is None:
            p_pre.kill()
            p_pre.wait(timeout=5)

    # 3b. Post-completion orphaned marker DOES expire once post-completion age > marker_ttl_seconds!
    u_ttl = tmp_path / "unassigned_ttl.flag"
    _install_fake_colab_pkgs(fake_pkg, u_ttl)
    pip_ttl_dir = tmp_path / "pip_ttl.d"
    rc_ttl = tmp_path / "rc_ttl"
    pd_ttl = tmp_path / "pd_ttl"
    driver_ttl = tmp_path / "driver_ttl.sh"
    driver_ttl.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver_ttl.chmod(0o700)
    script_ttl = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-ttl",
        driver_script_path=str(driver_ttl),
        log_file=str(tmp_path / "job_ttl.log"),
        rc_file=str(rc_ttl),
        pid_file=str(tmp_path / "pid_ttl"),
        pid_meta_file=str(tmp_path / "pid_meta_ttl.json"),
        env_file=str(tmp_path / "env_ttl"),
        status_file=str(tmp_path / "st_ttl.json"),
        pull_in_progress_file=str(tmp_path / "pip_ttl_legacy"),
        pull_in_progress_dir=str(pip_ttl_dir),
        pull_done_file=str(pd_ttl),
        budget_stop_file=str(tmp_path / "bs_ttl"),
        self_unassign=True,
        self_unassign_grace_seconds=5,
        pull_in_progress_max_seconds=60,
    ).replace("marker_ttl_seconds = float(max(60, raw_pull_max) if raw_pull_max > 0 else 1800)", "marker_ttl_seconds = 1.0")
    runner_ttl = tmp_path / "runner_ttl.py"
    runner_ttl.write_text(script_ttl, encoding="utf-8")
    p_ttl = subprocess.Popen(
        [sys.executable, str(runner_ttl)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_ttl.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_ttl.is_file()
        pip_ttl_dir.mkdir(parents=True, exist_ok=True)
        orphan = pip_ttl_dir / "orphaned_client"
        orphan.write_text("stale", encoding="utf-8")
        pd_ttl.write_text("1", encoding="utf-8")
        p_ttl.wait(timeout=8.0)
        assert p_ttl.returncode == 0
        assert u_ttl.is_file()
        assert not orphan.exists()
    finally:
        if p_ttl.poll() is None:
            p_ttl.kill()
            p_ttl.wait(timeout=5)

    # 3c. Non-budget --max-wall-hours timeout stopping [7] publish with exported weights present MUST preserve
    #     the VM for publish recovery instead of self-unassigning and destroying weights!
    u_nb_wall = tmp_path / "unassigned_nb_wall.flag"
    _install_fake_colab_pkgs(fake_pkg, u_nb_wall)
    rc_nb_wall = tmp_path / "rc_nb_wall"
    st_nb_wall = tmp_path / "st_nb_wall.json"
    pd_nb_wall = tmp_path / "pd_nb_wall"
    driver_slow_wall = tmp_path / "driver_slow_wall.sh"
    driver_slow_wall.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    driver_slow_wall.chmod(0o700)
    script_nb_wall = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-nb-wall",
        driver_script_path=str(driver_slow_wall),
        log_file=str(tmp_path / "job_nb_wall.log"),
        rc_file=str(rc_nb_wall),
        pid_file=str(tmp_path / "pid_nb_wall"),
        pid_meta_file=str(tmp_path / "pid_meta_nb_wall.json"),
        env_file=str(tmp_path / "env_nb_wall"),
        status_file=str(st_nb_wall),
        pull_in_progress_file=str(tmp_path / "pip_nb_wall"),
        pull_in_progress_dir=str(tmp_path / "pip_nb_wall.d"),
        pull_done_file=str(pd_nb_wall),
        budget_stop_file=str(tmp_path / "bs_nb_wall"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        max_wall_seconds=0.4,
        recovery_hold_seconds=15.0,
        will_publish=True,
        cu_budget_enforced=False,
    )
    runner_nb_wall = tmp_path / "runner_nb_wall.py"
    runner_nb_wall.write_text(script_nb_wall, encoding="utf-8")
    p_nb_wall = subprocess.Popen(
        [sys.executable, str(runner_nb_wall)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_nb_wall.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_nb_wall.is_file()
        time.sleep(0.8)
        assert not u_nb_wall.exists(), "Non-budget wall timeout with unpublished weights must preserve VM!"
        assert p_nb_wall.poll() is None
        st_nb = json.loads(st_nb_wall.read_text(encoding="utf-8"))
        assert st_nb["state"] == "preserved_for_publish_recovery"
        assert st_nb["preserved_for_publish_recovery"] is True
        assert st_nb["reason"] == "max_wall_seconds_exceeded"
        assert st_nb["cu_budget_enforced"] is False
        pd_nb_wall.write_text("1", encoding="utf-8")
        p_nb_wall.wait(timeout=8.0)
        assert p_nb_wall.returncode == 0
        # Receiving fresh pull_done on a self_unassign=True preserved VM MUST now unassign!
        assert u_nb_wall.is_file()
    finally:
        if p_nb_wall.poll() is None:
            p_nb_wall.kill()
            p_nb_wall.wait(timeout=5)

    # 3d. Explicit --no-pull-artifacts on a preserved_for_publish_recovery VM emits clear WARNING on stderr.
    pres_warn_sess, pres_warn_hw = _good_a100_session_and_hw("sess-pres-warn")
    fake_pres_warn = _DetachFakeRunner(
        session_info=pres_warn_sess,
        hw=pres_warn_hw,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "remote_run_dir": "/content/ablator/runs/m/presw",
        },
    )
    capsys.readouterr()
    assert colab.colab_pull(
        session_name="sess-pres-warn", pull_artifacts=False, repo_root=tmp_path, runner=fake_pres_warn
    ) == 0
    assert "pull excluded exported weights" in capsys.readouterr().err
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_pres_warn.calls)

    # 4. colab_attach passes dynamic finalize_timeout_seconds computed from recorded Drive copy + flush timeouts!
    fin_dir = tmp_path / "runs/m/dyn-fin"
    fin_dir.mkdir(parents=True)
    (fin_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-dyn-fin",
                "model": "org/m",
                "run_dir": "runs/m/dyn-fin",
                "detached": True,
                "self_unassign": True,
                "drive_backup_timeout_seconds": 600.0,
                "drive_flush_timeout_seconds": 120.0,
            }
        ),
        encoding="utf-8",
    )
    fin_sess, fin_hw = _good_a100_session_and_hw("sess-dyn-fin")
    captured_fin: dict[str, object] = {}
    orig_mon = colab.monitor_remote_job

    def _spy_fin(*args, **kwargs):
        captured_fin.update(kwargs)
        return orig_mon(*args, **kwargs)

    monkeypatch.setattr(colab, "monitor_remote_job", _spy_fin)
    assert colab.colab_attach(
        session_name="sess-dyn-fin", poll_seconds=0.0, repo_root=tmp_path, runner=_DetachFakeRunner(session_info=fin_sess, hw=fin_hw)
    ) == 0
    assert captured_fin.get("finalize_timeout_seconds") == pytest.approx(840.0)


def test_custom_run_dir_index_attach_budget_override_wall_vs_budget_and_remote_will_publish(tmp_path):
    import os
    import sys
    import time

    # 1. Custom --run-dir OUTSIDE runs/ is indexed and discoverable by attach --session and pull --session!
    cust_sess, cust_hw = _good_a100_session_and_hw("sess-custom-dir")
    fake_cust_launch = _DetachFakeRunner(session_info=cust_sess, hw=cust_hw, active_before_alloc=False)
    rc_launch = colab.run_colab_pipeline(
        model="org/m",
        run_dir="custom_experiments/exp1",
        session_name="sess-custom-dir",
        detach=True,
        no_publish=True,
        self_unassign=False,
        repo_root=tmp_path,
        runner=fake_cust_launch,
    )
    assert rc_launch == 0
    assert (tmp_path / "custom_experiments/exp1/colab_session.json").is_file()
    found_path, found_rec = colab.find_session_record(tmp_path, session_name="sess-custom-dir")
    assert found_path == (tmp_path / "custom_experiments/exp1/colab_session.json").resolve()
    assert isinstance(found_rec, dict) and found_rec["pull_artifacts"] is True

    # Pull by --session alone inherits pull_artifacts=True and targets custom_experiments/exp1!
    fake_cust_pull = _DetachFakeRunner(
        session_info=cust_sess,
        hw=cust_hw,
        remote_status_json={"state": "finished", "exit_code": 0, "remote_run_dir": "/content/ablator/custom_experiments/exp1"},
    )
    assert colab.colab_pull(session_name="sess-custom-dir", repo_root=tmp_path, runner=fake_cust_pull) == 0
    pull_c = [c for c in fake_cust_pull.calls if c[0] == "pull_run_dir"]
    assert pull_c and pull_c[-1][3] is True
    assert Path(pull_c[-1][2]) == (tmp_path / "custom_experiments/exp1").resolve()

    # 2. attach --cu-budget override on a non-budget run that preserved unpublished weights MUST NOT
    #    destroy weights (with pull_artifacts=False, neither touches pull_done nor stops VM; with
    #    pull_artifacts=None, upgrades pull to rescue weights first!).
    pres_ov_dir = tmp_path / "runs/m/pres-override"
    pres_ov_dir.mkdir(parents=True)
    (pres_ov_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-pres-ov",
                "model": "org/m",
                "run_dir": "runs/m/pres-override",
                "detached": True,
                "self_unassign": True,
                "will_publish": True,
                "cu_budget": None,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    pov_sess, pov_hw = _good_a100_session_and_hw("sess-pres-ov")

    class _PreservedOverrideRunner(_DetachFakeRunner):
        def usage(self):
            # Over the attach override --cu-budget=50 (spent=100 >= 50).
            return colab.ColabUsage(balance_cu=900.0, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

    r_pov_nopull = _PreservedOverrideRunner(
        session_info=pov_sess,
        hw=pov_hw,
        remote_rc=124,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "reason": "max_wall_seconds_exceeded",
            "cu_budget_enforced": False,
            "max_wall_bound_by_budget": False,
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/pres-override",
        },
    )
    rc_pov_np = colab.colab_attach(
        session_name="sess-pres-ov",
        cu_budget=50.0,
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pov_nopull,
    )
    assert rc_pov_np == 124
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_pov_nopull.calls)
    assert not any(c[0] == "stop_session" for c in r_pov_nopull.calls), "attach --cu-budget must NOT destroy preserved weights"

    # With pull_artifacts=None, attach rescues weights (pull_artifacts=True) before stopping!
    r_pov_rescue = _PreservedOverrideRunner(
        session_info=pov_sess,
        hw=pov_hw,
        remote_rc=124,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "reason": "max_wall_seconds_exceeded",
            "cu_budget_enforced": False,
            "max_wall_bound_by_budget": False,
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/pres-override",
        },
    )
    assert colab.colab_attach(
        session_name="sess-pres-ov",
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pov_rescue,
    ) == 124
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in r_pov_rescue.calls)

    # 3. --cu-budget 1000 + shorter --max-wall-hours 2 sets max_wall_bound_by_budget=False so a wall timeout
    #    during publish still holds for budgeted recovery instead of immediately unassigning!
    fake_pkg = tmp_path / "fake_site_r9"
    remote_run_dir = tmp_path / "run_r9"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"

    u_wb = tmp_path / "unassigned_wb.flag"
    _install_fake_colab_pkgs(fake_pkg, u_wb)
    rc_wb = tmp_path / "rc_wb"
    st_wb = tmp_path / "st_wb.json"
    pd_wb = tmp_path / "pd_wb"
    driver_wb = tmp_path / "driver_wb.sh"
    driver_wb.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    driver_wb.chmod(0o700)
    script_wb = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-wall-under-bud",
        driver_script_path=str(driver_wb),
        log_file=str(tmp_path / "job_wb.log"),
        rc_file=str(rc_wb),
        pid_file=str(tmp_path / "pid_wb"),
        pid_meta_file=str(tmp_path / "pid_meta_wb.json"),
        env_file=str(tmp_path / "env_wb"),
        status_file=str(st_wb),
        pull_in_progress_file=str(tmp_path / "pip_wb"),
        pull_in_progress_dir=str(tmp_path / "pip_wb.d"),
        pull_done_file=str(pd_wb),
        budget_stop_file=str(tmp_path / "bs_wb"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        max_wall_seconds=0.4,
        budget_hard_wall_seconds=15.0,
        will_publish=True,
        cu_budget_enforced=True,
        max_wall_bound_by_budget=False,
    )
    runner_wb = tmp_path / "runner_wb.py"
    runner_wb.write_text(script_wb, encoding="utf-8")
    p_wb = subprocess.Popen(
        [sys.executable, str(runner_wb)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_wb.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_wb.is_file()
        time.sleep(0.8)
        assert not u_wb.exists(), "Shorter --max-wall-hours under --cu-budget must hold for recovery!"
        st_wb_obj = json.loads(st_wb.read_text(encoding="utf-8"))
        assert st_wb_obj["preserved_for_publish_recovery"] is True
        assert st_wb_obj["max_wall_bound_by_budget"] is False
        assert st_wb_obj["will_publish"] is True
        pd_wb.write_text("1", encoding="utf-8")
        p_wb.wait(timeout=8.0)
        assert p_wb.returncode == 0
        assert u_wb.is_file()
    finally:
        if p_wb.poll() is None:
            p_wb.kill()
            p_wb.wait(timeout=5)

    # 4. Attach without local session record uses remote status JSON will_publish=True so a completed published
    #    run does NOT unnecessarily upgrade to pulling 60GB of already-published weights!
    norec_pub_sess, norec_pub_hw = _good_a100_session_and_hw("sess-norec-pub")
    fake_norec_pub = _DetachFakeRunner(
        session_info=norec_pub_sess,
        hw=norec_pub_hw,
        remote_rc=0,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "will_publish": True,
            "discard_artifacts": False,
            "remote_run_dir": "/content/ablator/runs/m/norec-pub",
        },
    )
    assert colab.colab_attach(
        session_name="sess-norec-pub", poll_seconds=0.0, repo_root=tmp_path, runner=fake_norec_pub
    ) == 0
    pull_np_calls = [c for c in fake_norec_pub.calls if c[0] == "pull_run_dir"]
    assert pull_np_calls and pull_np_calls[-1][3] is False

    # 5. Completion-time --cu-budget overage on a normally finished (rc=0) non-publish run with
    #    --no-pull-artifacts MUST NOT destroy unrecovered weights (must neither touch pull_done nor stop VM)!
    keep_ov_dir = tmp_path / "runs/m/keep-ov"
    keep_ov_dir.mkdir(parents=True)
    (keep_ov_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-keep-ov",
                "model": "org/m",
                "run_dir": "runs/m/keep-ov",
                "detached": True,
                "self_unassign": False,
                "keep_session": True,
                "will_publish": False,
                "pull_artifacts": True,
                "cu_budget": None,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    kov_sess, kov_hw = _good_a100_session_and_hw("sess-keep-ov")
    r_kov = _PreservedOverrideRunner(
        session_info=kov_sess,
        hw=kov_hw,
        remote_rc=0,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "remote_run_dir": "/content/ablator/runs/m/keep-ov",
        },
    )
    assert colab.colab_attach(
        session_name="sess-keep-ov",
        cu_budget=50.0,
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_kov,
    ) == 124
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_kov.calls)
    assert not any(c[0] == "stop_session" for c in r_kov.calls)

    # 6. _is_remote_job_finished treats state="finalizing" as NOT yet finished even when preserved_for_publish_recovery=True,
    #    AND kernel runner retains a pull_done written during Drive backup instead of deleting it after backup!
    assert colab._is_remote_job_finished(
        fake_norec_pub,
        "sess-norec-pub",
        {"state": "finalizing", "preserved_for_publish_recovery": True},
    ) is False

    u_drv_pd = tmp_path / "unassigned_drv_pd.flag"
    _install_fake_colab_pkgs(fake_pkg, u_drv_pd)
    pd_drv_ack = tmp_path / "pd_drv_ack"
    driver_fail_drv = tmp_path / "driver_fail_drv.sh"
    driver_fail_drv.write_text("#!/usr/bin/env bash\nexit 2\n", encoding="utf-8")
    driver_fail_drv.chmod(0o700)
    # Simulate a client writing pull_done WHILE Drive backup is executing after the driver already exited!
    script_drv_ack = (
        colab.build_remote_kernel_runner_script(
            remote_run_dir=str(remote_run_dir),
            session_name="sess-drv-ack",
            driver_script_path=str(driver_fail_drv),
            log_file=str(tmp_path / "job_drv_ack.log"),
            rc_file=str(tmp_path / "rc_drv_ack"),
            pid_file=str(tmp_path / "pid_drv_ack"),
            pid_meta_file=str(tmp_path / "pid_meta_drv_ack.json"),
            env_file=str(tmp_path / "env_drv_ack"),
            status_file=str(tmp_path / "st_drv_ack.json"),
            pull_in_progress_file=str(tmp_path / "pip_drv_ack"),
            pull_in_progress_dir=str(tmp_path / "pip_drv_ack.d"),
            pull_done_file=str(pd_drv_ack),
            budget_stop_file=str(tmp_path / "bs_drv_ack"),
            self_unassign=True,
            self_unassign_grace_seconds=0,
            pull_in_progress_max_seconds=0,
            recovery_hold_seconds=30.0,
            drive_backup_dir=str(tmp_path / "drv_ack_backup"),
            will_publish=True,
            cu_budget_enforced=False,
        ).replace(
            "_backup_lightweight_artifacts(src_dir, target, excludes, log_file)",
            f"Path({str(pd_drv_ack)!r}).write_text('1', encoding='utf-8'); "
            "_backup_lightweight_artifacts(src_dir, target, excludes, log_file)",
        )
    )
    runner_drv_ack = tmp_path / "runner_drv_ack.py"
    runner_drv_ack.write_text(script_drv_ack, encoding="utf-8")
    t_ack0 = time.monotonic()
    p_ack = subprocess.run([sys.executable, str(runner_drv_ack)], capture_output=True, text=True, env=env, timeout=10, check=False)
    assert p_ack.returncode == 0, p_ack.stderr
    assert time.monotonic() - t_ack0 < 6.0, "Runner lost pull_done acknowledgment written during Drive backup!"
    assert u_drv_pd.is_file()


def test_finalization_budget_overage_and_attach_no_self_unassign_stop_on_exit(tmp_path, monkeypatch, capsys):
    # 1. Budget overage detected DURING monitor_remote_job Drive finalization after driver exited 0
    #    MUST NOT touch REMOTE_BUDGET_STOP_FILE, MUST NOT send SIGTERM, MUST preserve exit_code=0,
    #    and in colab_attach with pull_artifacts=False MUST preserve unrecovered weights (no pull_done, no stop)!
    fin_status = {
        "execution_mode": "kernel",
        "state": "finalizing",
        "exit_code": 0,
        "reason": "completed",
        "will_publish": False,
        "remote_run_dir": "/content/ablator/runs/m/fin-ov",
    }

    class _FinalizingOverBudgetRunner(_DetachFakeRunner):
        def __init__(self, *, finish_after_polls: int | None = 2, **kw):
            super().__init__(**kw)
            self.finish_after_polls = finish_after_polls
            self.finalizing_polls = 0
            self.budget_stop_cmds: list[str] = []

        def usage(self):
            return colab.ColabUsage(balance_cu=900.0, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            # Driver exited (alive=0), RC file not written yet because Drive backup is finalizing.
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if colab.REMOTE_BUDGET_STOP_FILE in remote_cmd or (stdin_text and "SIGTERM" in stdin_text):
                self.budget_stop_cmds.append(remote_cmd)
            if "__ST__:" in remote_cmd:
                self.finalizing_polls += 1
                if self.finish_after_polls is not None and self.finalizing_polls > self.finish_after_polls:
                    return subprocess.CompletedProcess(args=[], returncode=0, stdout="__RC__:0\n", stderr="")
                return subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=f"__ST__:{json.dumps(fin_status)}\n",
                    stderr="",
                )
            if "__ABLATOR_HAS_ARTIFACTS__" in remote_cmd:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="__ABLATOR_HAS_ARTIFACTS__\n", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    fin_sess, fin_hw = _good_a100_session_and_hw("sess-fin-ov")
    r_fin_mon = _FinalizingOverBudgetRunner(session_info=fin_sess, hw=fin_hw, remote_status_json=fin_status)
    rc_fm, exc_fm = colab.monitor_remote_job(
        r_fin_mon,
        "sess-fin-ov",
        local_log_path=tmp_path / "fin_mon.log",
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        stream_to_stdout=False,
    )
    assert (rc_fm, exc_fm) == (0, True), "Finalization budget overage must preserve real exit_code=0"
    assert r_fin_mon.finalizing_polls == 3, "Must wait for Drive finalization to write __RC__ before returning"
    assert not r_fin_mon.budget_stop_cmds, "Finalization budget overage must not write budget_stop or send SIGTERM"

    # Also verify hung finalization reaching finalize_timeout_seconds returns (0, True) cleanly without killing.
    r_fin_hung = _FinalizingOverBudgetRunner(
        finish_after_polls=None, session_info=fin_sess, hw=fin_hw, remote_status_json=fin_status
    )
    assert colab.monitor_remote_job(
        r_fin_hung,
        "sess-fin-ov",
        local_log_path=tmp_path / "fin_hung.log",
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        finalize_timeout_seconds=0.0,
        stream_to_stdout=False,
    ) == (0, True)
    assert not r_fin_hung.budget_stop_cmds

    fin_dir = tmp_path / "runs/m/fin-ov"
    fin_dir.mkdir(parents=True)
    (fin_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-fin-ov",
                "model": "org/m",
                "run_dir": "runs/m/fin-ov",
                "detached": True,
                "self_unassign": False,
                "will_publish": False,
                "pull_artifacts": True,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    r_fin_att = _FinalizingOverBudgetRunner(session_info=fin_sess, hw=fin_hw, remote_status_json=fin_status)
    assert colab.colab_attach(
        session_name="sess-fin-ov",
        cu_budget=50.0,
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_fin_att,
    ) == 124
    assert not r_fin_att.budget_stop_cmds
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_fin_att.calls)
    assert not any(c[0] == "stop_session" for c in r_fin_att.calls)
    rec_fin = json.loads((fin_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_fin["remote_exit_code"] == 0
    assert rec_fin["cu_budget_exceeded"] is True
    assert rec_fin["session_preserved_for_pull_recovery"] is True

    # 1b. Even if monitor_remote_job returns (124, True) before reading __ST__ (e.g. first finalization SSH poll failed),
    #     colab_attach reconciles exit_code=0 from remote status JSON and protects unrecovered weights!
    r_fin_rec = _FinalizingOverBudgetRunner(session_info=fin_sess, hw=fin_hw, remote_status_json=fin_status)
    with monkeypatch.context() as mp:
        mp.setattr(colab, "monitor_remote_job", lambda *a, **kw: (124, True))
        assert colab.colab_attach(
            session_name="sess-fin-ov",
            cu_budget=50.0,
            pull_artifacts=False,
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_fin_rec,
        ) == 124
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_fin_rec.calls)
    assert not any(c[0] == "stop_session" for c in r_fin_rec.calls)
    rec_fin_rec = json.loads((fin_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_fin_rec["remote_exit_code"] == 0

    # 2. colab_attach on a --no-self-unassign session MUST NOT stop the VM unless --stop-on-exit is explicitly passed
    #    (both for normal completion and for preserved_for_publish_recovery after pulling weights)!
    ns_dir = tmp_path / "runs/m/ns-attach"
    ns_dir.mkdir(parents=True)
    (ns_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-ns-att",
                "model": "org/m",
                "run_dir": "runs/m/ns-attach",
                "detached": True,
                "self_unassign": False,
                "keep_session": False,
                "will_publish": False,
                "pull_artifacts": True,
            }
        ),
        encoding="utf-8",
    )
    ns_sess, ns_hw = _good_a100_session_and_hw("sess-ns-att")
    capsys.readouterr()
    r_ns_nostop = _DetachFakeRunner(session_info=ns_sess, hw=ns_hw, remote_rc=0)
    assert colab.colab_attach(
        session_name="sess-ns-att",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_ns_nostop,
    ) == 0
    assert not any(c[0] == "stop_session" for c in r_ns_nostop.calls), (
        "--no-self-unassign session must remain running when attach is invoked without --stop-on-exit"
    )
    ns_err = capsys.readouterr().err
    assert "--no-self-unassign" in ns_err and "--stop-on-exit" in ns_err

    # Preserved publish failure on a --no-self-unassign session also respects stop_on_exit=False.
    r_ns_pubfail = _DetachFakeRunner(
        session_info=ns_sess,
        hw=ns_hw,
        remote_rc=1,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "exit_code": 1,
            "reason": "driver_failed",
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/ns-attach",
        },
    )
    assert colab.colab_attach(
        session_name="sess-ns-att",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_ns_pubfail,
    ) == 1
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in r_ns_pubfail.calls)
    assert not any(c[0] == "stop_session" for c in r_ns_pubfail.calls)

    # With explicit --stop-on-exit, attach DOES stop the --no-self-unassign session after pulling artifacts.
    r_ns_stop = _DetachFakeRunner(session_info=ns_sess, hw=ns_hw, remote_rc=0)
    assert colab.colab_attach(
        session_name="sess-ns-att",
        stop_on_exit=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_ns_stop,
    ) == 0
    assert ("stop_session", "sess-ns-att") in r_ns_stop.calls


def test_drive_finalizing_pull_fail_and_three_state_artifact_probe(tmp_path, monkeypatch, capsys):
    # 1. If local pull fails while remote status is still `state="finalizing"` (Drive backup/flush in progress),
    #    even when publish succeeded (`has_unpublished_weights=False`) and budget was exceeded, attach MUST NOT
    #    stop the VM mid-flush so logs/reports can still complete their Drive backup!
    fin_pub_dir = tmp_path / "runs/m/fin-pub"
    fin_pub_dir.mkdir(parents=True)
    (fin_pub_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-fin-pub",
                "model": "org/m",
                "run_dir": "runs/m/fin-pub",
                "detached": True,
                "self_unassign": True,
                "will_publish": True,
                "pull_artifacts": False,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    fp_sess, fp_hw = _good_a100_session_and_hw("sess-fin-pub")
    r_fp = _DetachFakeRunner(
        session_info=fp_sess,
        hw=fp_hw,
        remote_rc=0,
        fail_pull=True,
        remote_status_json={
            "execution_mode": "kernel",
            "state": "finalizing",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/fin-pub",
        },
    )
    capsys.readouterr()
    with monkeypatch.context() as mp:
        mp.setattr(colab, "monitor_remote_job", lambda *a, **kw: (0, True))
        assert colab.colab_attach(
            session_name="sess-fin-pub",
            cu_budget=50.0,
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_fp,
        ) == 1
    assert not any(c[0] == "stop_session" for c in r_fp.calls), "Must not stop VM mid-Drive-flush when pull failed"
    assert "Drive backup is still finalizing" in capsys.readouterr().err

    # 2. _probe_remote_exported_artifacts is 3-state (True / False / None):
    #    SSH failure during artifact probe fails CLOSED (`None`), protecting weights on failed publish!
    probe_dir = tmp_path / "runs/m/probe-fail"
    probe_dir.mkdir(parents=True)
    (probe_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-probe-fail",
                "model": "org/m",
                "run_dir": "runs/m/probe-fail",
                "detached": True,
                "self_unassign": True,
                "will_publish": True,
                "pull_artifacts": False,
            }
        ),
        encoding="utf-8",
    )
    pf_sess, pf_hw = _good_a100_session_and_hw("sess-probe-fail")

    class _ProbeErrorRunner(_DetachFakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_HAS_ARTIFACTS__" in remote_cmd:
                return subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="ssh glitch")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_pe = _ProbeErrorRunner(
        session_info=pf_sess,
        hw=pf_hw,
        remote_rc=1,
        remote_status_json={
            "state": "finished",
            "exit_code": 1,
            "reason": "driver_failed",
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/probe-fail",
        },
    )
    assert colab._probe_remote_exported_artifacts(r_pe, "sess-probe-fail", "/content/ablator/runs/m/probe-fail") is None
    assert colab.colab_attach(
        session_name="sess-probe-fail",
        pull_artifacts=False,
        stop_on_exit=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pe,
    ) == 1
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_pe.calls)
    assert not any(c[0] == "stop_session" for c in r_pe.calls)

    # 3. When SSH explicitly confirms `__ABLATOR_NO_ARTIFACTS__` on `--keep-session --no-publish` (non-export run),
    #    attach does NOT emit misleading "unpublished weights remain" warning and touches pull_done cleanly!
    noart_dir = tmp_path / "runs/m/noart"
    noart_dir.mkdir(parents=True)
    (noart_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-noart",
                "model": "org/m",
                "run_dir": "runs/m/noart",
                "detached": True,
                "self_unassign": False,
                "keep_session": True,
                "will_publish": False,
                "pull_artifacts": False,
            }
        ),
        encoding="utf-8",
    )
    na_sess, na_hw = _good_a100_session_and_hw("sess-noart")

    class _NoArtifactsRunner(_DetachFakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_NO_ARTIFACTS__" in remote_cmd:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="__ABLATOR_NO_ARTIFACTS__\n", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    capsys.readouterr()
    r_na = _NoArtifactsRunner(
        session_info=na_sess,
        hw=na_hw,
        remote_rc=0,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "remote_run_dir": "/content/ablator/runs/m/noart",
        },
    )
    assert colab._probe_remote_exported_artifacts(r_na, "sess-noart", "/content/ablator/runs/m/noart") is False
    assert colab.colab_attach(
        session_name="sess-noart",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_na,
    ) == 0
    na_err = capsys.readouterr().err
    assert "unpublished weights remain" not in na_err
    assert any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_na.calls)
    assert not any(c[0] == "stop_session" for c in r_na.calls)


def test_pull_unpublished_recovery_remote_self_unassign_finalize_unassign_and_detach_scrub(
    tmp_path, monkeypatch, capsys
):
    # 1. colab_pull WITHOUT a local session record on a completed `--detach --no-publish --no-self-unassign` run
    #    MUST automatically include unpublished exported weights AND fall back to remote status `self_unassign=False`
    #    to touch REMOTE_PULL_DONE_FILE and release the kernel recovery hold!
    rp_sess, rp_hw = _good_a100_session_and_hw("sess-r13-norec")
    r_rp = _DetachFakeRunner(
        session_info=rp_sess,
        hw=rp_hw,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "self_unassign": False,
            "discard_artifacts": False,
            "remote_run_dir": "/content/ablator/runs/m/r13-norec",
        },
    )
    assert colab.colab_pull(session_name="sess-r13-norec", repo_root=tmp_path, runner=r_rp) == 0
    pull_calls = [c for c in r_rp.calls if c[0] == "pull_run_dir"]
    assert pull_calls and pull_calls[-1][3] is True, "Default recovery pull must include unpublished weights"
    assert any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_rp.calls), (
        "Must touch pull_done using remote status self_unassign=False when local record is absent"
    )

    # 1b. Explicitly passing --no-pull-artifacts (pull_artifacts=False) on that completed --no-publish session
    #     MUST NOT touch pull_done AND MUST emit an explicit warning that unpublished weights remain on the VM!
    capsys.readouterr()
    r_rp_excl = _DetachFakeRunner(
        session_info=rp_sess,
        hw=rp_hw,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "self_unassign": False,
            "discard_artifacts": False,
            "remote_run_dir": "/content/ablator/runs/m/r13-norec",
        },
    )
    assert colab.colab_pull(
        session_name="sess-r13-norec", pull_artifacts=False, repo_root=tmp_path, runner=r_rp_excl
    ) == 0
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_rp_excl.calls)
    assert "pull excluded exported weights" in capsys.readouterr().err

    # 2. If the VM self-unassigns during monitor_remote_job finalization AFTER finalizing_exit_code (e.g. 124)
    #    is already known from __ST__:, monitor_remote_job returns (124, True) instead of raising RuntimeError!
    class _SelfUnassignedDuringFinalizationRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.recheck_calls = 0

        def usage(self):
            return colab.ColabUsage(balance_cu=900.0, rate_cu_per_hour=10.0, active_assignments=0, raw_output="")

        def sessions(self):
            return []

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ST__:" in remote_cmd:
                self.recheck_calls += 1
                if self.recheck_calls == 1:
                    st = {
                        "execution_mode": "kernel",
                        "state": "finalizing",
                        "exit_code": 124,
                        "reason": "max_wall_seconds_exceeded",
                        "max_wall_bound_by_budget": True,
                    }
                    return subprocess.CompletedProcess(args=[], returncode=0, stdout=f"__ST__:{json.dumps(st)}\n", stderr="")
                return subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="connection refused")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_fin_gone = _SelfUnassignedDuringFinalizationRunner(session_info=rp_sess, hw=rp_hw)
    assert colab.monitor_remote_job(
        r_fin_gone,
        "sess-r13-norec",
        local_log_path=tmp_path / "fin_gone.log",
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        stream_to_stdout=False,
    ) == (124, True)

    # 3. Detached launch failing AFTER uploading REMOTE_ENV_FILE (e.g. launch_kernel_runner fails) MUST run
    #    verified credential scrub BEFORE calling stop_session!
    monkeypatch.setenv("HF_TOKEN", "hf_r13_detach_secret")
    ds_sess, ds_hw = _good_a100_session_and_hw("sess-det-scrub")
    r_det_fail = _DetachFakeRunner(
        session_info=ds_sess,
        hw=ds_hw,
        fail_kernel_launch=True,
        active_before_alloc=False,
    )
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/det-fail-scrub",
        session_name="sess-det-scrub",
        detach=True,
        hf_token_all_phases=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_det_fail,
    ) == 1
    scrub_idx = next(
        i for i, c in enumerate(r_det_fail.calls) if c[0] == "ssh_run" and "rm -f" in c[2] and colab.REMOTE_ENV_FILE in c[2]
    )
    stop_idx = next(i for i, c in enumerate(r_det_fail.calls) if c == ("stop_session", "sess-det-scrub"))
    assert scrub_idx < stop_idx, "Credential scrub MUST run BEFORE stop_session on failed detached launch"
    rec_df = json.loads((tmp_path / "runs/test/det-fail-scrub/colab_session.json").read_text(encoding="utf-8"))
    assert rec_df["env_scrub_verified"] is True


def test_tail_probe_non_ablator_guard_normal_poll_unassign_and_missing_rc_terminal_status(
    tmp_path, monkeypatch
):
    import sys
    from datetime import datetime, timedelta, timezone

    # 1. _probe_remote_job_state reads only a bounded tail via seek (NOT read_bytes()) and reports exact log_bytes!
    big_log = tmp_path / "big_job.log"
    lines_data = [f"line-{i:06d} " + ("x" * 120) for i in range(4000)]
    big_log.write_text("\n".join(lines_data) + "\n", encoding="utf-8")
    expected_size = big_log.stat().st_size

    captured_probe_scripts: list[str] = []

    class _LocalProbeExecRunner:
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            assert stdin_text is not None
            captured_probe_scripts.append(stdin_text)
            script = stdin_text.replace(repr(colab.REMOTE_LOG_FILE), repr(str(big_log)))
            script = script.replace(repr(colab.REMOTE_PID_FILE), repr(str(tmp_path / "no_pid")))
            script = script.replace(repr(colab.REMOTE_RC_FILE), repr(str(tmp_path / "no_rc")))
            script = script.replace(repr(colab.REMOTE_STATUS_FILE), repr(str(tmp_path / "no_st")))
            return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)

    probe_out = colab._probe_remote_job_state(_LocalProbeExecRunner(), "sess-tail", log_tail_lines=5)
    assert probe_out["log_bytes"] == expected_size
    assert probe_out["log_tail"].splitlines() == lines_data[-5:]
    assert captured_probe_scripts and "read_bytes()" not in captured_probe_scripts[0] and ".seek(" in captured_probe_scripts[0]

    # 2. _resolve_target_session MUST NOT auto-target an unrelated non-ablator session when --session is omitted!
    nb_sess, nb_hw = _good_a100_session_and_hw("my-personal-notebook")
    r_nb = _DetachFakeRunner(session_info=nb_sess, hw=nb_hw)
    with pytest.raises(RuntimeError, match="does not appear to be an ablator session"):
        colab.colab_stop(repo_root=tmp_path, runner=r_nb)
    assert not any(c[0] == "stop_session" for c in r_nb.calls)

    # An `ablator-*` session IS auto-targeted cleanly when it is the single active session.
    ab_sess, ab_hw = _good_a100_session_and_hw("ablator-a100-12281200-abcd1234")
    r_ab = _DetachFakeRunner(session_info=ab_sess, hw=ab_hw)
    assert colab.colab_stop(repo_root=tmp_path, runner=r_ab) == 0
    assert ("stop_session", "ablator-a100-12281200-abcd1234") in r_ab.calls

    # 3. Normal poll loop VM disappearance under CU budget overage returns (124, True), AND colab_attach
    #    infers budget-wall cutoff (exit code 124) when VM self-unassigns between polls after max_wall_bound_by_budget!
    class _DisappearedOverBudgetRunner(_DetachFakeRunner):
        def usage(self):
            return colab.ColabUsage(balance_cu=900.0, rate_cu_per_hour=10.0, active_assignments=0, raw_output="")

        def sessions(self):
            return []

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=255, stdout=b"", stderr=b"connection refused")

    assert colab.monitor_remote_job(
        _DisappearedOverBudgetRunner(session_info=ab_sess, hw=ab_hw),
        "sess-gone-bud",
        local_log_path=tmp_path / "gone_bud.log",
        poll_seconds=0.0,
        usage_poll_seconds=300.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        stream_to_stdout=False,
    ) == (124, True)

    wall_dir = tmp_path / "runs/m/wall-gone"
    wall_dir.mkdir(parents=True)
    started_past = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    (wall_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-wall-gone",
                "model": "org/m",
                "run_dir": "runs/m/wall-gone",
                "detached": True,
                "self_unassign": True,
                "started_at": started_past,
                "max_wall_seconds": 3600.0,
                "max_wall_bound_by_budget": True,
                "cu_budget": 100.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    wg_sess, wg_hw = _good_a100_session_and_hw("sess-wall-gone")

    class _DisappearedAfterWallRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.sess_calls = 0

        def usage(self):
            # Spent 94 CU (< 100 CU due to 5% safety margin on max_wall_bound_by_budget).
            return colab.ColabUsage(balance_cu=906.0, rate_cu_per_hour=10.0, active_assignments=0, raw_output="")

        def sessions(self):
            self.sess_calls += 1
            # Active on initial _resolve_target_session, then gone when monitor polls!
            return [self.session_info] if self.sess_calls == 1 else []

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=255, stdout=b"", stderr=b"connection refused")

    r_wg = _DisappearedAfterWallRunner(session_info=wg_sess, hw=wg_hw)
    assert colab.colab_attach(
        session_name="sess-wall-gone",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_wg,
    ) == 124
    rec_wg = json.loads((wall_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_wg["remote_exit_code"] == 124
    assert rec_wg["cu_budget_exceeded"] is True
    assert rec_wg["session_lost_on_server"] is True
    assert "finished_at" in rec_wg

    # 4. Terminal kernel status JSON (state="preserved_for_publish_recovery", exit_code=2) when REMOTE_RC_FILE
    #    failed to write (e.g. ENOSPC) MUST return (2, False) promptly instead of hanging or raising RuntimeError!
    fresh_ts = datetime.now(timezone.utc).isoformat()

    class _MissingRcTerminalStatusRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.st_polls = 0
            self.recheck_cmds: list[str] = []

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ST__:" in remote_cmd:
                self.recheck_cmds.append(remote_cmd)
                self.st_polls += 1
                st = {
                    "execution_mode": "kernel",
                    "state": "preserved_for_publish_recovery",
                    "exit_code": 2,
                    "reason": "driver_failed",
                    "updated_at": fresh_ts,
                }
                return subprocess.CompletedProcess(args=[], returncode=0, stdout=f"__ST__:{json.dumps(st)}\n", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_norc = _MissingRcTerminalStatusRunner(session_info=ab_sess, hw=ab_hw)
    assert colab.monitor_remote_job(
        r_norc,
        "ablator-a100-12281200-abcd1234",
        local_log_path=tmp_path / "norc.log",
        poll_seconds=0.0,
        stream_to_stdout=False,
    ) == (2, False)
    assert r_norc.st_polls == 2

    # 5. colab_pull creates per-pull marker BEFORE reading REMOTE_STATUS_FILE (no pre-marker status race)!
    r_ord = _DetachFakeRunner(
        session_info=ab_sess,
        hw=ab_hw,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "will_publish": False,
            "self_unassign": False,
            "remote_run_dir": "/content/ablator/runs/m/ord",
        },
    )
    assert colab.colab_pull(session_name="ablator-a100-12281200-abcd1234", repo_root=tmp_path, runner=r_ord) == 0
    mk_idx = next(i for i, c in enumerate(r_ord.calls) if c[0] == "ssh_run" and f"touch {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2])
    st_idx = next(i for i, c in enumerate(r_ord.calls) if c[0] == "ssh_run" and colab.REMOTE_STATUS_FILE in c[2])
    assert mk_idx < st_idx, "Per-pull marker MUST be created before reading REMOTE_STATUS_FILE"

    # 6. Budget-wall cutoff inference anchors to `detached_at` (when kernel runner started counting max_wall_seconds),
    #    NOT pre-allocation `started_at`: if `started_at` exceeds max_wall_seconds due to setup time while `detached_at`
    #    is well within budget, preemption MUST record rc=1 + error (NOT false 124 / cu_budget_exceeded)!
    preempt_dir = tmp_path / "runs/m/preempt-setup"
    preempt_dir.mkdir(parents=True)
    (preempt_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-preempt-setup",
                "model": "org/m",
                "run_dir": "runs/m/preempt-setup",
                "detached": True,
                "self_unassign": True,
                "started_at": (datetime.now(timezone.utc) - timedelta(minutes=65)).isoformat(),
                "detached_at": (datetime.now(timezone.utc) - timedelta(minutes=50)).isoformat(),
                "max_wall_seconds": 3600.0,
                "max_wall_bound_by_budget": True,
                "cu_budget": 100.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    ps_sess, ps_hw = _good_a100_session_and_hw("sess-preempt-setup")
    r_ps = _DisappearedAfterWallRunner(session_info=ps_sess, hw=ps_hw)
    assert colab.colab_attach(
        session_name="sess-preempt-setup",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_ps,
    ) == 1
    rec_ps = json.loads((preempt_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_ps["remote_exit_code"] is None
    assert rec_ps["exit_code_unknown"] is True
    assert rec_ps["cu_budget_exceeded"] is False
    assert "no longer active" in rec_ps["error"]

    # Naive ISO timestamp (without tzinfo) in detached_at/started_at is normalized to UTC cleanly!
    naive_dir = tmp_path / "runs/m/wall-naive"
    naive_dir.mkdir(parents=True)
    naive_past = (datetime.now(timezone.utc) - timedelta(hours=2)).replace(tzinfo=None).isoformat()
    (naive_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-wall-naive",
                "model": "org/m",
                "run_dir": "runs/m/wall-naive",
                "detached": True,
                "self_unassign": True,
                "detached_at": naive_past,
                "max_wall_seconds": 3600.0,
                "max_wall_bound_by_budget": True,
                "cu_budget": 100.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    nv_sess, nv_hw = _good_a100_session_and_hw("sess-wall-naive")
    assert colab.colab_attach(
        session_name="sess-wall-naive",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=_DisappearedAfterWallRunner(session_info=nv_sess, hw=nv_hw),
    ) == 124
    rec_nv = json.loads((naive_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_nv["remote_exit_code"] == 124
    assert rec_nv["cu_budget_exceeded"] is True

    # And finalization recheck checks `-s` (non-empty RC) rather than `-f`, so empty RC falls through to __ST__!
    assert any(f"[ -s {colab.REMOTE_RC_FILE} ]" in cmd for cmd in r_norc.recheck_cmds)


def test_preserved_attach_defers_stop_naive_hb_detach_keep_warning_and_stale_flags_cleared(
    tmp_path, monkeypatch, capsys
):
    from datetime import datetime, timezone

    # 1. On preserved_for_publish_recovery with self_unassign=True and stop_on_exit=False, attach touches
    #    pull_done and does NOT eagerly call stop_session (so concurrent recovery pulls are not killed mid-transfer),
    #    AND clears any stale session_lost_on_server / exit_code_unknown / error keys on completion!
    pr_dir = tmp_path / "runs/m/pr-coord"
    pr_dir.mkdir(parents=True)
    (pr_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-pr-coord",
                "model": "org/m",
                "run_dir": "runs/m/pr-coord",
                "detached": True,
                "self_unassign": True,
                "will_publish": True,
                "pull_artifacts": False,
                "session_lost_on_server": True,
                "exit_code_unknown": True,
                "error": "stale transient API glitch",
            }
        ),
        encoding="utf-8",
    )
    pr_sess, pr_hw = _good_a100_session_and_hw("sess-pr-coord")
    r_pr = _DetachFakeRunner(
        session_info=pr_sess,
        hw=pr_hw,
        remote_rc=2,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "exit_code": 2,
            "reason": "driver_failed",
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/pr-coord",
        },
    )
    assert colab.colab_attach(
        session_name="sess-pr-coord",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pr,
    ) == 2
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in r_pr.calls)
    assert any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_pr.calls)
    assert not any(c[0] == "stop_session" for c in r_pr.calls), (
        "Must let kernel runner coordinate shutdown via pull_done + per-pull markers instead of eager stop_session"
    )
    rec_pr = json.loads((pr_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_pr["remote_exit_code"] == 2
    assert "session_lost_on_server" not in rec_pr
    assert "exit_code_unknown" not in rec_pr
    assert "error" not in rec_pr

    # 2. monitor_remote_job finalization handles naive ISO updated_at (no tzinfo) cleanly without TypeError!
    naive_now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    class _NaiveHeartbeatRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.n = 0

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ST__:" in remote_cmd:
                self.n += 1
                if self.n == 1:
                    st = {"execution_mode": "kernel", "state": "running", "updated_at": naive_now}
                    return subprocess.CompletedProcess(args=[], returncode=0, stdout=f"__ST__:{json.dumps(st)}\n", stderr="")
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="__RC__:0\n", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    assert colab.monitor_remote_job(
        _NaiveHeartbeatRunner(session_info=pr_sess, hw=pr_hw),
        "sess-pr-coord",
        local_log_path=tmp_path / "naive_hb.log",
        poll_seconds=0.0,
        stream_to_stdout=False,
    ) == (0, False)

    # 3. --detach --keep-session --hf-token-all-phases with failed launch_kernel_runner records
    #    kernel_launch_unconfirmed=True, token_possibly_resident=True, and emits CRITICAL SECURITY WARNING!
    monkeypatch.setenv("HF_TOKEN", "hf_r17_detach_keep_secret")
    dk_sess, dk_hw = _good_a100_session_and_hw("sess-det-keep-fail")
    r_dk = _DetachFakeRunner(
        session_info=dk_sess,
        hw=dk_hw,
        fail_kernel_launch=True,
        active_before_alloc=False,
    )
    capsys.readouterr()
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/det-keep-fail",
        session_name="sess-det-keep-fail",
        detach=True,
        keep_session=True,
        hf_token_all_phases=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_dk,
    ) == 1
    assert not any(c[0] == "stop_session" for c in r_dk.calls)
    rec_dk = json.loads((tmp_path / "runs/test/det-keep-fail/colab_session.json").read_text(encoding="utf-8"))
    assert rec_dk["kernel_launch_unconfirmed"] is True
    assert rec_dk["token_possibly_resident"] is True
    assert "CRITICAL SECURITY WARNING" in capsys.readouterr().err


def test_probe_timeout_attach_budget_clears_stale_flags_finite_validation_and_attach_pull_budget(
    tmp_path, capsys
):
    from datetime import datetime, timedelta, timezone

    # 1. _probe_remote_job_state catches TimeoutExpired/exceptions cleanly so multi-session colab_status continues.
    s1, hw1 = _good_a100_session_and_hw("ablator-timeout-1")
    s2, _hw2 = _good_a100_session_and_hw("ablator-healthy-2")

    class _MultiStatusTimeoutRunner(_DetachFakeRunner):
        def sessions(self):
            return [s1, s2]

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if session_name == "ablator-timeout-1":
                raise subprocess.TimeoutExpired(cmd="colab ssh", timeout=45)
            return subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps({"alive": True, "pid": 42, "runner_alive": True, "exit_code": None, "log_bytes": 12}),
                stderr="",
            )

    r_ms = _MultiStatusTimeoutRunner(session_info=s1, hw=hw1)
    st_res = colab._probe_remote_job_state(r_ms, "ablator-timeout-1")
    assert "ssh_error" in st_res and "timed out" in st_res["ssh_error"]
    capsys.readouterr()
    assert colab.colab_status(repo_root=tmp_path, runner=r_ms) == 0
    out_ms = capsys.readouterr().out
    assert "ablator-timeout-1" in out_ms and "probe_error:" in out_ms
    assert "ablator-healthy-2" in out_ms and "alive=True pid=42" in out_ms

    # 2. colab_attach budget-wall disappearance clears stale exit_code_unknown and error from prior transient failure!
    bw_sess, bw_hw = _good_a100_session_and_hw("sess-r18-bw-clear")
    bw_dir = tmp_path / "runs/m/bw-clear"
    bw_dir.mkdir(parents=True)
    old_det = (datetime.now(timezone.utc) - timedelta(seconds=3600)).isoformat()
    (bw_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r18-bw-clear",
                "run_dir": "runs/m/bw-clear",
                "detached": True,
                "detached_at": old_det,
                "max_wall_seconds": 1800.0,
                "max_wall_bound_by_budget": True,
                "cu_budget": 100.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
                "exit_code_unknown": True,
                "error": "prior transient disconnect",
            }
        ),
        encoding="utf-8",
    )

    class _DisappearBudgetClearRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.sess_calls = 0

        def sessions(self):
            self.sess_calls += 1
            return [self.session_info] if self.sess_calls == 1 else []

        def usage(self):
            # Below 100 CU so monitor_remote_job hits server disappearance -> attach infers budget-wall cutoff.
            return colab.ColabUsage(balance_cu=906.0, rate_cu_per_hour=10.0, active_assignments=0, raw_output="")

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=255, stdout=b"", stderr=b"connection refused")

    r_bw = _DisappearBudgetClearRunner(session_info=bw_sess, hw=bw_hw)
    assert colab.colab_attach(
        session_name="sess-r18-bw-clear", poll_seconds=0.0, repo_root=tmp_path, runner=r_bw
    ) == 124
    rec_bw = json.loads((bw_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_bw["remote_exit_code"] == 124
    assert rec_bw["cu_budget_exceeded"] is True
    assert "exit_code_unknown" not in rec_bw
    assert "error" not in rec_bw

    # 3. Non-finite float validation across detach options, compute_effective_max_wall_seconds, and colab_attach.
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            colab.compute_effective_max_wall_seconds(
                max_wall_hours=bad, cu_budget=None, rate_cu_per_hour=10.0, detach=True
            )
        with pytest.raises(ValueError, match="finite"):
            colab.compute_effective_max_wall_seconds(
                max_wall_hours=None, cu_budget=bad, rate_cu_per_hour=10.0, detach=True
            )
        with pytest.raises(ValueError, match="finite"):
            colab.run_colab_pipeline(
                model="org/m", detach=True, max_wall_hours=bad, discard_artifacts=True, dry_run=True, repo_root=tmp_path
            )
        with pytest.raises(ValueError, match="finite"):
            colab.run_colab_pipeline(
                model="org/m",
                detach=True,
                kernel_handshake_timeout=bad,
                discard_artifacts=True,
                dry_run=True,
                repo_root=tmp_path,
            )
        with pytest.raises(ValueError, match="finite"):
            colab.colab_attach(session_name="sess-r18-bw-clear", cu_budget=bad, repo_root=tmp_path, runner=r_bw)
        with pytest.raises(ValueError, match="finite"):
            colab.colab_attach(session_name="sess-r18-bw-clear", poll_seconds=bad, repo_root=tmp_path, runner=r_bw)

    # 4a. colab_attach under-budget pull aborted by ColabBudgetExceededError transitions ONCE to bounded
    #     recovery pull; if bounded recovery also aborts, stops immediately (no retries), stops VM, returns 124.
    #     Also preserves non-zero job_rc (e.g. 2) instead of masking it as 124!
    ap_sess, ap_hw = _good_a100_session_and_hw("sess-r18-attach-pull-abort")
    ap_dir = tmp_path / "runs/m/attach-pull-abort"
    ap_dir.mkdir(parents=True)
    (ap_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r18-attach-pull-abort",
                "run_dir": "runs/m/attach-pull-abort",
                "detached": True,
                "will_publish": False,
                "pull_artifacts": True,
                "cu_budget": 50.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
            }
        ),
        encoding="utf-8",
    )

    class _AttachPullAbortRunner(_DetachFakeRunner):
        def __init__(self, *, fail_recovery: bool = True, **kw):
            super().__init__(**kw)
            self.pull_attempts = 0
            self.fail_recovery = fail_recovery

        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            self.pull_attempts += 1
            assert kwargs.get("budget_check") is not None
            if self.pull_attempts == 1 or self.fail_recovery:
                raise colab.ColabBudgetExceededError("rsync download aborted: --cu-budget exceeded during transfer")

    r_apa = _AttachPullAbortRunner(session_info=ap_sess, hw=ap_hw, remote_rc=0, fail_recovery=True)
    assert colab.colab_attach(
        session_name="sess-r18-attach-pull-abort", poll_seconds=0.0, repo_root=tmp_path, runner=r_apa
    ) == 124
    assert r_apa.pull_attempts == 2, "Attach must transition ONCE to bounded recovery pull and stop on budget abort"
    assert ("stop_session", "sess-r18-attach-pull-abort") in r_apa.calls
    rec_apa = json.loads((ap_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_apa["cu_budget_exceeded"] is True
    assert rec_apa["bounded_weight_recovery_attempted"] is True
    assert rec_apa["unpublished_weights_lost_on_budget_stop"] is True

    r_apa_rc2 = _AttachPullAbortRunner(session_info=ap_sess, hw=ap_hw, remote_rc=2, fail_recovery=True)
    assert colab.colab_attach(
        session_name="sess-r18-attach-pull-abort", poll_seconds=0.0, repo_root=tmp_path, runner=r_apa_rc2
    ) == 2

    # 4b/4c. When --keep-session/--no-self-unassign holds the VM and --no-pull-artifacts excludes unpublished weights
    #        past --cu-budget, colab_attach logs CRITICAL warning about ongoing CU burn and sets
    #        session_preserved_for_pull_recovery=True + session_preserved_over_budget=True.
    #        When a subsequent attach pulls weights successfully past --cu-budget, it stops the VM, returns 124,
    #        and CLEARS stale session_preserved_for_pull_recovery and session_preserved_over_budget!
    as_sess, as_hw = _good_a100_session_and_hw("sess-r18-attach-slow-pull")
    as_dir = tmp_path / "runs/m/attach-slow-pull"
    as_dir.mkdir(parents=True)
    (as_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r18-attach-slow-pull",
                "run_dir": "runs/m/attach-slow-pull",
                "detached": True,
                "keep_session": True,
                "self_unassign": False,
                "will_publish": False,
                "pull_artifacts": True,
                "cu_budget": 50.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
            }
        ),
        encoding="utf-8",
    )

    class _AttachSlowPullBudgetRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.pulled = False

        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            self.calls.append(("pull_run_dir", remote_run_dir, str(local_run_dir), pull_artifacts))
            self.pulled = True

        def usage(self):
            bal = 940.0 if self.pulled else 999.0
            return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

    r_asp_nopull = _AttachSlowPullBudgetRunner(session_info=as_sess, hw=as_hw, remote_rc=0)
    capsys.readouterr()
    assert colab.colab_attach(
        session_name="sess-r18-attach-slow-pull",
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_asp_nopull,
    ) == 124
    assert ("stop_session", "sess-r18-attach-slow-pull") not in r_asp_nopull.calls
    err_nopull = capsys.readouterr().err
    assert "CRITICAL: --cu-budget was exceeded" in err_nopull
    assert "continuing to consume CU" in err_nopull
    rec_np = json.loads((as_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_np["cu_budget_exceeded"] is True
    assert rec_np["session_preserved_for_pull_recovery"] is True
    assert rec_np["session_preserved_over_budget"] is True

    # Subsequent attach that recovers weights clears BOTH stale preservation flags and stops the VM!
    r_asp = _AttachSlowPullBudgetRunner(session_info=as_sess, hw=as_hw, remote_rc=0)
    assert colab.colab_attach(
        session_name="sess-r18-attach-slow-pull", poll_seconds=0.0, repo_root=tmp_path, runner=r_asp
    ) == 124
    assert ("stop_session", "sess-r18-attach-slow-pull") in r_asp.calls
    rec_asp = json.loads((as_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_asp["cu_budget_exceeded"] is True
    assert "pull_error" not in rec_asp
    assert "session_preserved_for_pull_recovery" not in rec_asp
    assert "session_preserved_over_budget" not in rec_asp

    # 4d. On a self_unassign=True non-preserved session, --no-pull-artifacts does NOT falsely claim VM is kept alive:
    #     - Under budget: warns accurately about grace-window self-unassign and omits session_preserved_for_pull_recovery.
    #     - Over budget: stops VM immediately and records unpublished_weights_lost_on_budget_stop=True.
    su_sess, su_hw = _good_a100_session_and_hw("sess-r20-su-nopull")
    su_dir = tmp_path / "runs/m/su-nopull"
    su_dir.mkdir(parents=True)
    (su_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r20-su-nopull",
                "run_dir": "runs/m/su-nopull",
                "detached": True,
                "self_unassign": True,
                "self_unassign_grace_seconds": 45,
                "will_publish": False,
                "cu_budget": 50.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
            }
        ),
        encoding="utf-8",
    )
    r_su_under = _DetachFakeRunner(session_info=su_sess, hw=su_hw, remote_rc=0)
    capsys.readouterr()
    assert colab.colab_attach(
        session_name="sess-r20-su-nopull",
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_su_under,
    ) == 0
    err_su_u = capsys.readouterr().err
    assert "grace window (~45s)" in err_su_u
    assert "keeping VM alive" not in err_su_u
    rec_su_u = json.loads((su_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert "session_preserved_for_pull_recovery" not in rec_su_u

    r_su_over = _AttachSlowPullBudgetRunner(session_info=su_sess, hw=su_hw, remote_rc=0)
    capsys.readouterr()
    assert colab.colab_attach(
        session_name="sess-r20-su-nopull",
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_su_over,
    ) == 124
    assert ("stop_session", "sess-r20-su-nopull") in r_su_over.calls
    rec_su_o = json.loads((su_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_su_o["unpublished_weights_lost_on_budget_stop"] is True
    assert "session_preserved_over_budget" not in rec_su_o

    # 4e. Over-budget attach pull failing with ordinary rsync RuntimeError (even with --keep-session!) MUST stop VM
    #     and record unpublished_weights_lost_on_budget_stop=True, matching foreground PR #1399!
    err_sess, err_hw = _good_a100_session_and_hw("sess-r20-overbud-rsync-fail")
    err_dir = tmp_path / "runs/m/overbud-rsync-fail"
    err_dir.mkdir(parents=True)
    (err_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r20-overbud-rsync-fail",
                "run_dir": "runs/m/overbud-rsync-fail",
                "detached": True,
                "keep_session": True,
                "self_unassign": False,
                "will_publish": False,
                "pull_artifacts": True,
                "cu_budget": 50.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
            }
        ),
        encoding="utf-8",
    )

    class _OverBudgetOrdinaryPullFailRunner(_DetachFakeRunner):
        def usage(self):
            return colab.ColabUsage(balance_cu=940.0, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            raise RuntimeError("ordinary rsync network error")

    r_ob_err = _OverBudgetOrdinaryPullFailRunner(session_info=err_sess, hw=err_hw, remote_rc=0)
    assert colab.colab_attach(
        session_name="sess-r20-overbud-rsync-fail",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_ob_err,
    ) == 124
    assert ("stop_session", "sess-r20-overbud-rsync-fail") in r_ob_err.calls
    rec_obe = json.loads((err_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_obe["cu_budget_exceeded"] is True
    assert rec_obe["unpublished_weights_lost_on_budget_stop"] is True
    assert "session_preserved_for_pull_recovery" not in rec_obe
    assert "session_preserved_over_budget" not in rec_obe

    # 5a. Long recovery pull refreshes its per-pull marker periodically via `touch -c <marker>`
    #     (atomically never recreating a cleared marker!) in BOTH colab_pull and colab_attach!
    import threading

    hb_sess, hb_hw = _good_a100_session_and_hw("sess-r21-marker-hb")
    hb_dir = tmp_path / "runs/m/marker-hb"
    hb_dir.mkdir(parents=True)
    (hb_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r21-marker-hb",
                "run_dir": "runs/m/marker-hb",
                "detached": True,
                "self_unassign": True,
                "pull_artifacts": True,
                "will_publish": False,
                "pull_in_progress_max_seconds": 60,
            }
        ),
        encoding="utf-8",
    )

    class _SlowMarkerHeartbeatRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.refresh_cmds: list[str] = []
            self._refreshed_twice = threading.Event()

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if remote_cmd.startswith("touch -c ") and colab.REMOTE_PULL_IN_PROGRESS_DIR in remote_cmd:
                self.refresh_cmds.append(remote_cmd)
                if len(self.refresh_cmds) >= 2:
                    self._refreshed_twice.set()
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            self._refreshed_twice.wait(timeout=5.0)
            self.calls.append(("pull_run_dir", remote_run_dir, str(local_run_dir), pull_artifacts))

    orig_refresh = colab.DEFAULT_PULL_MARKER_REFRESH_SECONDS
    try:
        colab.DEFAULT_PULL_MARKER_REFRESH_SECONDS = 0.02
        r_hb_pull = _SlowMarkerHeartbeatRunner(session_info=hb_sess, hw=hb_hw, remote_rc=0)
        assert colab.colab_pull(
            session_name="sess-r21-marker-hb",
            pull_artifacts=True,
            repo_root=tmp_path,
            runner=r_hb_pull,
        ) == 0
        assert len(r_hb_pull.refresh_cmds) >= 2, (
            f"colab_pull must refresh per-pull marker periodically during long transfer; got {r_hb_pull.refresh_cmds}"
        )
        assert all(cmd.startswith("touch -c ") and "mkdir" not in cmd for cmd in r_hb_pull.refresh_cmds), (
            "Heartbeat refresh must use atomic `touch -c` so it can never recreate a deleted marker"
        )

        r_hb_att = _SlowMarkerHeartbeatRunner(session_info=hb_sess, hw=hb_hw, remote_rc=0)
        assert colab.colab_attach(
            session_name="sess-r21-marker-hb",
            pull_artifacts=True,
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_hb_att,
        ) == 0
        assert len(r_hb_att.refresh_cmds) >= 2, (
            f"colab_attach must refresh per-pull marker periodically during long transfer; got {r_hb_att.refresh_cmds}"
        )
    finally:
        colab.DEFAULT_PULL_MARKER_REFRESH_SECONDS = orig_refresh

    # 5b. --keep-session / --no-self-unassign session attached with --cu-budget whose Drive backup is still
    #     state="finalizing" when pull fails MUST stop the VM (not leak billing past --cu-budget)!
    fin_keep_sess, fin_keep_hw = _good_a100_session_and_hw("sess-r21-keep-fin-bud")
    fin_keep_dir = tmp_path / "runs/m/keep-fin-bud"
    fin_keep_dir.mkdir(parents=True)
    (fin_keep_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r21-keep-fin-bud",
                "run_dir": "runs/m/keep-fin-bud",
                "detached": True,
                "keep_session": True,
                "self_unassign": False,
                "will_publish": False,
                "pull_artifacts": True,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
            }
        ),
        encoding="utf-8",
    )
    r_kf = _OverBudgetOrdinaryPullFailRunner(
        session_info=fin_keep_sess,
        hw=fin_keep_hw,
        remote_rc=0,
        remote_status_json={
            "execution_mode": "kernel",
            "state": "finalizing",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "self_unassign": False,
            "remote_run_dir": "/content/ablator/runs/m/keep-fin-bud",
        },
    )
    assert colab.colab_attach(
        session_name="sess-r21-keep-fin-bud",
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_kf,
    ) == 124
    assert ("stop_session", "sess-r21-keep-fin-bud") in r_kf.calls, (
        "Over-budget attach on --keep-session/--no-self-unassign must stop VM even if Drive is finalizing on pull fail"
    )
    rec_kf = json.loads((fin_keep_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_kf["cu_budget_exceeded"] is True
    assert rec_kf["unpublished_weights_lost_on_budget_stop"] is True
    assert "session_preserved_for_pull_recovery" not in rec_kf

    # 5c. Remote kernel runner publishes pull_in_progress_max_seconds in status JSON so clients without
    #     a local colab_session.json still compute a refresh interval well below a tight budget TTL!
    kr_script = colab.build_remote_kernel_runner_script(
        remote_run_dir="/content/ablator/runs/m/r",
        session_name="sess-r23-ttl",
        pull_in_progress_max_seconds=90,
    )
    assert '"pull_in_progress_max_seconds": int(CFG["pull_in_progress_max_seconds"])' in kr_script
    assert colab._compute_pull_marker_refresh_interval(None, {"pull_in_progress_max_seconds": 90}) == pytest.approx(30.0)
    assert colab._compute_pull_marker_refresh_interval(None, {"pull_in_progress_max_seconds": 60}) == pytest.approx(20.0)
    assert colab._compute_pull_marker_refresh_interval(
        {"pull_in_progress_max_seconds": 1800},
        {"pull_in_progress_max_seconds": 90},
    ) == pytest.approx(30.0)

    # 5d. Standalone colab_pull on a completed `--no-publish --no-self-unassign` run with NO exported weights
    #     (e.g. `--only report` / `--until eval`) MUST still touch REMOTE_PULL_DONE_FILE to release the remote
    #     kernel runner's recovery hold (and must fail closed when will_publish is omitted and weights exist).
    class _PullNoArtifactsRunner(_DetachFakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_NO_ARTIFACTS__" in remote_cmd:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="__ABLATOR_NO_ARTIFACTS__\n", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    na_pull_sess, na_pull_hw = _good_a100_session_and_hw("sess-r24-pull-noart")
    capsys.readouterr()
    r_pna = _PullNoArtifactsRunner(
        session_info=na_pull_sess,
        hw=na_pull_hw,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "self_unassign": False,
            "discard_artifacts": False,
            "remote_run_dir": "/content/ablator/runs/m/r24-noart",
        },
    )
    assert colab.colab_pull(session_name="sess-r24-pull-noart", repo_root=tmp_path, runner=r_pna) == 0
    assert any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_pna.calls), (
        "colab_pull must touch pull_done to release recovery hold when no exported weights exist"
    )
    assert "pull excluded exported weights" not in capsys.readouterr().err

    # Also verify fail-closed when will_publish is omitted from remote status and weights exist with pull_artifacts=False.
    unk_sess, unk_hw = _good_a100_session_and_hw("sess-r24-pull-unk")
    r_unk = _DetachFakeRunner(
        session_info=unk_sess,
        hw=unk_hw,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "self_unassign": False,
            "remote_run_dir": "/content/ablator/runs/m/r24-unk",
        },
    )
    assert colab.colab_pull(
        session_name="sess-r24-pull-unk", pull_artifacts=False, repo_root=tmp_path, runner=r_unk
    ) == 0
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_unk.calls), (
        "colab_pull must fail closed and not touch pull_done when will_publish is unknown and weights exist"
    )
