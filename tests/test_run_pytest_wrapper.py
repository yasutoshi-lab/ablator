from __future__ import annotations

import json
import os
import platform
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "scripts" / "run_pytest.sh"


def _make_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _base_env(tmp_path: Path, fake_pytest: Path, **overrides: str) -> dict[str, str]:
    env = os.environ.copy()
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "ABLATOR_PYTEST_LOCK",
        "ABLATOR_PYTEST_BIN",
        "ABLATOR_PYTEST_SYSTEMD",
        "ABLATOR_PYTEST_MEMORY_MAX",
        "ABLATOR_PYTEST_CPU_QUOTA",
        "ABLATOR_PYTEST_TASKS_MAX",
        "ABLATOR_PYTEST_TIMEOUT",
    ):
        env.pop(var, None)
    env["ABLATOR_PYTEST_BIN"] = str(fake_pytest)
    env["ABLATOR_PYTEST_LOCK"] = str(tmp_path / "pytest.lock")
    env["ABLATOR_PYTEST_SYSTEMD"] = "0"
    env.update(overrides)
    return env


def test_wrapper_is_executable() -> None:
    assert WRAPPER.is_file()
    assert os.access(WRAPPER, os.X_OK)


@pytest.mark.parametrize("exit_code", [0, 1, 5, 17])
def test_passthrough_args_and_exit_code(tmp_path: Path, exit_code: int) -> None:
    out_json = tmp_path / "args.json"
    fake_pytest = _make_executable(
        tmp_path / "fake_pytest.py",
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"with open({str(out_json)!r}, 'w', encoding='utf-8') as f:\n"
        "    json.dump({'argv': sys.argv[1:]}, f)\n"
        f"sys.exit({exit_code})\n",
    )

    cli_args = ["-q", "-k", "alpha and not beta", "--maxfail=2", "path with spaces/test_foo.py"]
    proc = subprocess.run(
        [str(WRAPPER), *cli_args],
        env=_base_env(tmp_path, fake_pytest),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == exit_code, proc.stderr
    recorded = json.loads(out_json.read_text(encoding="utf-8"))
    assert recorded["argv"] == cli_args


def test_default_thread_env_vars_set_when_unset(tmp_path: Path) -> None:
    out_json = tmp_path / "env.json"
    fake_pytest = _make_executable(
        tmp_path / "fake_pytest.py",
        f"#!{sys.executable}\n"
        "import json, os\n"
        "keys = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']\n"
        f"with open({str(out_json)!r}, 'w', encoding='utf-8') as f:\n"
        "    json.dump({k: os.environ.get(k) for k in keys}, f)\n",
    )

    proc = subprocess.run(
        [str(WRAPPER)],
        env=_base_env(tmp_path, fake_pytest),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    recorded = json.loads(out_json.read_text(encoding="utf-8"))
    assert recorded == {
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
    }


def test_thread_env_vars_preserve_user_overrides(tmp_path: Path) -> None:
    out_json = tmp_path / "env_override.json"
    fake_pytest = _make_executable(
        tmp_path / "fake_pytest.py",
        f"#!{sys.executable}\n"
        "import json, os\n"
        "keys = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']\n"
        f"with open({str(out_json)!r}, 'w', encoding='utf-8') as f:\n"
        "    json.dump({k: os.environ.get(k) for k in keys}, f)\n",
    )

    overrides = {
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "3",
        "NUMEXPR_NUM_THREADS": "6",
    }
    proc = subprocess.run(
        [str(WRAPPER)],
        env=_base_env(tmp_path, fake_pytest, **overrides),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    recorded = json.loads(out_json.read_text(encoding="utf-8"))
    assert recorded == overrides


@pytest.mark.skipif(shutil.which("flock") is None, reason="flock not available")
def test_concurrent_invocations_are_strictly_serialized(tmp_path: Path) -> None:
    log_file = tmp_path / "timeline.log"
    lock_file = tmp_path / "nested" / "serial.lock"
    fake_pytest = _make_executable(
        tmp_path / "fake_pytest.py",
        f"#!{sys.executable}\n"
        "import sys, time\n"
        "worker_id = sys.argv[1]\n"
        f"log_path = {str(log_file)!r}\n"
        "t_start = time.time()\n"
        "with open(log_path, 'a', encoding='utf-8') as f:\n"
        "    f.write(f'START {worker_id} {t_start:.6f}\\n')\n"
        "time.sleep(0.4)\n"
        "t_end = time.time()\n"
        "with open(log_path, 'a', encoding='utf-8') as f:\n"
        "    f.write(f'END {worker_id} {t_end:.6f}\\n')\n",
    )

    env = _base_env(tmp_path, fake_pytest, ABLATOR_PYTEST_LOCK=str(lock_file))
    p1 = subprocess.Popen(
        [str(WRAPPER), "worker-1"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [str(WRAPPER), "worker-2"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    out1, err1 = p1.communicate(timeout=15)
    out2, err2 = p2.communicate(timeout=15)
    assert p1.returncode == 0, (out1, err1)
    assert p2.returncode == 0, (out2, err2)

    lines = [line.strip().split() for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 4, lines

    events = [(kind, worker, float(ts)) for kind, worker, ts in lines]
    # First worker must finish completely before second worker starts.
    assert events[0][0] == "START"
    assert events[1][0] == "END"
    assert events[0][1] == events[1][1]
    assert events[2][0] == "START"
    assert events[3][0] == "END"
    assert events[2][1] == events[3][1]
    assert {events[0][1], events[2][1]} == {"worker-1", "worker-2"}
    assert events[2][2] >= events[1][2]


def test_concurrent_invocations_serialized_when_flock_binary_missing(tmp_path: Path) -> None:
    log_file = tmp_path / "timeline_fallback.log"
    lock_file = tmp_path / "fallback.lock"
    fake_pytest = _make_executable(
        tmp_path / "fake_pytest.py",
        f"#!{sys.executable}\n"
        "import sys, time\n"
        "worker_id = sys.argv[1]\n"
        f"log_path = {str(log_file)!r}\n"
        "t_start = time.time()\n"
        "with open(log_path, 'a', encoding='utf-8') as f:\n"
        "    f.write(f'START {worker_id} {t_start:.6f}\\n')\n"
        "time.sleep(0.4)\n"
        "t_end = time.time()\n"
        "with open(log_path, 'a', encoding='utf-8') as f:\n"
        "    f.write(f'END {worker_id} {t_end:.6f}\\n')\n",
    )

    bin_dir = tmp_path / "no_flock_bin"
    bin_dir.mkdir()
    for tool in ("bash", "dirname", "mkdir", "uname", "nice", "timeout"):
        resolved = shutil.which(tool)
        if resolved is not None:
            (bin_dir / tool).symlink_to(resolved)
    (bin_dir / "python3").symlink_to(sys.executable)

    env = _base_env(
        tmp_path,
        fake_pytest,
        ABLATOR_PYTEST_LOCK=str(lock_file),
        PATH=str(bin_dir),
    )
    p1 = subprocess.Popen(
        [str(WRAPPER), "worker-1"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [str(WRAPPER), "worker-2"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    out1, err1 = p1.communicate(timeout=15)
    out2, err2 = p2.communicate(timeout=15)
    assert p1.returncode == 0, (out1, err1)
    assert p2.returncode == 0, (out2, err2)

    lines = [line.strip().split() for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 4, lines

    events = [(kind, worker, float(ts)) for kind, worker, ts in lines]
    assert events[0][0] == "START"
    assert events[1][0] == "END"
    assert events[0][1] == events[1][1]
    assert events[2][0] == "START"
    assert events[3][0] == "END"
    assert events[2][1] == events[3][1]
    assert {events[0][1], events[2][1]} == {"worker-1", "worker-2"}
    assert events[2][2] >= events[1][2]


@pytest.mark.skipif(platform.system() != "Linux", reason="systemd-run is Linux-only")
def test_systemd_mode_passes_configured_resource_limits(tmp_path: Path) -> None:
    systemd_log = tmp_path / "systemd_args.json"
    fake_bin_dir = tmp_path / "bin"
    fake_bin_dir.mkdir()

    _make_executable(
        fake_bin_dir / "systemd-run",
        f"#!{sys.executable}\n"
        "import json, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        f"with open({str(systemd_log)!r}, 'w', encoding='utf-8') as f:\n"
        "    json.dump(args, f)\n"
        "sep = args.index('--')\n"
        "cmd = args[sep + 1:]\n"
        "sys.exit(subprocess.call(cmd))\n",
    )

    fake_pytest = _make_executable(
        tmp_path / "fake_pytest.py",
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.exit(0)\n",
    )

    env = _base_env(
        tmp_path,
        fake_pytest,
        ABLATOR_PYTEST_SYSTEMD="1",
        ABLATOR_PYTEST_MEMORY_MAX="6G",
        ABLATOR_PYTEST_CPU_QUOTA="200%",
        ABLATOR_PYTEST_TASKS_MAX="512",
        PATH=f"{fake_bin_dir}:{os.environ.get('PATH', '')}",
    )

    proc = subprocess.run(
        [str(WRAPPER), "-q"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    recorded = json.loads(systemd_log.read_text(encoding="utf-8"))
    assert "--user" in recorded
    assert "--scope" in recorded
    assert "MemoryMax=6G" in recorded
    assert "CPUQuota=200%" in recorded
    assert "TasksMax=512" in recorded
    assert "-q" in recorded


@pytest.mark.skipif(platform.system() != "Linux", reason="systemd-run is Linux-only")
def test_systemd_auto_falls_back_when_scope_creation_fails(tmp_path: Path) -> None:
    ran_marker = tmp_path / "ran.txt"
    fake_bin_dir = tmp_path / "bin_fail"
    fake_bin_dir.mkdir()

    _make_executable(
        fake_bin_dir / "systemd-run",
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stderr.write('Failed to start transient scope unit\\n')\n"
        "sys.exit(1)\n",
    )

    fake_pytest = _make_executable(
        tmp_path / "fake_pytest.py",
        f"#!{sys.executable}\n"
        "import sys\n"
        f"open({str(ran_marker)!r}, 'w', encoding='utf-8').write('ok')\n"
        "sys.exit(0)\n",
    )

    env = _base_env(
        tmp_path,
        fake_pytest,
        ABLATOR_PYTEST_SYSTEMD="auto",
        PATH=f"{fake_bin_dir}:{os.environ.get('PATH', '')}",
    )

    proc = subprocess.run(
        [str(WRAPPER), "-q"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert ran_marker.read_text(encoding="utf-8") == "ok"


def test_invalid_systemd_mode_exits_with_error(tmp_path: Path) -> None:
    fake_pytest = _make_executable(
        tmp_path / "fake_pytest.py",
        f"#!{sys.executable}\nimport sys\nsys.exit(0)\n",
    )
    proc = subprocess.run(
        [str(WRAPPER)],
        env=_base_env(tmp_path, fake_pytest, ABLATOR_PYTEST_SYSTEMD="invalid-mode"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "invalid ABLATOR_PYTEST_SYSTEMD" in proc.stderr
