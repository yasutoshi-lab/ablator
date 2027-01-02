"""Tests for issue #1488: process-wide cgroup v2 RAM limit detection, enforcement, warnings, and offload safety stop."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from ablator import cli, colab, cuda_oom, environment
from ablator.timing import StepTimer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_SH = PROJECT_ROOT / "run.sh"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GIB = 1 << 30
MIB = 1 << 20


def _clean_ram_env(base: dict[str, str] | None = None) -> dict[str, str]:
    src = dict(os.environ if base is None else base)
    for key in (
        "ABULATOR_NO_RAM_LIMIT",
        "ABULATOR_RAM_LIMIT_PCT",
        "ABULATOR_RAM_LIMIT",
        "ABULATOR_ALLOW_RAM_SWAP",
        "ABULATOR_RAM_LIMIT_BYTES",
        "ABULATOR_RAM_LIMIT_SOURCE",
        "ABULATOR_RAM_TOTAL_BYTES",
        "ABULATOR_RAM_EFFECTIVE_TOTAL_BYTES",
        "ABULATOR_RAM_PARENT_CGROUP_MAX_BYTES",
        "ABULATOR_RAM_CLAMPED_BY_PARENT",
        "ABULATOR_RAM_SWAP_ALLOWED",
        "ABULATOR_RAM_LIMIT_WRAPPED",
        "ABULATOR_RAM_LIMIT_WRAP_PPID",
        "ABULATOR_RAM_WRAP_MARKER",
        "ABULATOR_RAM_SCOPE_UNIT",
        "ABULATOR_PROC_MEMINFO",
        "ABULATOR_PROC_CGROUP",
        "ABULATOR_CGROUP_ROOT",
        "ABULATOR_PROC_MOUNTINFO",
        "ABULATOR_MAX_MEMORY",
        "ABULATOR_EXPERT_OFFLOAD",
        "ABULATOR_PIN_OFFLOADED",
        "ABULATOR_GPU_ONLY",
        "ABULATOR_OFFLOAD_FALLBACK",
        "ABULATOR_OFFLOAD_FALLBACK_STATE_FILE",
        "ABULATOR_ALLOW_DISK_OFFLOAD",
        "ABULATOR_NO_DISK_OFFLOAD",
    ):
        src.pop(key, None)
    return src


def _records_dir(tmp_path: Path) -> str:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.yaml").write_text(
        "".join(f"{name}:\n  recorded: yes\n" for name in ("provenance", "contrast_set", "edit", "eval")),
        encoding="utf-8",
    )
    return str(run_dir)


def _setup_synthetic_cgroup(
    tmp_path: Path,
    *,
    mem_total_gib: int = 64,
    mem_avail_gib: int = 58,
    swap_total_gib: int = 8,
    parent_slice_max_gib: int | None = None,
    caller_leaf_max_gib: int | None = None,
    caller_leaf_swap_max: str | None = "max",
    caller_leaf_cpu_max: str | None = None,
    caller_rel_path: str | None = None,
    has_memory_controller: bool = True,
    cgroup_v2_mounted: bool = True,
    apply_memory_max: bool = True,
    apply_swap_max: bool = True,
    omit_swap_max_file: bool = False,
    systemd_version: int = 255,
    systemd_run_present: bool = True,
    systemd_run_fails: bool = False,
    uv_phase_snippet: str = "",
    oom_cmd_snippet: str = 'echo \'{"0": "28GiB", "cpu": "40GiB"}\'',
) -> tuple[dict[str, str], Path, Path, Path]:
    """Create synthetic /proc/meminfo, cgroup v2 hierarchy, fake uv, and fake systemd-run for deterministic tests."""
    uid = os.getuid()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    cg_root = tmp_path / "sys_cgroup"
    cg_root.mkdir(parents=True, exist_ok=True)
    if cgroup_v2_mounted:
        controllers = "cpu io memory pids\n" if has_memory_controller else "cpu io pids\n"
        (cg_root / "cgroup.controllers").write_text(controllers, encoding="utf-8")

    # Shared user slice ancestor (mirrors real /user.slice/user-<uid>.slice/session-1.scope).
    rel = caller_rel_path or f"/user.slice/user-{uid}.slice/session-1.scope"
    user_slice_dir = cg_root / "user.slice" / f"user-{uid}.slice"
    user_slice_dir.mkdir(parents=True, exist_ok=True)
    (user_slice_dir / "memory.max").write_text(
        f"{parent_slice_max_gib * GIB}\n" if parent_slice_max_gib is not None else "max\n", encoding="utf-8"
    )
    caller_dir = cg_root / rel.lstrip("/")
    caller_dir.mkdir(parents=True, exist_ok=True)
    (caller_dir / "memory.max").write_text(
        f"{caller_leaf_max_gib * GIB}\n" if caller_leaf_max_gib is not None else "max\n", encoding="utf-8"
    )
    if caller_leaf_swap_max is not None and not omit_swap_max_file:
        (caller_dir / "memory.swap.max").write_text(f"{caller_leaf_swap_max}\n", encoding="utf-8")
    if caller_leaf_cpu_max is not None:
        (caller_dir / "cpu.max").write_text(f"{caller_leaf_cpu_max}\n", encoding="utf-8")
    (caller_dir / "memory.events").write_text("oom 0\noom_kill 0\noom_group_kill 0\n", encoding="utf-8")

    proc_meminfo = tmp_path / "proc_meminfo"
    proc_meminfo.write_text(
        f"MemTotal:       {mem_total_gib * 1024 * 1024} kB\n"
        f"MemFree:        {mem_avail_gib * 1024 * 1024} kB\n"
        f"MemAvailable:   {mem_avail_gib * 1024 * 1024} kB\n"
        f"SwapTotal:      {swap_total_gib * 1024 * 1024} kB\n",
        encoding="utf-8",
    )
    proc_cgroup = tmp_path / "proc_cgroup"
    proc_cgroup.write_text(f"0::{rel}\n", encoding="utf-8")
    proc_mountinfo = tmp_path / "proc_mountinfo"
    proc_mountinfo.write_text(
        f"29 22 0:26 / {cg_root} rw,nosuid,nodev,noexec - cgroup2 cgroup2 rw\n", encoding="utf-8"
    )

    systemd_log = tmp_path / "systemd_run.log"
    calls_log = tmp_path / "calls.log"
    scope_rel = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/active.scope"
    scope_dir = cg_root / scope_rel.lstrip("/")
    scope_dir.mkdir(parents=True, exist_ok=True)
    (scope_dir / "memory.events").write_text("oom 0\noom_kill 0\noom_group_kill 0\n", encoding="utf-8")

    if systemd_run_present:
        fake_sd = bin_dir / "systemd-run"
        if systemd_run_fails:
            fake_sd.write_text(
                f"#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'systemd {systemd_version} (test)'; exit 0; fi\n"
                "echo 'Failed to connect to bus' >&2\nexit 1\n",
                encoding="utf-8",
            )
        else:
            apply_mem = "1" if apply_memory_max else "0"
            apply_sw = "1" if apply_swap_max else "0"
            omit_sw = "1" if omit_swap_max_file else "0"
            fake_sd.write_text(
                "#!/usr/bin/env bash\n"
                "set -u\n"
                f'if [ "${{1:-}}" = "--version" ]; then echo "systemd {systemd_version} (test)"; exit 0; fi\n'
                f'echo "$*" >> "{systemd_log}"\n'
                'mem_max="max"\n'
                'swap_max="max"\n'
                'while [ "$#" -gt 0 ]; do\n'
                '  case "$1" in\n'
                '    --) shift; break ;;\n'
                '    -p)\n'
                '      case "$2" in\n'
                '        MemoryMax=*) mem_max="${2#MemoryMax=}" ;;\n'
                '        MemorySwapMax=infinity) swap_max="max" ;;\n'
                '        MemorySwapMax=*) swap_max="${2#MemorySwapMax=}" ;;\n'
                '      esac\n'
                '      shift 2 ;;\n'
                '    *) shift ;;\n'
                '  esac\n'
                'done\n'
                f'if [ "{apply_mem}" = 1 ]; then echo "$mem_max" > "{scope_dir}/memory.max"; else echo "max" > "{scope_dir}/memory.max"; fi\n'
                f'if [ "{omit_sw}" = 1 ]; then rm -f "{scope_dir}/memory.swap.max"; '
                f'elif [ "{apply_sw}" = 1 ]; then echo "$swap_max" > "{scope_dir}/memory.swap.max"; '
                f'else echo "max" > "{scope_dir}/memory.swap.max"; fi\n'
                f'active_cg="{tmp_path}/proc_cgroup_active"\n'
                f'echo "0::{scope_rel}" > "$active_cg"\n'
                'export ABULATOR_PROC_CGROUP="$active_cg"\n'
                'exec "$@"\n',
                encoding="utf-8",
            )
        fake_sd.chmod(0o755)
    else:
        for tool in ("awk", "basename", "bash", "cat", "date", "df", "dirname", "env", "grep", "head",
                     "id", "mkdir", "mktemp", "rm", "seq", "sh", "tr", "uname", "python3"):
            found = shutil.which(tool)
            if found and not (bin_dir / tool).exists():
                (bin_dir / tool).symlink_to(found)

    fake_uv = bin_dir / "uv"
    fake_uv.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        '  *"--version"*) echo "uv 0.0.0" ;;\n'
        '  *"pip install --help"*) echo "--torch-backend" ;;\n'
        f'  *"python find"*) echo "{sys.executable}" ;;\n'
        '  *"python -c"*) exit 0 ;;\n'
        f'  *"python -m ablator.cuda_oom"*) {oom_cmd_snippet} ;;\n'
        '  *"ablator "*)\n'
        f'    echo "$*|ram_bytes=${{ABULATOR_RAM_LIMIT_BYTES:-}}|ram_src=${{ABULATOR_RAM_LIMIT_SOURCE:-}}|swap=${{ABULATOR_RAM_SWAP_ALLOWED:-}}|phase=${{ABULATOR_CURRENT_PHASE:-}}|wrapped=${{ABULATOR_RAM_LIMIT_WRAPPED:-}}|marker=${{ABULATOR_RAM_WRAP_MARKER:-}}" >> "{calls_log}"\n'
        f'    {uv_phase_snippet}\n'
        '    ;;\n'
        'esac\n'
        'exit 0\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    env = _clean_ram_env()
    env["PATH"] = str(bin_dir) if not systemd_run_present else f"{bin_dir}:{os.environ['PATH']}"
    env["ABULATOR_PROC_MEMINFO"] = str(proc_meminfo)
    env["ABULATOR_PROC_CGROUP"] = str(proc_cgroup)
    env["ABULATOR_CGROUP_ROOT"] = str(cg_root)
    env["ABULATOR_PROC_MOUNTINFO"] = str(proc_mountinfo)
    return env, systemd_log, calls_log, scope_dir


def _run_sh(*args: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(RUN_SH), *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_run_sh_default_85pct_parent_clamping_and_env_isolation(tmp_path):
    # Default 85% of 64 GiB = 54.40 GiB (page-aligned), MemorySwapMax=0, OOMPolicy=continue on systemd>=253,
    # public env vars propagated to phases while internal wrapper vars do NOT leak.
    env, sd_log, calls_log, _ = _setup_synthetic_cgroup(
        tmp_path, mem_total_gib=64, mem_avail_gib=60, caller_leaf_cpu_max="400000 100000"
    )
    proc = _run_sh(MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path), env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    expected_85 = (int(64 * GIB * 0.85) // 4096) * 4096
    sd_line = sd_log.read_text(encoding="utf-8").strip()
    assert f"MemoryMax={expected_85}" in sd_line
    assert "MemorySwapMax=0" in sd_line
    assert "OOMPolicy=continue" in sd_line
    assert "CPUQuota=400%" in sd_line
    assert "WARNING: Swap is enabled" not in proc.stderr
    calls = calls_log.read_text(encoding="utf-8")
    assert f"ram_bytes={expected_85}|ram_src=default:85%|swap=0|phase=report|wrapped=|marker=" in calls
    assert "MemTotal 64.00 GiB, MemAvailable 60.00 GiB" in proc.stdout
    assert "ram limit: 85.0%" in proc.stdout

    # Older systemd (<253, e.g. Ubuntu 22.04 v249) omits OOMPolicy=continue in BOTH probe and wrap (Claude P1 #4).
    env_old, sd_old, _, _ = _setup_synthetic_cgroup(tmp_path / "old_sd", systemd_version=249)
    p_chk = _run_sh("--check-only", env=env_old)
    assert p_chk.returncode == 0, p_chk.stdout + p_chk.stderr
    p_old = _run_sh(MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path / "old_sd"), env=env_old)
    assert p_old.returncode == 0, p_old.stdout + p_old.stderr
    assert "OOMPolicy=" not in sd_old.read_text(encoding="utf-8")

    # Shared parent slice 32 GiB < host MemTotal 64 GiB -> effective_total = 32 GiB, 85% = 27.20 GiB.
    env_p, sd_p, _, _ = _setup_synthetic_cgroup(
        tmp_path / "parent", mem_total_gib=64, mem_avail_gib=60, parent_slice_max_gib=32
    )
    proc_p = _run_sh(MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path / "parent"), env=env_p)
    assert proc_p.returncode == 0, proc_p.stdout + proc_p.stderr
    expected_p = (int(32 * GIB * 0.85) // 4096) * 4096
    assert f"MemoryMax={expected_p}" in sd_p.read_text(encoding="utf-8")
    assert "parent cgroup memory.max 32.00 GiB" in proc_p.stdout

    # Absolute --ram-limit 48G inside 32 GiB parent slice clamps to parent 32 GiB with warning.
    env_c, sd_c, _, _ = _setup_synthetic_cgroup(
        tmp_path / "clamp", mem_total_gib=64, mem_avail_gib=60, parent_slice_max_gib=32
    )
    proc_c = _run_sh(
        MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path / "clamp"), "--ram-limit", "48G", env=env_c
    )
    assert proc_c.returncode == 0, proc_c.stdout + proc_c.stderr
    assert f"MemoryMax={32 * GIB}" in sd_c.read_text(encoding="utf-8")
    assert "clamped to 32.00 GiB" in proc_c.stdout


def test_run_sh_in_place_enforcement_and_caller_cgroup_escape_guard(tmp_path):
    # 1. Caller cgroup ALREADY enforces memory.max <= target and memory.swap.max == 0 (explicit --ram-limit 32G
    #    matching outer 32 GiB scope) -> stays in-place without systemd-run.
    env_in, sd_in, _, _ = _setup_synthetic_cgroup(
        tmp_path / "in_place",
        mem_total_gib=64,
        caller_rel_path="/system.slice/worker.service",
        caller_leaf_max_gib=32,
        caller_leaf_swap_max="0",
        systemd_run_present=False,
    )
    p_in = _run_sh(
        MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path / "in_place"), "--ram-limit", "32G", env=env_in
    )
    assert p_in.returncode == 0, p_in.stdout + p_in.stderr
    assert "enforced in-place" in p_in.stdout
    assert not sd_in.exists()

    # 2. Default 85% inside a limited non-slice caller cgroup (32 GiB -> target 27.2 GiB < 32 GiB, even with
    #    swap=0) must NOT silently consume 100% of the parent cgroup or escape to a sibling scope (Codex R4 P1).
    env_esc, sd_esc, _, _ = _setup_synthetic_cgroup(
        tmp_path / "escape",
        mem_total_gib=64,
        caller_rel_path="/system.slice/worker.service",
        caller_leaf_max_gib=32,
        caller_leaf_swap_max="0",
    )
    p_esc = _run_sh(MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path / "escape"), env=env_esc)
    assert p_esc.returncode == 1, p_esc.stdout + p_esc.stderr
    assert "sibling scope outside it" in p_esc.stderr
    assert f"--ram-limit {32 * GIB}B" in p_esc.stderr
    assert not sd_esc.exists()

    # 3. --dry-run NEVER invokes systemd-run (Claude P2 #10).
    env_dry, sd_dry, _, _ = _setup_synthetic_cgroup(tmp_path / "dry", mem_total_gib=64)
    p_dry = _run_sh("--dry-run", MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path / "dry"), env=env_dry)
    assert p_dry.returncode == 0, p_dry.stdout + p_dry.stderr
    assert not sd_dry.exists()
    assert "would enforce RAM limit:" in p_dry.stdout


def test_run_sh_ram_limit_overrides_warnings_and_swap_english_warning(tmp_path):
    # High pct (92.5%) + MemAvailable < limit + --allow-ram-swap -> MemorySwapMax=infinity + all warnings.
    env, sd_log, calls_log, _ = _setup_synthetic_cgroup(tmp_path, mem_total_gib=64, mem_avail_gib=40)
    proc = _run_sh(
        MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path),
        "--ram-limit-pct", "92.5", "--allow-ram-swap", env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    expected = (int(64 * GIB * 92.5 / 100.0) // 4096) * 4096
    sd_text = sd_log.read_text(encoding="utf-8")
    assert f"MemoryMax={expected}" in sd_text
    assert "MemorySwapMax=infinity" in sd_text
    assert "WARNING: Swap is enabled (--allow-ram-swap)" in proc.stderr
    assert "disk offload" in proc.stderr and "slow down" in proc.stderr
    assert "exceeds current MemAvailable" in proc.stdout
    assert "exceeds 90%" in proc.stdout
    assert f"ram_bytes={expected}|ram_src=pct:92.5%|swap=1|" in calls_log.read_text(encoding="utf-8")

    # Lower pct override via env var ABULATOR_RAM_LIMIT_PCT=50 and absolute override via CLI --ram-limit 40GiB.
    env_lo, sd_lo, _, _ = _setup_synthetic_cgroup(tmp_path / "lo", mem_total_gib=64, mem_avail_gib=60)
    env_lo["ABULATOR_RAM_LIMIT_PCT"] = "50"
    p_lo = _run_sh(MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path / "lo"), env=env_lo)
    assert p_lo.returncode == 0, p_lo.stdout + p_lo.stderr
    assert f"MemoryMax={32 * GIB}" in sd_lo.read_text(encoding="utf-8")

    env_abs, sd_abs, _, _ = _setup_synthetic_cgroup(tmp_path / "abs", mem_total_gib=64, mem_avail_gib=60)
    p_abs = _run_sh(
        MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path / "abs"), "--ram-limit", "40GiB", env=env_abs
    )
    assert p_abs.returncode == 0, p_abs.stdout + p_abs.stderr
    assert f"MemoryMax={40 * GIB}" in sd_abs.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("extra_args", "extra_env"),
    [
        (["--ram-limit-pct", "80", "--ram-limit", "40G"], {}),
        ([], {"ABULATOR_RAM_LIMIT_PCT": "80", "ABULATOR_RAM_LIMIT": "40G"}),
        (["--no-ram-limit", "--ram-limit-pct", "80"], {}),
        (["--no-ram-limit", "--ram-limit", "40G"], {}),
        (["--no-ram-limit", "--allow-ram-swap"], {}),
        ([], {"ABULATOR_NO_RAM_LIMIT": "1", "ABULATOR_RAM_LIMIT_PCT": "80"}),
        (["--ram-limit-pct", "9"], {}),
        (["--ram-limit-pct", "99"], {}),
        (["--ram-limit-pct", "abc"], {}),
        (["--ram-limit-pct", "-10"], {}),
        (["--ram-limit", "0"], {}),
        (["--ram-limit", "-4G"], {}),
        (["--ram-limit", "512K"], {}),
        (["--ram-limit", "not_a_size"], {}),
        (["--ram-limit", "100G"], {}),  # exceeds synthetic 64 GiB MemTotal
        ([], {"ABULATOR_ALLOW_RAM_SWAP": "yes"}),
        ([], {"ABULATOR_NO_RAM_LIMIT": "yes"}),
    ],
)
def test_run_sh_ram_limit_validation_fails_fast(tmp_path, extra_args, extra_env):
    env, _, _, _ = _setup_synthetic_cgroup(tmp_path, mem_total_gib=64, mem_avail_gib=60)
    env.update(extra_env)
    proc = _run_sh("--dry-run", MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path), *extra_args, env=env)
    assert proc.returncode == 2, f"expected rc=2 for args={extra_args} env={extra_env}, got {proc.returncode}: {proc.stdout}\n{proc.stderr}"


@pytest.mark.parametrize(
    ("kwargs", "expected_fragment"),
    [
        ({"cgroup_v2_mounted": False}, "cgroup v2"),
        ({"has_memory_controller": False}, "cgroup v2"),
        ({"systemd_run_present": False}, "systemd-run"),
        ({"systemd_run_fails": True}, "systemd-run"),
        ({"apply_memory_max": False}, "memory.max"),
        ({"apply_swap_max": False}, "memory.swap.max"),
        ({"omit_swap_max_file": True, "swap_total_gib": 8}, "memory.swap.max"),
    ],
)
def test_run_sh_fails_closed_when_cgroup_v2_unavailable(tmp_path, kwargs, expected_fragment):
    env, _, _, _ = _setup_synthetic_cgroup(tmp_path, **kwargs)
    proc = _run_sh(MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path), env=env)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert expected_fragment in proc.stderr
    assert "--no-ram-limit" in proc.stderr
    # Post-wrap verify failure must NOT print a duplicate "systemd-run --user --scope failed to start" error (Claude P2 #7).
    if kwargs.get("apply_memory_max") is False or kwargs.get("apply_swap_max") is False:
        assert "failed to start" not in proc.stderr

    # Explicit --no-ram-limit opts out cleanly even when cgroup v2 is unavailable.
    proc_opt_out = _run_sh(MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path), "--no-ram-limit", env=env)
    assert proc_opt_out.returncode == 0, proc_opt_out.stdout + proc_opt_out.stderr
    assert "ram limit: disabled (--no-ram-limit)" in proc_opt_out.stdout


def test_run_sh_sigint_reaches_phase_and_grandchild_and_default_run_dir_is_preserved(tmp_path):
    # 1. Default RUN_DIR is passed through re-exec so outer and inner agree (Claude P2 #6).
    env_rd, sd_rd, _, _ = _setup_synthetic_cgroup(tmp_path / "rd", mem_total_gib=64)
    p_rd = _run_sh(MODEL, "--only", "provenance", env=env_rd)
    assert p_rd.returncode == 0, p_rd.stdout + p_rd.stderr
    assert "--run-dir" in sd_rd.read_text(encoding="utf-8")

    # 2. SIGINT (Ctrl-C) reaches Python/phase process AND its grandchild under both wrapped and --no-ram-limit runs
    #    (Claude P1 #1 & P2 #14).
    for extra_flags, tag in (([], "wrapped"), (["--no-ram-limit"], "unwrapped")):
        case_dir = tmp_path / f"sigint_{tag}"
        case_dir.mkdir(parents=True, exist_ok=True)
        phase_pid_f = case_dir / "phase.pid"
        grand_pid_f = case_dir / "grand.pid"
        int_flag = case_dir / "int.flag"
        grand_py = case_dir / "grand.py"
        grand_py.write_text(
            "import os, time\n"
            f"open({json.dumps(str(grand_pid_f))}, 'w').write(str(os.getpid()))\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        helper_py = case_dir / "waiter.py"
        helper_py.write_text(
            "import os, signal, subprocess, sys, time\n"
            f"def on_int(s, f): open({json.dumps(str(int_flag))}, 'w').write('got_int'); sys.exit(130)\n"
            "signal.signal(signal.SIGINT, on_int)\n"
            f"open({json.dumps(str(phase_pid_f))}, 'w').write(str(os.getpid()))\n"
            f"subprocess.Popen([sys.executable, {json.dumps(str(grand_py))}])\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        snippet = f'case "$*" in *"ablator report"*) exec "{sys.executable}" "{helper_py}" ;; esac'
        env_i, _, _, _ = _setup_synthetic_cgroup(case_dir, uv_phase_snippet=snippet)
        proc = subprocess.Popen(
            ["bash", str(RUN_SH), MODEL, "--only", "report", "--run-dir", _records_dir(case_dir), *extra_flags],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env_i,
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not (phase_pid_f.exists() and grand_pid_f.exists()):
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        if not (phase_pid_f.exists() and grand_pid_f.exists()):
            out, err = proc.communicate(timeout=2.0)
            pytest.fail(f"{tag}: child/grandchild did not start (rc={proc.returncode}):\n{out}\n{err}")
        grand_pid = int(grand_pid_f.read_text(encoding="utf-8").strip())
        proc.send_signal(signal.SIGINT)
        proc.communicate(timeout=5.0)
        assert int_flag.exists() and "got_int" in int_flag.read_text(encoding="utf-8"), f"{tag}: SIGINT ignored!"
        # Grandchild must also have been signalled and reaped.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                os.kill(grand_pid, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                break
        with pytest.raises(ProcessLookupError):
            os.kill(grand_pid, 0)

    # 3. Signal received between phases (during save_env_snapshot before publish) must stop immediately and NOT start
    #    the next phase (Claude R3 P2).
    gap_dir = tmp_path / "sig_between"
    gap_dir.mkdir(parents=True, exist_ok=True)
    env_pid_f = gap_dir / "env.pid"
    pub_ran_f = gap_dir / "pub_ran"
    gap_snippet = (
        f'case "$*" in '
        f'*"ablator env"*) echo $$ > "{env_pid_f}"; sleep 1 ;; '
        f'*"ablator publish"*) touch "{pub_ran_f}" ;; '
        f'esac'
    )
    env_g, _, _, _ = _setup_synthetic_cgroup(gap_dir, uv_phase_snippet=gap_snippet)
    p_gap = subprocess.Popen(
        ["bash", str(RUN_SH), MODEL, "--only", "report,publish", "--run-dir", _records_dir(gap_dir), "--no-ram-limit"],
        cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env_g,
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not env_pid_f.exists():
        if p_gap.poll() is not None:
            break
        time.sleep(0.05)
    assert env_pid_f.exists(), "save_env_snapshot did not start"
    p_gap.send_signal(signal.SIGTERM)
    p_gap.communicate(timeout=5.0)
    assert p_gap.returncode == 143
    assert not pub_ran_f.exists()


def test_offload_ram_budget_safety_stop_and_guidance(monkeypatch, capsys):
    total = 62 * GIB
    limit = int(total * 0.85)
    monkeypatch.setenv(cuda_oom.RAM_LIMIT_BYTES_ENV, str(limit))
    monkeypatch.setenv(cuda_oom.RAM_TOTAL_BYTES_ENV, str(total))
    monkeypatch.setenv(cuda_oom.RAM_EFFECTIVE_TOTAL_BYTES_ENV, str(total))
    monkeypatch.setenv(cuda_oom.RAM_LIMIT_SOURCE_ENV, "default:85%")
    monkeypatch.delenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV, raising=False)
    monkeypatch.setattr(cuda_oom, "_cgroup_bytes_left", lambda: limit)
    monkeypatch.setattr(cuda_oom, "_host_mem_available_bytes", lambda: 60 * GIB)

    ok = cuda_oom.check_offload_ram_budget(model_bytes=40 * GIB, gpu_budget_bytes=14 * GIB)
    assert ok["checked"] is True and ok["fits"] is True

    # Exceeds 85% limit (needs ~54.4 GiB < 62 GiB total) -> RamLimitExceeded with --ram-limit-pct override guidance.
    with pytest.raises(cuda_oom.RamLimitExceeded) as exc_info:
        cuda_oom.check_offload_ram_budget(
            model_bytes=60 * GIB, gpu_budget_bytes=int(14.4 * GIB), phase="edit", run_dir="runs/demo"
        )
    exc = exc_info.value
    msg = str(exc)
    assert not cuda_oom.is_cuda_oom(exc)
    assert not cuda_oom.caused_by_cuda_oom(exc)
    assert cuda_oom.caused_by_ram_limit(exc)
    assert "NOT automatically raised" in msg
    assert "85.0%" in msg
    assert "--ram-limit-pct 90" in msg
    assert "--from edit" in msg and "--run-dir runs/demo" in msg
    assert exc.exceeds_total_ram is False

    # Forced CPU bytes (e.g. PLE table) are ALWAYS counted in CPU offload even when GPU budget is large (Claude P2 #11).
    with pytest.raises(cuda_oom.RamLimitExceeded):
        cuda_oom.check_offload_ram_budget(
            model_bytes=90 * GIB, gpu_budget_bytes=80 * GIB, forced_cpu_bytes=48 * GIB
        )

    # Pure CPU-resident load (is_offload=False) does not add GPU-offload staging buffer (Claude P2 #12).
    cpu_ok = cuda_oom.check_offload_ram_budget(
        model_bytes=50 * GIB, gpu_budget_bytes=0, is_offload=False
    )
    assert cpu_ok["fits"] is True and cpu_ok["working_buffer_bytes"] == 0

    # CPU-budget-only overflow when MemAvailable < limit explains MemAvailable bottleneck (Claude P2 #13).
    with pytest.raises(cuda_oom.RamLimitExceeded) as exc_avail:
        cuda_oom.check_offload_ram_budget(
            model_bytes=40 * GIB,
            gpu_budget_bytes=14 * GIB,
            cpu_budget_bytes=20 * GIB,
            mem_available_bytes=25 * GIB,
        )
    assert "MemAvailable" in str(exc_avail.value)

    # Exceeds total host RAM (90 GiB model) -> suggests --allow-disk-offload.
    with pytest.raises(cuda_oom.RamLimitExceeded) as exc_big:
        cuda_oom.check_offload_ram_budget(
            model_bytes=90 * GIB, gpu_budget_bytes=14 * GIB, phase="eval", run_dir="runs/demo"
        )
    assert exc_big.value.exceeds_total_ram is True
    assert "--allow-disk-offload" in str(exc_big.value)

    # Explicit --allow-disk-offload skips RAM-limit offload block.
    monkeypatch.setenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV, "1")
    skipped = cuda_oom.check_offload_ram_budget(model_bytes=90 * GIB, gpu_budget_bytes=14 * GIB)
    assert skipped["checked"] is False

    # cli.main returns EXIT_RAM_LIMIT_EXCEEDED (76) even when RamLimitExceeded is chained from a CUDA OOM.
    def chained_ram_stop(args):
        try:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        except RuntimeError as oom:
            raise exc from oom

    monkeypatch.setattr(cli, "cmd_report", chained_ram_stop)
    assert cli.main(["report", "--from-run", "r"]) == cuda_oom.EXIT_RAM_LIMIT_EXCEEDED
    assert "RAM LIMIT EXCEEDED" in capsys.readouterr().err


def test_preload_ram_limit_check_blocks_cpu_and_explicit_cpu_device_map(monkeypatch, tiny_model_and_tokenizer):
    from ablator import provenance

    monkeypatch.setenv(cuda_oom.RAM_LIMIT_BYTES_ENV, str(10 * GIB))
    monkeypatch.setenv(cuda_oom.RAM_TOTAL_BYTES_ENV, str(12 * GIB))
    monkeypatch.setenv(cuda_oom.RAM_EFFECTIVE_TOTAL_BYTES_ENV, str(12 * GIB))
    monkeypatch.delenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV, raising=False)
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
    monkeypatch.setattr(cuda_oom, "_cgroup_bytes_left", lambda: 10 * GIB)
    monkeypatch.setattr(cuda_oom, "estimate_model_weight_bytes", lambda *a, **kw: 20 * GIB)

    called = []
    monkeypatch.setattr(provenance.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: called.append(True))
    with pytest.raises(cuda_oom.RamLimitExceeded):
        provenance.load_model_and_tokenizer(str(tiny_model_and_tokenizer), device="cpu")
    assert called == []

    # Explicit device="cpu" ignores cap["cpu"] placement budgets when the model fits within RAM limit (Codex R5 P2).
    monkeypatch.setattr(cuda_oom, "estimate_model_weight_bytes", lambda *a, **kw: 4 * GIB)
    provenance._check_ram_limit_before_load(
        tiny_model_and_tokenizer,
        auto_cls=provenance.AutoModelForCausalLM,
        config=None,
        device="cpu",
        cap={"cpu": 1 * GIB},
        ple_plan=None,
        dtype=torch.bfloat16,
        gpu_only=False,
    )
    monkeypatch.setattr(cuda_oom, "estimate_model_weight_bytes", lambda *a, **kw: 20 * GIB)

    # Explicit CPU-only device_map dict on a CUDA host must NOT subtract unreferenced GPU free memory (Codex P2).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (48 * GIB, 48 * GIB))
    with pytest.raises(cuda_oom.RamLimitExceeded):
        provenance._check_ram_limit_before_load(
            tiny_model_and_tokenizer,
            auto_cls=provenance.AutoModelForCausalLM,
            config=None,
            device={"": "cpu"},
            cap=None,
            ple_plan=None,
            dtype=torch.bfloat16,
            gpu_only=False,
        )

    # Explicit device_map dict: test real prefix-matching on tiny_cfg AND verify cap["cpu"] is ignored for explicit
    # dicts when CPU-assigned weights fit inside ABULATOR_RAM_LIMIT_BYTES (Codex R3 P2, Claude R3).
    from transformers import AutoConfig

    tiny_cfg = AutoConfig.from_pretrained(str(tiny_model_and_tokenizer))
    tiny_mixed_map = {
        "model.embed_tokens": 0, "model.layers.0": "cpu", "model.layers.1": 0,
        "model.layers.2": 0, "model.norm": 0, "lm_head": 0,
    }
    total_tiny, cpu_tiny = provenance._estimate_explicit_cpu_map_bytes(
        provenance.AutoModelForCausalLM, tiny_cfg, tiny_mixed_map, torch.bfloat16
    )
    assert 0 < cpu_tiny < total_tiny
    provenance._check_ram_limit_before_load(
        tiny_model_and_tokenizer,
        auto_cls=provenance.AutoModelForCausalLM,
        config=tiny_cfg,
        device=tiny_mixed_map,
        cap={"cpu": 1},  # ignored for explicit dict device_map
        ple_plan=None,
        dtype=torch.bfloat16,
        gpu_only=False,
    )

    # Mixed explicit device_map dict: CPU-assigned module bytes exceeding RAM limit must be blocked even when a
    # referenced GPU has abundant free VRAM (Codex R2 P2).
    monkeypatch.setattr(provenance, "_estimate_explicit_cpu_map_bytes", lambda *a, **kw: (25 * GIB, 15 * GIB))
    with pytest.raises(cuda_oom.RamLimitExceeded):
        provenance._check_ram_limit_before_load(
            tiny_model_and_tokenizer,
            auto_cls=provenance.AutoModelForCausalLM,
            config=object(),
            device={"model.embed_tokens": 0, "model.layers.0": "cpu"},
            cap=None,
            ple_plan=None,
            dtype=torch.bfloat16,
            gpu_only=False,
        )

    # PLE plan must NOT double-subtract ple_bytes from orig_cpu_budget (Claude R2 P2 #4):
    # 20 GiB CPU budget, 11 GiB PLE, non-PLE fits on GPU -> must pass (limit 25 GiB).
    monkeypatch.setenv(cuda_oom.RAM_LIMIT_BYTES_ENV, str(25 * GIB))
    monkeypatch.setenv(cuda_oom.RAM_TOTAL_BYTES_ENV, str(32 * GIB))
    monkeypatch.setenv(cuda_oom.RAM_EFFECTIVE_TOTAL_BYTES_ENV, str(32 * GIB))
    monkeypatch.setattr(cuda_oom, "_cgroup_bytes_left", lambda: 25 * GIB)
    provenance._check_ram_limit_before_load(
        tiny_model_and_tokenizer,
        auto_cls=provenance.AutoModelForCausalLM,
        config=None,
        device={"model.layers.0": 0},
        cap={"cpu": 9 * GIB},  # already reduced by 11 GiB PLE inside _plan_no_placement_device_map
        ple_plan={
            "placement": "cpu_ram",
            "bytes": 11 * GIB,
            "non_ple_bytes": 10 * GIB,
            "gpu_budgets": {0: 20 * GIB},
            "orig_cpu_budget": 20 * GIB,
            "effective_cpu_budget": 9 * GIB,
        },
        dtype=torch.bfloat16,
        gpu_only=False,
    )


def test_run_sh_stops_safely_on_exit_76_and_detects_cgroup_oom_kill(tmp_path):
    # 1. Offload fallback python -m ablator.cuda_oom exits 76 -> run.sh stops safely without retrying or raising limit.
    env76, _, calls76, _ = _setup_synthetic_cgroup(
        tmp_path / "stop76",
        uv_phase_snippet='case "$*" in *"ablator edit"*) exit 75 ;; esac',
        oom_cmd_snippet='echo "RAM LIMIT EXCEEDED (safety stop)" >&2; exit 76',
    )
    p76 = _run_sh(MODEL, "--only", "edit", "--run-dir", _records_dir(tmp_path / "stop76"), env=env76)
    assert p76.returncode == 1, p76.stdout + p76.stderr
    assert "RAM LIMIT EXCEEDED" in p76.stderr
    assert "edit: failed with code 76 (RAM limit exceeded; safety stop)" in p76.stdout
    edit_calls = [ln for ln in calls76.read_text(encoding="utf-8").splitlines() if "ablator edit" in ln]
    assert len(edit_calls) == 1

    # 2. Runtime cgroup OOM-kill increments memory.events oom_kill -> run.sh detects it and prints rerun guidance.
    uid = os.getuid()
    oom_scope_dir = (
        tmp_path / "oom_ev" / "sys_cgroup" / "user.slice" / f"user-{uid}.slice"
        / f"user@{uid}.service" / "app.slice" / "active.scope"
    )
    env_oom, _, calls_oom, _ = _setup_synthetic_cgroup(
        tmp_path / "oom_ev",
        uv_phase_snippet=(
            'case "$*" in *"ablator edit"*) '
            f'printf "oom 1\\noom_kill 1\\noom_group_kill 0\\n" > "{oom_scope_dir}/memory.events"; exit 137 ;; esac'
        ),
    )
    p_oom = _run_sh(MODEL, "--only", "edit", "--run-dir", _records_dir(tmp_path / "oom_ev"), env=env_oom)
    assert p_oom.returncode == 1, p_oom.stdout + p_oom.stderr
    assert "stopped by the cgroup v2 RAM limit" in p_oom.stderr
    assert "--ram-limit-pct 90" in p_oom.stderr
    assert "--from edit" in p_oom.stderr
    assert "edit: failed with code 137 (RAM limit / cgroup OOM)" in p_oom.stdout
    assert len([ln for ln in calls_oom.read_text(encoding="utf-8").splitlines() if "ablator edit" in ln]) == 1

    # 3. Direct cuda_oom._cli_fallback_main with --model exits 76 when estimated model weights exceed RAM limit.
    fake_model_dir = tmp_path / "big_model"
    fake_model_dir.mkdir()
    (fake_model_dir / "config.json").write_text(json.dumps({"torch_dtype": "bfloat16"}), encoding="utf-8")
    (fake_model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 80 * GIB}, "weight_map": {}}), encoding="utf-8"
    )
    # Also verify FP32 checkpoint file-size fallback scales by dtype and safetensors headers compute exact BF16 size
    # without overcounting FP32 files by 2x (Codex R6 P2).
    fp32_idx_dir = tmp_path / "fp32_idx"
    fp32_idx_dir.mkdir()
    (fp32_idx_dir / "config.json").write_text(json.dumps({"torch_dtype": "float32"}), encoding="utf-8")
    (fp32_idx_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 40 * GIB}, "weight_map": {}}), encoding="utf-8"
    )
    assert cuda_oom.estimate_model_weight_bytes(fp32_idx_dir, dtype=torch.bfloat16) == 20 * GIB

    unknown_dtype_dir = tmp_path / "unknown_dtype"
    unknown_dtype_dir.mkdir()
    (unknown_dtype_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 40 * GIB}, "weight_map": {}}), encoding="utf-8"
    )
    assert cuda_oom.estimate_model_weight_bytes(unknown_dtype_dir, dtype=torch.bfloat16) is None

    import struct as _struct

    fp32_st_dir = tmp_path / "fp32_st"
    fp32_st_dir.mkdir()
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [1024, 1024], "data_offsets": [0, 4 * 1024 * 1024]}}).encode()
    (fp32_st_dir / "model.safetensors").write_bytes(_struct.pack("<Q", len(hdr)) + hdr)
    assert cuda_oom.estimate_model_weight_bytes(fp32_st_dir, dtype=torch.bfloat16) == 2 * 1024 * 1024

    # HF cache snapshot layout with symlinked shards into ../../blobs/ must still resolve headers (Claude R7 P2).
    blobs_dir = tmp_path / "hf_cache" / "blobs"
    snap_dir = tmp_path / "hf_cache" / "snapshots" / "rev1"
    blobs_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)
    blob_file = blobs_dir / "deadbeef"
    blob_file.write_bytes(_struct.pack("<Q", len(hdr)) + hdr)
    (snap_dir / "model-00001-of-00001.safetensors").symlink_to(blob_file)
    (snap_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 4 * 1024 * 1024}, "weight_map": {"w": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    assert cuda_oom.estimate_model_weight_bytes(snap_dir, dtype=torch.bfloat16) == 2 * 1024 * 1024

    # --allow-ram-swap accounts for available swap headroom in preflight checks and host CPU budget (Codex R7 P2).
    swap_ok = cuda_oom.check_offload_ram_budget(
        model_bytes=50 * GIB,
        gpu_budget_bytes=0,
        limit_bytes=40 * GIB,
        total_ram_bytes=48 * GIB,
        effective_total_bytes=48 * GIB,
        current_cgroup_used=0,
        is_offload=False,
        allow_disk_offload=False,
        allow_swap=True,
        swap_free_bytes=20 * GIB,
    )
    assert swap_ok["fits"] is True
    with pytest.raises(cuda_oom.RamLimitExceeded) as exc_swap:
        cuda_oom.check_offload_ram_budget(
            model_bytes=70 * GIB,
            gpu_budget_bytes=0,
            limit_bytes=40 * GIB,
            total_ram_bytes=48 * GIB,
            effective_total_bytes=48 * GIB,
            current_cgroup_used=0,
            is_offload=False,
            allow_disk_offload=False,
            allow_swap=True,
            swap_free_bytes=20 * GIB,
        )
    assert "available swap" in str(exc_swap.value)

    # Verify _cgroup_swap_bytes_left hierarchy semantics (max / finite / 0; Claude R8 nit).
    cg_root = tmp_path / "swap_cg"
    leaf = cg_root / "parent" / "child"
    leaf.mkdir(parents=True)
    proc_cg = tmp_path / "swap_proc_cgroup"
    proc_cg.write_text("0::/parent/child\n", encoding="utf-8")
    (cg_root / "parent" / "memory.swap.max").write_text("max\n", encoding="utf-8")
    (leaf / "memory.swap.max").write_text("max\n", encoding="utf-8")
    assert cuda_oom._cgroup_swap_bytes_left(str(cg_root), str(proc_cg)) is None
    (cg_root / "parent" / "memory.swap.max").write_text(f"{10 * GIB}\n", encoding="utf-8")
    (cg_root / "parent" / "memory.swap.current").write_text(f"{3 * GIB}\n", encoding="utf-8")
    assert cuda_oom._cgroup_swap_bytes_left(str(cg_root), str(proc_cg)) == 7 * GIB
    (leaf / "memory.swap.max").write_text("0\n", encoding="utf-8")
    assert cuda_oom._cgroup_swap_bytes_left(str(cg_root), str(proc_cg)) == 0
    cli_env = _clean_ram_env()
    cli_env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    cli_env[cuda_oom.RAM_LIMIT_BYTES_ENV] = str(40 * GIB)
    cli_env[cuda_oom.RAM_TOTAL_BYTES_ENV] = str(48 * GIB)
    cli_env[cuda_oom.RAM_EFFECTIVE_TOTAL_BYTES_ENV] = str(48 * GIB)
    cli_env[cuda_oom.RAM_LIMIT_SOURCE_ENV] = "default:85%"
    p_cli = subprocess.run(
        [sys.executable, "-m", "ablator.cuda_oom", "--model", str(fake_model_dir),
         "--phase", "edit", "--run-dir", "runs/test", "--device", "cpu"],
        capture_output=True, text=True, env=cli_env, check=False,
    )
    assert p_cli.returncode == cuda_oom.EXIT_RAM_LIMIT_EXCEEDED, p_cli.stdout + p_cli.stderr
    assert "RAM LIMIT EXCEEDED" in p_cli.stderr
    assert "--allow-disk-offload" in p_cli.stderr

    # 4. cuda_oom._cli_fallback_main redirects noisy estimator prints to stderr so stdout stays pure JSON (Claude R2 P2 #5).
    noisy_script = (
        "import ablator.cuda_oom as c, sys\n"
        "def noisy(*a, **kw):\n"
        "    print('NOISY_REMOTE_CODE_STDOUT')\n"
        "    return 1024\n"
        "c.estimate_model_weight_bytes = noisy\n"
        "c.fallback_max_memory = lambda: {'cpu': '4096MiB'}\n"
        "sys.exit(c._cli_fallback_main(['--model', 'fake', '--device', 'cpu']))\n"
    )
    p_noisy = subprocess.run(
        [sys.executable, "-c", noisy_script],
        capture_output=True, text=True, env=cli_env, check=False,
    )
    assert p_noisy.returncode == 0, p_noisy.stdout + p_noisy.stderr
    assert json.loads(p_noisy.stdout) == {"cpu": "4096MiB"}
    assert "NOISY_REMOTE_CODE_STDOUT" in p_noisy.stderr

    # 5. run.sh forwards --revision to python -m ablator.cuda_oom and warns unconditionally on Linger=no
    #    (Codex R2 P2 #1, Claude R2 P1 #1).
    rev_log = tmp_path / "rev_case" / "oom_args.log"
    env_rev, _, _, _ = _setup_synthetic_cgroup(
        tmp_path / "rev_case",
        uv_phase_snippet='case "$*" in *"ablator edit"*) [ "${ABULATOR_EXPERT_OFFLOAD:-}" = pinned ] || exit 75 ;; esac',
        oom_cmd_snippet=f'echo "$*" > "{rev_log}"; echo \'{{"0": "28GiB", "cpu": "40GiB"}}\'',
    )
    fake_loginctl = tmp_path / "rev_case" / "bin" / "loginctl"
    fake_loginctl.write_text("#!/bin/sh\necho no\n", encoding="utf-8")
    fake_loginctl.chmod(0o755)
    p_rev = _run_sh(
        MODEL, "--only", "edit", "--run-dir", _records_dir(tmp_path / "rev_case"),
        "--edit-args", "--revision deadbeef1234", env=env_rev,
    )
    assert p_rev.returncode == 0, p_rev.stdout + p_rev.stderr
    assert "--revision deadbeef1234" in rev_log.read_text(encoding="utf-8")
    assert "Linger=no" in p_rev.stderr


def test_environment_timing_and_colab_ram_limit_integration(monkeypatch):
    monkeypatch.setenv(cuda_oom.RAM_LIMIT_BYTES_ENV, str(50 * GIB))
    monkeypatch.setenv(cuda_oom.RAM_LIMIT_SOURCE_ENV, "default:85%")
    monkeypatch.setenv(cuda_oom.RAM_SWAP_ALLOWED_ENV, "0")

    env_info = environment.collect()
    assert env_info["ram_limit_bytes"] == 50 * GIB
    assert env_info["ram_limit_source"] == "default:85%"
    assert env_info["ram_swap_allowed"] is False
    for key in ("ram_limit_bytes", "ram_limit_source", "ram_swap_allowed"):
        assert key in environment.NAMES_ONLY

    rec = StepTimer("edit").finish(gpu_model="x", gpu_count=1, offload_enabled=False)
    assert rec["ram_limit_bytes"] == 50 * GIB
    assert rec["ram_limit_source"] == "default:85%"
    assert rec["ram_swap_allowed"] is False

    # colab._extract_flag_value treats --ram-limit-pct and --ram-limit as value-taking run.sh flags.
    assert colab._extract_flag_value(["--ram-limit-pct", "90", "--only", "edit"], "--only") == "edit"
    assert colab._extract_flag_value(["--ram-limit", "40G", "--from", "eval"], "--from") == "eval"

    # colab remote driver opts out of run.sh systemd-run wrap by default (Claude P1 #3), unless caller sets --ram-limit*.
    default_script = colab.build_remote_driver_script(
        model=MODEL, run_rel_dir="runs/m/r1", run_sh_args=(), no_publish=True
    )
    assert "--no-ram-limit" in default_script
    explicit_script = colab.build_remote_driver_script(
        model=MODEL, run_rel_dir="runs/m/r1", run_sh_args=("--ram-limit-pct", "90"), no_publish=True
    )
    assert "--ram-limit-pct 90" in explicit_script and "--no-ram-limit" not in explicit_script


def _host_supports_live_systemd_cgroup_v2() -> bool:
    if sys.platform != "linux" or not Path("/sys/fs/cgroup/cgroup.controllers").is_file():
        return False
    if "memory" not in Path("/sys/fs/cgroup/cgroup.controllers").read_text(encoding="utf-8").split():
        return False
    if not shutil.which("systemd-run"):
        return False
    probe = subprocess.run(
        [
            "systemd-run", "--user", "--scope", "--quiet", "--collect",
            "-p", "MemoryMax=1G", "-p", "MemorySwapMax=0", "--",
            "bash", "-c",
            'cg=$(awk -F:: \'$1=="0"{print $2}\' /proc/self/cgroup); '
            '[ "$(cat "/sys/fs/cgroup${cg}/memory.max")" = "1073741824" ]',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.returncode == 0


def test_live_cgroup_v2_enforcement_oom_detection_and_sigterm_propagation(tmp_path):
    """Live Linux kernel integration: real MemoryMax/MemorySwapMax=0, real OOM-kill detection, and SIGTERM cleanup."""
    if not _host_supports_live_systemd_cgroup_v2():
        pytest.skip("host does not provide live systemd-run --user --scope cgroup v2 memory delegation")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    run_dir = _records_dir(tmp_path)
    out_log = tmp_path / "inside.txt"
    phase_pid_file = tmp_path / "phase.pid"
    term_flag = tmp_path / "term.flag"

    sys_py = shutil.which("python3") or sys.executable
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        '  *"--version"*) echo "uv 0.0.0" ;;\n'
        '  *"pip install --help"*) echo "--torch-backend" ;;\n'
        f'  *"python find"*) echo "{sys_py}" ;;\n'
        '  *"python -c"*) exit 0 ;;\n'
        '  *"ablator report"*)\n'
        '    cg=$(awk -F:: \'$1=="0"{print $2}\' /proc/self/cgroup)\n'
        f'    echo "$(cat "/sys/fs/cgroup${{cg}}/memory.max")|$(cat "/sys/fs/cgroup${{cg}}/memory.swap.max")" > "{out_log}" ;;\n'
        '  *"ablator edit"*)\n'
        f'    "{sys_py}" -c "b = bytearray(256 * 1024 * 1024); b[0] = 1"\n'
        '    exit $? ;;\n'
        '  *"ablator export"*)\n'
        f'    echo $$ > "{phase_pid_file}"\n'
        f'    trap \'echo got_term > "{term_flag}"; exit 143\' TERM\n'
        '    sleep 30 &\n'
        '    wait $! ;;\n'
        'esac\n'
        'exit 0\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    env = _clean_ram_env()
    env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"

    # Run inside a fresh unlimited user scope so we test fresh-session wrapping even when pytest itself runs under
    # run_pytest.sh's MemoryMax=8G leaf scope.
    def _run_in_clean_scope(*run_args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["systemd-run", "--user", "--scope", "--quiet", "--collect", "--", "bash", str(RUN_SH), *run_args],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, env=env, check=False,
        )

    # 1. Real MemoryMax + MemorySwapMax=0 verified in kernel cgroupfs.
    p_ok = _run_in_clean_scope(MODEL, "--only", "report", "--run-dir", run_dir, "--ram-limit", "1GiB")
    assert p_ok.returncode == 0, p_ok.stdout + p_ok.stderr
    assert out_log.read_text(encoding="utf-8").strip() == f"{1 * GIB}|0"

    # 2. Real kernel OOM-kill under 128 MiB limit (child allocates 256 MiB -> child killed, run.sh survives) is detected.
    p_oom = _run_in_clean_scope(MODEL, "--only", "edit", "--run-dir", run_dir, "--ram-limit", "128MiB")
    assert p_oom.returncode == 1, p_oom.stdout + p_oom.stderr
    assert "stopped by the cgroup v2 RAM limit" in p_oom.stderr
    assert "RAM limit / cgroup OOM" in p_oom.stdout

    # 3. Real SIGTERM to outer run.sh propagates cleanly into the systemd scope and stops the phase.
    proc = subprocess.Popen(
        [
            "systemd-run", "--user", "--scope", "--quiet", "--collect", "--",
            "bash", str(RUN_SH), MODEL, "--only", "export", "--run-dir", run_dir, "--ram-limit", "1GiB",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not phase_pid_file.exists():
        time.sleep(0.05)
    assert phase_pid_file.exists(), "phase process did not start within 5s"
    phase_pid = int(phase_pid_file.read_text(encoding="utf-8").strip())
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=5.0)
    assert term_flag.exists() and "got_term" in term_flag.read_text(encoding="utf-8")
    with pytest.raises(ProcessLookupError):
        os.kill(phase_pid, 0)


def test_swap_headroom_and_device_filtered_in_process_offload(monkeypatch):
    """Issue #1509: `_cpu_bounded_now` preserves `--allow-ram-swap` headroom consistently with `fallback_max_memory`,
    and `turn_offload_on_in_process` / `run_with_in_process_offload_retry` filter GPU budgets by target `device`."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (48 * GIB, 48 * GIB))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.delenv(cuda_oom.FALLBACK_GPU_FRACTION_ENV, raising=False)
    monkeypatch.delenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV, raising=False)
    monkeypatch.delenv(cuda_oom.RAM_ALLOW_SWAP_ENV, raising=False)
    monkeypatch.delenv(cuda_oom.RAM_SWAP_ALLOWED_ENV, raising=False)
    monkeypatch.delenv(cuda_oom.RAM_LIMIT_BYTES_ENV, raising=False)
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
    monkeypatch.setenv(cuda_oom.FALLBACK_ENV, "retry")

    # 1. `_cpu_bounded_now` and `fallback_max_memory` agree on `--allow-ram-swap` headroom (Defect 1).
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: 40 * GIB)
    monkeypatch.setattr(cuda_oom, "_available_swap_bytes", lambda: 20 * GIB)

    # Without swap opt-in (swap_allowed=None or False), swap is NOT added.
    _, cap_none, _ = cuda_oom.plan_load("auto", {0: 20 * GIB, "cpu": 60 * GIB})
    assert cap_none["cpu"] == int(40 * GIB * cuda_oom.FALLBACK_CPU_FRACTION)

    monkeypatch.setenv(cuda_oom.RAM_LIMIT_BYTES_ENV, str(40 * GIB))
    monkeypatch.setenv(cuda_oom.RAM_SWAP_ALLOWED_ENV, "0")
    _, cap_disallowed, _ = cuda_oom.plan_load("auto", {0: 20 * GIB, "cpu": 60 * GIB})
    assert cap_disallowed["cpu"] == int(40 * GIB * cuda_oom.FALLBACK_CPU_FRACTION)

    # With ABULATOR_RAM_SWAP_ALLOWED=1 (or ABULATOR_ALLOW_RAM_SWAP=1), swap headroom is preserved through plan_load.
    monkeypatch.setenv(cuda_oom.RAM_SWAP_ALLOWED_ENV, "1")
    fb_budget = cuda_oom.fallback_max_memory()
    expected_cpu = int(60 * GIB * cuda_oom.FALLBACK_CPU_FRACTION)
    assert fb_budget["cpu"] == f"{expected_cpu // MIB}MiB"
    _, cap_swap, _ = cuda_oom.plan_load("auto", {0: 20 * GIB, "cpu": fb_budget["cpu"]})
    assert cap_swap["cpu"] == expected_cpu

    monkeypatch.delenv(cuda_oom.RAM_SWAP_ALLOWED_ENV, raising=False)
    monkeypatch.setenv(cuda_oom.RAM_ALLOW_SWAP_ENV, "1")
    assert cuda_oom._cpu_bounded_now({"cpu": 60 * GIB})["cpu"] == expected_cpu

    # Zero free RAM + swap headroom still computes swap * FALLBACK_CPU_FRACTION in both helpers.
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: 0)
    expected_zero = int(20 * GIB * cuda_oom.FALLBACK_CPU_FRACTION)
    assert cuda_oom.fallback_max_memory()["cpu"] == f"{expected_zero // MIB}MiB"
    assert cuda_oom._cpu_bounded_now({"cpu": 60 * GIB})["cpu"] == expected_zero

    # Unknown host memory leaves cap["cpu"] untouched.
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: None)
    assert cuda_oom._cpu_bounded_now({"cpu": 12 * GIB})["cpu"] == 12 * GIB

    # 2. Shared `_gpu_budget_bytes_for_device` helper covers cpu/mps/single-GPU/auto/explicit-dict (Defect 2).
    sample_budget = {"0": "20GiB", "1": "12GiB", "cpu": "30GiB"}
    assert cuda_oom._gpu_budget_bytes_for_device(sample_budget, "cpu") == 0
    assert cuda_oom._gpu_budget_bytes_for_device(sample_budget, "mps") == 0
    assert cuda_oom._gpu_budget_bytes_for_device(sample_budget, "mps:0") == 0
    assert cuda_oom._gpu_budget_bytes_for_device(sample_budget, "cuda:0") == 20 * GIB
    assert cuda_oom._gpu_budget_bytes_for_device(sample_budget, "cuda:1") == 12 * GIB
    assert cuda_oom._gpu_budget_bytes_for_device(sample_budget, "cuda:9") == 0
    assert cuda_oom._gpu_budget_bytes_for_device(sample_budget, "cuda") == 12 * GIB  # current_device == 1
    assert cuda_oom._gpu_budget_bytes_for_device(sample_budget, "auto") == 32 * GIB
    assert cuda_oom._gpu_budget_bytes_for_device(sample_budget, None) == 32 * GIB
    assert cuda_oom._gpu_budget_bytes_for_device(sample_budget, {"a": 1, "b": "cpu"}) == 12 * GIB
    assert cuda_oom._gpu_budget_bytes_for_device(sample_budget, {"a": "cpu"}) == 0

    # 3. `turn_offload_on_in_process(..., device="cuda:0")` rejects a model that exceeds 1 GPU + RAM limit even on a
    #    2-GPU host, without mutating env, while `device="auto"` accepts it using both GPUs.
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: 25 * GIB)
    monkeypatch.setattr(cuda_oom, "_cgroup_bytes_left", lambda: 25 * GIB)
    monkeypatch.setattr(cuda_oom, "_host_mem_available_bytes", lambda: 25 * GIB)
    monkeypatch.setenv(cuda_oom.RAM_LIMIT_BYTES_ENV, str(25 * GIB))
    monkeypatch.setenv(cuda_oom.RAM_TOTAL_BYTES_ENV, str(32 * GIB))
    monkeypatch.setenv(cuda_oom.RAM_EFFECTIVE_TOTAL_BYTES_ENV, str(32 * GIB))
    monkeypatch.setenv(cuda_oom.RAM_SWAP_ALLOWED_ENV, "0")
    monkeypatch.delenv(cuda_oom.RAM_ALLOW_SWAP_ENV, raising=False)
    for var in ("ABULATOR_EXPERT_OFFLOAD", "ABULATOR_MAX_MEMORY", "ABULATOR_PIN_OFFLOADED", cuda_oom.FALLBACK_ENV):
        monkeypatch.delenv(var, raising=False)

    # Each GPU gets floor(48 * 0.6) = 28.8 GiB -> 2 GPUs = 57.6 GiB > 50 GiB, but 1 GPU = 28.8 GiB leaves 21.2 GiB
    # offload + working buffer > 25 GiB RAM limit.
    with pytest.raises(cuda_oom.RamLimitExceeded):
        cuda_oom.turn_offload_on_in_process("post-release", model_bytes=50 * GIB, device="cuda:0", phase="extract")
    assert "ABULATOR_EXPERT_OFFLOAD" not in os.environ

    # `run_with_in_process_offload_retry` forwards `model_bytes` and `device` as well.
    monkeypatch.setenv(cuda_oom.GPU_ONLY_ENV, "1")
    with pytest.raises(cuda_oom.RamLimitExceeded):
        cuda_oom.run_with_in_process_offload_retry(
            lambda: (_ for _ in ()).throw(cuda_oom.GpuOnlyLoadDoesNotFit("oom")),
            reason="post-release",
            model_bytes=50 * GIB,
            device="cuda:0",
            phase="extract",
        )
    assert "ABULATOR_EXPERT_OFFLOAD" not in os.environ

    # Multi-GPU `device="auto"` fits across both cards and turns offload on.
    budget_ok = cuda_oom.turn_offload_on_in_process(
        "post-release", model_bytes=50 * GIB, device="auto", phase="extract"
    )
    assert "0" in budget_ok and "1" in budget_ok
    assert os.environ["ABULATOR_EXPERT_OFFLOAD"] == "pinned"
