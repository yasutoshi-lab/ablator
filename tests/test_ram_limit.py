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
    parent_max_gib: int | None = None,
    has_memory_controller: bool = True,
    cgroup_v2_mounted: bool = True,
    apply_memory_max: bool = True,
    apply_swap_max: bool = True,
    systemd_run_present: bool = True,
    systemd_run_fails: bool = False,
    uv_phase_snippet: str = "",
    oom_cmd_snippet: str = 'echo \'{"0": "28GiB", "cpu": "40GiB"}\'',
) -> tuple[dict[str, str], Path, Path, Path]:
    """Create synthetic /proc/meminfo, cgroup v2 hierarchy, fake uv, and fake systemd-run for deterministic tests."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    cg_root = tmp_path / "sys_cgroup"
    cg_root.mkdir(parents=True, exist_ok=True)
    if cgroup_v2_mounted:
        controllers = "cpu io memory pids\n" if has_memory_controller else "cpu io pids\n"
        (cg_root / "cgroup.controllers").write_text(controllers, encoding="utf-8")
    parent_dir = cg_root / "user.slice" / "parent.scope"
    parent_dir.mkdir(parents=True, exist_ok=True)
    (parent_dir / "memory.max").write_text(
        f"{parent_max_gib * GIB}\n" if parent_max_gib is not None else "max\n", encoding="utf-8"
    )
    (parent_dir / "memory.swap.max").write_text("max\n", encoding="utf-8")
    (parent_dir / "memory.events").write_text("oom 0\noom_kill 0\noom_group_kill 0\n", encoding="utf-8")

    proc_meminfo = tmp_path / "proc_meminfo"
    proc_meminfo.write_text(
        f"MemTotal:       {mem_total_gib * 1024 * 1024} kB\n"
        f"MemFree:        {mem_avail_gib * 1024 * 1024} kB\n"
        f"MemAvailable:   {mem_avail_gib * 1024 * 1024} kB\n",
        encoding="utf-8",
    )
    proc_cgroup = tmp_path / "proc_cgroup"
    proc_cgroup.write_text("0::/user.slice/parent.scope\n", encoding="utf-8")
    proc_mountinfo = tmp_path / "proc_mountinfo"
    proc_mountinfo.write_text(
        f"29 22 0:26 / {cg_root} rw,nosuid,nodev,noexec - cgroup2 cgroup2 rw\n", encoding="utf-8"
    )

    systemd_log = tmp_path / "systemd_run.log"
    calls_log = tmp_path / "calls.log"
    scope_dir = cg_root / "user.slice" / "active.scope"
    scope_dir.mkdir(parents=True, exist_ok=True)
    (scope_dir / "memory.events").write_text("oom 0\noom_kill 0\noom_group_kill 0\n", encoding="utf-8")

    if systemd_run_present:
        fake_sd = bin_dir / "systemd-run"
        if systemd_run_fails:
            fake_sd.write_text("#!/bin/sh\necho 'Failed to connect to bus' >&2\nexit 1\n", encoding="utf-8")
        else:
            apply_mem = "1" if apply_memory_max else "0"
            apply_sw = "1" if apply_swap_max else "0"
            fake_sd.write_text(
                "#!/usr/bin/env bash\n"
                "set -u\n"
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
                f'if [ "{apply_sw}" = 1 ]; then echo "$swap_max" > "{scope_dir}/memory.swap.max"; else echo "max" > "{scope_dir}/memory.swap.max"; fi\n'
                f'active_cg="{tmp_path}/proc_cgroup_active"\n'
                'echo "0::/user.slice/active.scope" > "$active_cg"\n'
                'export ABULATOR_PROC_CGROUP="$active_cg"\n'
                'exec "$@"\n',
                encoding="utf-8",
            )
        fake_sd.chmod(0o755)
    else:
        # Build isolated PATH without systemd-run (copy/symlink minimal utilities only).
        for tool in ("awk", "basename", "bash", "cat", "date", "df", "dirname", "grep", "head",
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
        f'    echo "$*|ram_bytes=${{ABULATOR_RAM_LIMIT_BYTES:-}}|ram_src=${{ABULATOR_RAM_LIMIT_SOURCE:-}}|swap=${{ABULATOR_RAM_SWAP_ALLOWED:-}}|phase=${{ABULATOR_CURRENT_PHASE:-}}" >> "{calls_log}"\n'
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


def test_run_sh_default_85pct_and_parent_cgroup_clamping(tmp_path):
    # Default 85% of 64 GiB = 54.40 GiB (page-aligned), MemorySwapMax=0, env propagated to phases.
    env, sd_log, calls_log, _ = _setup_synthetic_cgroup(tmp_path, mem_total_gib=64, mem_avail_gib=60)
    proc = _run_sh(MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path), env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    expected_85 = (int(64 * GIB * 0.85) // 4096) * 4096
    sd_line = sd_log.read_text(encoding="utf-8").strip()
    assert f"MemoryMax={expected_85}" in sd_line
    assert "MemorySwapMax=0" in sd_line
    assert "WARNING: Swap is enabled" not in proc.stderr
    calls = calls_log.read_text(encoding="utf-8")
    assert f"ram_bytes={expected_85}|ram_src=default:85%|swap=0|phase=report" in calls
    assert "MemTotal 64.00 GiB, MemAvailable 60.00 GiB" in proc.stdout
    assert "ram limit: 85.0%" in proc.stdout

    # Parent cgroup 32 GiB < host MemTotal 64 GiB -> effective_total = 32 GiB, 85% = 27.20 GiB.
    env_p, sd_p, _, _ = _setup_synthetic_cgroup(
        tmp_path / "parent", mem_total_gib=64, mem_avail_gib=60, parent_max_gib=32
    )
    proc_p = _run_sh(MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path / "parent"), env=env_p)
    assert proc_p.returncode == 0, proc_p.stdout + proc_p.stderr
    expected_p = (int(32 * GIB * 0.85) // 4096) * 4096
    assert f"MemoryMax={expected_p}" in sd_p.read_text(encoding="utf-8")
    assert "parent cgroup memory.max 32.00 GiB" in proc_p.stdout

    # Absolute --ram-limit 48G inside 32 GiB parent cgroup clamps to parent 32 GiB with warning.
    env_c, sd_c, _, _ = _setup_synthetic_cgroup(
        tmp_path / "clamp", mem_total_gib=64, mem_avail_gib=60, parent_max_gib=32
    )
    proc_c = _run_sh(
        MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path / "clamp"), "--ram-limit", "48G", env=env_c
    )
    assert proc_c.returncode == 0, proc_c.stdout + proc_c.stderr
    assert f"MemoryMax={32 * GIB}" in sd_c.read_text(encoding="utf-8")
    assert "clamped to 32.00 GiB" in proc_c.stdout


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
    ],
)
def test_run_sh_fails_closed_when_cgroup_v2_unavailable(tmp_path, kwargs, expected_fragment):
    env, _, _, _ = _setup_synthetic_cgroup(tmp_path, **kwargs)
    proc = _run_sh(MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path), env=env)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert expected_fragment in proc.stderr
    assert "--no-ram-limit" in proc.stderr

    # Explicit --no-ram-limit opts out cleanly even when cgroup v2 is unavailable.
    proc_opt_out = _run_sh(MODEL, "--only", "report", "--run-dir", _records_dir(tmp_path), "--no-ram-limit", env=env)
    assert proc_opt_out.returncode == 0, proc_opt_out.stdout + proc_opt_out.stderr
    assert "ram limit: disabled (--no-ram-limit)" in proc_opt_out.stdout


def test_offload_ram_budget_safety_stop_and_guidance(monkeypatch, capsys):
    # 62 GiB total, 85% = 52.7 GiB limit; 60 GiB model with 14.4 GiB GPU budget -> ~45.6 GiB offloaded + buffer > 52.7 GiB.
    total = 62 * GIB
    limit = int(total * 0.85)
    monkeypatch.setenv(cuda_oom.RAM_LIMIT_BYTES_ENV, str(limit))
    monkeypatch.setenv(cuda_oom.RAM_TOTAL_BYTES_ENV, str(total))
    monkeypatch.setenv(cuda_oom.RAM_EFFECTIVE_TOTAL_BYTES_ENV, str(total))
    monkeypatch.setenv(cuda_oom.RAM_LIMIT_SOURCE_ENV, "default:85%")
    monkeypatch.delenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV, raising=False)
    monkeypatch.setattr(cuda_oom, "_cgroup_bytes_left", lambda: limit)

    # Fits comfortably when model is 40 GiB with 14 GiB GPU budget (~26 GiB offloaded + ~5.9 GiB buffer < 52.7 GiB).
    ok = cuda_oom.check_offload_ram_budget(model_bytes=40 * GIB, gpu_budget_bytes=14 * GIB)
    assert ok["checked"] is True and ok["fits"] is True

    # Exceeds 85% limit (needs ~54.4 GiB < 62 GiB total) -> RamLimitExceeded with --ram-limit-pct override guidance.
    with pytest.raises(cuda_oom.RamLimitExceeded) as exc_info:
        cuda_oom.check_offload_ram_budget(
            model_bytes=60 * GIB,
            gpu_budget_bytes=int(14.4 * GIB),
            phase="edit",
            run_dir="runs/demo",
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


def test_preload_ram_limit_check_blocks_before_from_pretrained(monkeypatch, tiny_model_and_tokenizer):
    from ablator import provenance

    monkeypatch.setenv(cuda_oom.RAM_LIMIT_BYTES_ENV, str(10 * GIB))
    monkeypatch.setenv(cuda_oom.RAM_TOTAL_BYTES_ENV, str(12 * GIB))
    monkeypatch.setenv(cuda_oom.RAM_EFFECTIVE_TOTAL_BYTES_ENV, str(12 * GIB))
    monkeypatch.delenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV, raising=False)
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
    monkeypatch.setattr(cuda_oom, "_cgroup_bytes_left", lambda: 10 * GIB)
    monkeypatch.setattr(cuda_oom, "estimate_model_weight_bytes", lambda *a, **kw: 20 * GIB)

    called = []
    monkeypatch.setattr(
        provenance.AutoModelForCausalLM,
        "from_pretrained",
        lambda *a, **kw: called.append(True),
    )
    with pytest.raises(cuda_oom.RamLimitExceeded):
        provenance.load_model_and_tokenizer(str(tiny_model_and_tokenizer), device="cpu")
    assert called == []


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
    oom_scope_dir = tmp_path / "oom_ev" / "sys_cgroup" / "user.slice" / "active.scope"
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
    (fake_model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 80 * GIB}, "weight_map": {}}), encoding="utf-8"
    )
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


@pytest.mark.skipif(
    not _host_supports_live_systemd_cgroup_v2(),
    reason="host does not provide live systemd-run --user --scope cgroup v2 memory delegation",
)
def test_live_cgroup_v2_enforcement_oom_detection_and_sigterm_propagation(tmp_path):
    """Live Linux kernel integration: real MemoryMax/MemorySwapMax=0, real OOM-kill detection, and SIGTERM cleanup."""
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
        f'    "{sys_py}" -c "b = bytearray(128 * 1024 * 1024); b[0] = 1"\n'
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

    # 1. Real MemoryMax + MemorySwapMax=0 verified in kernel cgroupfs.
    p_ok = _run_sh(MODEL, "--only", "report", "--run-dir", run_dir, "--ram-limit", "1GiB", env=env)
    assert p_ok.returncode == 0, p_ok.stdout + p_ok.stderr
    assert out_log.read_text(encoding="utf-8").strip() == f"{1 * GIB}|0"

    # 2. Real kernel OOM-kill under 32 MiB limit is detected and reported with guidance.
    p_oom = _run_sh(MODEL, "--only", "edit", "--run-dir", run_dir, "--ram-limit", "32MiB", env=env)
    assert p_oom.returncode == 1, p_oom.stdout + p_oom.stderr
    assert "stopped by the cgroup v2 RAM limit" in p_oom.stderr
    assert "RAM limit / cgroup OOM" in p_oom.stdout

    # 3. Real SIGTERM to outer run.sh propagates cleanly into the systemd scope and stops the phase.
    proc = subprocess.Popen(
        ["bash", str(RUN_SH), MODEL, "--only", "export", "--run-dir", run_dir, "--ram-limit", "1GiB"],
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
