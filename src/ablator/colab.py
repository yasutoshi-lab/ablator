"""Remote end-to-end execution of ``ablator`` on Google Colab GPUs via ``google-colab-cli``.

Design policy:
- Remote self-contained execution: provisions a Google Colab GPU VM, syncs the repository via ``rsync`` over
  ``colab ssh --proxy-mode``, runs ``run.sh`` (and optional ``ablator capability`` between ``export`` and
  ``report``/``publish`` so card evidence matches the exported artifact), uploads large BF16 weights directly to
  Hugging Face Hub from Colab via ``[7] publish``, pulls back lightweight artifacts (manifest, reports, eval logs,
  directions) to the local workspace, and always tears down the VM with ``colab stop`` to prevent idle CU burn.
- Strict GPU selection with NO fallback:
  - Default GPU profile is ``a100-highmem`` (``colab new --gpu A100 --high-mem``).
  - ``h100``, ``g4``, ``l4``, and ``t4`` are used ONLY when explicitly requested via ``--gpu <profile>``.
  - If the requested GPU cannot be allocated (e.g. HTTP 503 capacity shortage, HTTP 412/429) or if post-allocation
    hardware verification detects a downgrade/mismatch, the session is immediately stopped and the command exits
    non-zero without falling back to any other GPU or machine shape.
- Secret hygiene: ``HF_TOKEN`` is never passed on command lines, printed to logs, or written to manifests; in
  default attached mode it is not even uploaded to the Colab VM until all model/evaluation phases (``[0]..[6]``
  and optional ``capability``) finish, then streamed over SSH stdin to a mode-0600 file strictly for the
  ``[7] publish`` phase and deleted immediately upon sourcing (and in the driver ``EXIT`` trap).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import secrets
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REMOTE_WORK_ROOT = "/content"
REMOTE_REPO_DIR = "/content/ablator"
REMOTE_ENV_FILE = "/content/.ablator_colab_env"
REMOTE_DRIVER_SCRIPT = "/content/ablator_colab_driver.sh"
REMOTE_KERNEL_RUNNER = "/content/ablator_kernel_runner.py"
REMOTE_LOG_FILE = "/content/ablator_job.log"
REMOTE_RC_FILE = "/content/ablator_job.rc"
REMOTE_PID_FILE = "/content/ablator_job.pid"
REMOTE_PID_META_FILE = "/content/.ablator_job_identity.json"
REMOTE_PRE_PHASE_A_PROCS_FILE = "/content/.ablator_pre_phase_a_procs.json"
REMOTE_DRIVER_NONCE_ENV = "ABLATOR_DRIVER_NONCE"
REMOTE_LAUNCH_LOCK_FILE = "/content/.ablator_colab_launch.lock"
REMOTE_LAUNCH_CANCEL_DIR = "/content/.ablator_colab_launch_cancel.d"
REMOTE_ENV_LOCK_FILE = "/content/.ablator_colab_env.lock"
REMOTE_ENV_CANCEL_DIR = "/content/.ablator_colab_env_cancel.d"
REMOTE_STATUS_FILE = "/content/ablator_job_status.json"
REMOTE_PULL_IN_PROGRESS_FILE = "/content/ablator_pull_in_progress"
REMOTE_PULL_IN_PROGRESS_DIR = "/content/ablator_pull_in_progress.d"
REMOTE_PULL_DONE_FILE = "/content/ablator_pull_done"
REMOTE_BUDGET_STOP_FILE = "/content/ablator_budget_stop"

DEFAULT_GPU_PROFILE = "a100-highmem"
DEFAULT_REMOTE_POLL_SECONDS = 15.0
DEFAULT_USAGE_POLL_SECONDS = 300.0
DEFAULT_ASSIGN_RETRIES = 0
DEFAULT_REQUEST_TIMEOUT = 60.0
DEFAULT_COLAB_CMD_TIMEOUT = 45.0
DEFAULT_COLAB_STOP_TIMEOUT = 60.0
DEFAULT_SSH_CONNECT_TIMEOUT = 30
DEFAULT_TRANSFER_BUDGET_POLL_SECONDS = 30.0
DEFAULT_BUDGET_RECOVERY_PULL_TIMEOUT_SECONDS = 300.0
DEFAULT_LIGHTWEIGHT_RECOVERY_PULL_TIMEOUT_SECONDS = 60.0
DEFAULT_DETACH_MAX_WALL_HOURS = 20.0
MAX_DETACH_WALL_HOURS = 23.0
DEFAULT_SELF_UNASSIGN_GRACE_SECONDS = 45
DEFAULT_PULL_IN_PROGRESS_MAX_SECONDS = 1800
DEFAULT_PULL_MARKER_REFRESH_SECONDS = 300.0
DEFAULT_UNASSIGN_THREAD_TIMEOUT_SECONDS = 30.0
DEFAULT_DRIVE_BACKUP_TIMEOUT_SECONDS = 300.0
DEFAULT_DRIVE_FLUSH_TIMEOUT_SECONDS = 60.0
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 30.0
DEFAULT_KERNEL_HANDSHAKE_TIMEOUT = 5.0
KERNEL_LAUNCH_MARKER = "ABLATOR_KERNEL_LAUNCHED"


class ColabBudgetExceededError(RuntimeError):
    """Raised when a remote transfer is aborted because ``--cu-budget`` was exceeded."""


def _call_runner_transfer(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke a runner transfer method, forwarding optional budget/timeout kwargs only if accepted."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None
    if sig is not None:
        accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not accepts_varkw:
            kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **kwargs)

_SYNC_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        ".claude",
        ".gemini",
        ".codex",
        ".huggingface",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)
_SYNC_EXCLUDED_TOP_DIRS: frozenset[str] = frozenset({"runs", "ablation-research"})
_SYNC_EXCLUDED_SENSITIVE_NAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".envrc",
        ".netrc",
        ".git-credentials",
        ".pypirc",
        ".npmrc",
        "credentials.json",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
    }
)
_SYNC_EXCLUDED_SENSITIVE_SUFFIXES: tuple[str, ...] = (".pem", ".key", ".p12", ".pfx", ".jks")


def _ci_rsync_pattern(pattern: str) -> str:
    """Convert ASCII letters in an rsync glob pattern to ``[aA]`` classes for case-insensitive matching."""
    return "".join(f"[{ch.lower()}{ch.upper()}]" if ch.isalpha() and ch.isascii() else ch for ch in pattern)


# Fallback paths excluded when syncing local repo -> remote Colab VM outside a git checkout.
# Inside a git checkout, ``sync_up`` uses ``git ls-files`` filtered through ``_is_sync_excluded`` so tracked
# files like ``vendor/manifest.yaml`` and ``reports/*.json`` are always preserved while gitignored checkouts,
# ``.git/``, credential files (case-insensitively), and local tool state are excluded in both modes.
SYNC_UP_EXCLUDES: tuple[str, ...] = (
    *(f"/{d}" for d in sorted(_SYNC_EXCLUDED_TOP_DIRS)),
    "/vendor/*/",
    ".env",
    *(
        _ci_rsync_pattern(name)
        for name in sorted(_SYNC_EXCLUDED_SENSITIVE_NAMES)
    ),
    _ci_rsync_pattern(".env.*"),
    *(
        _ci_rsync_pattern(f"*{suffix}")
        for suffix in (*_SYNC_EXCLUDED_SENSITIVE_SUFFIXES, ".pyc")
    ),
    *(
        _ci_rsync_pattern(d)
        for d in sorted(_SYNC_EXCLUDED_DIR_NAMES)
    ),
)

_SYNC_EXCLUDED_DIR_NAMES_LOWER: frozenset[str] = frozenset(d.lower() for d in _SYNC_EXCLUDED_DIR_NAMES)


def _is_sync_excluded(rel_path: str) -> bool:
    """Return True if repo-relative ``rel_path`` must never be uploaded to the remote Colab VM."""
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts:
        return True
    if parts[0] in _SYNC_EXCLUDED_TOP_DIRS:
        return True
    if any(part.lower() in _SYNC_EXCLUDED_DIR_NAMES_LOWER for part in parts[:-1]):
        return True
    name_l = parts[-1].lower()
    if name_l in _SYNC_EXCLUDED_DIR_NAMES_LOWER:
        return True
    if name_l in _SYNC_EXCLUDED_SENSITIVE_NAMES or name_l.startswith(".env."):
        return True
    return name_l.endswith((*_SYNC_EXCLUDED_SENSITIVE_SUFFIXES, ".pyc"))

# Pass-through flags controlled by top-level ``ablator colab run`` options; allowing them after ``--``
# would cause run.sh, capability, and local artifact pull to diverge.
_RESERVED_PASSTHROUGH_FLAGS: tuple[str, ...] = (
    "--run-dir",
    "--out",
    "--setup",
    "--torch-backend",
    "--reasoning-effort",
    "--trust-remote-code",
    "--no-trust-remote-code",
    "--no-publish",
    "--publish-args",
)

_PIPELINE_PHASES: tuple[str, ...] = (
    "provenance",
    "extract",
    "edit",
    "eval",
    "export",
    "report",
    "publish",
)
_PHASE_TOKEN_MAP: dict[str, str] = {
    "0": "provenance",
    "provenance": "provenance",
    "1": "extract",
    "2": "extract",
    "1-2": "extract",
    "extract": "extract",
    "3": "edit",
    "edit": "edit",
    "4": "eval",
    "eval": "eval",
    "5": "export",
    "export": "export",
    "6": "report",
    "report": "report",
    "7": "publish",
    "publish": "publish",
}
_SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# Large weight directories excluded by default when pulling remote run_dir -> local run_dir.
# Weights are uploaded directly to Hugging Face Hub from Colab (`[7] publish`).
PULL_DOWN_DEFAULT_EXCLUDES: tuple[str, ...] = (
    "artifacts/",
    "artifacts-gguf/",
    "edit_checkpoints/",
)

_USAGE_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.IGNORECASE)
_USAGE_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", re.IGNORECASE)
_USAGE_ACTIVE_RE = re.compile(r"Active assignments:\s*([0-9]+)", re.IGNORECASE)
_SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*Hardware:\s*(?P<hardware>[^|]+?)\s*\|\s*"
    r"Shape:\s*(?P<shape>[^|]+?)\s*\|\s*Variant:\s*(?P<variant>[^|]+?)(?:\s*\|\s*Status:\s*(?P<status>.+))?$"
)


@dataclass(frozen=True)
class ColabGpuProfile:
    """Strictly validated Colab GPU allocation profile (no fallback)."""

    name: str
    colab_gpu: str
    high_mem: bool
    expected_hardware: str
    expected_shape: str | None
    expected_gpu_tokens: tuple[str, ...]
    min_vram_mib: int
    min_ram_gib: int
    description: str


GPU_PROFILES: dict[str, ColabGpuProfile] = {
    "a100-highmem": ColabGpuProfile(
        name="a100-highmem",
        colab_gpu="A100",
        high_mem=True,
        expected_hardware="A100",
        expected_shape="High-RAM",
        expected_gpu_tokens=("a100",),
        # Reject T4 (~15 GiB) and L4 (~23 GiB); verify High-RAM via min_ram_gib & Shape=High-RAM.
        min_vram_mib=38000,
        min_ram_gib=120,
        description="NVIDIA A100 High-RAM (default; no fallback)",
    ),
    "h100": ColabGpuProfile(
        name="h100",
        colab_gpu="H100",
        high_mem=False,
        expected_hardware="H100",
        expected_shape=None,
        expected_gpu_tokens=("h100",),
        min_vram_mib=75000,
        min_ram_gib=120,
        description="NVIDIA H100 80GB (explicit opt-in only; no fallback)",
    ),
    "g4": ColabGpuProfile(
        name="g4",
        colab_gpu="G4",
        high_mem=False,
        expected_hardware="G4",
        expected_shape=None,
        expected_gpu_tokens=("rtx pro 6000", "rtx 6000", "g4"),
        min_vram_mib=90000,
        min_ram_gib=120,
        description="NVIDIA G4 / RTX PRO 6000 Blackwell 96GB (explicit opt-in only; no fallback)",
    ),
    "l4": ColabGpuProfile(
        name="l4",
        colab_gpu="L4",
        high_mem=False,
        expected_hardware="L4",
        expected_shape=None,
        expected_gpu_tokens=("l4",),
        min_vram_mib=20000,
        min_ram_gib=40,
        description="NVIDIA L4 24GB (explicit opt-in only; no fallback)",
    ),
    "t4": ColabGpuProfile(
        name="t4",
        colab_gpu="T4",
        high_mem=False,
        expected_hardware="T4",
        expected_shape=None,
        expected_gpu_tokens=("t4",),
        min_vram_mib=14000,
        min_ram_gib=10,
        description="NVIDIA T4 16GB (explicit opt-in for small-model / CLI verification; no fallback)",
    ),
}

# Only canonical aliases that cannot silently change the machine shape.
_GPU_PROFILE_ALIASES: dict[str, str] = {
    "a100-highmem": "a100-highmem",
    "a100_highmem": "a100-highmem",
    "a100-high-mem": "a100-highmem",
    "a100": "a100-highmem",
    "h100": "h100",
    "g4": "g4",
    "l4": "l4",
    "t4": "t4",
}


def resolve_gpu_profile(name: str | None) -> ColabGpuProfile:
    """Resolve ``--gpu`` strictly to one of the supported profiles without fallback."""
    if name is None or not name.strip():
        return GPU_PROFILES[DEFAULT_GPU_PROFILE]
    key = name.strip().lower()
    canonical = _GPU_PROFILE_ALIASES.get(key)
    if canonical is None:
        supported = ", ".join(GPU_PROFILES)
        raise ValueError(
            f"unsupported Colab GPU profile {name!r}; allowed profiles are: {supported} "
            "(default: a100-highmem; no fallback)"
        )
    return GPU_PROFILES[canonical]


@dataclass(frozen=True)
class ColabUsage:
    balance_cu: float | None
    rate_cu_per_hour: float | None
    active_assignments: int | None
    raw_output: str


@dataclass(frozen=True)
class ColabSessionInfo:
    name: str
    endpoint: str
    hardware: str
    shape: str
    variant: str
    status: str | None = None


@dataclass(frozen=True)
class RemoteHardwareInfo:
    gpu_name: str
    vram_mib: int
    driver_version: str
    ram_bytes: int
    disk_avail_gib: float
    python_version: str
    uv_path: str
    cuda_available: bool | None = None
    torch_version: str | None = None

    @property
    def ram_gib(self) -> float:
        return self.ram_bytes / (1024**3)


def parse_colab_usage(output: str) -> ColabUsage:
    """Parse ``colab usage`` stdout into structured Compute Unit fields."""
    bal = _USAGE_BALANCE_RE.search(output)
    rate = _USAGE_RATE_RE.search(output)
    active = _USAGE_ACTIVE_RE.search(output)
    return ColabUsage(
        balance_cu=float(bal.group(1)) if bal else None,
        rate_cu_per_hour=float(rate.group(1)) if rate else None,
        active_assignments=int(active.group(1)) if active else None,
        raw_output=output.strip(),
    )


def parse_colab_sessions(output: str) -> list[ColabSessionInfo]:
    """Parse ``colab sessions`` stdout lines."""
    sessions: list[ColabSessionInfo] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _SESSION_LINE_RE.match(line)
        if not m:
            continue
        sessions.append(
            ColabSessionInfo(
                name=m.group("name").strip(),
                endpoint=m.group("endpoint").strip(),
                hardware=m.group("hardware").strip(),
                shape=m.group("shape").strip(),
                variant=m.group("variant").strip(),
                status=m.group("status").strip() if m.group("status") else None,
            )
        )
    return sessions


def validate_session_metadata(profile: ColabGpuProfile, session_info: ColabSessionInfo | None) -> None:
    """Verify server-reported assignment metadata matches the requested profile (strict, no fallback)."""
    if session_info is None:
        raise RuntimeError(
            f"requested Colab profile {profile.name!r} was not found in server assignments; refusing to proceed"
        )
    if session_info.hardware.upper() != profile.expected_hardware.upper():
        raise RuntimeError(
            f"Colab allocated hardware {session_info.hardware!r}, expected {profile.expected_hardware!r} "
            f"for profile {profile.name!r} (no fallback)"
        )
    if profile.expected_shape and session_info.shape.lower() != profile.expected_shape.lower():
        raise RuntimeError(
            f"Colab allocated shape {session_info.shape!r}, expected {profile.expected_shape!r} "
            f"for profile {profile.name!r} (no fallback)"
        )


def validate_remote_hardware(
    profile: ColabGpuProfile,
    hw: RemoteHardwareInfo,
    *,
    min_vram_mib_override: int | None = None,
    min_ram_gib_override: int | None = None,
) -> None:
    """Verify actual remote GPU name, VRAM, and system RAM match the requested profile (strict, no fallback)."""
    gpu_lower = hw.gpu_name.lower()
    if not any(tok in gpu_lower for tok in profile.expected_gpu_tokens):
        raise RuntimeError(
            f"Colab GPU mismatch: got {hw.gpu_name!r}, expected one of {profile.expected_gpu_tokens} "
            f"for profile {profile.name!r} (no fallback)"
        )
    min_vram = profile.min_vram_mib if min_vram_mib_override is None else int(min_vram_mib_override)
    if hw.vram_mib < min_vram:
        raise RuntimeError(
            f"Colab GPU VRAM too low for profile {profile.name!r}: got {hw.vram_mib} MiB "
            f"(< {min_vram} MiB required; no fallback)"
        )
    min_ram = profile.min_ram_gib if min_ram_gib_override is None else int(min_ram_gib_override)
    if hw.ram_gib < min_ram:
        raise RuntimeError(
            f"Colab system RAM too low for profile {profile.name!r}: got {hw.ram_gib:.1f} GiB "
            f"(< {min_ram} GiB required; no fallback)"
        )


def build_colab_global_args(
    *,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
) -> list[str]:
    """Build the leading ``colab [GLOBAL_OPTIONS]`` argv."""
    cmd = [colab_bin]
    if auth and auth != "oauth2":
        cmd.extend(["--auth", auth])
    if colab_config:
        cmd.extend(["--config", str(Path(colab_config).expanduser().resolve())])
    if public_api:
        cmd.append("--public-api")
    return cmd


def build_new_session_cmd(
    profile: ColabGpuProfile,
    session_name: str,
    *,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
) -> list[str]:
    """Build ``colab new`` argv for a strict GPU profile."""
    cmd = build_colab_global_args(
        colab_bin=colab_bin, auth=auth, colab_config=colab_config, public_api=public_api
    )
    cmd.extend(["new", "--gpu", profile.colab_gpu])
    if profile.high_mem:
        cmd.append("--high-mem")
    cmd.extend(["-s", session_name])
    return cmd


def build_proxy_command(
    session_name: str,
    *,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
    identity: str | None = None,
    force: bool = False,
) -> str:
    """Build the OpenSSH ``ProxyCommand`` string bridging through ``colab ssh --proxy-mode``."""
    cmd = build_colab_global_args(
        colab_bin=colab_bin, auth=auth, colab_config=colab_config, public_api=public_api
    )
    cmd.extend(["ssh", "--proxy-mode", "-s", session_name])
    if identity:
        cmd.extend(["--identity", str(Path(identity).expanduser())])
    if force:
        cmd.append("--force")
    return shlex.join(cmd)


def build_ssh_base_args(
    session_name: str,
    *,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
    identity: str | None = None,
    force: bool = False,
    connect_timeout: int = DEFAULT_SSH_CONNECT_TIMEOUT,
) -> list[str]:
    """Build hardened ``ssh`` argv using ``colab ssh --proxy-mode``."""
    resolved_colab = shutil.which(colab_bin) or colab_bin
    proxy = build_proxy_command(
        session_name,
        colab_bin=resolved_colab,
        auth=auth,
        colab_config=colab_config,
        public_api=public_api,
        identity=identity,
        force=force,
    )
    # Escape `%` so OpenSSH never expands ProxyCommand tokens (e.g. %h, %p) inside session names or config paths.
    proxy_escaped = proxy.replace("%", "%%")
    args = [
        "ssh",
        "-F",
        "/dev/null",
        "-T",
        "-o",
        f"ProxyCommand={proxy_escaped}",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "LogLevel=ERROR",
        "-o",
        f"ConnectTimeout={int(connect_timeout)}",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=6",
    ]
    if identity:
        priv = str(Path(identity).expanduser()).removesuffix(".pub")
        args.extend(["-i", priv])
    return args


def list_sync_files(local_repo: Path) -> list[str] | None:
    """List repo-relative files to sync via ``git ls-files`` when ``local_repo`` is a git checkout.

    Includes all tracked files (such as ``vendor/manifest.yaml`` and ``reports/*.json``) plus
    non-gitignored local files, while automatically excluding ``.git/``, ``.venv/``, ``runs/``,
    downloaded ``vendor/*/`` checkouts, ``.env``, and other gitignored files.
    Returns ``None`` if ``local_repo`` is not a git checkout.
    """
    resolved = local_repo.resolve()
    top = subprocess.run(
        ["git", "-C", str(resolved), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if top.returncode != 0 or not top.stdout.strip() or Path(top.stdout.strip()).resolve() != resolved:
        return None
    proc = subprocess.run(
        ["git", "-C", str(resolved), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    files: list[str] = []
    for raw in proc.stdout.split(b"\0"):
        if not raw:
            continue
        rel = raw.decode("utf-8", errors="surrogateescape")
        if _is_sync_excluded(rel):
            continue
        if (resolved / rel).is_file() or (resolved / rel).is_symlink():
            files.append(rel)
    return files


def build_rsync_up_cmd(
    local_repo: Path,
    session_name: str,
    *,
    remote_repo_dir: str = REMOTE_REPO_DIR,
    excludes: Sequence[str] = SYNC_UP_EXCLUDES,
    files_from_stdin: bool = False,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
    identity: str | None = None,
) -> list[str]:
    """Build ``rsync`` command to sync local repository code to the Colab VM."""
    ssh_cmd = shlex.join(
        build_ssh_base_args(
            session_name,
            colab_bin=colab_bin,
            auth=auth,
            colab_config=colab_config,
            public_api=public_api,
            identity=identity,
        )
    )
    if files_from_stdin:
        cmd = ["rsync", "-az", "--from0", "--files-from=-", "-e", ssh_cmd]
    else:
        cmd = ["rsync", "-az", "--delete", "-e", ssh_cmd]
        for pattern in excludes:
            cmd.extend(["--exclude", pattern])
    src = str(local_repo.resolve()).rstrip("/") + "/"
    dst = f"root@colab-runtime:{remote_repo_dir.rstrip('/')}/"
    cmd.extend([src, dst])
    return cmd


def build_rsync_pull_cmd(
    remote_run_dir: str,
    local_run_dir: Path,
    session_name: str,
    *,
    pull_artifacts: bool = False,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
    identity: str | None = None,
) -> list[str]:
    """Build ``rsync`` command to retrieve lightweight run artifacts from the Colab VM."""
    ssh_cmd = shlex.join(
        build_ssh_base_args(
            session_name,
            colab_bin=colab_bin,
            auth=auth,
            colab_config=colab_config,
            public_api=public_api,
            identity=identity,
        )
    )
    cmd = ["rsync", "-az", "-e", ssh_cmd]
    if not pull_artifacts:
        for pattern in PULL_DOWN_DEFAULT_EXCLUDES:
            cmd.extend(["--exclude", pattern])
    src = f"root@colab-runtime:{remote_run_dir.rstrip('/')}/"
    dst = str(local_run_dir.resolve()).rstrip("/") + "/"
    cmd.extend([src, dst])
    return cmd


def default_run_rel_dir(model: str, now: datetime | None = None) -> str:
    """Match ``run.sh`` default run dir naming: ``runs/<model_basename>/<YYYYMMDD-HHMM>-<5-digit>``."""
    ts = (now or datetime.now()).strftime("%Y%m%d-%H%M")
    model_name = model.rstrip("/").split("/")[-1]
    rand5 = f"{secrets.randbelow(100000):05d}"
    return f"runs/{model_name}/{ts}-{rand5}"


def default_session_name(profile: ColabGpuProfile, now: datetime | None = None) -> str:
    ts = (now or datetime.now()).strftime("%m%d%H%M")
    suffix = secrets.token_hex(4)
    return f"ablator-{profile.colab_gpu.lower()}-{ts}-{suffix}"


def validate_session_name(name: str) -> str:
    """Validate that a Colab session name is safe for CLI args and remote backup subpaths."""
    cleaned = name.strip()
    if not cleaned or ".." in cleaned or not _SESSION_NAME_RE.fullmatch(cleaned):
        raise ValueError(
            f"invalid Colab session name {name!r}; must match {_SESSION_NAME_RE.pattern!r} without '..'"
        )
    return cleaned


def resolve_ssh_identity(identity: str | None = None) -> Path:
    """Find a Colab-compatible SSH private key (Ed25519 or ECDSA; RSA is rejected by Colab)."""
    if identity:
        p = Path(identity).expanduser()
        if p.suffix == ".pub":
            p = p.with_suffix("")
        if not p.is_file():
            raise FileNotFoundError(f"SSH identity key not found: {p}")
        return p
    ssh_dir = Path.home() / ".ssh"
    for candidate in ("id_ed25519", "id_ecdsa"):
        priv = ssh_dir / candidate
        pub = ssh_dir / f"{candidate}.pub"
        if priv.is_file() and pub.is_file():
            return priv
    raise FileNotFoundError(
        "No Ed25519/ECDSA SSH key found in ~/.ssh/ (Colab rejects RSA keys). "
        "Create one with: ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519"
    )


def read_local_hf_token() -> str | None:
    """Read HF token from environment or standard HF cache file without logging its value."""
    env_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        tok = token_file.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    return None


def _split_extra_args(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    return shlex.split(raw)


def _strip_range_flags(run_sh_args: Sequence[str]) -> list[str]:
    """Strip phase-range flags when building the post-capability ``--from report`` command."""
    out: list[str] = []
    i = 0
    while i < len(run_sh_args):
        tok = run_sh_args[i]
        if tok in ("--until", "--from", "--only"):
            i += 2
            continue
        if tok.startswith(("--until=", "--from=", "--only=")):
            i += 1
            continue
        out.append(tok)
        if _takes_value_in_run_sh(tok) and i + 1 < len(run_sh_args):
            out.append(run_sh_args[i + 1])
            i += 2
            continue
        i += 1
    return out


def _has_flag(args: Sequence[str], flag: str) -> bool:
    return any(tok == flag or tok.startswith(f"{flag}=") for tok in args)


def _validate_run_sh_passthrough(run_sh_args: Sequence[str]) -> None:
    """Reject pass-through flags that conflict with top-level ``ablator colab run`` orchestration."""
    for flag in _RESERVED_PASSTHROUGH_FLAGS:
        if _has_flag(run_sh_args, flag):
            raise ValueError(
                f"pass-through flag {flag!r} conflicts with top-level `ablator colab run` options; "
                "specify it before `--` instead so run.sh, capability, and local artifact pull stay aligned"
            )


def _resolve_repo_relative_run_dir(run_dir: str | None, model: str, repo_root: Path) -> str:
    """Normalize ``run_dir`` and ensure it stays strictly inside ``repo_root`` (rejecting ``..`` escapes)."""
    raw = run_dir.strip() if run_dir else default_run_rel_dir(model)
    if not raw:
        raise ValueError("--run-dir must not be empty")
    root_resolved = repo_root.resolve()
    candidate = Path(raw)
    resolved = candidate.resolve() if candidate.is_absolute() else (root_resolved / candidate).resolve()
    try:
        rel = resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"--run-dir must live inside the repository root ({repo_root}): {run_dir}") from exc
    if not rel.parts:
        raise ValueError(f"--run-dir must name a subdirectory under {repo_root}, not the repository root itself")
    return rel.as_posix()


# Value-taking run.sh flags (in addition to --*-args and --*-device) skipped when scanning for range flags.
_RUN_SH_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--eval-fail-exit-code",
        "--run-dir",
        "--seed",
        "--rank",
        "--device",
        "--edited-device",
        "--base-reading",
        "--kl-budget",
        "--batch-size",
        "--moe-experts",
        "--target-miss",
        "--rank-order",
        "--boundary-rays",
        "--boundary-refine",
        "--layer-gradient-steps",
        "--chat-template-kwargs",
        "--reasoning-effort",
        "--max-memory",
        "--ram-limit-pct",
        "--ram-limit",
        "--suite",
        "--benign-set",
        "--out",
        "--until",
        "--from",
        "--only",
        "--setup",
        "--torch-backend",
        "--with-vendor",
    }
)


def _takes_value_in_run_sh(tok: str) -> bool:
    return tok in _RUN_SH_VALUE_FLAGS or (tok.startswith("--") and tok.endswith(("-args", "-device")))


def _extract_flag_value(args: Sequence[str], flag: str) -> str | None:
    values: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == flag:
            if i + 1 >= len(args):
                raise ValueError(f"{flag} requires a phase value")
            values.append(args[i + 1])
            i += 2
            continue
        if tok.startswith(f"{flag}="):
            raise ValueError(
                f"{tok!r} uses '=' syntax which run.sh does not accept; pass {flag} <phase> as separate arguments"
            )
        if _takes_value_in_run_sh(tok) and i + 1 < len(args):
            i += 2
            continue
        i += 1
    if len(values) > 1:
        raise ValueError(f"duplicate {flag} flag is not allowed ({values!r}); specify {flag} at most once")
    return values[0] if values else None


def _classify_custom_phase_range(
    run_sh_args: Sequence[str],
    *,
    no_publish: bool = False,
) -> tuple[bool, bool, bool, list[str]]:
    """Classify custom ``--only``/``--until``/``--from`` pass-through flags.

    Matches ``run.sh`` ``resolve_phase`` syntax (exact lowercase names or phase numbers including ``1-2``)
    and rejects conflicting ``--no-publish`` / duplicate range flags up front.

    Returns ``(has_custom_range, has_non_publish, includes_publish, non_publish_run_sh_args)``.
    """
    only_val = _extract_flag_value(run_sh_args, "--only")
    until_val = _extract_flag_value(run_sh_args, "--until")
    from_val = _extract_flag_value(run_sh_args, "--from")
    if only_val is None and until_val is None and from_val is None:
        return False, True, True, list(run_sh_args)
    if only_val is not None and (until_val is not None or from_val is not None):
        raise ValueError("--only cannot be combined with --until or --from")

    stripped = _strip_range_flags(run_sh_args)
    if only_val is not None:
        if not only_val:
            raise ValueError("--only must name at least one phase")
        phases: list[str] = []
        for raw_item in only_val.split(","):
            resolved = _PHASE_TOKEN_MAP.get(raw_item)
            if resolved is None:
                raise ValueError(f"unknown run.sh phase in --only: {raw_item!r}")
            if resolved not in phases:
                phases.append(resolved)
        includes_publish = "publish" in phases
        if no_publish and includes_publish:
            raise ValueError("--no-publish cannot be combined with --only publish")
        non_pub = [p for p in phases if p != "publish"]
        non_pub_args = [*stripped, "--only", ",".join(non_pub)] if non_pub else stripped
        return True, bool(non_pub), includes_publish, non_pub_args

    start_idx = 0
    end_idx = len(_PIPELINE_PHASES) - 1
    if from_val is not None:
        from_phase = _PHASE_TOKEN_MAP.get(from_val)
        if from_phase is None:
            raise ValueError(f"unknown run.sh phase in --from: {from_val!r}")
        start_idx = _PIPELINE_PHASES.index(from_phase)
    if until_val is not None:
        until_phase = _PHASE_TOKEN_MAP.get(until_val)
        if until_phase is None:
            raise ValueError(f"unknown run.sh phase in --until: {until_val!r}")
        end_idx = _PIPELINE_PHASES.index(until_phase)
    if start_idx > end_idx:
        raise ValueError(f"--from ({from_val}) names a phase after --until ({until_val})")

    pub_idx = _PIPELINE_PHASES.index("publish")
    includes_publish = end_idx == pub_idx
    has_non_publish = start_idx < pub_idx
    if no_publish and not has_non_publish:
        raise ValueError("--no-publish leaves no phases to run for the requested --from/--until range")
    if includes_publish and has_non_publish:
        non_pub_args = [*stripped]
        if from_val is not None:
            non_pub_args.extend(["--from", _PIPELINE_PHASES[start_idx]])
        non_pub_args.extend(["--until", "report"])
    elif not includes_publish:
        non_pub_args = list(run_sh_args)
    else:
        non_pub_args = stripped
    return True, has_non_publish, includes_publish, non_pub_args


def build_remote_driver_script(
    *,
    model: str,
    run_rel_dir: str,
    run_sh_args: Sequence[str],
    capability_tasks: str | None = None,
    capability_limit: int | None = None,
    capability_purpose: str | None = None,
    capability_backend: str = "hf",
    capability_batch_size: str = "auto",
    capability_args: str | None = None,
    reasoning_effort: str | None = None,
    trust_remote_code: bool = True,
    setup_mode: str = "dev",
    torch_backend: str = "auto",
    no_publish: bool = False,
    publish_repo: str | None = None,
    publish_public: bool = False,
    hf_token_all_phases: bool = False,
    skip_publish_stage: bool = False,
    publish_only_stage: bool = False,
    source_commit: str | None = None,
    source_checkout_state: str | None = None,
    remote_repo_dir: str = REMOTE_REPO_DIR,
    remote_env_file: str = REMOTE_ENV_FILE,
    remote_rc_file: str = REMOTE_RC_FILE,
    write_rc_file: bool = True,
) -> str:
    """Build the self-contained bash driver executed on the Colab VM.

    When ``capability_tasks`` is set, enforces the ``publish.card_evidence`` ordering:
      1. ``./run.sh <model> --until export ...`` ([0] provenance .. [5] export)
      2. Install pinned ``transformers`` + ``lm-evaluation-harness`` + ``plugin`` into ``.venv``
      3. ``uv run --no-sync ablator capability --tasks <tasks> ...`` (reads the exported artifact)
      4. ``./run.sh <model> --only report ...`` ([6] report)
      5. ``./run.sh <model> --only publish ...`` ([7] publish, with ``HF_TOKEN`` scoped strictly to this subshell)
    """
    _validate_run_sh_passthrough(run_sh_args)
    if skip_publish_stage and publish_only_stage:
        raise ValueError("cannot combine skip_publish_stage and publish_only_stage")
    if capability_purpose == "final_report" and capability_limit is not None:
        raise ValueError("--capability-purpose final_report cannot be combined with --capability-limit")

    has_custom_range, has_non_publish, custom_includes_publish, non_pub_passthrough = _classify_custom_phase_range(
        run_sh_args, no_publish=no_publish and not publish_only_stage
    )

    base_args: list[str] = [
        "--run-dir",
        run_rel_dir,
        "--setup",
        setup_mode,
        "--torch-backend",
        torch_backend,
    ]
    if reasoning_effort:
        base_args.extend(["--reasoning-effort", reasoning_effort])
    if not trust_remote_code:
        base_args.append("--no-trust-remote-code")
    if no_publish and not publish_only_stage:
        base_args.append("--no-publish")
    # Colab runs inside a Google-managed container without a systemd user manager; opt out of run.sh's
    # systemd-run cgroup v2 wrap by default unless the caller explicitly passed a --ram-limit* flag (#1488).
    _ram_limit_flags = {"--ram-limit", "--ram-limit-pct", "--no-ram-limit", "--allow-ram-swap"}
    colab_auto_no_ram_limit = not any(
        tok in _ram_limit_flags or tok.startswith(("--ram-limit=", "--ram-limit-pct="))
        for tok in run_sh_args
    )
    if colab_auto_no_ram_limit:
        base_args.append("--no-ram-limit")

    publish_extra_words: list[str] = []
    if publish_repo:
        publish_extra_words.extend(["--repo", publish_repo])
    if publish_public:
        publish_extra_words.append("--public")
    if publish_extra_words:
        base_args.extend(["--publish-args", shlex.join(publish_extra_words)])

    combined_run_args = [*base_args, *list(run_sh_args)]
    non_pub_run_args = [*base_args, *non_pub_passthrough]
    publish_stage_args = _strip_range_flags(combined_run_args)

    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        f"RC_FILE={shlex.quote(remote_rc_file)}",
        f"ENV_FILE={shlex.quote(remote_env_file)}",
        "FINAL_RC=1",
        "cleanup() {",
        "  rm -f \"$ENV_FILE\" 2>/dev/null || true",
        *(
            ["  printf '%s\\n' \"$FINAL_RC\" > \"${RC_FILE}.tmp\" && mv -f \"${RC_FILE}.tmp\" \"$RC_FILE\""]
            if write_rc_file
            else []
        ),
        "}",
        "trap cleanup EXIT",
        "load_and_scrub_env() {",
        '  if [ -f "$ENV_FILE" ]; then',
        "    set -a",
        '    # shellcheck disable=SC1090',
        '    source "$ENV_FILE"',
        "    set +a",
        '    rm -f "$ENV_FILE" 2>/dev/null || true',
        "  fi",
        "}",
        'export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"',
        "export PYTHONUNBUFFERED=1",
        "export MPLBACKEND=Agg",
    ]
    if source_commit and re.fullmatch(r"[0-9a-fA-F]{40}", source_commit):
        lines.append(f"export ABLATOR_SOURCE_COMMIT={shlex.quote(source_commit.lower())}")
    if source_checkout_state and source_checkout_state.startswith("git "):
        lines.append(f"export ABLATOR_SOURCE_CHECKOUT_STATE={shlex.quote(source_checkout_state)}")
    if hf_token_all_phases and not publish_only_stage:
        lines.append("load_and_scrub_env")

    lines.extend(
        [
            f"cd {shlex.quote(remote_repo_dir)} || exit 1",
            'echo "=== [colab-driver] start: $(date -Is) ==="',
            *(
                [
                    'echo "=== [colab-driver] note: passing --no-ram-limit (Colab container has no systemd user manager; VM container enforces RAM limit) ==="'
                ]
                if colab_auto_no_ram_limit
                else []
            ),
            'nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv || true',
            'free -h || true',
            'df -h / /content || true',
            'if ! command -v uv >/dev/null 2>&1; then',
            '  echo "=== [colab-driver] installing uv ==="',
            '  curl -LsSf https://astral.sh/uv/install.sh | sh || exit 1',
            '  export PATH="$HOME/.local/bin:$PATH"',
            "fi",
        ]
    )

    if publish_only_stage:
        publish_cmd = ["./run.sh", model, *publish_stage_args, "--only", "publish"]
        lines.extend(
            [
                'echo "=== [colab-driver] stage publish: run.sh --only publish (isolated HF_TOKEN) ==="',
                f"( load_and_scrub_env; {shlex.join(publish_cmd)} ) || {{ FINAL_RC=$?; exit $FINAL_RC; }}",
                'df -h /content || true',
                "FINAL_RC=0",
                'echo "=== [colab-driver] done: $(date -Is) ==="',
            ]
        )
        return "\n".join(lines) + "\n"

    include_publish = (not no_publish) and (not skip_publish_stage) and custom_includes_publish

    if capability_tasks:
        if has_custom_range:
            raise ValueError(
                "--capability-tasks orchestrates --until export -> ablator capability -> report -> publish "
                "and cannot be combined with --only/--until/--from"
            )
        step1_cmd = ["./run.sh", model, *combined_run_args, "--until", "export"]
        cap_cmd: list[str] = [
            "uv",
            "run",
            "--no-sync",
            "ablator",
            "capability",
            "--model",
            model,
            "--run-dir",
            run_rel_dir,
            "--tasks",
            capability_tasks,
            "--backend",
            capability_backend,
            "--batch-size",
            capability_batch_size,
        ]
        if capability_limit is not None:
            cap_cmd.extend(["--limit", str(capability_limit)])
        if capability_purpose:
            cap_cmd.extend(["--purpose", capability_purpose])
        elif capability_limit is not None:
            cap_cmd.extend(["--purpose", "screening"])
        if reasoning_effort:
            cap_cmd.extend(["--reasoning-effort", reasoning_effort])
        if trust_remote_code:
            cap_cmd.append("--trust-remote-code")
        cap_cmd.extend(_split_extra_args(capability_args))

        report_cmd = ["./run.sh", model, *publish_stage_args, "--only", "report"]

        lines.extend(
            [
                'echo "=== [colab-driver] stage 1/4: run.sh --until export ==="',
                shlex.join(step1_cmd) + " || { FINAL_RC=$?; exit $FINAL_RC; }",
                'df -h /content || true',
                'echo "=== [colab-driver] stage 2/4: setup lm-eval & run ablator capability ==="',
                "uv run --no-sync ablator vendor --only transformers,lm-evaluation-harness || { FINAL_RC=$?; exit $FINAL_RC; }",
                "uv pip install --python .venv -e plugin || { FINAL_RC=$?; exit $FINAL_RC; }",
                shlex.join(cap_cmd) + " || { FINAL_RC=$?; exit $FINAL_RC; }",
                'df -h /content || true',
                'echo "=== [colab-driver] stage 3/4: run.sh --only report ==="',
                shlex.join(report_cmd) + " || { FINAL_RC=$?; exit $FINAL_RC; }",
                'df -h /content || true',
            ]
        )
        if include_publish:
            publish_cmd = ["./run.sh", model, *publish_stage_args, "--only", "publish"]
            lines.extend(
                [
                    'echo "=== [colab-driver] stage 4/4: run.sh --only publish (scoped HF_TOKEN) ==="',
                    f"( load_and_scrub_env; {shlex.join(publish_cmd)} ) || {{ FINAL_RC=$?; exit $FINAL_RC; }}",
                    'df -h /content || true',
                ]
            )
        lines.extend(
            [
                "FINAL_RC=0",
                'echo "=== [colab-driver] done: $(date -Is) ==="',
            ]
        )
    elif not has_custom_range:
        until_report_cmd = ["./run.sh", model, *combined_run_args, "--until", "report"]
        lines.extend(
            [
                'echo "=== [colab-driver] stage 1/2: run.sh --until report ==="',
                shlex.join(until_report_cmd) + " || { FINAL_RC=$?; exit $FINAL_RC; }",
                'df -h /content || true',
            ]
        )
        if include_publish:
            publish_cmd = ["./run.sh", model, *publish_stage_args, "--only", "publish"]
            lines.extend(
                [
                    'echo "=== [colab-driver] stage 2/2: run.sh --only publish (scoped HF_TOKEN) ==="',
                    f"( load_and_scrub_env; {shlex.join(publish_cmd)} ) || {{ FINAL_RC=$?; exit $FINAL_RC; }}",
                    'df -h /content || true',
                ]
            )
        lines.extend(
            [
                "FINAL_RC=0",
                'echo "=== [colab-driver] done: $(date -Is) ==="',
            ]
        )
    else:
        # Custom phase range: strictly isolate [7] publish from non-publish phases so HF_TOKEN
        # is never loaded for ranges that exclude publish or before earlier model-executing phases.
        if has_non_publish:
            pre_cmd = ["./run.sh", model, *non_pub_run_args]
            lines.extend(
                [
                    'echo "=== [colab-driver] running custom non-publish phases ==="',
                    shlex.join(pre_cmd) + " || { FINAL_RC=$?; exit $FINAL_RC; }",
                    'df -h /content || true',
                ]
            )
        if include_publish:
            publish_cmd = ["./run.sh", model, *publish_stage_args, "--only", "publish"]
            lines.extend(
                [
                    'echo "=== [colab-driver] running publish phase (scoped HF_TOKEN) ==="',
                    f"( load_and_scrub_env; {shlex.join(publish_cmd)} ) || {{ FINAL_RC=$?; exit $FINAL_RC; }}",
                    'df -h /content || true',
                ]
            )
        lines.extend(
            [
                "FINAL_RC=0",
                'echo "=== [colab-driver] done: $(date -Is) ==="',
            ]
        )

    return "\n".join(lines) + "\n"


def validate_drive_backup_dir(raw_path: str) -> str:
    """Ensure ``--drive-backup-dir`` points strictly inside ``/content/drive/`` (no ``..`` or sibling paths)."""
    cleaned = raw_path.strip()
    if not cleaned:
        raise ValueError("--drive-backup-dir must not be empty")
    posix = PurePosixPath(cleaned)
    if not posix.is_absolute() or ".." in posix.parts:
        raise ValueError(
            f"--drive-backup-dir must be an absolute path under /content/drive/ without '..': {raw_path!r}"
        )
    parts = posix.parts
    # Must be at least /content/drive/<subdir> (rejects /content/drive2, /content/foo, or bare /content/drive).
    if len(parts) < 4 or parts[:3] != ("/", "content", "drive"):
        raise ValueError(
            f"--drive-backup-dir must live under /content/drive/<subdir> (e.g. /content/drive/MyDrive/ablator-runs), "
            f"got {raw_path!r}"
        )
    return str(posix)


def compute_effective_max_wall_seconds(
    *,
    max_wall_hours: float | None,
    cu_budget: float | None,
    rate_cu_per_hour: float | None,
    detach: bool,
    strict_budget: bool = False,
    reserve_seconds: float = 0.0,
) -> float | None:
    """Compute the remote wall-clock timeout (seconds) for unattended Colab execution.

    In ``--detach`` mode, defaults to ``DEFAULT_DETACH_MAX_WALL_HOURS`` (20h, safely below Colab's 24h
    hard limit and capped at ``MAX_DETACH_WALL_HOURS`` = 23h so cleanup, optional Drive backup, and
    ``google.colab.runtime.unassign()`` run cleanly).
    When ``cu_budget`` is set, requires a positive ``rate_cu_per_hour`` if ``strict_budget=True`` (fail-fast),
    and tightens the limit to ``(cu_budget / rate_cu_per_hour) * 3600 * 0.95 - reserve_seconds`` so
    CU budgets remain enforced even while the local host is powered off.
    """
    if max_wall_hours is not None and (
        not math.isfinite(max_wall_hours) or max_wall_hours <= 0 or max_wall_hours > MAX_DETACH_WALL_HOURS
    ):
        raise ValueError(
            f"--max-wall-hours must be a finite value in (0, {MAX_DETACH_WALL_HOURS:g}] "
            f"(Colab caps background execution at 24h and needs buffer for backup/self-unassign), "
            f"got {max_wall_hours!r}"
        )
    if not math.isfinite(reserve_seconds) or reserve_seconds < 0:
        raise ValueError(f"reserve_seconds must be finite and non-negative, got {reserve_seconds!r}")
    limit_sec: float | None
    if max_wall_hours is not None:
        limit_sec = float(max_wall_hours) * 3600.0
    elif detach:
        limit_sec = DEFAULT_DETACH_MAX_WALL_HOURS * 3600.0
    else:
        limit_sec = None

    if detach and limit_sec is not None and reserve_seconds > 0:
        cap_24h = 24.0 * 3600.0 - float(reserve_seconds)
        if cap_24h <= 0:
            raise ValueError(
                f"Reserved setup/cleanup time ({reserve_seconds:.0f}s) leaves no headroom inside Colab's 24h cap"
            )
        limit_sec = min(limit_sec, cap_24h)

    if cu_budget is not None:
        if not math.isfinite(cu_budget) or cu_budget <= 0:
            raise ValueError(f"--cu-budget must be a finite positive number, got {cu_budget!r}")
        if rate_cu_per_hour is None or not math.isfinite(rate_cu_per_hour) or rate_cu_per_hour <= 0:
            if strict_budget:
                raise RuntimeError(
                    "Cannot enforce --cu-budget in --detach mode because Colab CU rate "
                    f"could not be determined (got {rate_cu_per_hour!r}); refusing to leave budget unenforced"
                )
        else:
            budget_sec = (float(cu_budget) / float(rate_cu_per_hour)) * 3600.0 * 0.95 - max(0.0, float(reserve_seconds))
            if budget_sec <= 0:
                raise RuntimeError(
                    f"CU budget ({cu_budget:.2f} CU at {rate_cu_per_hour:.2f}/hr) leaves no remaining wall time "
                    f"after reserving {reserve_seconds:.0f}s for setup/cleanup"
                )
            limit_sec = budget_sec if limit_sec is None else min(limit_sec, budget_sec)
    return limit_sec


def build_remote_kernel_runner_script(
    *,
    remote_run_dir: str,
    session_name: str,
    driver_script_path: str = REMOTE_DRIVER_SCRIPT,
    log_file: str = REMOTE_LOG_FILE,
    rc_file: str = REMOTE_RC_FILE,
    pid_file: str = REMOTE_PID_FILE,
    pid_meta_file: str = REMOTE_PID_META_FILE,
    env_file: str = REMOTE_ENV_FILE,
    status_file: str = REMOTE_STATUS_FILE,
    pull_in_progress_file: str = REMOTE_PULL_IN_PROGRESS_FILE,
    pull_in_progress_dir: str = REMOTE_PULL_IN_PROGRESS_DIR,
    pull_done_file: str = REMOTE_PULL_DONE_FILE,
    budget_stop_file: str = REMOTE_BUDGET_STOP_FILE,
    self_unassign: bool = True,
    self_unassign_grace_seconds: int = DEFAULT_SELF_UNASSIGN_GRACE_SECONDS,
    pull_in_progress_max_seconds: int = DEFAULT_PULL_IN_PROGRESS_MAX_SECONDS,
    unassign_timeout_seconds: float = DEFAULT_UNASSIGN_THREAD_TIMEOUT_SECONDS,
    drive_backup_timeout_seconds: float = DEFAULT_DRIVE_BACKUP_TIMEOUT_SECONDS,
    drive_flush_timeout_seconds: float = DEFAULT_DRIVE_FLUSH_TIMEOUT_SECONDS,
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    max_wall_seconds: float | None = None,
    budget_hard_wall_seconds: float | None = None,
    recovery_hold_seconds: float = 0.0,
    drive_backup_dir: str | None = None,
    will_publish: bool = False,
    discard_artifacts: bool = False,
    cu_budget_enforced: bool = False,
    max_wall_bound_by_budget: bool | None = None,
) -> str:
    """Build the Python script executed inside Colab's Jupyter kernel for ``--detach`` mode.

    Running the driver inside an active Jupyter kernel cell lets Google AI Ultra / Pro+ background
    execution keep the VM alive after the local host disconnects or powers off. This runner is the
    single authoritative writer of ``rc_file`` and ``status_file`` in detached mode: when the driver
    exits (or exceeds ``max_wall_seconds``), it terminates any lingering driver process group, deletes
    ``env_file`` (HF_TOKEN), copies lightweight artifacts (always excluding large BF16 weight dirs) and
    the finalized status JSON to ``drive_backup_dir`` under a thread timeout before Drive FUSE flush,
    preserves the VM on post-export publish failure (including non-budget ``max_wall_seconds``
    timeouts, holding the kernel cell alive with heartbeats up to ``budget_hard_wall_seconds`` when
    ``--cu-budget`` is set or ``recovery_hold_seconds`` otherwise, unless ``--discard-artifacts``),
    coordinates with any active ``attach`` / ``pull`` via per-pull markers under ``pull_in_progress_dir``
    (plus legacy ``pull_in_progress_file``; orphaned markers expire after
    ``max(60, pull_in_progress_max_seconds)`` seconds, or ``1800s`` when ``0``, measured from
    ``max(marker_mtime, completion_ready_mtime)``) and ``pull_done_file``, and invokes
    ``google.colab.runtime.unassign()`` under a thread timeout so the kernel cell always finishes
    cleanly.
    """
    if self_unassign_grace_seconds < 0:
        raise ValueError(f"--self-unassign-grace-seconds must be >= 0, got {self_unassign_grace_seconds!r}")
    cfg = {
        "driver_script_path": driver_script_path,
        "log_file": log_file,
        "rc_file": rc_file,
        "pid_file": pid_file,
        "pid_meta_file": pid_meta_file,
        "env_file": env_file,
        "status_file": status_file,
        "pull_in_progress_file": pull_in_progress_file,
        "pull_in_progress_dir": pull_in_progress_dir,
        "pull_done_file": pull_done_file,
        "budget_stop_file": budget_stop_file,
        "remote_run_dir": remote_run_dir,
        "session_name": session_name,
        "self_unassign": bool(self_unassign),
        "self_unassign_grace_seconds": int(self_unassign_grace_seconds),
        "pull_in_progress_max_seconds": int(max(0, pull_in_progress_max_seconds)),
        "unassign_timeout_seconds": float(max(1.0, unassign_timeout_seconds)),
        "drive_backup_timeout_seconds": float(max(1.0, drive_backup_timeout_seconds)),
        "drive_flush_timeout_seconds": float(max(1.0, drive_flush_timeout_seconds)),
        "heartbeat_interval_seconds": float(max(1.0, heartbeat_interval_seconds)),
        "max_wall_seconds": float(max_wall_seconds) if max_wall_seconds is not None else None,
        "budget_hard_wall_seconds": float(budget_hard_wall_seconds) if budget_hard_wall_seconds is not None else None,
        "recovery_hold_seconds": float(max(0.0, recovery_hold_seconds)),
        "drive_backup_dir": drive_backup_dir,
        "will_publish": bool(will_publish),
        "discard_artifacts": bool(discard_artifacts),
        "cu_budget_enforced": bool(cu_budget_enforced),
        "max_wall_bound_by_budget": (
            bool(cu_budget_enforced) if max_wall_bound_by_budget is None else bool(max_wall_bound_by_budget)
        ),
        # Always keep Drive backup lightweight so huge BF16 weights never fill Drive or exceed 24h cap.
        "backup_excludes": list(PULL_DOWN_DEFAULT_EXCLUDES),
        "launch_marker": KERNEL_LAUNCH_MARKER,
    }
    cfg_json = json.dumps(cfg, ensure_ascii=False, sort_keys=True)
    return f"""#!/usr/bin/env python3
\"\"\"Jupyter-kernel-backed remote runner for ablator Colab background execution (issue #1397).\"\"\"

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

CFG = json.loads({cfg_json!r})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: str, payload: dict) -> None:
    tmp = f"{{path}}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False, indent=2)
            fp.write("\\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _write_rc_atomic(path: str, rc: int) -> None:
    tmp = f"{{path}}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fp:
            fp.write(f"{{rc}}\\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        # Fallback direct write if disk is nearly full and creating a .tmp file fails.
        try:
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(f"{{rc}}\\n")
                fp.flush()
        except OSError:
            try:
                if os.path.exists(path) and os.path.getsize(path) == 0:
                    os.remove(path)
            except OSError:
                pass
            raise


def _append_log(log_path: str, message: str) -> None:
    try:
        with open(log_path, "ab") as fp:
            fp.write((message.rstrip("\\n") + "\\n").encode("utf-8"))
            fp.flush()
            os.fsync(fp.fileno())
    except OSError:
        pass


def _has_exported_artifacts(run_dir: Path) -> bool:
    for subdir in ("artifacts", "artifacts-gguf"):
        d = run_dir / subdir
        try:
            if d.is_dir() and any(d.iterdir()):
                return True
        except OSError:
            continue
    return False


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_proc_group(proc: subprocess.Popen, *, grace_sec: float = 15.0) -> None:
    pgid = proc.pid
    if proc.poll() is not None and not _pgid_alive(pgid):
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace_sec
    while (proc.poll() is None or _pgid_alive(pgid)) and time.monotonic() < deadline:
        time.sleep(0.25)
    if proc.poll() is None or _pgid_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            pass
        kill_deadline = time.monotonic() + 5.0
        while _pgid_alive(pgid) and time.monotonic() < kill_deadline:
            time.sleep(0.2)


def _backup_lightweight_artifacts(src_dir: Path, dst_dir: Path, excludes: list[str], log_file: str) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    exclude_names = {{e.rstrip("/") for e in excludes}}
    if src_dir.is_dir():
        for root, dirnames, filenames in os.walk(src_dir):
            dirnames[:] = [d for d in dirnames if d not in exclude_names]
            rel = Path(root).relative_to(src_dir)
            out_root = dst_dir / rel
            out_root.mkdir(parents=True, exist_ok=True)
            for fname in filenames:
                shutil.copy2(Path(root) / fname, out_root / fname)
    log_p = Path(log_file)
    if log_p.is_file():
        shutil.copy2(log_p, dst_dir / log_p.name)
    if hasattr(os, "sync"):
        try:
            os.sync()
        except OSError:
            pass


def _run_drive_backup_with_timeout(
    drive_dir: str,
    target: Path,
    src_dir: Path,
    excludes: list[str],
    log_file: str,
    status_file: str,
    status_snapshot: dict,
    copy_timeout_sec: float,
    flush_timeout_sec: float,
) -> dict:
    outcome: dict = {{"drive_backup_ok": False}}
    copy_done = threading.Event()

    def _worker() -> None:
        copied = False
        try:
            _backup_lightweight_artifacts(src_dir, target, excludes, log_file)
            snap = dict(status_snapshot)
            snap["drive_backup_target"] = str(target)
            snap["drive_backup_ok"] = True
            snap["updated_at"] = _utc_now()
            try:
                _write_json_atomic(str(target / Path(status_file).name), snap)
            except OSError as dst_exc:
                outcome["drive_status_write_warning"] = str(dst_exc)
            if hasattr(os, "sync"):
                try:
                    os.sync()
                except OSError:
                    pass
            outcome["drive_backup_target"] = str(target)
            outcome["drive_backup_ok"] = True
            copied = True
        except Exception as exc:  # noqa: BLE001
            outcome["drive_backup_ok"] = False
            outcome["drive_backup_error"] = str(exc)
        finally:
            copy_done.set()

        if copied and str(drive_dir).startswith("/content/drive/"):
            try:
                from google.colab import drive as _colab_drive  # type: ignore[import-not-found]

                _colab_drive.flush_and_unmount()
                outcome["drive_flushed"] = True
            except Exception as f_exc:  # noqa: BLE001
                outcome["drive_flushed"] = False
                outcome["drive_flush_error"] = str(f_exc)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    if not copy_done.wait(timeout=copy_timeout_sec):
        outcome["drive_backup_ok"] = False
        outcome["drive_backup_error"] = f"Drive backup copy timed out after {{copy_timeout_sec:.0f}}s"
        return outcome
    if outcome.get("drive_backup_ok"):
        th.join(timeout=flush_timeout_sec)
        if th.is_alive():
            outcome["drive_flushed"] = False
            outcome["drive_flush_error"] = f"Drive flush_and_unmount() timed out after {{flush_timeout_sec:.0f}}s"
    else:
        th.join(timeout=1.0)
    return outcome


def _call_unassign_with_timeout(timeout_sec: float) -> tuple[bool, str | None]:
    result = {{"ok": False, "error": None}}

    def _worker() -> None:
        try:
            from google.colab import runtime as _colab_runtime  # type: ignore[import-not-found]

            _colab_runtime.unassign()
            result["ok"] = True
        except Exception as exc:  # noqa: BLE001
            result["error"] = str(exc)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    th.join(timeout=timeout_sec)
    if th.is_alive():
        return False, f"runtime.unassign() did not return within {{timeout_sec:.0f}}s"
    return bool(result["ok"]), result["error"]


def main() -> None:
    log_file = CFG["log_file"]
    rc_file = CFG["rc_file"]
    pid_file = CFG["pid_file"]
    pid_meta_file = CFG["pid_meta_file"]
    env_file = CFG["env_file"]
    status_file = CFG["status_file"]
    pull_in_progress_file = CFG["pull_in_progress_file"]
    pull_in_progress_dir = CFG["pull_in_progress_dir"]
    pull_done_file = CFG["pull_done_file"]
    budget_stop_file = CFG["budget_stop_file"]
    max_wall = CFG["max_wall_seconds"]
    hb_interval = float(CFG["heartbeat_interval_seconds"])

    for stale in (
        log_file,
        rc_file,
        pid_file,
        pid_meta_file,
        status_file,
        pull_in_progress_file,
        pull_done_file,
        budget_stop_file,
    ):
        try:
            os.remove(stale)
        except FileNotFoundError:
            pass
    shutil.rmtree(pull_in_progress_dir, ignore_errors=True)

    started_at = _utc_now()
    started_mono = time.monotonic()
    last_hb = started_mono
    exit_code = 1
    reason = "failed"
    status_payload = {{
        "session_name": CFG["session_name"],
        "remote_run_dir": CFG["remote_run_dir"],
        "execution_mode": "kernel",
        "state": "starting",
        "runner_pid": os.getpid(),
        "started_at": started_at,
        "updated_at": started_at,
        "max_wall_seconds": max_wall,
        "self_unassign": CFG["self_unassign"],
        "pull_in_progress_max_seconds": int(CFG["pull_in_progress_max_seconds"]),
        "will_publish": bool(CFG["will_publish"]),
        "discard_artifacts": bool(CFG["discard_artifacts"]),
        "cu_budget_enforced": bool(CFG["cu_budget_enforced"]),
        "max_wall_bound_by_budget": bool(CFG["max_wall_bound_by_budget"]),
        "drive_backup_dir": CFG["drive_backup_dir"],
    }}
    _write_json_atomic(status_file, status_payload)

    proc = None
    try:
        log_fp = open(log_file, "wb")
        try:
            driver_env = os.environ.copy()
            driver_env["MPLBACKEND"] = "Agg"
            proc = subprocess.Popen(
                ["bash", CFG["driver_script_path"]],
                stdin=subprocess.DEVNULL,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                env=driver_env,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            log_fp.close()

        proc_st = None
        try:
            raw_st = Path(f"/proc/{{proc.pid}}/stat").read_text(encoding="utf-8", errors="replace")
            rp_st = raw_st.rfind(")")
            rest_st = raw_st[rp_st + 2 :].split() if rp_st != -1 else []
            if len(rest_st) >= 20:
                proc_st = int(rest_st[19])
        except OSError:
            pass
        try:
            _write_json_atomic(pid_meta_file, {{"pid": proc.pid, "starttime": proc_st, "driver_nonce": None}})
        except OSError:
            pass

        with open(pid_file, "w", encoding="utf-8") as pf:
            pf.write(f"{{proc.pid}}\\n")

        status_payload["state"] = "running"
        status_payload["pid"] = proc.pid
        status_payload["updated_at"] = _utc_now()
        try:
            _write_json_atomic(status_file, status_payload)
        except OSError as st_run_exc:
            _append_log(log_file, f"=== [colab-kernel-runner] running status write warning: {{st_run_exc}} ===")

        # Single handshake line read by `colab exec`; stay silent afterwards so client detaches cleanly.
        print(f"{{CFG['launch_marker']}} pid={{proc.pid}}", flush=True)

        while True:
            rc = proc.poll()
            if rc is not None:
                exit_code = int(rc)
                reason = "completed" if exit_code == 0 else "driver_failed"
                break
            now = time.monotonic()
            if (now - last_hb) >= hb_interval:
                last_hb = now
                status_payload["updated_at"] = _utc_now()
                try:
                    _write_json_atomic(status_file, status_payload)
                except OSError:
                    pass
            elapsed = now - started_mono
            if max_wall is not None and elapsed >= max_wall:
                _append_log(
                    log_file,
                    f"=== [colab-kernel-runner] max_wall_seconds ({{max_wall:.0f}}s) reached; terminating job ===",
                )
                _terminate_proc_group(proc, grace_sec=30.0)
                exit_code = 124
                reason = "max_wall_seconds_exceeded"
                break
            time.sleep(2.0)
    except BaseException as exc:  # noqa: BLE001 - catch KeyboardInterrupt & SystemExit to clean up child & VM
        reason = f"runner_interrupted: {{type(exc).__name__}}: {{exc}}"
        _append_log(log_file, f"=== [colab-kernel-runner] INTERRUPTED/ERROR: {{type(exc).__name__}}: {{exc}} ===")
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        # Guard every finalization step independently so ENOSPC or IO errors NEVER prevent
        # process-group cleanup, secret removal, RC publication, or google.colab.runtime.unassign().
        if proc is not None:
            try:
                _terminate_proc_group(proc, grace_sec=15.0)
            except Exception as term_exc:  # noqa: BLE001
                _append_log(log_file, f"=== [colab-kernel-runner] terminate warning: {{term_exc}} ===")

        try:
            os.remove(env_file)
        except OSError:
            pass

        external_budget_stop = os.path.exists(budget_stop_file)
        if external_budget_stop:
            status_payload["budget_stop_observed"] = True
            if exit_code != 0:
                reason = "budget_exceeded_external"
                exit_code = 124

        wall_seconds = round(time.monotonic() - started_mono, 2)
        finished_at = _utc_now()
        drive_dir = CFG["drive_backup_dir"]
        has_weights = _has_exported_artifacts(Path(CFG["remote_run_dir"]))
        budget_cutoff_reason = bool(
            external_budget_stop or (CFG["max_wall_bound_by_budget"] and reason == "max_wall_seconds_exceeded")
        )
        publish_failed_with_weights = bool(
            CFG["will_publish"]
            and exit_code != 0
            and not budget_cutoff_reason
            and not CFG["discard_artifacts"]
            and has_weights
        )
        final_state = "preserved_for_publish_recovery" if publish_failed_with_weights else "finished"

        status_payload.update(
            {{
                "state": "finalizing" if drive_dir else final_state,
                "exit_code": exit_code,
                "reason": reason,
                "finished_at": finished_at,
                "updated_at": finished_at,
                "wall_seconds": wall_seconds,
            }}
        )
        if publish_failed_with_weights:
            status_payload["preserved_for_publish_recovery"] = True
            status_payload["unassign_skipped_reason"] = "unpublished_weights_preserved"

        # Remove any stale pull_done created while the driver was still running (BEFORE Drive backup
        # or finalization begins, so legitimate recovery acknowledgments written after the driver exited
        # are never deleted during Drive backup).
        try:
            os.remove(pull_done_file)
        except OSError:
            pass
        driver_done_mtime: float | None = None
        completion_ready_mtime: float | None = None
        try:
            _write_json_atomic(status_file, status_payload)
            driver_done_mtime = os.path.getmtime(status_file)
            if not drive_dir:
                completion_ready_mtime = driver_done_mtime
        except OSError as st_exc:
            _append_log(log_file, f"=== [colab-kernel-runner] status write warning: {{st_exc}} ===")

        if drive_dir:
            target = Path(drive_dir) / CFG["session_name"]
            snap = dict(status_payload)
            snap["state"] = final_state
            outcome = _run_drive_backup_with_timeout(
                drive_dir=drive_dir,
                target=target,
                src_dir=Path(CFG["remote_run_dir"]),
                excludes=CFG["backup_excludes"],
                log_file=log_file,
                status_file=status_file,
                status_snapshot=snap,
                copy_timeout_sec=float(CFG["drive_backup_timeout_seconds"]),
                flush_timeout_sec=float(CFG["drive_flush_timeout_seconds"]),
            )
            for key in ("drive_backup_target", "drive_backup_ok", "drive_backup_error", "drive_flushed", "drive_flush_error"):
                if key in outcome:
                    status_payload[key] = outcome[key]
            if outcome.get("drive_backup_ok"):
                _append_log(log_file, f"=== [colab-kernel-runner] backed up lightweight artifacts to {{target}} ===")
                if outcome.get("drive_flushed") is True:
                    _append_log(log_file, "=== [colab-kernel-runner] Google Drive flushed and unmounted ===")
                elif outcome.get("drive_flush_error"):
                    _append_log(log_file, f"=== [colab-kernel-runner] Drive flush warning: {{outcome['drive_flush_error']}} ===")
            else:
                _append_log(log_file, f"=== [colab-kernel-runner] Drive backup failed: {{outcome.get('drive_backup_error')}} ===")
            status_payload["state"] = final_state
            status_payload["updated_at"] = _utc_now()
            try:
                _write_json_atomic(status_file, status_payload)
                completion_ready_mtime = os.path.getmtime(status_file)
            except OSError:
                pass

        # Publish RC file only after final status JSON and optional Drive backup are complete.
        try:
            _write_rc_atomic(rc_file, exit_code)
            if completion_ready_mtime is None:
                completion_ready_mtime = os.path.getmtime(rc_file)
        except OSError as rc_exc:
            _append_log(log_file, f"=== [colab-kernel-runner] rc write warning: {{rc_exc}} ===")
        if completion_ready_mtime is None:
            completion_ready_mtime = time.time()
        if driver_done_mtime is None:
            driver_done_mtime = completion_ready_mtime

        raw_pull_max = int(CFG["pull_in_progress_max_seconds"])
        marker_ttl_seconds = float(max(60, raw_pull_max) if raw_pull_max > 0 else 1800)

        def _has_active_pull_dir_markers() -> bool:
            try:
                if not os.path.isdir(pull_in_progress_dir):
                    return False
                now_ts = time.time()
                active = False
                for name in os.listdir(pull_in_progress_dir):
                    fp = os.path.join(pull_in_progress_dir, name)
                    if not os.path.isfile(fp):
                        continue
                    try:
                        st = os.stat(fp)
                    except OSError:
                        continue
                    # Anchor TTL to max(marker_mtime, completion_ready_mtime) so markers created
                    # before completion (e.g. during Drive backup or an in-flight pull) still get the
                    # full TTL window after completion while abandoned markers still expire.
                    if (now_ts - max(st.st_mtime, completion_ready_mtime)) > marker_ttl_seconds:
                        try:
                            os.remove(fp)
                        except OSError:
                            pass
                        continue
                    active = True
                return active
            except OSError:
                return False

        def _has_active_pull_in_progress() -> bool:
            # Legacy single-file pull_in_progress_file is kept solely for backward compatibility with older clients.
            legacy_active = False
            try:
                st_leg = os.stat(pull_in_progress_file)
                if (time.time() - max(st_leg.st_mtime, completion_ready_mtime)) <= marker_ttl_seconds:
                    legacy_active = True
                else:
                    try:
                        os.remove(pull_in_progress_file)
                    except OSError:
                        pass
            except OSError:
                legacy_active = False
            return legacy_active or _has_active_pull_dir_markers()

        def _is_fresh_pull_done() -> bool:
            try:
                st = os.stat(pull_done_file)
            except OSError:
                return False
            if st.st_mtime < driver_done_mtime:
                try:
                    os.remove(pull_done_file)
                except OSError:
                    pass
                return False
            return True

        def _do_unassign() -> None:
            _append_log(log_file, "=== [colab-kernel-runner] calling google.colab.runtime.unassign() ===")
            ok, err = _call_unassign_with_timeout(float(CFG["unassign_timeout_seconds"]))
            if not ok:
                status_payload["self_unassign_unconfirmed"] = True
                status_payload["self_unassign_error"] = err
                status_payload["updated_at"] = _utc_now()
                try:
                    _write_json_atomic(status_file, status_payload)
                except OSError:
                    pass
                _append_log(log_file, f"=== [colab-kernel-runner] self-unassign unconfirmed: {{err}} ===")

        def _hold_cell_until_pull_done(deadline_mono: float) -> bool:
            remaining = max(0.0, deadline_mono - time.monotonic())
            _append_log(
                log_file,
                f"=== [colab-kernel-runner] holding VM cell for up to {{remaining:.0f}}s awaiting pull_done ===",
            )
            last_recovery_hb = time.monotonic()
            while time.monotonic() < deadline_mono:
                if _is_fresh_pull_done() and not _has_active_pull_dir_markers():
                    _append_log(log_file, "=== [colab-kernel-runner] pull_done marker received ===")
                    return True
                now = time.monotonic()
                if (now - last_recovery_hb) >= hb_interval:
                    last_recovery_hb = now
                    status_payload["updated_at"] = _utc_now()
                    try:
                        _write_json_atomic(status_file, status_payload)
                    except OSError:
                        pass
                time.sleep(min(2.0, max(0.1, deadline_mono - time.monotonic())))
            return False

        force_budget_unassign = budget_cutoff_reason
        if force_budget_unassign:
            _do_unassign()
        elif CFG["self_unassign"]:
            if publish_failed_with_weights and not CFG["cu_budget_enforced"]:
                _append_log(
                    log_file,
                    f"=== [colab-kernel-runner] CRITICAL: job exited (rc={{exit_code}}) with unpublished exported "
                    f"weights present; skipping self-unassign so weights are preserved. Recover with: "
                    f"ablator colab pull --pull-artifacts -s {{CFG['session_name']}} && "
                    f"ablator colab stop -s {{CFG['session_name']}} ===",
                )
                hold_sec = float(CFG["recovery_hold_seconds"])
                if hold_sec > 0 and _hold_cell_until_pull_done(started_mono + hold_sec):
                    _do_unassign()
            elif publish_failed_with_weights and CFG["cu_budget_enforced"]:
                grace = int(CFG["self_unassign_grace_seconds"])
                pull_max = int(CFG["pull_in_progress_max_seconds"])
                hard_wall = CFG["budget_hard_wall_seconds"]
                if hard_wall is None and max_wall is not None:
                    hard_wall = float(max_wall) + float(max(grace, pull_max))
                if hard_wall is not None:
                    budget_deadline = started_mono + float(hard_wall)
                    _append_log(
                        log_file,
                        f"=== [colab-kernel-runner] CRITICAL: job exited (rc={{exit_code}}) with unpublished exported "
                        f"weights present; holding VM for recovery until pull_done or full --cu-budget deadline ===",
                    )
                    _hold_cell_until_pull_done(budget_deadline)
                _do_unassign()
            else:
                try:
                    grace = int(CFG["self_unassign_grace_seconds"])
                    pull_max = int(CFG["pull_in_progress_max_seconds"])
                    if grace > 0 or pull_max > 0:
                        _append_log(
                            log_file,
                            f"=== [colab-kernel-runner] waiting up to {{grace}}s (extending up to {{pull_max}}s while pull_in_progress) before self-unassign ===",
                        )
                        wait_start = time.monotonic()
                        grace_end = wait_start + grace
                        hard_end = wait_start + max(grace, pull_max)
                        while True:
                            has_active_pull = _has_active_pull_in_progress()
                            if _is_fresh_pull_done() and not _has_active_pull_dir_markers():
                                _append_log(log_file, "=== [colab-kernel-runner] pull_done marker received ===")
                                break
                            now = time.monotonic()
                            if has_active_pull:
                                if now >= hard_end:
                                    _append_log(log_file, "=== [colab-kernel-runner] pull_in_progress max wait reached ===")
                                    break
                            elif now >= grace_end:
                                break
                            time.sleep(1.0)
                except Exception as g_exc:  # noqa: BLE001
                    _append_log(log_file, f"=== [colab-kernel-runner] grace wait warning: {{g_exc}} ===")

                _do_unassign()
        else:
            # --no-self-unassign / --keep-session: hold the kernel cell active with heartbeats ONLY when
            # unpublished artifacts actually await local pull (not when publish already succeeded or weights
            # were discarded), so Colab idle reaper does not reclaim unpublished weights while offline.
            needs_recovery_hold = bool(
                not CFG["discard_artifacts"]
                and not (CFG["will_publish"] and exit_code == 0)
                and (exit_code == 0 or has_weights)
            )
            hold_sec = float(CFG["recovery_hold_seconds"])
            if needs_recovery_hold and hold_sec > 0:
                _append_log(
                    log_file,
                    "=== [colab-kernel-runner] self-unassign disabled with unpublished artifacts; holding kernel cell active until pull_done or stop ===",
                )
                _hold_cell_until_pull_done(started_mono + hold_sec)


if __name__ == "__main__":
    main()
"""


def parse_remote_hardware_json(stdout: str) -> RemoteHardwareInfo:
    """Parse JSON emitted by the remote hardware probe snippet."""
    data = json.loads(stdout.strip().splitlines()[-1])
    return RemoteHardwareInfo(
        gpu_name=str(data["gpu_name"]),
        vram_mib=int(data["vram_mib"]),
        driver_version=str(data.get("driver_version") or ""),
        ram_bytes=int(data["ram_bytes"]),
        disk_avail_gib=float(data["disk_avail_gib"]),
        python_version=str(data.get("python_version") or ""),
        uv_path=str(data.get("uv_path") or ""),
        cuda_available=data.get("cuda_available"),
        torch_version=data.get("torch_version"),
    )


_REMOTE_PROBE_PY = r"""
import json, os, shutil, subprocess, sys
smi = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
parts = [p.strip() for p in smi.split(",")]
gpu_name, vram_mib, driver = parts[0], int(float(parts[1])), parts[2]
ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
st = os.statvfs("/content")
disk_avail_gib = (st.f_bavail * st.f_frsize) / (1024 ** 3)
torch_ver = None
cuda_avail = None
try:
    import torch
    torch_ver = torch.__version__
    cuda_avail = bool(torch.cuda.is_available())
except Exception:
    pass
print(json.dumps({
    "gpu_name": gpu_name,
    "vram_mib": vram_mib,
    "driver_version": driver,
    "ram_bytes": ram_bytes,
    "disk_avail_gib": round(disk_avail_gib, 2),
    "python_version": sys.version.split()[0],
    "uv_path": shutil.which("uv") or "",
    "torch_version": torch_ver,
    "cuda_available": cuda_avail,
}))
""".strip()


class ColabCliRunner:
    """Thin subprocess wrapper around ``colab``, ``ssh``, and ``rsync`` for testability."""

    def __init__(
        self,
        *,
        colab_bin: str = "colab",
        auth: str = "oauth2",
        colab_config: str | None = None,
        public_api: bool = False,
        identity: Path | None = None,
        assign_retries: int = DEFAULT_ASSIGN_RETRIES,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        run_subprocess: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        popen_subprocess: Callable[..., subprocess.Popen] | None = None,
    ) -> None:
        self.colab_bin = colab_bin
        self.auth = auth
        self.colab_config = colab_config
        self.public_api = public_api
        self.identity = identity
        self.assign_retries = max(0, int(assign_retries))
        self.request_timeout = float(request_timeout)
        self._run = run_subprocess
        self._popen = popen_subprocess

    def _colab_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["COLAB_CLI_ASSIGN_RETRIES"] = str(self.assign_retries)
        env["COLAB_CLI_REQUEST_TIMEOUT"] = str(self.request_timeout)
        return env

    def usage(self) -> ColabUsage:
        cmd = build_colab_global_args(
            colab_bin=self.colab_bin,
            auth=self.auth,
            colab_config=self.colab_config,
            public_api=self.public_api,
        ) + ["usage"]
        cmd_timeout = max(DEFAULT_COLAB_CMD_TIMEOUT, self.request_timeout)
        try:
            proc = self._run(
                cmd, capture_output=True, text=True, check=False, timeout=cmd_timeout, env=self._colab_env()
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"colab usage timed out after {cmd_timeout:.0f}s") from exc
        if proc.returncode != 0:
            raise RuntimeError(f"colab usage failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}")
        return parse_colab_usage(proc.stdout)

    def sessions(self) -> list[ColabSessionInfo]:
        cmd = build_colab_global_args(
            colab_bin=self.colab_bin,
            auth=self.auth,
            colab_config=self.colab_config,
            public_api=self.public_api,
        ) + ["sessions"]
        cmd_timeout = max(DEFAULT_COLAB_CMD_TIMEOUT, self.request_timeout)
        try:
            proc = self._run(
                cmd, capture_output=True, text=True, check=False, timeout=cmd_timeout, env=self._colab_env()
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"colab sessions timed out after {cmd_timeout:.0f}s") from exc
        if proc.returncode != 0:
            raise RuntimeError(f"colab sessions failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}")
        return parse_colab_sessions(proc.stdout)

    def new_session(self, profile: ColabGpuProfile, session_name: str) -> None:
        cmd = build_new_session_cmd(
            profile,
            session_name,
            colab_bin=self.colab_bin,
            auth=self.auth,
            colab_config=self.colab_config,
            public_api=self.public_api,
        )
        proc_timeout = max(120.0, self.request_timeout * (self.assign_retries + 2))
        proc = self._run(
            cmd, capture_output=True, text=True, check=False, timeout=proc_timeout, env=self._colab_env()
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"Failed to allocate Colab GPU profile {profile.name!r} "
                f"(--gpu {profile.colab_gpu}{' --high-mem' if profile.high_mem else ''}); "
                f"no fallback will be attempted.\n{detail}"
            )

    def stop_session(self, session_name: str) -> bool:
        cmd = build_colab_global_args(
            colab_bin=self.colab_bin,
            auth=self.auth,
            colab_config=self.colab_config,
            public_api=self.public_api,
        ) + ["stop", "-s", session_name]
        cmd_timeout = max(DEFAULT_COLAB_STOP_TIMEOUT, self.request_timeout)
        try:
            proc = self._run(
                cmd, capture_output=True, text=True, check=False, timeout=cmd_timeout, env=self._colab_env()
            )
        except subprocess.TimeoutExpired:
            print(
                f"[ablator-colab] WARNING: `colab stop -s {session_name}` timed out after {cmd_timeout:.0f}s",
                file=sys.stderr,
            )
            return False
        return proc.returncode == 0

    def exec_code(
        self,
        session_name: str,
        code: str,
        *,
        timeout: float = DEFAULT_KERNEL_HANDSHAKE_TIMEOUT,
    ) -> subprocess.CompletedProcess:
        cmd = build_colab_global_args(
            colab_bin=self.colab_bin,
            auth=self.auth,
            colab_config=self.colab_config,
            public_api=self.public_api,
        ) + ["exec", "-s", session_name, "--timeout", str(timeout)]
        proc_timeout = max(60.0, float(timeout) + 45.0)
        return self._run(
            cmd,
            input=code,
            capture_output=True,
            text=True,
            check=False,
            timeout=proc_timeout,
            env=self._colab_env(),
        )

    def drivemount(self, session_name: str, mount_path: str = "/content/drive") -> None:
        cmd = build_colab_global_args(
            colab_bin=self.colab_bin,
            auth=self.auth,
            colab_config=self.colab_config,
            public_api=self.public_api,
        ) + ["drivemount", "-s", session_name, mount_path]
        proc = self._run(cmd, check=False, env=self._colab_env())
        if proc.returncode != 0:
            raise RuntimeError(f"colab drivemount failed on session {session_name!r} (rc={proc.returncode})")

    def launch_kernel_runner(
        self,
        session_name: str,
        *,
        runner_path: str = REMOTE_KERNEL_RUNNER,
        handshake_timeout: float = DEFAULT_KERNEL_HANDSHAKE_TIMEOUT,
    ) -> int:
        """Start ``runner_path`` inside the Colab Jupyter kernel and detach immediately on handshake.

        Streams ``colab exec`` stdout via ``Popen`` + ``selectors`` so we detach as soon as
        ``KERNEL_LAUNCH_MARKER`` arrives (sending ``SIGINT`` to ``colab exec``, which runs its
        ``finally:`` handler calling ``runtime.stop(shutdown_kernel=False)`` without interrupting
        the remote Jupyter kernel) instead of blocking for the full idle timeout or risking an outer
        subprocess timeout discarding a successful handshake.
        """
        code = f"exec(open({runner_path!r}, encoding='utf-8').read(), {{'__name__': '__main__'}})\n"
        marker_re = re.compile(rf"{re.escape(KERNEL_LAUNCH_MARKER)}\s+pid=(\d+)")

        # Support unit-test injection of custom `run_subprocess` without `popen_subprocess`.
        if self._popen is None and self._run is not subprocess.run:
            try:
                proc = self.exec_code(session_name, code, timeout=handshake_timeout)
                stdout = proc.stdout or ""
                stderr = proc.stderr or ""
                rc_info = f"rc={proc.returncode}"
            except subprocess.TimeoutExpired as exc:
                raw_out = exc.stdout or ""
                raw_err = exc.stderr or ""
                stdout = raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else str(raw_out)
                stderr = raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else str(raw_err)
                rc_info = "timeout"
            m = marker_re.search(stdout)
            if m:
                return int(m.group(1))
            detail = (stderr or stdout or rc_info).strip()
            raise RuntimeError(
                f"Failed to confirm detached Jupyter kernel launch on session {session_name!r} "
                f"(missing {KERNEL_LAUNCH_MARKER} handshake): {detail[:400]}"
            )

        popen_fn = self._popen if self._popen is not None else subprocess.Popen
        cmd = build_colab_global_args(
            colab_bin=self.colab_bin,
            auth=self.auth,
            colab_config=self.colab_config,
            public_api=self.public_api,
        ) + ["exec", "-s", session_name, "--timeout", str(handshake_timeout)]
        env = self._colab_env()
        env["PYTHONUNBUFFERED"] = "1"
        deadline = time.monotonic() + max(60.0, float(handshake_timeout) + 45.0)
        proc = popen_fn(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
        chunks: list[bytes] = []
        matched_pid: int | None = None
        sel = selectors.DefaultSelector()
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.write(code.encode("utf-8"))
                    proc.stdin.flush()
                except BrokenPipeError:
                    pass
                finally:
                    proc.stdin.close()
            if proc.stdout is not None:
                fd = proc.stdout.fileno()
                sel.register(fd, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    events = sel.select(timeout=min(0.25, remaining))
                    if not events:
                        if proc.poll() is not None:
                            break
                        continue
                    data = os.read(fd, 4096)
                    if not data:
                        break
                    chunks.append(data)
                    text_so_far = b"".join(chunks).decode("utf-8", errors="replace")
                    m = marker_re.search(text_so_far)
                    if m:
                        matched_pid = int(m.group(1))
                        break
        finally:
            sel.close()
            if proc.poll() is None:
                # SIGINT lets `colab exec` execute its `finally:` (resetting s.running=None and closing
                # the WebSocket via runtime.stop(shutdown_kernel=False)) without interrupting the kernel.
                try:
                    proc.send_signal(signal.SIGINT)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
            if proc.stdout is not None:
                try:
                    tail = proc.stdout.read()
                    if tail:
                        chunks.append(tail if isinstance(tail, bytes) else str(tail).encode("utf-8"))
                except OSError:
                    pass
                finally:
                    proc.stdout.close()

        combined = b"".join(chunks).decode("utf-8", errors="replace")
        if matched_pid is None:
            m = marker_re.search(combined)
            if m:
                matched_pid = int(m.group(1))
        if matched_pid is not None:
            return matched_pid
        detail = (combined or f"rc={proc.returncode}").strip()
        raise RuntimeError(
            f"Failed to confirm detached Jupyter kernel launch on session {session_name!r} "
            f"(missing {KERNEL_LAUNCH_MARKER} handshake): {detail[:400]}"
        )

    def ssh_run(
        self,
        session_name: str,
        remote_cmd: str,
        *,
        stdin_text: str | None = None,
        force: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess:
        cmd = build_ssh_base_args(
            session_name,
            colab_bin=self.colab_bin,
            auth=self.auth,
            colab_config=self.colab_config,
            public_api=self.public_api,
            identity=str(self.identity) if self.identity else None,
            force=force,
        )
        cmd.extend(["root@colab-runtime", remote_cmd])
        return self._run(
            cmd,
            input=stdin_text,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            env=self._colab_env(),
        )

    def ssh_run_bytes(
        self,
        session_name: str,
        remote_cmd: str,
        *,
        force: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess:
        cmd = build_ssh_base_args(
            session_name,
            colab_bin=self.colab_bin,
            auth=self.auth,
            colab_config=self.colab_config,
            public_api=self.public_api,
            identity=str(self.identity) if self.identity else None,
            force=force,
        )
        cmd.extend(["root@colab-runtime", remote_cmd])
        return self._run(
            cmd,
            capture_output=True,
            text=False,
            check=False,
            timeout=timeout,
            env=self._colab_env(),
        )

    def probe_hardware(self, session_name: str, *, retries: int = 3) -> RemoteHardwareInfo:
        last_err = ""
        for attempt in range(max(1, retries)):
            proc = self.ssh_run(session_name, "python3 -", stdin_text=_REMOTE_PROBE_PY, timeout=60)
            if proc.returncode == 0 and proc.stdout.strip():
                return parse_remote_hardware_json(proc.stdout)
            last_err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
            if attempt + 1 < max(1, retries):
                time.sleep(3.0)
        raise RuntimeError(f"Remote hardware probe failed on session {session_name!r}: {last_err}")

    def _run_transfer_cmd(
        self,
        cmd: Sequence[str],
        *,
        input_bytes: bytes | None = None,
        text: bool = True,
        timeout: float | None = None,
        budget_check: Callable[[], bool] | None = None,
        poll_interval: float = 5.0,
        budget_bounded: bool = False,
        label: str = "rsync transfer",
    ) -> subprocess.CompletedProcess:
        if budget_check is not None and budget_check():
            raise ColabBudgetExceededError(f"{label} aborted: --cu-budget exceeded before transfer started")
        if timeout is not None and timeout <= 0:
            if budget_bounded:
                raise ColabBudgetExceededError(f"{label} aborted: transfer budget window exhausted")
            raise RuntimeError(f"{label} timed out before transfer started")

        if self._run is not subprocess.run or (budget_check is None and timeout is None):
            run_kwargs: dict[str, Any] = {
                "capture_output": True,
                "text": text,
                "check": False,
                "env": self._colab_env(),
            }
            if input_bytes is not None:
                run_kwargs["input"] = input_bytes
            if timeout is not None:
                run_kwargs["timeout"] = float(timeout)
            try:
                return self._run(cmd, **run_kwargs)
            except subprocess.TimeoutExpired as exc:
                if budget_bounded:
                    raise ColabBudgetExceededError(
                        f"{label} aborted: transfer timed out after {float(timeout or 0.0):.1f}s under --cu-budget"
                    ) from exc
                raise RuntimeError(f"{label} timed out after {float(timeout or 0.0):.1f}s") from exc

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE if input_bytes is not None else None,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "env": self._colab_env(),
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **popen_kwargs)

        out_buf: list[bytes] = []
        err_buf: list[bytes] = []

        def _drain(stream: Any, bucket: list[bytes]) -> None:
            if stream is None:
                return
            try:
                data = stream.read()
                if data:
                    bucket.append(data)
            except OSError:
                pass
            finally:
                try:
                    stream.close()
                except OSError:
                    pass

        def _feed_stdin(stream: Any, payload: bytes) -> None:
            if stream is None:
                return
            try:
                stream.write(payload)
                stream.flush()
            except OSError:
                pass
            finally:
                try:
                    stream.close()
                except OSError:
                    pass

        t_out = threading.Thread(target=_drain, args=(proc.stdout, out_buf), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, err_buf), daemon=True)
        t_out.start()
        t_err.start()
        t_in: threading.Thread | None = None
        if input_bytes is not None:
            t_in = threading.Thread(target=_feed_stdin, args=(proc.stdin, input_bytes), daemon=True)
            t_in.start()

        def _terminate_proc_group() -> None:
            if proc.poll() is not None:
                return
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    return
                except OSError:
                    proc.terminate()
            else:
                proc.terminate()
            try:
                proc.wait(timeout=5.0)
                return
            except subprocess.TimeoutExpired:
                pass
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    return
                except OSError:
                    proc.kill()
            else:
                proc.kill()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass

        deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
        step_base = max(0.05, float(poll_interval))
        try:
            while True:
                if budget_check is not None and budget_check():
                    _terminate_proc_group()
                    raise ColabBudgetExceededError(f"{label} aborted: --cu-budget exceeded during transfer")
                wait_s = step_base
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        _terminate_proc_group()
                        if budget_bounded:
                            raise ColabBudgetExceededError(
                                f"{label} aborted: transfer timeout ({float(timeout):.1f}s) reached under --cu-budget"
                            )
                        raise RuntimeError(f"{label} timed out after {float(timeout):.1f}s")
                    wait_s = min(wait_s, rem)
                try:
                    rc = proc.wait(timeout=wait_s)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            _terminate_proc_group()
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            if t_in is not None:
                t_in.join(timeout=1.0)
            raise

        t_out.join(timeout=5.0)
        t_err.join(timeout=5.0)
        if t_in is not None:
            t_in.join(timeout=2.0)
        raw_out = b"".join(out_buf)
        raw_err = b"".join(err_buf)
        if text:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=rc,
                stdout=raw_out.decode("utf-8", errors="replace"),
                stderr=raw_err.decode("utf-8", errors="replace"),
            )
        return subprocess.CompletedProcess(args=cmd, returncode=rc, stdout=raw_out, stderr=raw_err)

    def sync_up(
        self,
        local_repo: Path,
        session_name: str,
        remote_repo_dir: str = REMOTE_REPO_DIR,
        *,
        timeout: float | None = None,
        budget_check: Callable[[], bool] | None = None,
        poll_interval: float = 5.0,
    ) -> None:
        sync_started = time.monotonic()
        budget_bounded = budget_check is not None
        if budget_check is not None and budget_check():
            raise ColabBudgetExceededError("rsync upload aborted: --cu-budget exceeded before upload")
        if timeout is not None and timeout <= 0:
            if budget_bounded:
                raise ColabBudgetExceededError("rsync upload aborted: transfer budget window exhausted")
            raise RuntimeError("rsync upload timed out before upload started")
        mkdir_timeout = 60.0 if timeout is None else min(60.0, float(timeout))
        try:
            prep = self.ssh_run(session_name, f"mkdir -p {shlex.quote(remote_repo_dir)}", timeout=mkdir_timeout)
        except subprocess.TimeoutExpired as exc:
            if budget_bounded and (
                (budget_check is not None and budget_check())
                or (timeout is not None and (time.monotonic() - sync_started) >= float(timeout))
            ):
                raise ColabBudgetExceededError(
                    "rsync upload aborted: --cu-budget exceeded while preparing remote repo directory"
                ) from exc
            raise RuntimeError(f"Timed out preparing {remote_repo_dir} after {mkdir_timeout:.1f}s") from exc
        if prep.returncode != 0:
            raise RuntimeError(f"Failed to prepare {remote_repo_dir}: {(prep.stderr or prep.stdout).strip()}")

        rem_timeout = None if timeout is None else max(0.0, float(timeout) - (time.monotonic() - sync_started))
        sync_files = list_sync_files(local_repo)
        if sync_files is not None:
            if not sync_files:
                raise RuntimeError(
                    f"git ls-files returned 0 syncable files for {local_repo}; "
                    "refusing to upload empty checkout or fall back to exclude-list rsync --delete"
                )
            cmd = build_rsync_up_cmd(
                local_repo,
                session_name,
                remote_repo_dir=remote_repo_dir,
                files_from_stdin=True,
                colab_bin=self.colab_bin,
                auth=self.auth,
                colab_config=self.colab_config,
                public_api=self.public_api,
                identity=str(self.identity) if self.identity else None,
            )
            payload = b"\0".join(f.encode("utf-8", errors="surrogateescape") for f in sync_files) + b"\0"
            proc = self._run_transfer_cmd(
                cmd,
                input_bytes=payload,
                text=False,
                timeout=rem_timeout,
                budget_check=budget_check,
                poll_interval=poll_interval,
                budget_bounded=budget_bounded,
                label="rsync upload",
            )
            if proc.returncode != 0:
                err_b = proc.stderr or proc.stdout or b""
                err_txt = err_b.decode("utf-8", errors="replace") if isinstance(err_b, bytes) else str(err_b)
                raise RuntimeError(f"rsync upload failed (rc={proc.returncode}): {err_txt.strip()}")
            return

        cmd = build_rsync_up_cmd(
            local_repo,
            session_name,
            remote_repo_dir=remote_repo_dir,
            files_from_stdin=False,
            colab_bin=self.colab_bin,
            auth=self.auth,
            colab_config=self.colab_config,
            public_api=self.public_api,
            identity=str(self.identity) if self.identity else None,
        )
        proc = self._run_transfer_cmd(
            cmd,
            input_bytes=None,
            text=True,
            timeout=rem_timeout,
            budget_check=budget_check,
            poll_interval=poll_interval,
            budget_bounded=budget_bounded,
            label="rsync upload",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"rsync upload failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}")

    def pull_run_dir(
        self,
        remote_run_dir: str,
        local_run_dir: Path,
        session_name: str,
        *,
        pull_artifacts: bool = False,
        timeout: float | None = None,
        budget_check: Callable[[], bool] | None = None,
        poll_interval: float = 5.0,
    ) -> None:
        local_run_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_rsync_pull_cmd(
            remote_run_dir,
            local_run_dir,
            session_name,
            pull_artifacts=pull_artifacts,
            colab_bin=self.colab_bin,
            auth=self.auth,
            colab_config=self.colab_config,
            public_api=self.public_api,
            identity=str(self.identity) if self.identity else None,
        )
        proc = self._run_transfer_cmd(
            cmd,
            input_bytes=None,
            text=True,
            timeout=timeout,
            budget_check=budget_check,
            poll_interval=poll_interval,
            budget_bounded=budget_check is not None,
            label="rsync download",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"rsync download failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}")


def _write_remote_file_via_ssh(
    runner: ColabCliRunner,
    session_name: str,
    remote_path: str,
    content: str,
    *,
    mode: str = "600",
) -> None:
    remote_cmd = f"umask 077 && cat > {shlex.quote(remote_path)} && chmod {shlex.quote(mode)} {shlex.quote(remote_path)}"
    proc = runner.ssh_run(session_name, remote_cmd, stdin_text=content, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to write remote file {remote_path} (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}"
        )


def _build_remote_env_upload_cmd(
    *,
    remote_path: str = REMOTE_ENV_FILE,
    upload_nonce: str,
    env_lock_file: str = REMOTE_ENV_LOCK_FILE,
    env_cancel_dir: str = REMOTE_ENV_CANCEL_DIR,
) -> str:
    """Build SSH command writing secret env stdin under flock + per-upload cancel guard."""
    if not upload_nonce or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", upload_nonce):
        raise ValueError(f"invalid upload_nonce: {upload_nonce!r}")
    upload_py = (
        "import fcntl, os, sys\n"
        "from pathlib import Path\n"
        f"env_p = Path({remote_path!r})\n"
        f"lock_p = Path({env_lock_file!r})\n"
        f"cancel_p = Path({env_cancel_dir!r}) / {upload_nonce!r}\n"
        "data = sys.stdin.buffer.read()\n"
        "lock_p.parent.mkdir(parents=True, exist_ok=True)\n"
        "os.umask(0o077)\n"
        "with open(lock_p, 'a+', encoding='utf-8') as lf:\n"
        "    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)\n"
        "    try:\n"
        "        if cancel_p.exists():\n"
        "            print('__ABLATOR_ENV_UPLOAD_CANCELLED__', file=sys.stderr)\n"
        "            sys.exit(1)\n"
        "        fd = os.open(str(env_p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
        "        with os.fdopen(fd, 'wb') as ef:\n"
        "            os.chmod(str(env_p), 0o600)\n"
        "            ef.write(data)\n"
        "            ef.flush()\n"
        "    finally:\n"
        "        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)\n"
    )
    return f"python3 -c {shlex.quote(upload_py)}"


def _build_remote_env_scrub_cmd(
    *,
    remote_path: str = REMOTE_ENV_FILE,
    upload_nonce: str | None = None,
    env_lock_file: str = REMOTE_ENV_LOCK_FILE,
    env_cancel_dir: str = REMOTE_ENV_CANCEL_DIR,
) -> str:
    """Build SSH command that linearizes credential scrub & cancel marker under flock."""
    q_env = shlex.quote(remote_path)
    cancel_line = ""
    if upload_nonce:
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", upload_nonce):
            raise ValueError(f"invalid upload_nonce: {upload_nonce!r}")
        cancel_line = (
            f"        cancel_d = Path({env_cancel_dir!r})\n"
            "        cancel_d.mkdir(parents=True, exist_ok=True)\n"
            f"        (cancel_d / {upload_nonce!r}).write_text('1', encoding='utf-8')\n"
        )
    scrub_py = (
        "import fcntl, os, sys\n"
        "from pathlib import Path\n"
        f"env_p = Path({remote_path!r})\n"
        f"lock_p = Path({env_lock_file!r})\n"
        "lock_p.parent.mkdir(parents=True, exist_ok=True)\n"
        "with open(lock_p, 'a+', encoding='utf-8') as lf:\n"
        "    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)\n"
        "    try:\n"
        + cancel_line
        + "        try:\n"
        "            os.unlink(str(env_p))\n"
        "        except FileNotFoundError:\n"
        "            pass\n"
        "        if os.path.lexists(str(env_p)):\n"
        "            sys.exit(1)\n"
        "    finally:\n"
        "        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)\n"
    )
    return f"python3 -c {shlex.quote(scrub_py)} && rm -f {q_env} && [ ! -e {q_env} ]"


def _write_remote_env_file_via_ssh(
    runner: ColabCliRunner,
    session_name: str,
    content: str,
    *,
    upload_nonce: str,
    remote_path: str = REMOTE_ENV_FILE,
) -> None:
    remote_cmd = _build_remote_env_upload_cmd(remote_path=remote_path, upload_nonce=upload_nonce)
    proc = runner.ssh_run(session_name, remote_cmd, stdin_text=content, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to write remote credential file {remote_path} (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()}"
        )


def _format_env_file(env_vars: dict[str, str]) -> str:
    lines = []
    for k, v in env_vars.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            raise ValueError(f"invalid environment variable name: {k!r}")
        lines.append(f"export {k}={shlex.quote(v)}")
    return "\n".join(lines) + ("\n" if lines else "")


def _build_remote_driver_launch_script(
    *,
    driver_script_path: str = REMOTE_DRIVER_SCRIPT,
    log_file: str = REMOTE_LOG_FILE,
    rc_file: str = REMOTE_RC_FILE,
    pid_file: str = REMOTE_PID_FILE,
    pid_meta_file: str = REMOTE_PID_META_FILE,
    snapshot_procs_file: str | None = None,
    extra_env: dict[str, str] | None = None,
    launch_lock_file: str = REMOTE_LAUNCH_LOCK_FILE,
    launch_cancel_dir: str = REMOTE_LAUNCH_CANCEL_DIR,
) -> str:
    """Build remote driver launcher serialized via flock + per-nonce cancel marker with the reaper."""
    driver_nonce_val = extra_env.get(REMOTE_DRIVER_NONCE_ENV) if extra_env else None
    snapshot_snippet = ""
    if snapshot_procs_file:
        snapshot_snippet = (
            "    base_procs = []\n"
            "    for ent in os.listdir('/proc'):\n"
            "        if not ent.isdigit():\n"
            "            continue\n"
            "        try:\n"
            "            raw = Path(f'/proc/{ent}/stat').read_text(encoding='utf-8', errors='replace')\n"
            "            rp = raw.rfind(')')\n"
            "            rest = raw[rp + 2:].split() if rp != -1 else []\n"
            "            if len(rest) >= 20:\n"
            "                base_procs.append([int(ent), int(rest[19])])\n"
            "        except OSError:\n"
            "            continue\n"
            f"    Path({snapshot_procs_file!r}).write_text(json.dumps(base_procs), encoding='utf-8')\n"
        )
    env_snippet = (
        "    child_env = os.environ.copy()\n"
        f"    child_env.pop({REMOTE_DRIVER_NONCE_ENV!r}, None)\n"
        + (f"    child_env.update({dict(extra_env)!r})\n" if extra_env else "")
    )
    cancel_check = ""
    if driver_nonce_val:
        cancel_check = (
            f"        cancel_path = Path({launch_cancel_dir!r}) / {driver_nonce_val!r}\n"
            "        if cancel_path.exists():\n"
            "            print('__ABLATOR_LAUNCH_CANCELLED__', file=sys.stderr)\n"
            "            sys.exit(1)\n"
        )
    return (
        "import fcntl, json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        f"lock_path = Path({launch_lock_file!r})\n"
        "lock_path.parent.mkdir(parents=True, exist_ok=True)\n"
        "with open(lock_path, 'a+', encoding='utf-8') as _lf:\n"
        "    fcntl.flock(_lf.fileno(), fcntl.LOCK_EX)\n"
        "    try:\n"
        + cancel_check
        + f"        for p in ({log_file!r}, {rc_file!r}, {pid_file!r}, {pid_meta_file!r}):\n"
        "            try:\n"
        "                os.remove(p)\n"
        "            except FileNotFoundError:\n"
        "                pass\n"
        + snapshot_snippet.replace("\n    ", "\n        ").replace("    ", "        ", 1)
        + env_snippet.replace("\n    ", "\n        ").replace("    ", "        ", 1)
        + f"        log_fp = open({log_file!r}, 'wb')\n"
        f"        proc = subprocess.Popen(['bash', {driver_script_path!r}], "
        "stdin=subprocess.DEVNULL, stdout=log_fp, stderr=subprocess.STDOUT, "
        "env=child_env, start_new_session=True, close_fds=True)\n"
        "        log_fp.close()\n"
        "        proc_st = None\n"
        "        try:\n"
        "            raw_st = Path(f'/proc/{proc.pid}/stat').read_text(encoding='utf-8', errors='replace')\n"
        "            rp_st = raw_st.rfind(')')\n"
        "            rest_st = raw_st[rp_st + 2:].split() if rp_st != -1 else []\n"
        "            if len(rest_st) >= 20:\n"
        "                proc_st = int(rest_st[19])\n"
        "        except OSError:\n"
        "            pass\n"
        f"        Path({pid_meta_file!r}).write_text(\n"
        f"            json.dumps({{'pid': proc.pid, 'starttime': proc_st, 'driver_nonce': {driver_nonce_val!r}}}),\n"
        "            encoding='utf-8',\n"
        "        )\n"
        f"        with open({pid_file!r}, 'w', encoding='utf-8') as pf:\n"
        "            pf.write(f'{proc.pid}\\n')\n"
        "        print(proc.pid)\n"
        "    finally:\n"
        "        fcntl.flock(_lf.fileno(), fcntl.LOCK_UN)\n"
    )


def _build_remote_phase_a_reap_script(
    *,
    driver_nonce: str,
    pid_file: str = REMOTE_PID_FILE,
    pid_meta_file: str = REMOTE_PID_META_FILE,
    baseline_file: str | None = REMOTE_PRE_PHASE_A_PROCS_FILE,
    allow_missing_pid: bool = False,
    term_wait_seconds: float = 5.0,
    kill_wait_seconds: float = 5.0,
    proc_root: str = "/proc",
    launch_lock_file: str | None = None,
    launch_cancel_dir: str | None = None,
) -> str:
    """Build a fail-closed pure-Python ``/proc`` reaper for processes attributable to a driver phase.

    Targets ONLY processes attributable to the driver launch:
    - any process (including ``setsid()``-escaped double-forked daemons) whose ``/proc/<pid>/environ``
      contains the unique launch marker ``ABLATOR_DRIVER_NONCE=<driver_nonce>``,
    - while the saved driver PID is verified still alive with its original ``/proc/<pid>/stat``
      ``starttime`` and matching ``driver_nonce`` in ``pid_meta_file``, the driver PID and its
      ``ppid`` descendant chain, AND
    - as long as the saved driver PID has not been reused by a newer process with a different
      ``starttime``, any process in its process group (``pgid``) or session (``sid``) with
      ``starttime >= expected_starttime`` (Linux keeps a ``struct pid`` refcount for active
      ``pgid``/``sid`` members, preventing PID reuse while any member survives, so sanitized-env
      ``env -i`` children in the driver's PGID/SID are still reaped even after the driver exits).

    Unrelated Colab services, ``sshd`` / ``sshd-session``, reused PIDs, and interactive user shells are
    never targeted (a residual theoretical edge case where an entire PGID/SID exits and an unrelated
    double-forked daemon reuses the exact PID via ``setsid()`` and exits before reap runs is negligible
    under 64-bit Linux ``pid_max``). An optional pre-launch ``baseline_file`` is used solely for
    diagnostic logging of other newly observed processes (never for killing). Exits non-zero if
    ``pid_file`` or ``pid_meta_file`` is missing/invalid (unless ``allow_missing_pid=True``) or any
    non-zombie attributable process survives ``SIGKILL`` + grace wait.
    """
    if not driver_nonce or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", driver_nonce):
        raise ValueError(f"invalid driver_nonce: {driver_nonce!r}")
    return f"""import fcntl, json, os, signal, sys, time
from pathlib import Path

PID_FILE = Path({pid_file!r})
PID_META_FILE = Path({pid_meta_file!r})
BASE_FILE = Path({baseline_file!r}) if {baseline_file is not None!r} else None
PROC_ROOT = Path({proc_root!r})
ALLOW_MISSING_PID = {bool(allow_missing_pid)!r}
DRIVER_NONCE = {driver_nonce!r}
NONCE_ENTRY = {f"{REMOTE_DRIVER_NONCE_ENV}={driver_nonce}".encode("ascii")!r}
LAUNCH_LOCK_FILE = Path({launch_lock_file!r}) if {launch_lock_file is not None!r} else None
LAUNCH_CANCEL_DIR = Path({launch_cancel_dir!r}) if {launch_cancel_dir is not None!r} else None

# Linearize with any in-flight driver launcher: acquire the launch lock and write the per-nonce
# cancel marker BEFORE reading PID files or /proc, so a stalled launch script either already finished
# spawning & recording its PID before we scan, or will observe the cancel marker and abort without Popen.
if LAUNCH_LOCK_FILE is not None and LAUNCH_CANCEL_DIR is not None:
    LAUNCH_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    LAUNCH_CANCEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(LAUNCH_LOCK_FILE, "a+", encoding="utf-8") as _lf:
        fcntl.flock(_lf.fileno(), fcntl.LOCK_EX)
        try:
            (LAUNCH_CANCEL_DIR / DRIVER_NONCE).write_text("1", encoding="utf-8")
        finally:
            fcntl.flock(_lf.fileno(), fcntl.LOCK_UN)

def _read_proc():
    out = []
    for entry in os.listdir(PROC_ROOT):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            raw = (PROC_ROOT / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lp = raw.find("(")
        rp = raw.rfind(")")
        if lp == -1 or rp == -1 or rp <= lp:
            continue
        comm = raw[lp + 1 : rp]
        rest = raw[rp + 2 :].split()
        if len(rest) < 20:
            continue
        state = rest[0]
        ppid = int(rest[1])
        pgid = int(rest[2])
        sid = int(rest[3])
        starttime = int(rest[19])
        out.append((pid, comm, state, ppid, pgid, sid, starttime))
    return out

target_pid = None
if not PID_FILE.is_file():
    if not ALLOW_MISSING_PID:
        print("__ABLATOR_REAP_MISSING_PID__", file=sys.stderr)
        sys.exit(1)
else:
    try:
        target_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
        if target_pid <= 0:
            raise ValueError("non-positive pid")
    except Exception as exc:
        print(f"__ABLATOR_REAP_INVALID_PID__:{{exc}}", file=sys.stderr)
        sys.exit(1)

expected_starttime = None
meta_valid = False
if not PID_META_FILE.is_file():
    if not ALLOW_MISSING_PID:
        print("__ABLATOR_REAP_MISSING_PID_META__", file=sys.stderr)
        sys.exit(1)
else:
    try:
        meta = json.loads(PID_META_FILE.read_text(encoding="utf-8"))
        if (
            isinstance(meta, dict)
            and target_pid is not None
            and int(meta.get("pid", -1)) == target_pid
            and meta.get("driver_nonce") == DRIVER_NONCE
            and meta.get("starttime") is not None
        ):
            meta_valid = True
            expected_starttime = int(meta["starttime"])
        elif not ALLOW_MISSING_PID:
            raise ValueError("pid/starttime/nonce mismatch in pid_meta_file")
    except Exception as exc:
        if not ALLOW_MISSING_PID:
            print(f"__ABLATOR_REAP_INVALID_PID_META__:{{exc}}", file=sys.stderr)
            sys.exit(1)

baseline = None
if BASE_FILE is not None and BASE_FILE.is_file():
    try:
        raw_base = json.loads(BASE_FILE.read_text(encoding="utf-8"))
        baseline = {{(int(p), int(st)) for p, st in raw_base}}
    except Exception:
        baseline = None

def _ancestors(entries):
    ppid_map = {{p: pp for p, _c, _s, pp, _g, _si, _st in entries}}
    anc = set()
    cur = os.getpid()
    while cur > 1 and cur not in anc:
        anc.add(cur)
        cur = ppid_map.get(cur, 0)
    anc.add(1)
    return anc, ppid_map

def _is_descendant(pid, ppid_map, root_pid):
    cur = ppid_map.get(pid, 0)
    seen = set()
    while cur > 1 and cur not in seen:
        if cur == root_pid:
            return True
        seen.add(cur)
        cur = ppid_map.get(cur, 0)
    return False

def _has_nonce(pid):
    try:
        env_bytes = (PROC_ROOT / str(pid) / "environ").read_bytes()
    except OSError:
        return False
    return NONCE_ENTRY in env_bytes.split(b"\\x00")

def _targets():
    entries = _read_proc()
    anc, ppid_map = _ancestors(entries)
    # On Linux, active pgid/sid members keep a kernel struct-pid refcount so target_pid cannot be reused
    # while any member survives. Disable tree/group matching ONLY when target_pid is observed alive with
    # a mismatched starttime (proving PID reuse) or when identity metadata is invalid.
    target_entry = next((e for e in entries if e[0] == target_pid), None) if target_pid is not None else None
    reused = bool(
        expected_starttime is not None
        and target_entry is not None
        and target_entry[6] != expected_starttime
    )
    leader_alive = bool(
        meta_valid
        and expected_starttime is not None
        and target_entry is not None
        and target_entry[6] == expected_starttime
    )
    allow_group_match = bool(
        meta_valid
        and expected_starttime is not None
        and not reused
    )
    hits = []
    has_pgid_hit = False
    for pid, comm, state, ppid, pgid, sid, starttime in entries:
        if state == "Z" or pid in anc or pid == 2 or ppid == 2:
            continue
        by_tree = (
            leader_alive and (pid == target_pid or _is_descendant(pid, ppid_map, target_pid))
        ) or (
            allow_group_match
            and (pgid == target_pid or sid == target_pid)
            and starttime >= expected_starttime
        )
        if by_tree or _has_nonce(pid):
            hits.append((pid, comm))
            if allow_group_match and pgid == target_pid:
                has_pgid_hit = True
    return hits, anc, has_pgid_hit, allow_group_match, entries

def _signal_all(sig, targets, anc, has_pgid_hit, allow_group_match):
    if (
        allow_group_match
        and target_pid is not None
        and has_pgid_hit
        and target_pid not in anc
        and os.getpgrp() != target_pid
    ):
        try:
            os.killpg(target_pid, sig)
        except OSError:
            pass
    for pid, _comm in targets:
        try:
            os.kill(pid, sig)
        except OSError:
            pass

reaped_seen = {{}}
targets, anc, has_pgid_hit, allow_group_match, entries = _targets()
for pid, comm in targets:
    reaped_seen[pid] = comm
if targets:
    _signal_all(signal.SIGTERM, targets, anc, has_pgid_hit, allow_group_match)
    deadline = time.monotonic() + {float(term_wait_seconds)!r}
    while time.monotonic() < deadline:
        targets, anc, has_pgid_hit, allow_group_match, entries = _targets()
        for pid, comm in targets:
            reaped_seen[pid] = comm
        if not targets:
            break
        time.sleep(0.2)

if targets:
    _signal_all(signal.SIGKILL, targets, anc, has_pgid_hit, allow_group_match)
    deadline = time.monotonic() + {float(kill_wait_seconds)!r}
    while time.monotonic() < deadline:
        targets, anc, has_pgid_hit, allow_group_match, entries = _targets()
        for pid, comm in targets:
            reaped_seen[pid] = comm
        if not targets:
            break
        time.sleep(0.2)

if BASE_FILE is not None:
    try:
        BASE_FILE.unlink()
    except OSError:
        pass
if meta_valid:
    try:
        PID_META_FILE.unlink()
    except OSError:
        pass

if targets:
    print(f"__ABLATOR_REAP_SURVIVORS__:{{targets}}", file=sys.stderr)
    sys.exit(1)

other_new = []
if baseline is not None:
    for pid, comm, state, ppid, _pgid, _sid, starttime in entries:
        if state == "Z" or pid in anc or pid == 2 or ppid == 2:
            continue
        if (pid, starttime) not in baseline and comm not in ("sshd", "sshd-session"):
            other_new.append([pid, comm])

print("__ABLATOR_REAP_CLEAN__ " + json.dumps({{"reaped": [[p, c] for p, c in sorted(reaped_seen.items())], "other_new": other_new}}))
"""


def _build_remote_validated_term_script(
    *,
    driver_nonce: str | None = None,
    pid_file: str = REMOTE_PID_FILE,
    pid_meta_file: str = REMOTE_PID_META_FILE,
    touch_budget_stop_file: str | None = None,
    proc_root: str = "/proc",
) -> str:
    """Build a pure-Python remote script that sends ``SIGTERM`` only after validating process identity.

    Verifies ``pid_file`` against ``pid_meta_file`` (``pid``, ``starttime``, and optional ``driver_nonce``)
    and ``/proc/<pid>/stat`` before signaling so a reused PID is never killed (the same negligible
    residual edge case as ``_build_remote_phase_a_reap_script`` applies if an entire PGID/SID exits and
    an unrelated ``setsid()`` daemon reuses the PID and exits first). Never falls back to an unvalidated
    single-PID ``kill -TERM <pid>``. Optionally creates ``touch_budget_stop_file`` first so a detached
    kernel runner knows an external CU-budget check initiated the stop.
    """
    if driver_nonce is not None and (not driver_nonce or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", driver_nonce)):
        raise ValueError(f"invalid driver_nonce: {driver_nonce!r}")
    nonce_entry = (
        f"{REMOTE_DRIVER_NONCE_ENV}={driver_nonce}".encode("ascii") if driver_nonce is not None else None
    )
    budget_stop_snippet = (
        f"try:\n    Path({touch_budget_stop_file!r}).touch()\nexcept OSError:\n    pass\n"
        if touch_budget_stop_file
        else ""
    )
    return f"""import json, os, signal, sys
from pathlib import Path

{budget_stop_snippet}PID_FILE = Path({pid_file!r})
PID_META_FILE = Path({pid_meta_file!r})
PROC_ROOT = Path({proc_root!r})
EXPECTED_NONCE = {driver_nonce!r}
NONCE_ENTRY = {nonce_entry!r}

def _read_proc():
    out = []
    for entry in os.listdir(PROC_ROOT):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            raw = (PROC_ROOT / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lp = raw.find("(")
        rp = raw.rfind(")")
        if lp == -1 or rp == -1 or rp <= lp:
            continue
        rest = raw[rp + 2 :].split()
        if len(rest) < 20:
            continue
        out.append((pid, rest[0], int(rest[1]), int(rest[2]), int(rest[3]), int(rest[19])))
    return out

target_pid = None
if PID_FILE.is_file():
    try:
        val = int(PID_FILE.read_text(encoding="utf-8").strip())
        if val > 0:
            target_pid = val
    except Exception:
        target_pid = None

expected_starttime = None
meta_valid = False
if target_pid is not None and PID_META_FILE.is_file():
    try:
        meta = json.loads(PID_META_FILE.read_text(encoding="utf-8"))
        if (
            isinstance(meta, dict)
            and int(meta.get("pid", -1)) == target_pid
            and meta.get("starttime") is not None
            and (EXPECTED_NONCE is None or meta.get("driver_nonce") == EXPECTED_NONCE)
        ):
            meta_valid = True
            expected_starttime = int(meta["starttime"])
    except Exception:
        meta_valid = False

entries = _read_proc()
ppid_map = {{p: pp for p, _s, pp, _g, _si, _st in entries}}
anc = {{1}}
cur = os.getpid()
while cur > 1 and cur not in anc:
    anc.add(cur)
    cur = ppid_map.get(cur, 0)

def _is_desc(pid):
    c = ppid_map.get(pid, 0)
    seen = set()
    while c > 1 and c not in seen:
        if c == target_pid:
            return True
        seen.add(c)
        c = ppid_map.get(c, 0)
    return False

def _has_nonce(pid):
    if NONCE_ENTRY is None:
        return False
    try:
        return NONCE_ENTRY in (PROC_ROOT / str(pid) / "environ").read_bytes().split(b"\\x00")
    except OSError:
        return False

target_entry = next((e for e in entries if e[0] == target_pid), None) if target_pid is not None else None
reused = bool(expected_starttime is not None and target_entry is not None and target_entry[5] != expected_starttime)
leader_alive = bool(meta_valid and expected_starttime is not None and target_entry is not None and target_entry[5] == expected_starttime)
allow_group = bool(meta_valid and expected_starttime is not None and not reused)

hits = []
has_pgid_hit = False
for pid, state, ppid, pgid, sid, starttime in entries:
    if state == "Z" or pid in anc or pid == 2 or ppid == 2:
        continue
    by_tree = (
        leader_alive and (pid == target_pid or _is_desc(pid))
    ) or (
        allow_group and (pgid == target_pid or sid == target_pid) and starttime >= expected_starttime
    )
    if by_tree or _has_nonce(pid):
        hits.append(pid)
        if allow_group and pgid == target_pid:
            has_pgid_hit = True

if allow_group and target_pid is not None and has_pgid_hit and target_pid not in anc and os.getpgrp() != target_pid:
    try:
        os.killpg(target_pid, signal.SIGTERM)
    except OSError:
        pass
for pid in hits:
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
"""


def _probe_remote_exported_artifacts(
    runner: ColabCliRunner,
    session_name: str,
    remote_run_dir: str,
) -> bool | None:
    """Check for non-empty exported weight directories on the remote Colab VM.

    Returns ``True`` if non-empty ``artifacts`` or ``artifacts-gguf`` exist, ``False`` if SSH
    confirmed neither exists, or ``None`` if the remote probe could not be completed.
    """
    q_run = shlex.quote(remote_run_dir.rstrip("/"))
    probe_code = (
        "import os, sys\n"
        "run_dir = sys.argv[1]\n"
        "found = False\n"
        "err = False\n"
        "for sub in ('artifacts', 'artifacts-gguf'):\n"
        "    p = os.path.join(run_dir, sub)\n"
        "    try:\n"
        "        with os.scandir(p) as it:\n"
        "            if any(True for _ in it):\n"
        "                found = True\n"
        "                break\n"
        "    except FileNotFoundError:\n"
        "        continue\n"
        "    except OSError:\n"
        "        err = True\n"
        "if found:\n"
        "    print('__ABLATOR_HAS_ARTIFACTS__')\n"
        "elif err:\n"
        "    print('__ABLATOR_PROBE_ERROR__', file=sys.stderr)\n"
        "    sys.exit(1)\n"
        "else:\n"
        "    print('__ABLATOR_NO_ARTIFACTS__')\n"
    )
    cmd = f"python3 -c {shlex.quote(probe_code)} {q_run}"
    try:
        proc = runner.ssh_run(session_name, cmd, timeout=20)
    except Exception:  # noqa: BLE001
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout or ""
    if "__ABLATOR_HAS_ARTIFACTS__" in out:
        return True
    if "__ABLATOR_NO_ARTIFACTS__" in out:
        return False
    return None


def _remote_has_exported_artifacts(
    runner: ColabCliRunner,
    session_name: str,
    remote_run_dir: str,
) -> bool:
    """Best-effort check for non-empty exported weight directories on the remote Colab VM."""
    return _probe_remote_exported_artifacts(runner, session_name, remote_run_dir) is True


def monitor_remote_job(
    runner: ColabCliRunner,
    session_name: str,
    *,
    local_log_path: Path,
    poll_seconds: float = DEFAULT_REMOTE_POLL_SECONDS,
    usage_poll_seconds: float = DEFAULT_USAGE_POLL_SECONDS,
    start_balance_cu: float | None = None,
    cu_budget: float | None = None,
    rate_cu_per_hour: float | None = None,
    stream_to_stdout: bool = True,
    started_mono: float | None = None,
    initial_last_usage_check: float | None = None,
    driver_nonce: str | None = None,
    initial_offset: int = 0,
    on_finalizing: Callable[[], None] | None = None,
    finalize_timeout_seconds: float | None = None,
) -> tuple[int, bool]:
    """Monitor the detached remote driver while keeping the Colab session alive and surviving 1h token expiry.

    Returns ``(exit_code, budget_exceeded)``.
    """
    if cu_budget is not None and (not math.isfinite(cu_budget) or cu_budget <= 0):
        raise ValueError(f"cu_budget must be a finite positive number, got {cu_budget!r}")
    if not math.isfinite(poll_seconds) or poll_seconds < 0:
        raise ValueError(f"poll_seconds must be a finite non-negative number, got {poll_seconds!r}")
    if not math.isfinite(usage_poll_seconds) or usage_poll_seconds < 0:
        raise ValueError(f"usage_poll_seconds must be a finite non-negative number, got {usage_poll_seconds!r}")
    local_log_path.parent.mkdir(parents=True, exist_ok=True)
    offset = max(0, int(initial_offset))
    post_rc_drain_cap: int | None = None
    observed_rc: int | None = None
    run_started_mono = time.monotonic() if started_mono is None else float(started_mono)
    last_usage_check = run_started_mono if initial_last_usage_check is None else float(initial_last_usage_check)
    consecutive_ssh_failures = 0
    consecutive_missing_on_server = 0
    consecutive_malformed_headers = 0
    consecutive_unmeasurable_budget_checks = 0
    use_force = False

    def _send_remote_term() -> None:
        try:
            term_py = _build_remote_validated_term_script(
                driver_nonce=driver_nonce,
                touch_budget_stop_file=REMOTE_BUDGET_STOP_FILE,
            )
            runner.ssh_run(
                session_name,
                "python3 -",
                stdin_text=term_py,
                timeout=30,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[ablator-colab] warning: failed to send SIGTERM to remote job: {exc}", file=sys.stderr)

    def _enforce_cu_budget(*, force: bool = False, kill_remote: bool = True) -> bool:
        nonlocal last_usage_check, consecutive_unmeasurable_budget_checks
        if cu_budget is None:
            return False
        now = time.monotonic()
        if not force and (now - last_usage_check) < usage_poll_seconds:
            return False
        last_usage_check = now
        spent: float | None = None
        cur_balance: float | None = None
        cur_rate: float | None = rate_cu_per_hour
        try:
            cur = runner.usage()
            cur_balance = cur.balance_cu
            if cur.rate_cu_per_hour is not None and cur.rate_cu_per_hour > 0:
                cur_rate = cur.rate_cu_per_hour
            if cur.balance_cu is not None and start_balance_cu is not None:
                spent = max(0.0, start_balance_cu - cur.balance_cu)
        except Exception as exc:  # noqa: BLE001
            print(f"[ablator-colab] warning: periodic CU check failed: {exc}", file=sys.stderr)

        if spent is None and cur_rate is not None and cur_rate > 0:
            spent = max(0.0, ((now - run_started_mono) / 3600.0) * cur_rate)
        if spent is None:
            consecutive_unmeasurable_budget_checks += 1
            print(
                f"[ablator-colab] WARNING: cannot measure CU spend for --cu-budget "
                f"(#{consecutive_unmeasurable_budget_checks}/3; balance={cur_balance}, rate={cur_rate})",
                file=sys.stderr,
            )
            if consecutive_unmeasurable_budget_checks >= 3:
                print(
                    "[ablator-colab] Failing closed: unable to measure CU spend for 3 consecutive checks; "
                    "stopping remote job.",
                    file=sys.stderr,
                )
                if kill_remote:
                    _send_remote_term()
                return True
            return False

        consecutive_unmeasurable_budget_checks = 0
        bal_s = f"{cur_balance:.2f}" if cur_balance is not None else "unknown"
        print(
            f"[ablator-colab] CU check: balance={bal_s}, "
            f"spent={spent:.2f}/{cu_budget:.2f}, rate={cur_rate}/hr",
            file=sys.stderr,
        )
        if spent >= cu_budget:
            print(
                f"[ablator-colab] CU budget reached ({spent:.2f} >= {cu_budget:.2f})"
                + ("; stopping remote job." if kill_remote else " at job completion."),
                file=sys.stderr,
            )
            if kill_remote:
                _send_remote_term()
            return True
        return False

    def _finish_with_observed_rc(note: str | None = None) -> tuple[int, bool]:
        assert observed_rc is not None
        if note:
            print(
                f"[ablator-colab] Remote job already exited (rc={observed_rc}); "
                f"ending trailing log drain ({note}).",
                file=sys.stderr,
            )
        budget_over = _enforce_cu_budget(force=True, kill_remote=False)
        return observed_rc, budget_over

    with local_log_path.open("ab") as log_fp:
        while True:
            # Read new log bytes + check rc/pid atomically in one short SSH round-trip.
            # Using periodic SSH polls also prevents Colab idle pruning and tolerates 1-hour proxy token expiry
            # by refreshing via `colab sessions` whenever SSH disconnects.
            poll_script = (
                f"OFF={offset}; "
                f"if [ -f {shlex.quote(REMOTE_LOG_FILE)} ]; then "
                f"  SZ=$(stat -c%s {shlex.quote(REMOTE_LOG_FILE)}); "
                f"else SZ=0; fi; "
                f"RC=''; "
                f"if [ -f {shlex.quote(REMOTE_RC_FILE)} ]; then RC=$(cat {shlex.quote(REMOTE_RC_FILE)}); fi; "
                f"ALIVE=0; "
                f"if [ -f {shlex.quote(REMOTE_PID_FILE)} ]; then "
                f"  PID=$(cat {shlex.quote(REMOTE_PID_FILE)}); "
                f"  if [ -n \"$PID\" ] && kill -0 \"$PID\" 2>/dev/null; then ALIVE=1; fi; "
                f"fi; "
                f"printf '__ABLATOR_META__:%s:%s:%s\\n' \"$SZ\" \"$ALIVE\" \"$RC\"; "
                f"if [ \"$SZ\" -gt \"$OFF\" ]; then "
                f"  tail -c +$((OFF + 1)) {shlex.quote(REMOTE_LOG_FILE)} | head -c 262144; "
                f"fi"
            )
            try:
                proc = runner.ssh_run_bytes(session_name, poll_script, force=use_force, timeout=90)
            except subprocess.TimeoutExpired:
                proc = subprocess.CompletedProcess(args=[], returncode=255, stdout=b"", stderr=b"ssh poll timed out")
            use_force = False

            if proc.returncode != 0:
                err_raw = proc.stderr or proc.stdout or b""
                err_text = (
                    err_raw.decode("utf-8", errors="replace") if isinstance(err_raw, bytes) else str(err_raw)
                ).strip()
                if observed_rc is not None:
                    return _finish_with_observed_rc(f"SSH poll failed: {err_text[:120]}")
                consecutive_ssh_failures += 1
                print(
                    f"[ablator-colab] SSH poll failed (#{consecutive_ssh_failures}): {err_text[:200]}",
                    file=sys.stderr,
                )
                # Refresh runtime proxy token via `colab sessions` and distinguish a failed lookup
                # from a verified server response where the session is genuinely gone.
                sessions_lookup_ok = False
                active: list[ColabSessionInfo] = []
                try:
                    active = runner.sessions()
                    sessions_lookup_ok = True
                except Exception as exc:  # noqa: BLE001
                    print(f"[ablator-colab] colab sessions refresh failed: {exc}", file=sys.stderr)
                if sessions_lookup_ok:
                    if any(s.name == session_name for s in active):
                        consecutive_missing_on_server = 0
                    else:
                        consecutive_missing_on_server += 1
                        if consecutive_missing_on_server >= 2:
                            if cu_budget is not None and _enforce_cu_budget(force=True, kill_remote=False):
                                return 124, True
                            raise RuntimeError(
                                f"Colab session {session_name!r} is no longer active on the server "
                                "(reclaimed, timed out, or stopped externally)"
                            )
                # Always enforce --cu-budget even while SSH polling is failing, so up to 12 slow retries
                # cannot burn unbounded CU while the VM stays active.
                if _enforce_cu_budget():
                    return 124, True
                if "429" in err_text or consecutive_ssh_failures >= 3:
                    use_force = True
                if consecutive_ssh_failures >= 12:
                    raise RuntimeError(
                        f"Lost SSH connectivity to Colab session {session_name!r} after "
                        f"{consecutive_ssh_failures} consecutive retries: {err_text}"
                    )
                time.sleep(min(poll_seconds, 10.0))
                continue

            consecutive_ssh_failures = 0
            consecutive_missing_on_server = 0
            out_bytes = proc.stdout if isinstance(proc.stdout, bytes) else str(proc.stdout).encode("utf-8")
            nl = out_bytes.find(b"\n")
            if nl == -1 or not out_bytes.startswith(b"__ABLATOR_META__:"):
                if observed_rc is not None:
                    return _finish_with_observed_rc("malformed trailing poll header")
                consecutive_malformed_headers += 1
                preview = out_bytes[:80].decode("utf-8", errors="replace").strip()
                print(
                    f"[ablator-colab] Malformed poll header (#{consecutive_malformed_headers}/12): {preview!r}",
                    file=sys.stderr,
                )
                if _enforce_cu_budget():
                    return 124, True
                if consecutive_malformed_headers >= 12:
                    raise RuntimeError(
                        f"Received {consecutive_malformed_headers} consecutive malformed poll headers "
                        f"from Colab session {session_name!r}: {preview!r}"
                    )
                time.sleep(poll_seconds)
                continue
            header = out_bytes[:nl].decode("utf-8", errors="replace")
            chunk_bytes = out_bytes[nl + 1 :]
            try:
                parts = header.split(":", 3)
                if len(parts) != 4:
                    raise ValueError("missing header fields")
                _, sz_s, alive_s, rc_s = parts
                remote_size = int(sz_s)
                if alive_s not in ("0", "1"):
                    raise ValueError(f"invalid alive field: {alive_s!r}")
                alive = alive_s == "1"
                rc_text = rc_s.strip()
                parsed_rc = int(rc_text) if rc_text else None
            except ValueError as hdr_exc:
                if observed_rc is not None:
                    return _finish_with_observed_rc(f"malformed trailing poll header: {header[:80]!r}")
                consecutive_malformed_headers += 1
                print(
                    f"[ablator-colab] Malformed poll header (#{consecutive_malformed_headers}/12, {hdr_exc}): "
                    f"{header[:80]!r}",
                    file=sys.stderr,
                )
                if _enforce_cu_budget():
                    return 124, True
                if consecutive_malformed_headers >= 12:
                    raise RuntimeError(
                        f"Received {consecutive_malformed_headers} consecutive malformed poll headers "
                        f"from Colab session {session_name!r}: {header[:80]!r}"
                    ) from hdr_exc
                time.sleep(poll_seconds)
                continue
            consecutive_malformed_headers = 0
            if parsed_rc is not None and observed_rc is None:
                observed_rc = parsed_rc
            if chunk_bytes:
                log_fp.write(chunk_bytes)
                log_fp.flush()
                if stream_to_stdout:
                    sys.stdout.write(chunk_bytes.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
                offset += len(chunk_bytes)
                # If remote has more buffered bytes beyond the 256 KiB slice, drain immediately.
                if remote_size > offset:
                    if observed_rc is not None:
                        # Job already wrote its exit code; drain remaining trailing log bytes up to a
                        # bounded cap before running the final completion CU budget check so the real
                        # exit code (e.g. publish rc=0) is never clobbered mid-drain.
                        if post_rc_drain_cap is None:
                            post_rc_drain_cap = min(remote_size, offset + 16 * 1024 * 1024)
                        if offset < post_rc_drain_cap:
                            continue
                    else:
                        if _enforce_cu_budget():
                            return 124, True
                        continue

            if observed_rc is not None:
                return _finish_with_observed_rc()
            if not alive and remote_size <= offset:
                # Re-check RC file; in detached kernel mode the runner may still be running its
                # Drive backup & flush_and_unmount() before publishing RC_FILE, so keep waiting
                # as long as REMOTE_STATUS_FILE shows active kernel finalization or a fresh heartbeat.
                # Tolerate transient SSH failures & 1h proxy token expiry just like the main poll loop.
                recheck_sleep = min(2.0, max(0.0, poll_seconds))
                effective_finalize_timeout = (
                    float(finalize_timeout_seconds)
                    if finalize_timeout_seconds is not None
                    else max(600.0, DEFAULT_DRIVE_BACKUP_TIMEOUT_SECONDS + DEFAULT_DRIVE_FLUSH_TIMEOUT_SECONDS + 120.0)
                )
                finalize_deadline = time.monotonic() + (
                    max(0.0, effective_finalize_timeout)
                    if finalize_timeout_seconds is not None
                    else max(60.0, effective_finalize_timeout)
                )
                non_finalizing_misses = 0
                finalize_ssh_failures = 0
                finalize_missing_on_server = 0
                finalize_use_force = False
                finalizing_notified = False
                finalizing_exit_code: int | None = None
                finalizing_budget_over = False
                terminal_status_without_rc = 0
                while True:
                    try:
                        recheck = runner.ssh_run(
                            session_name,
                            f"if [ -s {shlex.quote(REMOTE_RC_FILE)} ]; then "
                            f"  printf '__RC__:%s\\n' \"$(cat {shlex.quote(REMOTE_RC_FILE)})\"; "
                            f"elif [ -f {shlex.quote(REMOTE_STATUS_FILE)} ]; then "
                            f"  printf '__ST__:'; tr '\\n' ' ' < {shlex.quote(REMOTE_STATUS_FILE)}; echo; "
                            f"fi",
                            force=finalize_use_force,
                            timeout=30,
                        )
                    except subprocess.TimeoutExpired:
                        recheck = subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="ssh timeout")
                    finalize_use_force = False

                    if recheck.returncode != 0:
                        finalize_ssh_failures += 1
                        err_txt = (recheck.stderr or recheck.stdout or "").strip()
                        print(
                            f"[ablator-colab] Finalization SSH poll failed (#{finalize_ssh_failures}): {err_txt[:200]}",
                            file=sys.stderr,
                        )
                        lookup_ok = False
                        active_fin: list[ColabSessionInfo] = []
                        try:
                            active_fin = runner.sessions()
                            lookup_ok = True
                        except Exception as exc:  # noqa: BLE001
                            print(f"[ablator-colab] colab sessions refresh failed during finalization: {exc}", file=sys.stderr)
                        if lookup_ok:
                            if any(s.name == session_name for s in active_fin):
                                finalize_missing_on_server = 0
                            else:
                                finalize_missing_on_server += 1
                                if finalize_missing_on_server >= 2:
                                    if finalizing_exit_code is not None:
                                        budget_over = finalizing_budget_over or _enforce_cu_budget(
                                            force=True, kill_remote=False
                                        )
                                        return finalizing_exit_code, budget_over
                                    raise RuntimeError(
                                        f"Colab session {session_name!r} is no longer active on the server "
                                        "(finished & self-unassigned, reclaimed, or stopped externally)"
                                    )
                        if finalizing_exit_code is not None:
                            if not finalizing_budget_over and _enforce_cu_budget(kill_remote=False):
                                finalizing_budget_over = True
                        elif _enforce_cu_budget():
                            return 124, True
                        if "429" in err_txt or finalize_ssh_failures >= 3:
                            finalize_use_force = True
                        if finalize_ssh_failures >= 12 or time.monotonic() >= finalize_deadline:
                            if finalizing_exit_code is not None and finalizing_budget_over:
                                return finalizing_exit_code, True
                            raise RuntimeError(
                                f"Lost SSH connectivity to Colab session {session_name!r} during finalization "
                                f"after {finalize_ssh_failures} retries: {err_txt}"
                            )
                        if recheck_sleep > 0:
                            time.sleep(min(poll_seconds, 5.0))
                        continue

                    finalize_ssh_failures = 0
                    finalize_missing_on_server = 0
                    out_txt = (recheck.stdout or "").strip()
                    if out_txt.startswith("__RC__:"):
                        rc_val = out_txt.split(":", 1)[1].strip()
                        if rc_val:
                            budget_over = finalizing_budget_over or _enforce_cu_budget(force=True, kill_remote=False)
                            return int(rc_val), budget_over
                    elif out_txt.startswith("__ST__:"):
                        still_finalizing = False
                        terminal_kernel_done = False
                        try:
                            st_obj = json.loads(out_txt.split(":", 1)[1])
                            if isinstance(st_obj, dict) and st_obj.get("execution_mode") == "kernel":
                                st_state = st_obj.get("state")
                                raw_ec = st_obj.get("exit_code")
                                if isinstance(raw_ec, int) and not isinstance(raw_ec, bool):
                                    finalizing_exit_code = raw_ec
                                if st_state in ("finished", "preserved_for_publish_recovery") and finalizing_exit_code is not None:
                                    terminal_kernel_done = True
                                upd = st_obj.get("updated_at")
                                fresh_hb = False
                                if isinstance(upd, str) and upd:
                                    try:
                                        dt = datetime.fromisoformat(upd.replace("Z", "+00:00"))
                                        if dt.tzinfo is None:
                                            dt = dt.replace(tzinfo=timezone.utc)
                                        age = (datetime.now(timezone.utc) - dt).total_seconds()
                                        fresh_hb = age <= (3.0 * DEFAULT_HEARTBEAT_INTERVAL_SECONDS)
                                    except (ValueError, TypeError):
                                        pass
                                if st_state == "finalizing" or fresh_hb or terminal_kernel_done:
                                    still_finalizing = True
                        except json.JSONDecodeError:
                            pass
                        if terminal_kernel_done and finalizing_exit_code is not None:
                            terminal_status_without_rc += 1
                            if terminal_status_without_rc >= 2:
                                budget_over = finalizing_budget_over or _enforce_cu_budget(
                                    force=True, kill_remote=False
                                )
                                return finalizing_exit_code, budget_over
                        else:
                            terminal_status_without_rc = 0
                        if still_finalizing and time.monotonic() < finalize_deadline:
                            if on_finalizing is not None and not finalizing_notified:
                                finalizing_notified = True
                                try:
                                    on_finalizing()
                                except Exception as fin_cb_exc:  # noqa: BLE001
                                    print(
                                        f"[ablator-colab] Note: on_finalizing callback failed: {fin_cb_exc}",
                                        file=sys.stderr,
                                    )
                            if finalizing_exit_code is not None:
                                # Driver already exited and Drive backup/flush is finalizing within its reserved
                                # window: record budget overage without killing remote or cutting off the flush.
                                if not finalizing_budget_over and _enforce_cu_budget(kill_remote=False):
                                    finalizing_budget_over = True
                            elif _enforce_cu_budget():
                                return 124, True
                            if recheck_sleep > 0:
                                time.sleep(recheck_sleep)
                            continue
                    elif out_txt and not out_txt.startswith("__"):
                        # Backwards-compatible raw numeric RC response (e.g. from unit test stubs).
                        try:
                            parsed_rc = int(out_txt.splitlines()[0].strip())
                        except ValueError:
                            parsed_rc = None
                        if parsed_rc is not None:
                            budget_over = finalizing_budget_over or _enforce_cu_budget(force=True, kill_remote=False)
                            return parsed_rc, budget_over

                    if finalizing_exit_code is not None and (
                        finalizing_budget_over or _enforce_cu_budget(kill_remote=False)
                    ):
                        return finalizing_exit_code, True
                    non_finalizing_misses += 1
                    if non_finalizing_misses >= 5:
                        raise RuntimeError(
                            f"Remote driver process on session {session_name!r} exited without writing an exit code"
                        )
                    if finalizing_exit_code is None and _enforce_cu_budget():
                        return 124, True
                    if recheck_sleep > 0:
                        time.sleep(recheck_sleep)

            if _enforce_cu_budget():
                return 124, True

            time.sleep(poll_seconds)


def _make_runner_from_args(
    *,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
    identity: str | None = None,
    assign_retries: int = DEFAULT_ASSIGN_RETRIES,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
) -> ColabCliRunner:
    for bin_name in (colab_bin, "ssh", "rsync"):
        if shutil.which(bin_name) is None:
            raise RuntimeError(f"Required executable not found on PATH: {bin_name}")
    ssh_key = resolve_ssh_identity(identity)
    return ColabCliRunner(
        colab_bin=colab_bin,
        auth=auth,
        colab_config=colab_config,
        public_api=public_api,
        identity=ssh_key,
        assign_retries=assign_retries,
        request_timeout=request_timeout,
    )


LOCAL_SESSION_INDEX_REL = Path("runs") / ".colab_sessions_index.json"
_SESSION_SEARCH_PRUNE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "node_modules",
        "__pycache__",
        "vendor",
        "runs",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "ablation-research",
    }
)


def _update_session_index(repo_root: Path | None, rec_path: Path, session_name: str) -> None:
    if repo_root is None or not session_name.strip():
        return
    index_path = repo_root / LOCAL_SESSION_INDEX_REL
    tmp_path: Path | None = None
    try:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = index_path.with_name(f".{index_path.name}.lock")
        try:
            import fcntl as _fcntl
        except ImportError:
            _fcntl = None
        with open(lock_path, "a+", encoding="utf-8") as lock_fp:
            if _fcntl is not None:
                _fcntl.flock(lock_fp.fileno(), _fcntl.LOCK_EX)
            try:
                existing: dict[str, str] = {}
                if index_path.is_file():
                    try:
                        loaded = json.loads(index_path.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            existing = {
                                str(k): str(v)
                                for k, v in loaded.items()
                                if isinstance(k, str) and isinstance(v, str)
                            }
                    except (OSError, json.JSONDecodeError):
                        existing = {}
                try:
                    stored_val = str(rec_path.resolve().relative_to(repo_root.resolve()))
                except ValueError:
                    stored_val = str(rec_path.resolve())
                existing.pop(session_name, None)
                existing[session_name] = stored_val
                # Keep the most recent 500 session entries so the index stays tiny.
                if len(existing) > 500:
                    for old_key in list(existing.keys())[:-500]:
                        existing.pop(old_key, None)
                tmp_path = index_path.with_name(
                    f".{index_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
                )
                tmp_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_path, index_path)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                if _fcntl is not None:
                    _fcntl.flock(lock_fp.fileno(), _fcntl.LOCK_UN)
    except OSError:
        pass


def find_session_record(
    repo_root: Path,
    *,
    session_name: str | None = None,
    run_dir: str | None = None,
) -> tuple[Path | None, dict[str, Any] | None]:
    """Locate ``colab_session.json`` by ``--run-dir``, local session index, ``runs/**``, or bounded repo walk."""
    if run_dir:
        candidate = Path(run_dir)
        if not candidate.is_absolute():
            candidate = (repo_root / candidate).resolve()
        rec_path = candidate / "colab_session.json" if candidate.is_dir() or candidate.name != "colab_session.json" else candidate
        if rec_path.is_file():
            try:
                return rec_path, json.loads(rec_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return rec_path, None
        return None, None

    if not session_name:
        return None, None

    # 1. O(1) lookup via local session index (covers custom --run-dir outside runs/).
    index_path = repo_root / LOCAL_SESSION_INDEX_REL
    if index_path.is_file():
        try:
            idx_data = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(idx_data, dict) and isinstance(idx_data.get(session_name), str):
                indexed = Path(idx_data[session_name])
                if not indexed.is_absolute():
                    indexed = (repo_root / indexed).resolve()
                if indexed.is_file():
                    data = json.loads(indexed.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("session_name") == session_name:
                        return indexed, data
        except (OSError, json.JSONDecodeError):
            pass

    # 2. Fast scan of default runs/**/colab_session.json tree.
    runs_root = repo_root / "runs"
    if runs_root.is_dir():
        candidates = sorted(
            runs_root.glob("**/colab_session.json"),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            reverse=True,
        )
        for rec_path in candidates:
            try:
                data = json.loads(rec_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict) and data.get("session_name") == session_name:
                return rec_path, data

    # 3. Fallback bounded walk for custom --run-dir outside runs/ (e.g., pre-index or manually created records).
    extra_candidates: list[Path] = []
    root_resolved = repo_root.resolve()
    root_depth = len(root_resolved.parts)
    for cur_dir, dirnames, filenames in os.walk(root_resolved):
        cur_path = Path(cur_dir)
        depth = len(cur_path.parts) - root_depth
        if depth >= 4:
            dirnames[:] = []
        else:
            dirnames[:] = [d for d in dirnames if d not in _SESSION_SEARCH_PRUNE_DIRS and not d.startswith(".")]
        if "colab_session.json" in filenames:
            extra_candidates.append(cur_path / "colab_session.json")
    extra_candidates.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    for rec_path in extra_candidates:
        try:
            data = json.loads(rec_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("session_name") == session_name:
            return rec_path, data
    return None, None


def _resolve_target_session(
    runner: ColabCliRunner,
    *,
    repo_root: Path,
    session_name: str | None = None,
    run_dir: str | None = None,
    allow_missing_active: bool = False,
) -> tuple[str, Path | None, dict[str, Any] | None, ColabSessionInfo | None]:
    """Resolve target session name, local record path/dict, and active server session info."""
    rec_path, rec = find_session_record(repo_root, session_name=session_name, run_dir=run_dir)
    if run_dir is not None:
        if not isinstance(rec, dict) or not rec.get("session_name"):
            raise RuntimeError(
                f"No valid colab_session.json found for --run-dir {run_dir!r}; "
                "refusing to guess an unrelated active Colab session"
            )
        if session_name is not None and str(rec["session_name"]) != session_name:
            raise ValueError(
                f"--session {session_name!r} does not match session_name {rec['session_name']!r} "
                f"recorded in {rec_path}"
            )
    resolved_name = session_name or (str(rec.get("session_name")) if isinstance(rec, dict) and rec.get("session_name") else None)
    active_sessions = runner.sessions()
    if resolved_name is None:
        if len(active_sessions) == 1:
            cand_name = active_sessions[0].name
            rec_path, rec = find_session_record(repo_root, session_name=cand_name)
            if rec is None and not cand_name.startswith("ablator-"):
                raise RuntimeError(
                    f"Single active Colab session {cand_name!r} does not appear to be an ablator session "
                    "(no local colab_session.json record and name does not start with 'ablator-'); "
                    f"specify --session {cand_name} explicitly to target it."
                )
            resolved_name = cand_name
        elif not active_sessions:
            raise RuntimeError("No active Colab sessions found; specify --session or --run-dir to inspect a saved record.")
        else:
            names = ", ".join(s.name for s in active_sessions)
            raise RuntimeError(f"Multiple active Colab sessions found ({names}); specify --session or --run-dir.")
    matched = next((s for s in active_sessions if s.name == resolved_name), None)
    if matched is None and not allow_missing_active:
        raise RuntimeError(
            f"Colab session {resolved_name!r} is not active on the server "
            "(it may have already finished and self-unassigned, or been stopped)."
        )
    return resolved_name, rec_path, rec, matched


def _probe_remote_job_state(runner: ColabCliRunner, session_name: str, *, log_tail_lines: int = 15) -> dict[str, Any]:
    """Query remote status JSON, driver/runner PID liveness, heartbeat age, exit code, and recent log tail."""
    probe_py = f"""
import json, os, pathlib
from datetime import datetime, timezone
out = {{
    "alive": False,
    "pid": None,
    "runner_alive": None,
    "runner_pid": None,
    "heartbeat_age_seconds": None,
    "exit_code": None,
    "status": None,
    "log_bytes": 0,
    "log_tail": "",
}}
pid_p = pathlib.Path({REMOTE_PID_FILE!r})
if pid_p.is_file():
    try:
        pid = int(pid_p.read_text(encoding="utf-8").strip())
        out["pid"] = pid
        try:
            os.kill(pid, 0)
            out["alive"] = True
        except OSError:
            out["alive"] = False
    except ValueError:
        pass
rc_p = pathlib.Path({REMOTE_RC_FILE!r})
if rc_p.is_file():
    txt = rc_p.read_text(encoding="utf-8").strip()
    if txt:
        try:
            out["exit_code"] = int(txt)
        except ValueError:
            out["exit_code"] = txt
st_p = pathlib.Path({REMOTE_STATUS_FILE!r})
if st_p.is_file():
    try:
        st = json.loads(st_p.read_text(encoding="utf-8"))
        out["status"] = st
        if isinstance(st, dict):
            rpid = st.get("runner_pid")
            if isinstance(rpid, int):
                out["runner_pid"] = rpid
                try:
                    os.kill(rpid, 0)
                    out["runner_alive"] = True
                except OSError:
                    out["runner_alive"] = False
            upd = st.get("updated_at")
            if isinstance(upd, str) and upd:
                try:
                    dt = datetime.fromisoformat(upd.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    out["heartbeat_age_seconds"] = round(max(0.0, (datetime.now(timezone.utc) - dt).total_seconds()), 1)
                except (ValueError, TypeError):
                    pass
    except Exception:
        pass
log_p = pathlib.Path({REMOTE_LOG_FILE!r})
if log_p.is_file():
    st_size = log_p.stat().st_size
    out["log_bytes"] = st_size
    want_lines = {max(1, int(log_tail_lines))}
    max_scan = min(st_size, max(65536, want_lines * 4096, 2 * 1024 * 1024))
    chunk_sz = 65536
    buf = b""
    with log_p.open("rb") as lf:
        pos = st_size
        scanned = 0
        while pos > 0 and scanned < max_scan:
            step = min(chunk_sz, pos, max_scan - scanned)
            pos -= step
            lf.seek(pos)
            buf = lf.read(step) + buf
            scanned += step
            if buf.count(b"\\n") > want_lines:
                break
    lines = buf.decode("utf-8", errors="replace").splitlines()
    out["log_tail"] = "\\n".join(lines[-want_lines:])
print(json.dumps(out, ensure_ascii=False))
""".strip()
    try:
        proc = runner.ssh_run(session_name, "python3 -", stdin_text=probe_py, timeout=45)
    except subprocess.TimeoutExpired:
        return {"ssh_error": "ssh probe timed out after 45s"}
    except Exception as exc:  # noqa: BLE001
        return {"ssh_error": str(exc) or type(exc).__name__}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ssh_error": (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError:
        return {"ssh_error": proc.stdout.strip()[:200]}


def _pull_remote_meta_files(runner: ColabCliRunner, session_name: str, local_run_dir: Path) -> dict[str, Any] | None:
    """Pull remote job log and remote status JSON into ``local_run_dir``; returns parsed status JSON if present."""
    local_run_dir.mkdir(parents=True, exist_ok=True)
    remote_status: dict[str, Any] | None = None
    st_proc = runner.ssh_run(
        session_name,
        f"if [ -f {shlex.quote(REMOTE_STATUS_FILE)} ]; then cat {shlex.quote(REMOTE_STATUS_FILE)}; fi",
        timeout=30,
    )
    if st_proc.returncode == 0 and st_proc.stdout.strip():
        (local_run_dir / "colab_remote_status.json").write_text(st_proc.stdout, encoding="utf-8")
        try:
            parsed = json.loads(st_proc.stdout)
            if isinstance(parsed, dict):
                remote_status = parsed
        except json.JSONDecodeError:
            pass

    log_proc = runner.ssh_run_bytes(
        session_name,
        f"if [ -f {shlex.quote(REMOTE_LOG_FILE)} ]; then cat {shlex.quote(REMOTE_LOG_FILE)}; fi",
        timeout=90,
    )
    if log_proc.returncode == 0 and log_proc.stdout:
        raw = log_proc.stdout if isinstance(log_proc.stdout, bytes) else str(log_proc.stdout).encode("utf-8")
        (local_run_dir / "colab_job.log").write_bytes(raw)
    return remote_status


def _write_session_record(
    path: Path | None,
    record: dict[str, Any] | None,
    *,
    repo_root: Path | None = None,
) -> None:
    if path is None or record is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        return
    sess_val = record.get("session_name")
    if isinstance(sess_val, str) and sess_val.strip():
        _update_session_index(repo_root, path, sess_val.strip())


def colab_status(
    *,
    session_name: str | None = None,
    run_dir: str | None = None,
    log_tail_lines: int = 15,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
    identity: str | None = None,
    repo_root: Path = REPO_ROOT,
    runner: ColabCliRunner | None = None,
) -> int:
    """Show Colab CU usage, active sessions, and (when active) live remote job status."""
    if runner is None:
        runner = _make_runner_from_args(
            colab_bin=colab_bin,
            auth=auth,
            colab_config=colab_config,
            public_api=public_api,
            identity=identity,
        )
    usage = runner.usage()
    print(
        f"[ablator-colab] Usage: balance={usage.balance_cu} CU, "
        f"rate={usage.rate_cu_per_hour}/hr, active={usage.active_assignments}"
    )

    if session_name or run_dir:
        sess, rec_path, rec, active = _resolve_target_session(
            runner,
            repo_root=repo_root,
            session_name=session_name,
            run_dir=run_dir,
            allow_missing_active=True,
        )
        print(f"[ablator-colab] Session: {sess} | server_active={active is not None}")
        if rec_path is not None:
            print(f"[ablator-colab] Local record: {rec_path}")
        if isinstance(rec, dict):
            print(
                f"[ablator-colab] Model: {rec.get('model')} | run_dir={rec.get('run_dir')} | "
                f"detached={rec.get('detached', False)} | self_unassign={rec.get('self_unassign', False)}"
            )
            if rec.get("drive_backup_dir"):
                print(f"[ablator-colab] Drive backup dir: {rec['drive_backup_dir']}/{sess}")
        if active is not None:
            print(
                f"[ablator-colab] Server assignment: {active.endpoint} | "
                f"Hardware={active.hardware} | Shape={active.shape}"
            )
            state = _probe_remote_job_state(runner, sess, log_tail_lines=log_tail_lines)
            if "ssh_error" in state:
                print(f"[ablator-colab] Remote probe error: {state['ssh_error']}", file=sys.stderr)
            else:
                print(
                    f"[ablator-colab] Remote job: alive={state['alive']} pid={state['pid']} "
                    f"runner_alive={state.get('runner_alive')} heartbeat_age={state.get('heartbeat_age_seconds')}s "
                    f"exit_code={state['exit_code']} log_bytes={state['log_bytes']}"
                )
                hb_age = state.get("heartbeat_age_seconds")
                hb_stale = hb_age is not None and hb_age > (3.0 * DEFAULT_HEARTBEAT_INTERVAL_SECONDS)
                if state["alive"] and (state.get("runner_alive") is False or hb_stale):
                    print(
                        "[ablator-colab] WARNING: remote driver is alive but Jupyter kernel runner appears dead/stale "
                        f"(runner_alive={state.get('runner_alive')}, heartbeat_age={hb_age}s; "
                        "timeout/self-unassign watchdog may no longer be running — stop manually when finished).",
                        file=sys.stderr,
                    )
                if state.get("status"):
                    print(f"[ablator-colab] Remote status: {json.dumps(state['status'], ensure_ascii=False)}")
                if state.get("log_tail"):
                    print("--- remote log tail ---")
                    print(state["log_tail"])
        else:
            print(
                "[ablator-colab] Session is not active on the server "
                "(finished & self-unassigned, reclaimed, or stopped)."
            )
        return 0

    sessions = runner.sessions()
    if not sessions:
        print("[ablator-colab] No active Colab sessions on server.")
        return 0
    for s in sessions:
        rec_path, rec = find_session_record(repo_root, session_name=s.name)
        print(
            f"[{s.name}] {s.endpoint} | Hardware={s.hardware} | Shape={s.shape}"
            + (f" | run_dir={rec.get('run_dir')}" if isinstance(rec, dict) and rec.get("run_dir") else "")
        )
        if rec is None and not s.name.startswith("ablator-"):
            print("  (non-ablator session; skipping SSH probe — pass --session to probe explicitly)")
            continue
        state = _probe_remote_job_state(runner, s.name, log_tail_lines=log_tail_lines)
        if "ssh_error" in state:
            print(f"  probe_error: {state['ssh_error']}")
        else:
            print(
                f"  alive={state['alive']} pid={state['pid']} runner_alive={state.get('runner_alive')} "
                f"heartbeat_age={state.get('heartbeat_age_seconds')}s "
                f"exit_code={state['exit_code']} log_bytes={state['log_bytes']}"
            )
            hb_age = state.get("heartbeat_age_seconds")
            hb_stale = hb_age is not None and hb_age > (3.0 * DEFAULT_HEARTBEAT_INTERVAL_SECONDS)
            if state["alive"] and (state.get("runner_alive") is False or hb_stale):
                print(
                    f"  WARNING: remote driver on {s.name!r} is alive but Jupyter kernel runner appears dead/stale "
                    f"(runner_alive={state.get('runner_alive')}, heartbeat_age={hb_age}s; "
                    f"stop manually when finished: ./run_colab.sh stop --session {s.name})",
                    file=sys.stderr,
                )
    return 0


def _read_remote_status_json(runner: ColabCliRunner, session_name: str) -> dict[str, Any] | None:
    """Best-effort read of ``REMOTE_STATUS_FILE`` from the remote Colab VM."""
    try:
        st_proc = runner.ssh_run(
            session_name,
            f"if [ -f {shlex.quote(REMOTE_STATUS_FILE)} ]; then cat {shlex.quote(REMOTE_STATUS_FILE)}; fi",
            timeout=20,
        )
        if st_proc.returncode == 0 and st_proc.stdout.strip():
            st_obj = json.loads(st_proc.stdout)
            if isinstance(st_obj, dict):
                return st_obj
    except Exception:  # noqa: BLE001
        return None
    return None


def _pull_run_dir_with_retries(
    runner: ColabCliRunner,
    remote_run_dir: str,
    local_run_dir: Path,
    session_name: str,
    *,
    pull_artifacts: bool,
    max_attempts: int = 3,
    retry_sleep_seconds: float = 3.0,
    timeout: float | None = None,
    budget_check: Callable[[], bool] | None = None,
    poll_interval: float = 5.0,
) -> tuple[bool, Exception | None]:
    """Pull ``remote_run_dir`` with proxy-token refresh retries for transient SSH/rsync failures."""
    last_exc: Exception | None = None
    attempts = max(1, int(max_attempts))
    deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
    for attempt in range(attempts):
        attempt_timeout = max(0.0, deadline - time.monotonic()) if deadline is not None else None
        try:
            _call_runner_transfer(
                runner.pull_run_dir,
                remote_run_dir,
                local_run_dir,
                session_name,
                pull_artifacts=pull_artifacts,
                timeout=attempt_timeout,
                budget_check=budget_check,
                poll_interval=poll_interval,
            )
            return True, None
        except ColabBudgetExceededError as bud_exc:
            return False, bud_exc
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < attempts:
                if deadline is not None and time.monotonic() >= deadline:
                    return False, ColabBudgetExceededError(
                        f"rsync download aborted: transfer budget window exhausted ({exc})"
                    )
                if budget_check is not None and budget_check():
                    return False, ColabBudgetExceededError(
                        f"rsync download aborted: --cu-budget exceeded during retries ({exc})"
                    )
                print(
                    f"[ablator-colab] Pull attempt {attempt + 1}/{attempts} failed ({exc}); "
                    "refreshing Colab proxy token and retrying...",
                    file=sys.stderr,
                )
                try:
                    runner.sessions()
                except Exception as refresh_exc:  # noqa: BLE001
                    print(
                        f"[ablator-colab] Note: session refresh before pull retry failed: {refresh_exc}",
                        file=sys.stderr,
                    )
                if retry_sleep_seconds > 0:
                    sleep_s = retry_sleep_seconds
                    if deadline is not None:
                        sleep_s = min(sleep_s, max(0.0, deadline - time.monotonic()))
                    if sleep_s > 0:
                        time.sleep(sleep_s)
    return False, last_exc


def _resolve_remote_run_dir(
    runner: ColabCliRunner,
    session_name: str,
    rec: dict[str, Any] | None,
    fallback_rel_dir: str,
    *,
    remote_status: dict[str, Any] | None = None,
) -> str:
    """Resolve the remote run_dir from local record, remote status JSON, or fallback path."""
    if isinstance(rec, dict) and rec.get("run_dir"):
        return f"{REMOTE_REPO_DIR}/{rec['run_dir']}"
    st_obj = remote_status if isinstance(remote_status, dict) else _read_remote_status_json(runner, session_name)
    if isinstance(st_obj, dict) and isinstance(st_obj.get("remote_run_dir"), str) and st_obj["remote_run_dir"].strip():
        return st_obj["remote_run_dir"].strip()
    return f"{REMOTE_REPO_DIR}/{fallback_rel_dir}"


def _run_remote_marker_cmd(
    runner: ColabCliRunner,
    session_name: str,
    cmd: str,
    *,
    label: str,
) -> tuple[bool, str]:
    """Execute a short remote marker SSH command, checking returncode and retrying once after session refresh."""
    last_detail = ""
    for attempt in range(2):
        try:
            proc = runner.ssh_run(
                session_name,
                cmd,
                force=(attempt > 0),
                timeout=20,
            )
            if proc.returncode == 0:
                return True, ""
            last_detail = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
        except Exception as exc:  # noqa: BLE001
            last_detail = str(exc)
        if attempt == 0:
            try:
                runner.sessions()
            except Exception as refresh_exc:  # noqa: BLE001
                print(
                    f"[ablator-colab] Note: session refresh before {label} retry failed: {refresh_exc}",
                    file=sys.stderr,
                )
    return False, last_detail


def _touch_pull_in_progress_marker(
    runner: ColabCliRunner,
    session_name: str,
    *,
    marker_path: str | None = None,
) -> str | None:
    """Create or refresh a per-pull marker inside ``REMOTE_PULL_IN_PROGRESS_DIR``, retrying once on failure.

    Each concurrent ``pull`` / ``attach`` client owns a unique marker file so finishing one transfer
    never removes self-unassign protection for another active transfer. Pass an existing ``marker_path``
    to refresh its mtime before a follow-up transfer pass. Returns the marker path on success or ``None``
    on failure.
    """
    target_path = marker_path or f"{REMOTE_PULL_IN_PROGRESS_DIR}/{secrets.token_hex(8)}"
    cmd = f"mkdir -p {shlex.quote(REMOTE_PULL_IN_PROGRESS_DIR)} && touch {shlex.quote(target_path)}"
    ok, last_detail = _run_remote_marker_cmd(runner, session_name, cmd, label="pull marker")
    if ok:
        return target_path
    print(
        f"[ablator-colab] WARNING: failed to create/refresh pull marker {target_path} ({last_detail[:200]}); "
        "remote self-unassign grace window may not be extended during pull.",
        file=sys.stderr,
    )
    return None


def _refresh_pull_in_progress_marker(
    runner: ColabCliRunner,
    session_name: str,
    marker_path: str | None,
) -> bool:
    """Atomically refresh an existing per-pull marker mtime without ever recreating a cleared marker."""
    if not marker_path:
        return False
    q_target = shlex.quote(marker_path)
    cmd = f"touch -c {q_target}"
    ok, last_detail = _run_remote_marker_cmd(runner, session_name, cmd, label="pull marker refresh")
    if not ok:
        print(
            f"[ablator-colab] Note: failed to refresh pull marker {marker_path} ({last_detail[:200]}).",
            file=sys.stderr,
        )
    return ok


def _compute_pull_marker_refresh_interval(
    rec: dict[str, Any] | None,
    remote_status: dict[str, Any] | None,
) -> float:
    """Choose a marker refresh cadence well below the remote marker TTL."""
    candidates: list[float] = []
    for src in (rec, remote_status):
        if isinstance(src, dict) and src.get("pull_in_progress_max_seconds") is not None:
            try:
                parsed = float(src["pull_in_progress_max_seconds"])
                if math.isfinite(parsed) and parsed > 0:
                    candidates.append(parsed)
            except (TypeError, ValueError):
                pass
    ttl = min(candidates) if candidates else float(DEFAULT_PULL_IN_PROGRESS_MAX_SECONDS)
    return min(float(DEFAULT_PULL_MARKER_REFRESH_SECONDS), max(15.0, ttl / 3.0))


class _PullMarkerHeartbeat:
    """Keep an active per-pull marker fresh during long transfers so marker TTL never expires mid-transfer."""

    def __init__(
        self,
        runner: ColabCliRunner,
        session_name: str,
        get_marker_path: Callable[[], str | None],
        *,
        interval_seconds: float,
    ) -> None:
        self._runner = runner
        self._session_name = session_name
        self._get_marker_path = get_marker_path
        self._interval = max(0.02, float(interval_seconds))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            path = self._get_marker_path()
            if not path:
                continue
            try:
                _refresh_pull_in_progress_marker(self._runner, self._session_name, path)
            except Exception as exc:  # noqa: BLE001
                print(f"[ablator-colab] Note: pull marker heartbeat refresh error: {exc}", file=sys.stderr)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


def _clear_pull_in_progress_marker(
    runner: ColabCliRunner,
    session_name: str,
    marker_path: str | None,
) -> bool:
    """Remove only this client's per-pull marker file, retrying once on failure."""
    if not marker_path:
        return True
    ok, last_detail = _run_remote_marker_cmd(
        runner,
        session_name,
        f"rm -f {shlex.quote(marker_path)}",
        label="pull marker cleanup",
    )
    if not ok:
        print(
            f"[ablator-colab] WARNING: failed to clear pull marker {marker_path} ({last_detail[:200]}); "
            f"stop the VM manually if it does not self-unassign: ./run_colab.sh stop --session {session_name}",
            file=sys.stderr,
        )
    return ok


def _touch_pull_done_marker(runner: ColabCliRunner, session_name: str) -> bool:
    """Create ``REMOTE_PULL_DONE_FILE`` on the VM, checking returncode and retrying once on failure."""
    ok, last_detail = _run_remote_marker_cmd(
        runner,
        session_name,
        f"touch {shlex.quote(REMOTE_PULL_DONE_FILE)}",
        label="pull_done marker",
    )
    if not ok:
        print(
            f"[ablator-colab] WARNING: failed to create {REMOTE_PULL_DONE_FILE} ({last_detail[:200]}); "
            f"remote VM may remain held until deadline — stop manually with: "
            f"./run_colab.sh stop --session {session_name}",
            file=sys.stderr,
        )
    return ok


def _is_remote_job_finished(
    runner: ColabCliRunner,
    session_name: str,
    status_obj: dict[str, Any] | None,
) -> bool:
    """Check whether the remote job has completed finalization (status finished/preserved or non-empty RC)."""
    if isinstance(status_obj, dict):
        st_state = status_obj.get("state")
        if st_state == "finalizing":
            return False
        if st_state in ("finished", "preserved_for_publish_recovery"):
            return True
        if st_state is None and status_obj.get("preserved_for_publish_recovery"):
            return True
    try:
        rc_chk = runner.ssh_run(
            session_name,
            f"if [ -s {shlex.quote(REMOTE_RC_FILE)} ]; then echo __ABLATOR_RC_READY__; fi",
            timeout=15,
        )
        return rc_chk.returncode == 0 and "__ABLATOR_RC_READY__" in (rc_chk.stdout or "")
    except Exception:  # noqa: BLE001
        return False


def colab_pull(
    *,
    session_name: str | None = None,
    run_dir: str | None = None,
    pull_artifacts: bool | None = None,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
    identity: str | None = None,
    repo_root: Path = REPO_ROOT,
    runner: ColabCliRunner | None = None,
) -> int:
    """Pull artifacts, remote job log, and status JSON from an active Colab session.

    When ``pull_artifacts`` is omitted, inherits ``pull_artifacts`` from ``colab_session.json`` and
    automatically enables artifact pull when the remote session preserved exported weights after a
    publish failure (``preserved_for_publish_recovery``) or completed an unpublished run with
    exported artifacts remaining on the VM. Falls back to the remote status JSON's ``self_unassign``
    field when no local session record is present so post-completion recovery pulls release the
    kernel hold. Installs ``SIGTERM``/``SIGHUP`` handlers so this client's per-pull marker under
    ``REMOTE_PULL_IN_PROGRESS_DIR`` is always cleaned up.
    """
    if runner is None:
        runner = _make_runner_from_args(
            colab_bin=colab_bin,
            auth=auth,
            colab_config=colab_config,
            public_api=public_api,
            identity=identity,
        )
    sess, _rec_path, rec, _active = _resolve_target_session(
        runner, repo_root=repo_root, session_name=session_name, run_dir=run_dir
    )
    run_rel_dir = (
        run_dir.strip()
        if run_dir
        else (str(rec["run_dir"]) if isinstance(rec, dict) and rec.get("run_dir") else f"runs/_colab_attached/{sess}")
    )
    local_run_dir = Path(run_rel_dir)
    if not local_run_dir.is_absolute():
        local_run_dir = (repo_root / local_run_dir).resolve()
    local_run_dir.mkdir(parents=True, exist_ok=True)

    def _is_self_unassign_disabled(st_obj: dict[str, Any] | None) -> bool:
        if isinstance(rec, dict) and "self_unassign" in rec:
            return rec.get("self_unassign") is False
        if isinstance(st_obj, dict) and "self_unassign" in st_obj:
            return st_obj.get("self_unassign") is False
        return False

    received_signal: int | None = None
    in_cleanup = False

    def _handle_pull_signal(signum: int, _frame: Any) -> None:
        nonlocal received_signal
        if received_signal is None:
            received_signal = signum
        if in_cleanup:
            return
        raise KeyboardInterrupt(f"received signal {signum}")

    in_main = True
    prev_signals: dict[int, Any] = {}
    pull_sigs = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        pull_sigs.append(signal.SIGHUP)
    pull_marker_path: str | None = None
    pull_heartbeat: _PullMarkerHeartbeat | None = None
    try:
        try:
            for sig in pull_sigs:
                prev_signals[sig] = signal.signal(sig, _handle_pull_signal)
        except ValueError:
            in_main = False

        # Create per-pull marker FIRST so a concurrent job completion cannot self-unassign before we read status.
        pull_marker_path = _touch_pull_in_progress_marker(runner, sess)
        remote_status = _read_remote_status_json(runner, sess)
        remote_run_dir = _resolve_remote_run_dir(runner, sess, rec, run_rel_dir, remote_status=remote_status)
        preserved_publish_fail = bool(
            isinstance(remote_status, dict) and remote_status.get("preserved_for_publish_recovery")
        )
        remote_artifacts_checked = False
        remote_artifacts_state: bool | None = None

        def _probe_pull_artifacts() -> bool | None:
            nonlocal remote_artifacts_checked, remote_artifacts_state
            if not remote_artifacts_checked:
                remote_artifacts_checked = True
                remote_artifacts_state = _probe_remote_exported_artifacts(runner, sess, remote_run_dir)
            return remote_artifacts_state

        def _needs_unpublished_weight_recovery(st_obj: dict[str, Any] | None, *, finished: bool) -> bool:
            if isinstance(st_obj, dict) and st_obj.get("preserved_for_publish_recovery"):
                return True
            if not finished:
                return False
            discard = (
                bool(rec.get("discard_artifacts"))
                if isinstance(rec, dict) and "discard_artifacts" in rec
                else bool(isinstance(st_obj, dict) and st_obj.get("discard_artifacts"))
            )
            if discard:
                return False
            will_pub: bool | None
            if isinstance(rec, dict) and "will_publish" in rec:
                will_pub = bool(rec.get("will_publish"))
            elif isinstance(st_obj, dict) and "will_publish" in st_obj:
                will_pub = bool(st_obj.get("will_publish"))
            else:
                will_pub = None
            if will_pub is True and isinstance(st_obj, dict):
                ec = st_obj.get("exit_code")
                if isinstance(ec, int) and not isinstance(ec, bool) and ec == 0:
                    return False
            # Fail closed for non-publish runs, failed/unknown-rc publish runs, or statuses without will_publish.
            return _probe_pull_artifacts() is not False

        finished_before_pull = _is_remote_job_finished(runner, sess, remote_status)
        unpublished_recovery_before = _needs_unpublished_weight_recovery(
            remote_status, finished=finished_before_pull
        )
        if pull_artifacts is not None:
            effective_pull_artifacts = bool(pull_artifacts)
        elif preserved_publish_fail:
            effective_pull_artifacts = True
            print(
                "[ablator-colab] Note: remote session preserved exported weights after publish failure; "
                "pulling artifacts/ automatically (pass --no-pull-artifacts to exclude).",
                file=sys.stderr,
            )
        elif isinstance(rec, dict) and rec.get("pull_artifacts"):
            effective_pull_artifacts = True
        elif unpublished_recovery_before:
            effective_pull_artifacts = True
            print(
                "[ablator-colab] Note: completed remote session has unpublished exported weights; "
                "pulling artifacts/ automatically (pass --no-pull-artifacts to exclude).",
                file=sys.stderr,
            )
        else:
            effective_pull_artifacts = False

        print(
            f"[ablator-colab] Pulling remote files from {sess}:{remote_run_dir} -> {local_run_dir} "
            f"(pull_artifacts={effective_pull_artifacts})..."
        )

        # Keep our per-pull marker fresh throughout long weight pulls so remote marker TTL never expires mid-transfer.
        pull_heartbeat = _PullMarkerHeartbeat(
            runner,
            sess,
            lambda: pull_marker_path,
            interval_seconds=_compute_pull_marker_refresh_interval(rec, remote_status),
        )
        pull_heartbeat.start()

        pull_ok, pull_exc = _pull_run_dir_with_retries(
            runner,
            remote_run_dir,
            local_run_dir,
            sess,
            pull_artifacts=effective_pull_artifacts,
            max_attempts=3,
            retry_sleep_seconds=2.0,
        )
        if not pull_ok and pull_exc is not None:
            raise pull_exc
        pulled_meta = _pull_remote_meta_files(runner, sess, local_run_dir)
        latest_status = pulled_meta if isinstance(pulled_meta, dict) else remote_status
        if isinstance(latest_status, dict) and latest_status.get("preserved_for_publish_recovery"):
            preserved_publish_fail = True
        finished_after_pull = _is_remote_job_finished(runner, sess, latest_status)

        final_pull_complete = finished_before_pull
        if not finished_before_pull and finished_after_pull:
            # Job finished DURING our in-flight transfer: repeat an incremental rsync pass now that the
            # job has stopped writing so final exported weights/reports are completely copied before we
            # ever acknowledge REMOTE_PULL_DONE_FILE.
            unpublished_recovery_after = _needs_unpublished_weight_recovery(
                latest_status, finished=finished_after_pull
            )
            if (preserved_publish_fail or unpublished_recovery_after) and pull_artifacts is None and not effective_pull_artifacts:
                effective_pull_artifacts = True
                print(
                    "[ablator-colab] Note: remote job finished during pull with unpublished exported weights; "
                    "upgrading follow-up pull to include artifacts/.",
                    file=sys.stderr,
                )
            print(
                "[ablator-colab] Remote job finished while pull was in progress; running final incremental sync...",
                file=sys.stderr,
            )
            # Refresh our per-pull marker mtime before starting the follow-up pass.
            refreshed = _touch_pull_in_progress_marker(runner, sess, marker_path=pull_marker_path)
            if refreshed is not None:
                pull_marker_path = refreshed
            pull2_ok, pull2_exc = _pull_run_dir_with_retries(
                runner,
                remote_run_dir,
                local_run_dir,
                sess,
                pull_artifacts=effective_pull_artifacts,
                max_attempts=3,
                retry_sleep_seconds=2.0,
            )
            if not pull2_ok and pull2_exc is not None:
                raise pull2_exc
            pulled_meta2 = _pull_remote_meta_files(runner, sess, local_run_dir)
            if isinstance(pulled_meta2, dict):
                latest_status = pulled_meta2
                if latest_status.get("preserved_for_publish_recovery"):
                    preserved_publish_fail = True
            final_pull_complete = True

        if pull_heartbeat is not None:
            pull_heartbeat.stop()
            pull_heartbeat = None

        self_unassign_disabled = _is_self_unassign_disabled(latest_status)
        unpublished_recovery = preserved_publish_fail or _needs_unpublished_weight_recovery(
            latest_status, finished=final_pull_complete
        )
        if (
            (effective_pull_artifacts or not unpublished_recovery)
            and final_pull_complete
            and (preserved_publish_fail or self_unassign_disabled)
        ):
            # Release a budget-bounded or recovery-holding kernel runner ONLY after a complete post-completion
            # transfer succeeded (either exported weights were pulled or no unpublished weights remain).
            _touch_pull_done_marker(runner, sess)
            if effective_pull_artifacts:
                print(
                    f"[ablator-colab] Pull complete (recovered exported weights): {local_run_dir}. "
                    f"If the VM is not self-unassigning, stop it with: ./run_colab.sh stop --session {sess}"
                )
            else:
                print(
                    f"[ablator-colab] Pull complete (no unpublished exported weights to recover): {local_run_dir}. "
                    f"If the VM is not self-unassigning, stop it with: ./run_colab.sh stop --session {sess}"
                )
        else:
            if unpublished_recovery and not effective_pull_artifacts:
                if preserved_publish_fail or self_unassign_disabled:
                    print(
                        f"[ablator-colab] WARNING: pull excluded exported weights from session {sess!r} while "
                        "unpublished weights remain on the VM; NOT acknowledging pull_done and keeping VM alive. "
                        f"Recover weights with: ./run_colab.sh pull --pull-artifacts --session {sess} "
                        f"before stopping with: ./run_colab.sh stop --session {sess}",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"[ablator-colab] WARNING: pull excluded exported weights from session {sess!r} while "
                        "unpublished weights remain on the VM; NOT acknowledging pull_done, but remote runner has "
                        "self_unassign=True and may self-unassign after its grace window, destroying unpulled weights. "
                        f"Recover weights immediately with: ./run_colab.sh pull --pull-artifacts --session {sess}",
                        file=sys.stderr,
                    )
            if not final_pull_complete and self_unassign_disabled:
                print(
                    f"[ablator-colab] Pull complete (in-flight snapshot; remote job is still running, so "
                    f"post-completion recovery hold remains active): {local_run_dir}"
                )
            else:
                print(f"[ablator-colab] Pull complete: {local_run_dir}")
            if self_unassign_disabled:
                print(f"[ablator-colab] Reminder: stop VM when done: ./run_colab.sh stop --session {sess}")
        return 0
    except KeyboardInterrupt:
        print(
            f"\n[ablator-colab] Pull interrupted on {sess!r}; clearing pull_in_progress marker.",
            file=sys.stderr,
        )
        return 128 + received_signal if received_signal is not None else 130
    finally:
        in_cleanup = True
        prev_sigint = None
        if in_main:
            prev_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
            for sig in pull_sigs:
                signal.signal(sig, signal.SIG_IGN)
        try:
            if pull_heartbeat is not None:
                pull_heartbeat.stop()
                pull_heartbeat = None
            _clear_pull_in_progress_marker(runner, sess, pull_marker_path)
        finally:
            if in_main:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                for sig, prev in prev_signals.items():
                    signal.signal(sig, prev)


def colab_stop(
    *,
    session_name: str | None = None,
    run_dir: str | None = None,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
    identity: str | None = None,
    repo_root: Path = REPO_ROOT,
    runner: ColabCliRunner | None = None,
) -> int:
    """Stop a running Colab session, scrub remote env file best-effort, and confirm CU usage."""
    if runner is None:
        runner = _make_runner_from_args(
            colab_bin=colab_bin,
            auth=auth,
            colab_config=colab_config,
            public_api=public_api,
            identity=identity,
        )
    sess, rec_path, rec, active = _resolve_target_session(
        runner,
        repo_root=repo_root,
        session_name=session_name,
        run_dir=run_dir,
        allow_missing_active=True,
    )
    if active is None:
        print(f"[ablator-colab] Session {sess!r} is already inactive on server.")
        usage = runner.usage()
        print(
            f"[ablator-colab] Usage: balance={usage.balance_cu} CU, "
            f"rate={usage.rate_cu_per_hour}/hr, active={usage.active_assignments}"
        )
        if isinstance(rec, dict):
            rec["session_stopped"] = True
            rec.setdefault("finished_at", datetime.now(timezone.utc).isoformat())
            rec["usage_after"] = asdict(usage)
            usage_before = rec.get("usage_before")
            if isinstance(usage_before, dict) and usage_before.get("balance_cu") is not None and usage.balance_cu is not None:
                rec["cu_spent"] = round(max(0.0, float(usage_before["balance_cu"]) - usage.balance_cu), 4)
            _write_session_record(rec_path, rec, repo_root=repo_root)
        return 0

    try:
        stop_cleanup_py = (
            "import os\n"
            f"try:\n    os.remove({REMOTE_ENV_FILE!r})\nexcept OSError:\n    pass\n"
            + _build_remote_validated_term_script()
        )
        runner.ssh_run(
            sess,
            "python3 -",
            stdin_text=stop_cleanup_py,
            timeout=20,
        )
    except Exception as exc:  # noqa: BLE001 - stopping the VM is authoritative even if SSH fails
        print(f"[ablator-colab] Note: best-effort SSH cleanup before stop skipped: {exc}", file=sys.stderr)

    print(f"[ablator-colab] Stopping Colab session {sess!r}...")
    stopped = runner.stop_session(sess)
    usage = runner.usage()
    print(
        f"[ablator-colab] Stopped={stopped} | Usage: balance={usage.balance_cu} CU, "
        f"rate={usage.rate_cu_per_hour}/hr, active={usage.active_assignments}"
    )
    if isinstance(rec, dict):
        rec["session_stopped"] = stopped
        rec["stopped_manually_at"] = datetime.now(timezone.utc).isoformat()
        rec["usage_after"] = asdict(usage)
        usage_before = rec.get("usage_before")
        if isinstance(usage_before, dict) and usage_before.get("balance_cu") is not None and usage.balance_cu is not None:
            rec["cu_spent"] = round(max(0.0, float(usage_before["balance_cu"]) - usage.balance_cu), 4)
        _write_session_record(rec_path, rec, repo_root=repo_root)
    return 0 if stopped else 1


def colab_attach(
    *,
    session_name: str | None = None,
    run_dir: str | None = None,
    pull_artifacts: bool | None = None,
    stop_on_exit: bool = False,
    poll_seconds: float = DEFAULT_REMOTE_POLL_SECONDS,
    cu_budget: float | None = None,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
    identity: str | None = None,
    repo_root: Path = REPO_ROOT,
    runner: ColabCliRunner | None = None,
) -> int:
    """Reattach to a running detached Colab session, stream logs, and pull artifacts on completion.

    Interrupting ``attach`` (Ctrl-C / ``SIGTERM`` / ``SIGHUP``) detaches cleanly WITHOUT stopping the
    remote Colab VM. When ``pull_artifacts`` is omitted, inherits ``pull_artifacts`` from ``colab_session.json``.
    """
    if cu_budget is not None and (not math.isfinite(cu_budget) or cu_budget <= 0):
        raise ValueError(f"--cu-budget must be a finite positive number, got {cu_budget!r}")
    if not math.isfinite(poll_seconds) or poll_seconds < 0:
        raise ValueError(f"--poll-seconds must be a finite non-negative number, got {poll_seconds!r}")
    if runner is None:
        runner = _make_runner_from_args(
            colab_bin=colab_bin,
            auth=auth,
            colab_config=colab_config,
            public_api=public_api,
            identity=identity,
        )
    sess, rec_path, rec, active = _resolve_target_session(
        runner,
        repo_root=repo_root,
        session_name=session_name,
        run_dir=run_dir,
        allow_missing_active=True,
    )
    if active is None:
        print(
            f"[ablator-colab] Session {sess!r} is no longer active on the server "
            "(it may have already finished and self-unassigned)."
        )
        if isinstance(rec, dict) and rec.get("drive_backup_dir"):
            print(f"[ablator-colab] Check Drive backup: {rec['drive_backup_dir']}/{sess}")
        recorded_rc: int | None = None
        if isinstance(rec, dict) and rec.get("remote_exit_code") is not None:
            recorded_rc = int(rec["remote_exit_code"])
        elif rec_path is not None:
            local_st_path = rec_path.parent / "colab_remote_status.json"
            if local_st_path.is_file():
                try:
                    local_st = json.loads(local_st_path.read_text(encoding="utf-8"))
                    if isinstance(local_st, dict) and local_st.get("exit_code") is not None:
                        recorded_rc = int(local_st["exit_code"])
                except (OSError, ValueError, TypeError):
                    pass
        if recorded_rc is None:
            print(
                "[ablator-colab] Note: no local exit code recorded yet (detached run finished before attach); "
                "check Hugging Face Hub or Drive backup for the final status.",
                file=sys.stderr,
            )
            return 1
        return recorded_rc

    effective_pull_artifacts = (
        bool(rec.get("pull_artifacts", False))
        if pull_artifacts is None and isinstance(rec, dict)
        else bool(pull_artifacts)
    )

    run_rel_dir = (
        run_dir.strip()
        if run_dir
        else (str(rec["run_dir"]) if isinstance(rec, dict) and rec.get("run_dir") else f"runs/_colab_attached/{sess}")
    )
    local_run_dir = Path(run_rel_dir)
    if not local_run_dir.is_absolute():
        local_run_dir = (repo_root / local_run_dir).resolve()
    local_run_dir.mkdir(parents=True, exist_ok=True)
    local_log_path = local_run_dir / "colab_job.log"
    initial_offset = local_log_path.stat().st_size if local_log_path.is_file() else 0

    start_balance: float | None = None
    effective_cu_budget = cu_budget
    attach_rate_cu_per_hour: float | None = None
    attach_started_mono: float | None = None
    if isinstance(rec, dict):
        ub = rec.get("usage_before")
        ua = rec.get("usage_allocated")
        if isinstance(ub, dict) and ub.get("balance_cu") is not None:
            start_balance = float(ub["balance_cu"])
        if isinstance(ua, dict) and ua.get("rate_cu_per_hour") is not None:
            attach_rate_cu_per_hour = float(ua["rate_cu_per_hour"])
        elif isinstance(ub, dict) and ub.get("rate_cu_per_hour") is not None:
            attach_rate_cu_per_hour = float(ub["rate_cu_per_hour"])
        if effective_cu_budget is None and rec.get("cu_budget") is not None:
            try:
                rec_bud = float(rec["cu_budget"])
                if math.isfinite(rec_bud) and rec_bud > 0:
                    effective_cu_budget = rec_bud
            except (TypeError, ValueError):
                pass
        started_iso = rec.get("started_at")
        if isinstance(started_iso, str) and started_iso.strip():
            try:
                started_dt = datetime.fromisoformat(started_iso.replace("Z", "+00:00"))
                if started_dt.tzinfo is None:
                    started_dt = started_dt.replace(tzinfo=timezone.utc)
                elapsed_s = max(0.0, (datetime.now(timezone.utc) - started_dt).total_seconds())
                attach_started_mono = time.monotonic() - elapsed_s
            except ValueError:
                pass
    if effective_cu_budget is not None and attach_started_mono is None:
        init_st = _read_remote_status_json(runner, sess)
        if isinstance(init_st, dict) and isinstance(init_st.get("started_at"), str):
            try:
                started_dt = datetime.fromisoformat(init_st["started_at"].replace("Z", "+00:00"))
                if started_dt.tzinfo is None:
                    started_dt = started_dt.replace(tzinfo=timezone.utc)
                elapsed_s = max(0.0, (datetime.now(timezone.utc) - started_dt).total_seconds())
                attach_started_mono = time.monotonic() - elapsed_s
            except ValueError:
                pass
    if effective_cu_budget is not None and attach_rate_cu_per_hour is None:
        try:
            u_now = runner.usage()
            if u_now.rate_cu_per_hour is not None and u_now.rate_cu_per_hour > 0:
                attach_rate_cu_per_hour = float(u_now.rate_cu_per_hour)
        except Exception as exc:  # noqa: BLE001
            print(f"[ablator-colab] Note: initial CU rate lookup for attach failed: {exc}", file=sys.stderr)

    received_signal: int | None = None
    in_cleanup = False

    def _handle_detach_signal(signum: int, _frame: Any) -> None:
        nonlocal received_signal
        if received_signal is None:
            received_signal = signum
        if in_cleanup:
            return
        raise KeyboardInterrupt(f"received signal {signum}")

    in_main = True
    prev_signals: dict[int, Any] = {}
    detach_sigs = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        detach_sigs.append(signal.SIGHUP)

    # Ensure attach poll interval stays well inside the remote self-unassign grace window so
    # attach can create a per-pull marker under REMOTE_PULL_IN_PROGRESS_DIR before the VM unassigns itself.
    effective_poll_seconds = poll_seconds
    rec_self_unassign = rec.get("self_unassign") if isinstance(rec, dict) else None
    raw_grace = rec.get("self_unassign_grace_seconds") if isinstance(rec, dict) else None
    rec_grace = DEFAULT_SELF_UNASSIGN_GRACE_SECONDS if raw_grace is None else int(raw_grace)
    rec_drive_copy = (
        float(rec["drive_backup_timeout_seconds"])
        if isinstance(rec, dict) and rec.get("drive_backup_timeout_seconds") is not None
        else float(DEFAULT_DRIVE_BACKUP_TIMEOUT_SECONDS)
    )
    rec_drive_flush = (
        float(rec["drive_flush_timeout_seconds"])
        if isinstance(rec, dict) and rec.get("drive_flush_timeout_seconds") is not None
        else float(DEFAULT_DRIVE_FLUSH_TIMEOUT_SECONDS)
    )
    attach_finalize_timeout = max(600.0, rec_drive_copy + rec_drive_flush + 120.0)
    if rec_self_unassign is not False and rec_grace > 0:
        max_safe_poll = max(5.0, rec_grace / 3.0)
        if effective_poll_seconds > max_safe_poll:
            print(
                f"[ablator-colab] Clamping attach poll interval from {effective_poll_seconds:g}s to "
                f"{max_safe_poll:g}s so pull starts before the {rec_grace}s self-unassign grace expires.",
                file=sys.stderr,
            )
            effective_poll_seconds = max_safe_poll

    print(
        f"[ablator-colab] Attached to {sess} (offset={initial_offset}B, log={local_log_path}, "
        f"pull_artifacts={effective_pull_artifacts}). "
        "Press Ctrl-C to detach again without stopping the remote job."
    )
    pull_marker_path: str | None = None
    attach_pull_heartbeat: _PullMarkerHeartbeat | None = None
    job_finished = False
    job_rc = 1

    def _touch_pull_in_progress(*, refresh: bool = False) -> None:
        nonlocal pull_marker_path
        if pull_marker_path is not None and not refresh:
            return
        updated = _touch_pull_in_progress_marker(runner, sess, marker_path=pull_marker_path)
        if updated is not None:
            pull_marker_path = updated

    def _status_indicates_budget_cutoff(st_obj: dict[str, Any] | None) -> bool:
        if not isinstance(st_obj, dict):
            return False
        st_reason = st_obj.get("reason")
        if st_reason == "budget_exceeded_external":
            return True
        if st_reason == "max_wall_seconds_exceeded":
            if "max_wall_bound_by_budget" in st_obj:
                return bool(st_obj.get("max_wall_bound_by_budget"))
            return bool(st_obj.get("cu_budget_enforced"))
        return False

    try:
        try:
            for sig in detach_sigs:
                prev_signals[sig] = signal.signal(sig, _handle_detach_signal)
        except ValueError:
            in_main = False

        try:
            job_rc, budget_exceeded = monitor_remote_job(
                runner,
                sess,
                local_log_path=local_log_path,
                poll_seconds=effective_poll_seconds,
                start_balance_cu=start_balance,
                cu_budget=effective_cu_budget,
                rate_cu_per_hour=attach_rate_cu_per_hour,
                started_mono=attach_started_mono,
                initial_offset=initial_offset,
                on_finalizing=_touch_pull_in_progress,
                finalize_timeout_seconds=attach_finalize_timeout,
            )
        except RuntimeError as mon_exc:
            if "no longer active on the server" not in str(mon_exc):
                raise
            # The detached VM self-unassigned (e.g. immediate budget/max-wall cutoff with 0s grace)
            # or was reclaimed between poll intervals. Record usage & infer budget-wall cutoff cleanly
            # anchored to `detached_at` (when the remote kernel runner started counting max_wall_seconds),
            # not pre-allocation `started_at`.
            budget_wall_reached = False
            if isinstance(rec, dict) and rec.get("max_wall_bound_by_budget") and rec.get("max_wall_seconds"):
                try:
                    max_w = float(rec["max_wall_seconds"])
                    wall_ref_ts = rec.get("detached_at") or rec.get("started_at")
                    elapsed_w: float | None = None
                    if isinstance(wall_ref_ts, str) and wall_ref_ts:
                        dt_ref = datetime.fromisoformat(wall_ref_ts.replace("Z", "+00:00"))
                        if dt_ref.tzinfo is None:
                            dt_ref = dt_ref.replace(tzinfo=timezone.utc)
                        elapsed_w = max(0.0, (datetime.now(timezone.utc) - dt_ref).total_seconds())
                    elif attach_started_mono is not None:
                        elapsed_w = max(0.0, time.monotonic() - attach_started_mono)
                    if elapsed_w is not None and elapsed_w >= max(0.0, max_w - 60.0):
                        budget_wall_reached = True
                except (TypeError, ValueError):
                    pass
            usage_after: ColabUsage | None = None
            spent_val: float | None = None
            try:
                usage_after = runner.usage()
                if start_balance is not None and usage_after.balance_cu is not None:
                    spent_val = round(max(0.0, start_balance - usage_after.balance_cu), 4)
            except Exception as exc:  # noqa: BLE001
                if isinstance(rec, dict):
                    rec["usage_after_error"] = str(exc)
            if effective_cu_budget is not None and spent_val is not None and spent_val >= effective_cu_budget:
                budget_wall_reached = True
            return_rc = 124 if budget_wall_reached else 1
            print(
                f"[ablator-colab] {mon_exc}"
                + (
                    " (elapsed time/CU spend matches budgeted cutoff; recording exit code 124)."
                    if budget_wall_reached
                    else " (exit code unknown — session may have finished cleanly and self-unassigned, "
                    "or been reclaimed; check Hugging Face Hub or Drive backup for final status)."
                ),
                file=sys.stderr,
            )
            if isinstance(rec, dict):
                rec["session_lost_on_server"] = True
                if budget_wall_reached:
                    rec["remote_exit_code"] = 124
                    rec["cu_budget_exceeded"] = True
                    rec.pop("exit_code_unknown", None)
                    rec.pop("error", None)
                else:
                    # Do NOT stamp remote_exit_code=1 when a job may have finished cleanly and self-unassigned
                    # between polls (e.g. --self-unassign-grace-seconds 0 without Drive backup).
                    rec["remote_exit_code"] = None
                    rec["exit_code_unknown"] = True
                    rec["cu_budget_exceeded"] = False
                    rec["error"] = str(mon_exc)
                if usage_after is not None:
                    rec["usage_after"] = asdict(usage_after)
                if spent_val is not None:
                    rec["cu_spent"] = spent_val
                rec["finished_at"] = datetime.now(timezone.utc).isoformat()
                _write_session_record(rec_path, rec, repo_root=repo_root)
            return return_rc
        job_finished = True

        if budget_exceeded:
            # Give the kernel runner a brief window to publish finalized status JSON after kill -TERM.
            wait_step = min(1.0, max(0.0, effective_poll_seconds))
            for _ in range(5):
                try:
                    chk = runner.ssh_run(
                        sess,
                        f"if [ -f {shlex.quote(REMOTE_RC_FILE)} ]; then cat {shlex.quote(REMOTE_RC_FILE)}; fi",
                        timeout=15,
                    )
                except subprocess.TimeoutExpired:
                    break
                if chk.returncode == 0 and chk.stdout.strip():
                    break
                if wait_step > 0:
                    time.sleep(wait_step)

        # Signal (or refresh) our per-pull marker right before pulling so slow transfers extend grace.
        _touch_pull_in_progress(refresh=True)

        pre_pull_status = _read_remote_status_json(runner, sess)
        remote_run_dir = _resolve_remote_run_dir(runner, sess, rec, run_rel_dir, remote_status=pre_pull_status)
        remote_budget_cutoff = _status_indicates_budget_cutoff(pre_pull_status)
        if remote_budget_cutoff:
            budget_exceeded = True
        elif isinstance(pre_pull_status, dict) and budget_exceeded and job_rc == 124:
            # Reconcile real remote exit_code if budget overage triggered during finalization/SSH blip
            # after the driver had already exited normally (e.g. exit_code=0, reason="completed").
            st_ec = pre_pull_status.get("exit_code")
            if isinstance(st_ec, int) and not isinstance(st_ec, bool):
                job_rc = st_ec
        preserved_publish_fail = bool(
            not remote_budget_cutoff
            and isinstance(pre_pull_status, dict)
            and pre_pull_status.get("preserved_for_publish_recovery")
        )
        rec_will_publish = (
            bool(rec.get("will_publish"))
            if isinstance(rec, dict) and "will_publish" in rec
            else bool(isinstance(pre_pull_status, dict) and pre_pull_status.get("will_publish"))
        )
        rec_discard = (
            bool(rec.get("discard_artifacts"))
            if isinstance(rec, dict) and "discard_artifacts" in rec
            else bool(isinstance(pre_pull_status, dict) and pre_pull_status.get("discard_artifacts"))
        )
        remote_artifacts_checked = False
        remote_artifacts_state: bool | None = None

        def _probe_remote_artifacts() -> bool | None:
            nonlocal remote_artifacts_checked, remote_artifacts_state
            if not remote_artifacts_checked:
                remote_artifacts_checked = True
                remote_artifacts_state = _probe_remote_exported_artifacts(runner, sess, remote_run_dir)
            return remote_artifacts_state

        def _status_has_finished_rc(st_obj: dict[str, Any] | None) -> bool:
            if not isinstance(st_obj, dict):
                return False
            raw_ec = st_obj.get("exit_code")
            return isinstance(raw_ec, int) and not isinstance(raw_ec, bool)

        budget_cut_off = bool(
            remote_budget_cutoff
            or (
                budget_exceeded
                and job_rc == 124
                and not preserved_publish_fail
                and not _status_has_finished_rc(pre_pull_status)
            )
        )
        if (
            pull_artifacts is None
            and not effective_pull_artifacts
            and not rec_discard
            and (
                preserved_publish_fail
                or (
                    not budget_cut_off
                    and (not rec_will_publish or job_rc != 0)
                    and _probe_remote_artifacts() is not False
                )
            )
        ):
            effective_pull_artifacts = True
            print(
                f"[ablator-colab] WARNING: unpublished exported weights present on remote VM (rc={job_rc}); "
                "upgrading attach pull to include exported model weights.",
                file=sys.stderr,
            )

        print(
            f"[ablator-colab] Remote job finished (rc={job_rc}); pulling artifacts to {local_run_dir} "
            f"(pull_artifacts={effective_pull_artifacts})..."
        )

        attach_pull_check: Callable[[], bool] | None = None
        attach_pull_timeout: float | None = None
        attach_pull_poll = 5.0
        attach_pull_rate = attach_rate_cu_per_hour
        attach_unmeasurable_checks = 0

        def _check_attach_cu_budget(*, stage: str) -> bool:
            nonlocal attach_pull_rate, attach_unmeasurable_checks
            if effective_cu_budget is None:
                return False
            now = time.monotonic()
            spent: float | None = None
            cur_rate = attach_pull_rate
            try:
                cur = runner.usage()
                if cur.rate_cu_per_hour is not None and cur.rate_cu_per_hour > 0:
                    cur_rate = cur.rate_cu_per_hour
                    attach_pull_rate = cur_rate
                if cur.balance_cu is not None and start_balance is not None:
                    spent = max(0.0, start_balance - cur.balance_cu)
            except Exception as exc:  # noqa: BLE001
                print(f"[ablator-colab] warning: CU budget check during attach {stage} failed: {exc}", file=sys.stderr)
            if spent is None and cur_rate is not None and cur_rate > 0 and attach_started_mono is not None:
                spent = max(0.0, ((now - attach_started_mono) / 3600.0) * cur_rate)
            if spent is None:
                attach_unmeasurable_checks += 1
                return attach_unmeasurable_checks >= 3
            attach_unmeasurable_checks = 0
            if spent >= effective_cu_budget:
                print(
                    f"[ablator-colab] CU budget reached during attach {stage} "
                    f"({spent:.2f} >= {effective_cu_budget:.2f}).",
                    file=sys.stderr,
                )
                return True
            return False

        def _make_attach_pull_guard(
            *,
            recovery_mode: bool,
            pull_artifacts_mode: bool,
        ) -> tuple[Callable[[], bool] | None, float | None, float]:
            nonlocal attach_pull_rate
            if effective_cu_budget is None:
                return None, None, 5.0
            if recovery_mode:
                base_cap = (
                    DEFAULT_BUDGET_RECOVERY_PULL_TIMEOUT_SECONDS
                    if pull_artifacts_mode
                    else DEFAULT_LIGHTWEIGHT_RECOVERY_PULL_TIMEOUT_SECONDS
                )
                min_cap = 10.0 if pull_artifacts_mode else 5.0
                rec_timeout = float(base_cap)
                if attach_pull_rate is not None and attach_pull_rate > 0:
                    total_bw = (float(effective_cu_budget) / float(attach_pull_rate)) * 3600.0
                    rec_timeout = min(float(base_cap), max(min_cap, 0.05 * total_bw))
                rec_extra_cap = min(1.0, max(0.05, 0.05 * float(effective_cu_budget)))
                rec_start_bal: float | None = None
                try:
                    rec_u = runner.usage()
                    if rec_u.balance_cu is not None:
                        rec_start_bal = rec_u.balance_cu
                    if rec_u.rate_cu_per_hour is not None and rec_u.rate_cu_per_hour > 0:
                        attach_pull_rate = rec_u.rate_cu_per_hour
                except Exception:  # noqa: BLE001
                    rec_start_bal = None
                rec_dl = time.monotonic() + rec_timeout
                rec_u_int = min(DEFAULT_TRANSFER_BUDGET_POLL_SECONDS, max(1.0, rec_timeout / 4.0))
                rec_last = time.monotonic()
                rec_unm = 0

                def _attach_rec_check() -> bool:
                    nonlocal rec_last, rec_unm, rec_start_bal
                    now = time.monotonic()
                    if now >= rec_dl:
                        return True
                    if (now - rec_last) < rec_u_int:
                        return False
                    rec_last = now
                    try:
                        cur = runner.usage()
                        if cur.balance_cu is not None:
                            if rec_start_bal is None:
                                rec_start_bal = cur.balance_cu
                            rec_unm = 0
                            return max(0.0, rec_start_bal - cur.balance_cu) >= rec_extra_cap
                    except Exception as exc:  # noqa: BLE001
                        print(f"[ablator-colab] warning: attach recovery CU check failed: {exc}", file=sys.stderr)
                    rec_unm += 1
                    return rec_unm >= 3

                return _attach_rec_check, rec_timeout, min(5.0, rec_u_int)

            known_spent = 0.0
            try:
                pre_u = runner.usage()
                if pre_u.rate_cu_per_hour is not None and pre_u.rate_cu_per_hour > 0:
                    attach_pull_rate = pre_u.rate_cu_per_hour
                if pre_u.balance_cu is not None and start_balance is not None:
                    known_spent = max(0.0, start_balance - pre_u.balance_cu)
            except Exception:  # noqa: BLE001
                if attach_pull_rate is not None and attach_pull_rate > 0 and attach_started_mono is not None:
                    known_spent = max(0.0, ((time.monotonic() - attach_started_mono) / 3600.0) * attach_pull_rate)
            rem_wall: float | None = None
            if attach_pull_rate is not None and attach_pull_rate > 0:
                rem_cu = max(0.0, float(effective_cu_budget) - known_spent)
                rem_wall = max(0.0, (rem_cu / float(attach_pull_rate)) * 3600.0)
            u_int = (
                min(DEFAULT_TRANSFER_BUDGET_POLL_SECONDS, max(1.0, rem_wall / 2.0))
                if rem_wall is not None
                else DEFAULT_TRANSFER_BUDGET_POLL_SECONDS
            )
            last_chk = time.monotonic()

            def _attach_active_check() -> bool:
                nonlocal last_chk
                now = time.monotonic()
                if (now - last_chk) < u_int:
                    return False
                last_chk = now
                return _check_attach_cu_budget(stage="pull_run_dir")

            return _attach_active_check, rem_wall, min(5.0, u_int)

        attach_pull_recovery_mode = bool(budget_exceeded)
        attach_pull_check, attach_pull_timeout, attach_pull_poll = _make_attach_pull_guard(
            recovery_mode=attach_pull_recovery_mode,
            pull_artifacts_mode=effective_pull_artifacts,
        )

        pull_err: str | None = None
        pull_budget_aborted = False
        bounded_weight_recovery_attempted = False
        remote_status: dict[str, Any] | None = pre_pull_status
        attach_pull_heartbeat = _PullMarkerHeartbeat(
            runner,
            sess,
            lambda: pull_marker_path,
            interval_seconds=_compute_pull_marker_refresh_interval(rec, pre_pull_status),
        )
        attach_pull_heartbeat.start()
        try:
            pull_ok, pull_exc = _pull_run_dir_with_retries(
                runner,
                remote_run_dir,
                local_run_dir,
                sess,
                pull_artifacts=effective_pull_artifacts,
                max_attempts=3,
                retry_sleep_seconds=min(3.0, max(0.0, effective_poll_seconds)),
                timeout=attach_pull_timeout,
                budget_check=attach_pull_check,
                poll_interval=attach_pull_poll,
            )
            if not pull_ok:
                if isinstance(pull_exc, ColabBudgetExceededError) or (
                    effective_cu_budget is not None
                    and not budget_exceeded
                    and _check_attach_cu_budget(stage="pull_run_dir")
                ):
                    budget_exceeded = True
                if budget_exceeded and not attach_pull_recovery_mode and effective_pull_artifacts:
                    pre_publish_ok = bool(rec_will_publish and job_rc == 0 and not preserved_publish_fail)
                    pre_has_unpub = bool(
                        not pre_publish_ok
                        and not rec_discard
                        and (preserved_publish_fail or _probe_remote_artifacts() is not False)
                    )
                    if pre_has_unpub:
                        bounded_weight_recovery_attempted = True
                        print(
                            f"[ablator-colab] WARNING: --cu-budget was reached during attach pull on {sess!r} while "
                            "unpublished exported weights remain; attempting a bounded recovery pull before stopping the VM.",
                            file=sys.stderr,
                        )
                        rec_check, rec_timeout, rec_poll = _make_attach_pull_guard(
                            recovery_mode=True,
                            pull_artifacts_mode=True,
                        )
                        pull_ok, pull_exc = _pull_run_dir_with_retries(
                            runner,
                            remote_run_dir,
                            local_run_dir,
                            sess,
                            pull_artifacts=True,
                            max_attempts=3,
                            retry_sleep_seconds=min(3.0, max(0.0, effective_poll_seconds)),
                            timeout=rec_timeout,
                            budget_check=rec_check,
                            poll_interval=rec_poll,
                        )
        finally:
            if attach_pull_heartbeat is not None:
                attach_pull_heartbeat.stop()
                attach_pull_heartbeat = None

        if pull_ok:
            pulled_meta = _pull_remote_meta_files(runner, sess, local_run_dir)
            if pulled_meta is not None:
                remote_status = pulled_meta
            if effective_cu_budget is not None and not budget_exceeded and _check_attach_cu_budget(stage="pull_run_dir"):
                budget_exceeded = True
        else:
            pull_err = str(pull_exc)
            if isinstance(pull_exc, ColabBudgetExceededError):
                pull_budget_aborted = True
                budget_exceeded = True
            print(f"[ablator-colab] WARNING: pull failed (VM may have already self-unassigned): {pull_exc}", file=sys.stderr)

        if isinstance(remote_status, dict):
            if _status_indicates_budget_cutoff(remote_status):
                remote_budget_cutoff = True
                budget_exceeded = True
            elif budget_exceeded and job_rc == 124:
                st_ec = remote_status.get("exit_code")
                if isinstance(st_ec, int) and not isinstance(st_ec, bool):
                    job_rc = st_ec
            if not remote_budget_cutoff and remote_status.get("preserved_for_publish_recovery"):
                preserved_publish_fail = True
            if (not isinstance(rec, dict) or "will_publish" not in rec) and "will_publish" in remote_status:
                rec_will_publish = bool(remote_status["will_publish"])
            if (not isinstance(rec, dict) or "discard_artifacts" not in rec) and "discard_artifacts" in remote_status:
                rec_discard = bool(remote_status["discard_artifacts"])

        budget_cut_off = bool(
            remote_budget_cutoff
            or (
                budget_exceeded
                and job_rc == 124
                and not preserved_publish_fail
                and not _status_has_finished_rc(remote_status)
            )
        )
        publish_succeeded = bool(rec_will_publish and job_rc == 0 and not preserved_publish_fail)
        # Fail-closed when the remote artifact probe cannot complete (`None`): only treat artifacts
        # as absent when SSH explicitly confirmed `__ABLATOR_NO_ARTIFACTS__`.
        has_unpublished_weights = bool(
            not publish_succeeded
            and not rec_discard
            and (
                preserved_publish_fail
                or (
                    not budget_cut_off
                    and (
                        (not rec_will_publish and _probe_remote_artifacts() is not False)
                        or (rec_will_publish and job_rc != 0 and _probe_remote_artifacts() is not False)
                    )
                )
            )
        )
        rec_keep = bool(isinstance(rec, dict) and rec.get("keep_session"))
        if isinstance(rec, dict) and "self_unassign" in rec:
            rec_no_self_unassign = rec.get("self_unassign") is False
        elif isinstance(remote_status, dict) and "self_unassign" in remote_status:
            rec_no_self_unassign = remote_status.get("self_unassign") is False
        else:
            rec_no_self_unassign = False
        vm_held_without_pull_marker = bool(rec_keep or rec_no_self_unassign or preserved_publish_fail)

        preserve_for_pull_recovery = False
        preserved_over_budget = False
        weights_excluded_on_recovery = bool(
            has_unpublished_weights and not effective_pull_artifacts and (preserved_publish_fail or not budget_cut_off)
        )
        drive_still_finalizing_on_pull_fail = bool(
            pull_err is not None
            and not remote_budget_cutoff
            and not pull_budget_aborted
            and not (budget_exceeded and vm_held_without_pull_marker)
            and isinstance(remote_status, dict)
            and remote_status.get("state") == "finalizing"
        )

        if pull_err is None:
            if weights_excluded_on_recovery:
                # Caller explicitly excluded artifacts (e.g. --no-pull-artifacts) when unpublished weights
                # remain on the VM: do NOT touch pull_done. Only treat the VM as preserved when the remote
                # runner actually holds without our per-pull marker (--keep-session / --no-self-unassign /
                # preserved_for_publish_recovery); otherwise warn accurately about grace-window self-unassign
                # (or stop immediately when --cu-budget has already been exceeded).
                if vm_held_without_pull_marker:
                    preserve_for_pull_recovery = True
                    if budget_exceeded:
                        preserved_over_budget = True
                        print(
                            f"[ablator-colab] CRITICAL: --cu-budget was exceeded, but session {sess!r} is intentionally "
                            "left running (continuing to consume CU) because --no-pull-artifacts excluded unpublished "
                            "exported weights on the VM. Immediately pull weights with: "
                            f"./run_colab.sh pull --pull-artifacts --session {sess} "
                            f"and stop the VM with: ./run_colab.sh stop --session {sess}",
                            file=sys.stderr,
                        )
                    else:
                        print(
                            f"[ablator-colab] WARNING: artifact pull excluded exported weights from session {sess!r} "
                            "while unpublished weights remain on the VM; NOT acknowledging pull_done and keeping VM alive. "
                            f"Pull weights with: ./run_colab.sh pull --pull-artifacts --session {sess}",
                            file=sys.stderr,
                        )
                elif budget_exceeded:
                    if isinstance(rec, dict):
                        rec["unpublished_weights_lost_on_budget_stop"] = True
                    print(
                        f"[ablator-colab] CRITICAL: --cu-budget was exceeded and --no-pull-artifacts excluded "
                        f"unpublished exported weights on self-unassigning session {sess!r}; stopping session {sess!r} "
                        "to honor --cu-budget — unpublished model weights on the VM were NOT recovered!",
                        file=sys.stderr,
                    )
                else:
                    # Do not eagerly stop_session even if --stop-on-exit was passed; warn accurately that
                    # the remote runner will still self-unassign after its grace window.
                    preserve_for_pull_recovery = True
                    print(
                        f"[ablator-colab] WARNING: artifact pull excluded exported weights from session {sess!r} "
                        f"while unpublished weights remain on the VM; NOT acknowledging pull_done or stopping eagerly, "
                        f"but remote runner has self_unassign=True and will self-unassign after its grace window "
                        f"(~{rec_grace}s), destroying unpulled weights unless pulled immediately: "
                        f"./run_colab.sh pull --pull-artifacts --session {sess}",
                        file=sys.stderr,
                    )
            else:
                # Acknowledge successful pull so the remote kernel runner can exit grace immediately and self-unassign.
                _touch_pull_done_marker(runner, sess)
        else:
            if pull_budget_aborted or (budget_exceeded and not drive_still_finalizing_on_pull_fail):
                if has_unpublished_weights and isinstance(rec, dict):
                    rec["unpublished_weights_lost_on_budget_stop"] = True
                print(
                    f"[ablator-colab] CRITICAL: --cu-budget was exceeded and artifact pull did not complete on {sess!r}; "
                    f"stopping session {sess!r} to honor --cu-budget"
                    + (" — unpublished model weights on the VM were NOT recovered!" if has_unpublished_weights else "."),
                    file=sys.stderr,
                )
            elif has_unpublished_weights:
                if vm_held_without_pull_marker:
                    preserve_for_pull_recovery = True
                    print(
                        f"[ablator-colab] CRITICAL: exported weights are NOT on Hugging Face and all pull attempts "
                        f"failed. Keeping session {sess!r} alive so weights are not destroyed; "
                        f"recover with: ./run_colab.sh pull --pull-artifacts --session {sess} "
                        f"and stop with: ./run_colab.sh stop --session {sess}",
                        file=sys.stderr,
                    )
                else:
                    preserve_for_pull_recovery = True
                    print(
                        f"[ablator-colab] CRITICAL: exported weights are NOT on Hugging Face and all pull attempts "
                        f"failed. Not stopping {sess!r} eagerly, but remote runner has self_unassign=True and will "
                        f"self-unassign after its grace window (~{rec_grace}s); recover immediately with: "
                        f"./run_colab.sh pull --pull-artifacts --session {sess}",
                        file=sys.stderr,
                    )
            elif drive_still_finalizing_on_pull_fail:
                preserve_for_pull_recovery = True
                runner_fin_tail = (
                    "(VM remains running due to --keep-session/--no-self-unassign)"
                    if (rec_keep or rec_no_self_unassign)
                    else "and self-unassign"
                )
                print(
                    f"[ablator-colab] WARNING: local pull failed while Drive backup is still finalizing on {sess!r}; "
                    f"not stopping VM mid-flush so the remote runner can finish backing up logs/reports "
                    f"{runner_fin_tail}. Check status or stop manually if needed: ./run_colab.sh stop --session {sess}",
                    file=sys.stderr,
                )
            if job_rc == 0:
                job_rc = 124 if (pull_budget_aborted or (budget_exceeded and not drive_still_finalizing_on_pull_fail)) else 1

        # On preserved_for_publish_recovery with self_unassign=True, let the remote kernel runner
        # coordinate shutdown via pull_done + per-pull markers so concurrent recovery pulls are never
        # terminated mid-transfer by an eager stop_session.
        should_stop = (not preserve_for_pull_recovery) and (stop_on_exit or budget_exceeded)
        stopped: bool | None = None
        if should_stop:
            print(f"[ablator-colab] Stopping Colab session {sess!r}...")
            stopped = runner.stop_session(sess)
        elif not preserve_for_pull_recovery and (rec_keep or rec_no_self_unassign):
            flag_note = "--keep-session" if rec_keep else "--no-self-unassign"
            print(
                f"[ablator-colab] Session {sess!r} left running ({flag_note}; pass --stop-on-exit to stop on attach exit). "
                f"Remember to stop it when done: ./run_colab.sh stop --session {sess}",
                file=sys.stderr,
            )

        final_rc = 124 if (budget_exceeded and job_rc == 0) else job_rc
        if isinstance(rec, dict):
            rec["remote_exit_code"] = job_rc
            rec["cu_budget_exceeded"] = budget_exceeded
            rec.pop("session_lost_on_server", None)
            rec.pop("exit_code_unknown", None)
            rec.pop("error", None)
            if bounded_weight_recovery_attempted:
                rec["bounded_weight_recovery_attempted"] = True
            if isinstance(remote_status, dict) and remote_status.get("budget_stop_observed"):
                rec["budget_stop_observed"] = True
            if pull_err:
                rec["pull_error"] = pull_err
            else:
                rec.pop("pull_error", None)
            if preserve_for_pull_recovery and vm_held_without_pull_marker:
                rec["session_preserved_for_pull_recovery"] = True
            else:
                rec.pop("session_preserved_for_pull_recovery", None)
            if preserved_over_budget:
                rec["session_preserved_over_budget"] = True
            else:
                rec.pop("session_preserved_over_budget", None)
            if stopped is not None:
                rec["session_stopped"] = stopped
            rec["finished_at"] = datetime.now(timezone.utc).isoformat()
            try:
                usage_after = runner.usage()
                rec["usage_after"] = asdict(usage_after)
                if start_balance is not None and usage_after.balance_cu is not None:
                    rec["cu_spent"] = round(max(0.0, start_balance - usage_after.balance_cu), 4)
            except Exception as exc:  # noqa: BLE001
                rec["usage_after_error"] = str(exc)
            _write_session_record(rec_path, rec, repo_root=repo_root)

        return final_rc
    except KeyboardInterrupt:
        if job_finished:
            print(
                f"\n[ablator-colab] Interrupted during artifact pull on {sess!r} "
                f"(remote job already finished with rc={job_rc}); clearing pull_in_progress marker. "
                f"Recover artifacts if needed with: ./run_colab.sh pull --session {sess}",
                file=sys.stderr,
            )
            return 128 + received_signal if received_signal is not None else 130
        print(
            f"\n[ablator-colab] Detached from {sess!r}; remote Colab job continues running. "
            f"Reattach with: ./run_colab.sh attach --session {sess}",
            file=sys.stderr,
        )
        return 0
    finally:
        in_cleanup = True
        prev_sigint = None
        if in_main:
            prev_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
            for sig in detach_sigs:
                signal.signal(sig, signal.SIG_IGN)
        try:
            if attach_pull_heartbeat is not None:
                attach_pull_heartbeat.stop()
                attach_pull_heartbeat = None
            # Always clear this client's own per-pull marker on exit (never affecting concurrent pulls).
            _clear_pull_in_progress_marker(runner, sess, pull_marker_path)
        finally:
            if in_main:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                for sig, prev in prev_signals.items():
                    signal.signal(sig, prev)


def run_colab_pipeline(
    *,
    model: str,
    gpu: str | None = None,
    run_dir: str | None = None,
    session_name: str | None = None,
    run_sh_args: Sequence[str] = (),
    capability_tasks: str | None = None,
    capability_limit: int | None = None,
    capability_purpose: str | None = None,
    capability_backend: str = "hf",
    capability_batch_size: str = "auto",
    capability_args: str | None = None,
    reasoning_effort: str | None = None,
    trust_remote_code: bool = True,
    setup_mode: str = "dev",
    torch_backend: str = "auto",
    no_publish: bool = False,
    publish_repo: str | None = None,
    publish_public: bool = False,
    hf_token_all_phases: bool = False,
    pull_artifacts: bool = False,
    discard_artifacts: bool = False,
    keep_session: bool = False,
    detach: bool = False,
    max_wall_hours: float | None = None,
    self_unassign: bool | None = None,
    self_unassign_grace_seconds: int | None = None,
    drive_backup_dir: str | None = None,
    kernel_handshake_timeout: float | None = None,
    cu_budget: float | None = None,
    min_vram_mib: int | None = None,
    min_ram_gib: int | None = None,
    assign_retries: int = DEFAULT_ASSIGN_RETRIES,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    poll_seconds: float = DEFAULT_REMOTE_POLL_SECONDS,
    colab_bin: str = "colab",
    auth: str = "oauth2",
    colab_config: str | None = None,
    public_api: bool = False,
    identity: str | None = None,
    dry_run: bool = False,
    repo_root: Path = REPO_ROOT,
    runner: ColabCliRunner | None = None,
) -> int:
    """Provision a strict Colab GPU runtime, run the remote pipeline end-to-end, and clean up.

    When ``detach=True`` (issue #1397), executes the remote driver inside Colab's Jupyter kernel so
    Colab background execution keeps the VM alive even if the local host shuts down, enforces a remote
    wall-clock / CU-budget ceiling, optionally backs up lightweight artifacts to Google Drive, and
    calls ``google.colab.runtime.unassign()`` automatically upon completion or failure.
    """
    profile = resolve_gpu_profile(gpu)
    if not detach:
        detach_only = [
            flag
            for flag, present in (
                ("--max-wall-hours", max_wall_hours is not None),
                ("--no-self-unassign", self_unassign is not None),
                ("--self-unassign-grace-seconds", self_unassign_grace_seconds is not None),
                ("--drive-backup-dir", drive_backup_dir is not None),
                ("--kernel-handshake-timeout", kernel_handshake_timeout is not None),
            )
            if present
        ]
        if detach_only:
            raise ValueError(f"{', '.join(detach_only)} can only be used with --detach")

    effective_grace = (
        DEFAULT_SELF_UNASSIGN_GRACE_SECONDS if self_unassign_grace_seconds is None else int(self_unassign_grace_seconds)
    )
    effective_handshake_timeout = (
        DEFAULT_KERNEL_HANDSHAKE_TIMEOUT if kernel_handshake_timeout is None else float(kernel_handshake_timeout)
    )
    if max_wall_hours is not None and (
        not math.isfinite(max_wall_hours) or max_wall_hours <= 0 or max_wall_hours > MAX_DETACH_WALL_HOURS
    ):
        raise ValueError(
            f"--max-wall-hours must be a finite value in (0, {MAX_DETACH_WALL_HOURS:g}] "
            f"(Colab caps background execution at 24h and needs buffer for backup/self-unassign), "
            f"got {max_wall_hours!r}"
        )
    if effective_grace < 0:
        raise ValueError(f"--self-unassign-grace-seconds must be >= 0, got {effective_grace!r}")
    if not math.isfinite(effective_handshake_timeout) or effective_handshake_timeout <= 0:
        raise ValueError(
            f"--kernel-handshake-timeout must be a finite positive number, got {effective_handshake_timeout!r}"
        )
    if keep_session and self_unassign is True:
        raise ValueError("cannot combine --keep-session with --self-unassign")
    if cu_budget is not None and (not math.isfinite(cu_budget) or cu_budget <= 0):
        raise ValueError(f"--cu-budget must be a finite positive number, got {cu_budget!r}")
    if not math.isfinite(request_timeout) or request_timeout <= 0:
        raise ValueError(f"--request-timeout must be a finite positive number, got {request_timeout!r}")
    if not math.isfinite(poll_seconds) or poll_seconds < 0:
        raise ValueError(f"--poll-seconds must be a finite non-negative number, got {poll_seconds!r}")
    if pull_artifacts and discard_artifacts:
        raise ValueError("cannot combine --pull-artifacts with --discard-artifacts")

    normalized_drive_dir = validate_drive_backup_dir(drive_backup_dir) if drive_backup_dir is not None else None
    effective_self_unassign = (
        (not keep_session) if self_unassign is None else bool(self_unassign)
    ) if detach else False
    if detach and cu_budget is not None and not effective_self_unassign:
        raise ValueError(
            "--detach --cu-budget cannot be combined with --no-self-unassign or --keep-session because the paid VM "
            "would continue billing past --cu-budget while the local host is offline; omit --no-self-unassign/--keep-session "
            "or remove --cu-budget"
        )

    run_rel_dir = _resolve_repo_relative_run_dir(run_dir, model, repo_root)
    explicit_session_name = bool(session_name)
    sess = validate_session_name(session_name) if session_name else default_session_name(profile)
    _has_custom_range, has_non_publish, custom_includes_publish, _non_pub_pt = _classify_custom_phase_range(
        run_sh_args, no_publish=no_publish
    )

    if detach and effective_self_unassign and (no_publish or not custom_includes_publish) and not discard_artifacts:
        raise ValueError(
            "--detach with self-unassign and without [7] publish will destroy exported model weights when the VM "
            "unassigns itself (even with --drive-backup-dir, which backs up lightweight reports/logs only); "
            "pass --discard-artifacts to discard weights or --no-self-unassign/--keep-session to keep the VM alive for pull"
        )
    if detach and (not no_publish) and custom_includes_publish and not hf_token_all_phases:
        raise ValueError(
            "--detach with [7] publish cannot defer HF_TOKEN upload after laptop shutdown: pre-staging the token "
            "on the VM exposes it to earlier model/evaluation phases running as the same user. "
            "Pass --hf-token-all-phases to explicitly opt in (strongly prefer a repository-scoped fine-grained write token), "
            "run without --detach for late token delivery, or use --no-publish --no-self-unassign to pull and publish locally"
        )

    # Capture local git provenance so remote manifest/cards record the exact code commit without syncing 3GB .git/.
    source_commit: str | None = None
    source_checkout_state: str | None = None
    try:
        from . import environment as env_mod

        c = env_mod.ablator_commit()
        if c and c != "unknown":
            source_commit = c
        st = env_mod.checkout_state(repo_root)
        if st.startswith("git "):
            source_checkout_state = st
    except Exception:  # noqa: BLE001 - best-effort provenance enrichment
        source_commit = None
        source_checkout_state = None

    driver_script = build_remote_driver_script(
        model=model,
        run_rel_dir=run_rel_dir,
        run_sh_args=run_sh_args,
        capability_tasks=capability_tasks,
        capability_limit=capability_limit,
        capability_purpose=capability_purpose,
        capability_backend=capability_backend,
        capability_batch_size=capability_batch_size,
        capability_args=capability_args,
        reasoning_effort=reasoning_effort,
        trust_remote_code=trust_remote_code,
        setup_mode=setup_mode,
        torch_backend=torch_backend,
        no_publish=no_publish,
        publish_repo=publish_repo,
        publish_public=publish_public,
        hf_token_all_phases=hf_token_all_phases,
        source_commit=source_commit,
        source_checkout_state=source_checkout_state,
        write_rc_file=not detach,
    )

    if dry_run:
        will_publish_dry = (not no_publish) and custom_includes_publish
        two_phase_dry = (not detach) and (not hf_token_all_phases) and will_publish_dry and has_non_publish
        eff_pull_dry = pull_artifacts or ((not will_publish_dry) and not discard_artifacts and not keep_session)
        new_cmd = build_new_session_cmd(
            profile, sess, colab_bin=colab_bin, auth=auth, colab_config=colab_config, public_api=public_api
        )
        print(f"[dry-run] GPU profile: {profile.name} ({profile.description})")
        print(f"[dry-run] Fallback policy: DISABLED (strictly {profile.name} only)")
        print(f"[dry-run] Execution mode: {'detached Jupyter kernel (--detach)' if detach else 'attached SSH poll'}")
        if detach:
            wall_h = max_wall_hours if max_wall_hours is not None else DEFAULT_DETACH_MAX_WALL_HOURS
            print(
                f"[dry-run] Remote self-unassign: {effective_self_unassign} "
                f"(grace={effective_grace}s, max_wall_hours={wall_h:g})"
            )
            if normalized_drive_dir:
                print(f"[dry-run] Drive backup target: {normalized_drive_dir}/{sess}")
        print(f"[dry-run] Session name: {sess}")
        print(f"[dry-run] Run dir: {run_rel_dir}")
        print(f"[dry-run] Provision command: {shlex.join(new_cmd)}")
        print(f"[dry-run] Remote publish (HF push): {'enabled' if will_publish_dry else 'disabled'}")
        if will_publish_dry:
            try:
                has_local_tok = bool(read_local_hf_token())
            except OSError:
                has_local_tok = False
            if has_local_tok:
                print("[dry-run] Local HF_TOKEN: detected")
            else:
                auto_pull_note = (
                    " (and auto-pull exported artifacts)"
                    if (not discard_artifacts and not keep_session)
                    else ""
                )
                print(
                    f"[dry-run] Local HF_TOKEN: not set — live run will skip [7] publish{auto_pull_note} "
                    "and run as a single pre-publish script"
                )
        print(
            f"[dry-run] Local pull excludes: "
            f"{'none (pulling artifacts)' if eff_pull_dry else ', '.join(PULL_DOWN_DEFAULT_EXCLUDES)}"
        )
        if cu_budget is not None:
            print(f"[dry-run] CU budget cap: {cu_budget:.2f}")
        if two_phase_dry:
            pre_dry = build_remote_driver_script(
                model=model,
                run_rel_dir=run_rel_dir,
                run_sh_args=run_sh_args,
                capability_tasks=capability_tasks,
                capability_limit=capability_limit,
                capability_purpose=capability_purpose,
                capability_backend=capability_backend,
                capability_batch_size=capability_batch_size,
                capability_args=capability_args,
                reasoning_effort=reasoning_effort,
                trust_remote_code=trust_remote_code,
                setup_mode=setup_mode,
                torch_backend=torch_backend,
                no_publish=no_publish,
                publish_repo=publish_repo,
                publish_public=publish_public,
                hf_token_all_phases=False,
                skip_publish_stage=True,
                source_commit=source_commit,
                source_checkout_state=source_checkout_state,
            )
            pub_dry = build_remote_driver_script(
                model=model,
                run_rel_dir=run_rel_dir,
                run_sh_args=run_sh_args,
                reasoning_effort=reasoning_effort,
                trust_remote_code=trust_remote_code,
                setup_mode=setup_mode,
                torch_backend=torch_backend,
                no_publish=False,
                publish_repo=publish_repo,
                publish_public=publish_public,
                publish_only_stage=True,
                source_commit=source_commit,
                source_checkout_state=source_checkout_state,
            )
            print("[dry-run] --- remote driver script (Phase A: pre-publish, no HF_TOKEN on VM) ---")
            print(pre_dry, end="")
            print("[dry-run] --- remote driver script (Phase B: isolated [7] publish, HF_TOKEN uploaded after Phase A) ---")
            print(pub_dry, end="")
        else:
            print("[dry-run] --- remote driver script ---")
            print(driver_script, end="")
        return 0

    if runner is None:
        runner = _make_runner_from_args(
            colab_bin=colab_bin,
            auth=auth,
            colab_config=colab_config,
            public_api=public_api,
            identity=identity,
            assign_retries=assign_retries,
            request_timeout=request_timeout,
        )

    hf_token = read_local_hf_token()
    will_publish = (not no_publish) and custom_includes_publish and bool(hf_token)
    if detach and effective_self_unassign and not will_publish and not discard_artifacts:
        raise RuntimeError(
            "--detach with self-unassign requires HF_TOKEN (for [7] publish) so exported model weights are not lost "
            "when the VM unassigns itself (Drive backup saves lightweight reports/logs only); "
            "set HF_TOKEN, or pass --no-self-unassign / --discard-artifacts"
        )
    two_phase_token_isolation = (not detach) and (not hf_token_all_phases) and will_publish and has_non_publish
    # Preserve exported model weights automatically whenever HF publish will not run (including missing HF_TOKEN),
    # unless the caller explicitly passed --discard-artifacts or --keep-session.
    effective_pull_artifacts = pull_artifacts or ((not will_publish) and not discard_artifacts and not keep_session)
    if not no_publish and custom_includes_publish and not hf_token:
        print(
            "[ablator-colab] WARNING: HF_TOKEN not found locally; remote [7] publish will skip HF upload.",
            file=sys.stderr,
        )
    if not will_publish and not pull_artifacts and effective_pull_artifacts:
        reason_str = "--no-publish" if no_publish else ("publish excluded from phase range" if not custom_includes_publish else "HF_TOKEN not set")
        print(
            f"[ablator-colab] Note: {reason_str}; will automatically pull exported artifacts before stopping VM "
            "(pass --discard-artifacts to skip).",
            file=sys.stderr,
        )

    usage_before = runner.usage()
    print(
        f"[ablator-colab] Pre-run usage: balance={usage_before.balance_cu} CU, "
        f"rate={usage_before.rate_cu_per_hour}/hr, active={usage_before.active_assignments}"
    )
    if cu_budget is not None and usage_before.balance_cu is None:
        raise RuntimeError(
            "Cannot enforce --cu-budget because `colab usage` balance could not be parsed; refusing to start session"
        )
    if usage_before.balance_cu is not None and usage_before.balance_cu <= 0:
        raise RuntimeError("Colab Compute Unit balance is 0; refusing to start paid GPU session")

    try:
        preexisting_sessions = runner.sessions()
    except Exception as pre_sess_exc:
        raise RuntimeError(
            f"Failed to list existing Colab sessions before allocating {sess!r} ({pre_sess_exc}); "
            "refusing to proceed without verifying session name uniqueness"
        ) from pre_sess_exc
    if any(s.name == sess for s in preexisting_sessions):
        raise RuntimeError(
            f"Colab session {sess!r} already exists on the server; refusing to allocate a duplicate name. "
            f"Choose a different --session name or inspect/stop the existing session (`colab sessions` / `colab stop -s {sess}`)."
        )

    local_run_dir = (repo_root / run_rel_dir).resolve()
    local_run_dir.mkdir(parents=True, exist_ok=True)
    local_log_path = local_run_dir / "colab_job.log"
    session_record_path = local_run_dir / "colab_session.json"

    token_scope = (
        "all_phases"
        if (hf_token and hf_token_all_phases)
        else ("publish_only_late_delivery" if two_phase_token_isolation else ("publish_only" if will_publish else "none"))
    )
    record: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "run_dir": run_rel_dir,
        "session_name": sess,
        "gpu_profile": asdict(profile),
        "fallback_allowed": False,
        "detached": detach,
        "execution_mode": "kernel" if detach else "ssh",
        "keep_session": keep_session,
        "self_unassign": effective_self_unassign,
        "self_unassign_grace_seconds": effective_grace if detach else None,
        "drive_backup_dir": normalized_drive_dir,
        "cu_budget": cu_budget,
        "usage_before": asdict(usage_before),
        "hf_token_supplied": bool(hf_token and (will_publish or hf_token_all_phases)),
        "hf_token_scope": token_scope,
        "no_publish": no_publish,
        "will_publish": will_publish,
        "discard_artifacts": discard_artifacts,
        "pull_artifacts": effective_pull_artifacts,
        "capability_tasks": capability_tasks,
        "capability_limit": capability_limit,
        "reasoning_effort": reasoning_effort,
        "source_commit": source_commit,
    }

    allocation_attempted = False
    alloc_may_still_be_inflight = False
    allocated = False
    detached_successfully = False
    kernel_launch_attempted = False
    preserve_for_pull_recovery = False
    remote_env_upload_attempted = False
    env_upload_nonce = secrets.token_hex(16)
    session_lost_on_server = False
    driver_stop_unverified = False
    phase_b_stop_unverified = False
    unverified_stop_label = "remote driver"
    active_driver_launched = False
    active_driver_stop_verified = False
    active_driver_nonce: str | None = None
    active_driver_label = "remote driver"
    active_driver_prefix = "driver"
    token_driver_launched = False
    token_driver_stop_verified = False
    active_token_driver_nonce: str | None = None
    env_scrub_verified: bool | None = None
    usage_during: ColabUsage | None = None
    job_rc = 1
    budget_exceeded = False
    received_signal: int | None = None
    in_teardown = False

    def _stop_driver_verified(
        driver_nonce: str,
        *,
        phase_label: str = "remote driver",
        record_prefix: str = "driver",
    ) -> bool:
        nonlocal session_lost_on_server, driver_stop_unverified, phase_b_stop_unverified
        nonlocal unverified_stop_label, active_driver_stop_verified, token_driver_stop_verified
        if session_lost_on_server:
            if driver_nonce == active_driver_nonce:
                active_driver_stop_verified = True
            if driver_nonce == active_token_driver_nonce:
                token_driver_stop_verified = True
            return True
        stop_py = _build_remote_phase_a_reap_script(
            driver_nonce=driver_nonce,
            baseline_file=None,
            allow_missing_pid=True,
            launch_lock_file=REMOTE_LAUNCH_LOCK_FILE,
            launch_cancel_dir=REMOTE_LAUNCH_CANCEL_DIR,
        )
        stop_detail = ""
        for attempt in range(2):
            try:
                stop_proc = runner.ssh_run(sess, "python3 -", stdin_text=stop_py, force=(attempt > 0), timeout=35)
                stop_out = stop_proc.stdout or ""
                if stop_proc.returncode == 0 and "__ABLATOR_REAP_CLEAN__" in stop_out:
                    record[f"{record_prefix}_stop_verified"] = True
                    record.pop(f"{record_prefix}_stop_error", None)
                    if driver_nonce == active_driver_nonce:
                        active_driver_stop_verified = True
                    if driver_nonce == active_token_driver_nonce:
                        token_driver_stop_verified = True
                    return True
                stop_detail = (stop_proc.stderr or stop_out or f"rc={stop_proc.returncode}").strip()
                is_transient_ssh = (
                    stop_proc.returncode == 255
                    or any(tok in stop_detail.lower() for tok in ("401", "429", "timed out", "timeout", "connection"))
                ) and "__ABLATOR_REAP_SURVIVORS__" not in stop_detail
            except Exception as stop_exc:  # noqa: BLE001
                stop_detail = str(stop_exc)
                is_transient_ssh = True
            if "no longer active on the server" in stop_detail:
                session_lost_on_server = True
                if driver_nonce == active_driver_nonce:
                    active_driver_stop_verified = True
                if driver_nonce == active_token_driver_nonce:
                    token_driver_stop_verified = True
                return True
            if attempt == 0 and is_transient_ssh:
                try:
                    runner.sessions()
                except Exception as refresh_exc:  # noqa: BLE001
                    print(
                        f"[ablator-colab] Note: session refresh before stop verification retry failed: {refresh_exc}",
                        file=sys.stderr,
                    )
                continue
            break
        driver_stop_unverified = True
        if record_prefix == "phase_b":
            phase_b_stop_unverified = True
        unverified_stop_label = phase_label
        record[f"{record_prefix}_stop_verified"] = False
        record[f"{record_prefix}_stop_error"] = stop_detail[:200]
        print(
            f"[ablator-colab] WARNING: failed to verify that {phase_label} "
            f"stopped before recovery ({stop_detail[:200]}); remote process may "
            f"still be running on {sess!r}.",
            file=sys.stderr,
        )
        return False

    def _scrub_remote_env_file(*, retry_on_failure: bool = False) -> bool:
        nonlocal session_lost_on_server, env_scrub_verified
        if session_lost_on_server:
            env_scrub_verified = True
            record["env_scrub_verified"] = True
            record["env_scrub_skipped_session_lost"] = True
            record.pop("env_scrub_error", None)
            return True
        scrub_cmd = _build_remote_env_scrub_cmd(
            remote_path=REMOTE_ENV_FILE,
            upload_nonce=env_upload_nonce,
        )
        attempts = 2 if retry_on_failure else 1
        last_detail = ""
        for attempt in range(attempts):
            try:
                proc = runner.ssh_run(sess, scrub_cmd, force=(attempt > 0), timeout=15)
                if proc.returncode == 0:
                    env_scrub_verified = True
                    record["env_scrub_verified"] = True
                    record.pop("env_scrub_error", None)
                    return True
                last_detail = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
            except Exception as scrub_exc:  # noqa: BLE001
                last_detail = str(scrub_exc).strip()
            if "no longer active on the server" in last_detail:
                session_lost_on_server = True
                env_scrub_verified = True
                record["env_scrub_verified"] = True
                record["env_scrub_skipped_session_lost"] = True
                record.pop("env_scrub_error", None)
                return True
            if attempt + 1 < attempts:
                try:
                    runner.sessions()
                except Exception as refresh_exc:  # noqa: BLE001
                    print(
                        f"[ablator-colab] Note: session refresh before credential scrub retry failed: {refresh_exc}",
                        file=sys.stderr,
                    )
        env_scrub_verified = False
        record["env_scrub_verified"] = False
        record["env_scrub_error"] = (last_detail or "unverified scrub failure")[:200]
        print(
            f"[ablator-colab] CRITICAL: failed to verify removal of credential file {REMOTE_ENV_FILE} "
            f"on session {sess!r} ({record['env_scrub_error']}); HF_TOKEN may still be present on the VM! "
            f"Remove manually (`colab ssh -s {sess} -- 'rm -f {REMOTE_ENV_FILE}'`) or stop the VM (`colab stop -s {sess}`).",
            file=sys.stderr,
        )
        return False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal received_signal
        if received_signal is None:
            received_signal = signum
        if in_teardown:
            return
        raise KeyboardInterrupt(f"received signal {signum}")

    in_main = True
    prev_signals: dict[int, Any] = {}
    handled_sigs = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        handled_sigs.append(signal.SIGHUP)

    def _launch_and_monitor_driver(
        script_text: str,
        *,
        started_mono: float,
        initial_last_usage_check: float | None = None,
        snapshot_procs_file: str | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[int, bool]:
        _write_remote_file_via_ssh(runner, sess, REMOTE_DRIVER_SCRIPT, script_text, mode="700")
        driver_nonce_val = extra_env.get(REMOTE_DRIVER_NONCE_ENV) if extra_env else None
        launch_py = _build_remote_driver_launch_script(
            driver_script_path=REMOTE_DRIVER_SCRIPT,
            log_file=REMOTE_LOG_FILE,
            rc_file=REMOTE_RC_FILE,
            pid_file=REMOTE_PID_FILE,
            pid_meta_file=REMOTE_PID_META_FILE,
            snapshot_procs_file=snapshot_procs_file,
            extra_env=extra_env,
            launch_lock_file=REMOTE_LAUNCH_LOCK_FILE,
            launch_cancel_dir=REMOTE_LAUNCH_CANCEL_DIR,
        )
        launch = runner.ssh_run(sess, "python3 -", stdin_text=launch_py, timeout=60)
        if launch.returncode != 0:
            raise RuntimeError(
                f"Failed to launch remote driver (rc={launch.returncode}): {(launch.stderr or launch.stdout).strip()}"
            )
        return monitor_remote_job(
            runner,
            sess,
            local_log_path=local_log_path,
            poll_seconds=poll_seconds,
            start_balance_cu=usage_before.balance_cu,
            cu_budget=cu_budget,
            rate_cu_per_hour=usage_during.rate_cu_per_hour if usage_during else None,
            started_mono=started_mono,
            initial_last_usage_check=initial_last_usage_check,
            driver_nonce=driver_nonce_val,
        )

    try:
        try:
            for sig in handled_sigs:
                prev_signals[sig] = signal.signal(sig, _handle_signal)
        except ValueError:
            in_main = False

        print(
            f"[ablator-colab] Allocating {profile.name} "
            f"(colab new --gpu {profile.colab_gpu}{' --high-mem' if profile.high_mem else ''} -s {sess}; no fallback)..."
        )
        allocation_attempted = True
        job_started_mono = time.monotonic()
        try:
            runner.new_session(profile, sess)
        except BaseException as alloc_exc:
            alloc_err_l = str(alloc_exc).lower()
            if isinstance(alloc_exc, (subprocess.TimeoutExpired, KeyboardInterrupt)) or any(
                tok in alloc_err_l for tok in ("timeout", "timed out")
            ):
                alloc_may_still_be_inflight = True
            if "already exists" in alloc_err_l:
                record["allocation_already_exists_error"] = True
            raise
        allocated = True

        # Strict server-side & in-VM hardware validation (no silent downgrade / fallback).
        active_sessions = runner.sessions()
        matched_session = next((s for s in active_sessions if s.name == sess), None)
        validate_session_metadata(profile, matched_session)
        record["session_metadata"] = asdict(matched_session) if matched_session else None

        hw = runner.probe_hardware(sess)
        validate_remote_hardware(
            profile, hw, min_vram_mib_override=min_vram_mib, min_ram_gib_override=min_ram_gib
        )
        record["hardware"] = asdict(hw)

        usage_during = runner.usage()
        record["usage_allocated"] = asdict(usage_during)
        print(
            f"[ablator-colab] Verified hardware: {hw.gpu_name} ({hw.vram_mib} MiB VRAM), "
            f"RAM={hw.ram_gib:.1f} GiB, DiskAvail={hw.disk_avail_gib:.1f} GiB, "
            f"rate={usage_during.rate_cu_per_hour} CU/hr"
        )

        latest_known_rate: float | None = (
            usage_during.rate_cu_per_hour
            if usage_during.rate_cu_per_hour is not None and usage_during.rate_cu_per_hour > 0
            else None
        )
        latest_known_balance: float | None = usage_during.balance_cu
        transfer_unmeasurable_checks = 0

        def _check_pipeline_cu_budget(*, stage: str) -> bool:
            """Unthrottled CU budget check used at transfer boundaries (upload/download)."""
            nonlocal latest_known_rate, latest_known_balance, transfer_unmeasurable_checks
            if cu_budget is None:
                return False
            now = time.monotonic()
            spent: float | None = None
            cur_balance: float | None = None
            cur_rate = latest_known_rate
            try:
                cur = runner.usage()
                cur_balance = cur.balance_cu
                if cur.balance_cu is not None:
                    latest_known_balance = cur.balance_cu
                if cur.rate_cu_per_hour is not None and cur.rate_cu_per_hour > 0:
                    cur_rate = cur.rate_cu_per_hour
                    latest_known_rate = cur_rate
                if cur.balance_cu is not None and usage_before.balance_cu is not None:
                    spent = max(0.0, usage_before.balance_cu - cur.balance_cu)
            except Exception as exc:  # noqa: BLE001
                print(f"[ablator-colab] warning: CU budget check during {stage} failed: {exc}", file=sys.stderr)
            if spent is None and cur_rate is not None and cur_rate > 0:
                spent = max(0.0, ((now - job_started_mono) / 3600.0) * cur_rate)
            if spent is None:
                transfer_unmeasurable_checks += 1
                print(
                    f"[ablator-colab] WARNING: cannot measure CU spend during {stage} for --cu-budget "
                    f"(#{transfer_unmeasurable_checks}/3; balance={cur_balance}, rate={cur_rate})",
                    file=sys.stderr,
                )
                return transfer_unmeasurable_checks >= 3
            transfer_unmeasurable_checks = 0
            if spent >= cu_budget:
                print(
                    f"[ablator-colab] CU budget reached during {stage} ({spent:.2f} >= {cu_budget:.2f}).",
                    file=sys.stderr,
                )
                return True
            return False

        def _make_transfer_budget_guard(
            *,
            stage: str,
            recovery_mode: bool = False,
            pull_artifacts_mode: bool = False,
        ) -> tuple[Callable[[], bool] | None, float | None, float]:
            """Build ``(budget_check, timeout_seconds, poll_interval)`` for ``sync_up``/``pull_run_dir``."""
            nonlocal latest_known_rate, latest_known_balance
            if cu_budget is None:
                return None, None, 5.0

            if recovery_mode:
                base_cap = (
                    DEFAULT_BUDGET_RECOVERY_PULL_TIMEOUT_SECONDS
                    if pull_artifacts_mode
                    else DEFAULT_LIGHTWEIGHT_RECOVERY_PULL_TIMEOUT_SECONDS
                )
                min_cap = 10.0 if pull_artifacts_mode else 5.0
                rec_timeout = float(base_cap)
                if latest_known_rate is not None and latest_known_rate > 0:
                    total_budget_wall = (float(cu_budget) / float(latest_known_rate)) * 3600.0
                    rec_timeout = min(float(base_cap), max(min_cap, 0.05 * total_budget_wall))
                rec_extra_cap = min(1.0, max(0.05, 0.05 * float(cu_budget)))
                rec_start_balance: float | None = None
                try:
                    rec_u = runner.usage()
                    if rec_u.balance_cu is not None:
                        rec_start_balance = rec_u.balance_cu
                        latest_known_balance = rec_u.balance_cu
                    if rec_u.rate_cu_per_hour is not None and rec_u.rate_cu_per_hour > 0:
                        latest_known_rate = rec_u.rate_cu_per_hour
                except Exception:  # noqa: BLE001
                    rec_start_balance = None
                rec_deadline = time.monotonic() + rec_timeout
                rec_usage_interval = min(DEFAULT_TRANSFER_BUDGET_POLL_SECONDS, max(1.0, rec_timeout / 4.0))
                rec_last_check = time.monotonic()
                rec_unmeasurable = 0

                def _recovery_check() -> bool:
                    nonlocal rec_last_check, rec_unmeasurable, rec_start_balance, latest_known_balance
                    now = time.monotonic()
                    if now >= rec_deadline:
                        print(
                            f"[ablator-colab] Bounded recovery transfer timeout ({rec_timeout:.1f}s) reached "
                            f"during {stage} under --cu-budget.",
                            file=sys.stderr,
                        )
                        return True
                    if (now - rec_last_check) < rec_usage_interval:
                        return False
                    rec_last_check = now
                    try:
                        cur = runner.usage()
                        if cur.balance_cu is not None:
                            latest_known_balance = cur.balance_cu
                            if rec_start_balance is None:
                                rec_start_balance = cur.balance_cu
                            extra_spent = max(0.0, rec_start_balance - cur.balance_cu)
                            rec_unmeasurable = 0
                            if extra_spent >= rec_extra_cap:
                                print(
                                    f"[ablator-colab] Bounded recovery transfer CU cap reached during {stage} "
                                    f"(+{extra_spent:.2f} >= +{rec_extra_cap:.2f} CU).",
                                    file=sys.stderr,
                                )
                                return True
                            return False
                    except Exception as exc:  # noqa: BLE001
                        print(f"[ablator-colab] warning: recovery CU check failed: {exc}", file=sys.stderr)
                    rec_unmeasurable += 1
                    return rec_unmeasurable >= 3

                return _recovery_check, rec_timeout, min(5.0, rec_usage_interval)

            known_spent = 0.0
            if usage_before.balance_cu is not None and latest_known_balance is not None:
                known_spent = max(0.0, usage_before.balance_cu - latest_known_balance)
            elif latest_known_rate is not None and latest_known_rate > 0:
                known_spent = max(0.0, ((time.monotonic() - job_started_mono) / 3600.0) * latest_known_rate)
            rem_wall: float | None = None
            if latest_known_rate is not None and latest_known_rate > 0:
                rem_cu = max(0.0, float(cu_budget) - known_spent)
                rem_wall = max(0.0, (rem_cu / float(latest_known_rate)) * 3600.0)
            usage_interval = (
                min(DEFAULT_TRANSFER_BUDGET_POLL_SECONDS, max(1.0, rem_wall / 2.0))
                if rem_wall is not None
                else DEFAULT_TRANSFER_BUDGET_POLL_SECONDS
            )
            last_check = time.monotonic()

            def _active_check() -> bool:
                nonlocal last_check
                now = time.monotonic()
                if (now - last_check) < usage_interval:
                    return bool(
                        latest_known_balance is None
                        and latest_known_rate is not None
                        and latest_known_rate > 0
                        and ((now - job_started_mono) / 3600.0) * latest_known_rate >= cu_budget
                    )
                last_check = now
                return _check_pipeline_cu_budget(stage=stage)

            return _active_check, rem_wall, min(5.0, usage_interval)

        if cu_budget is not None:
            post_alloc_spent: float | None = None
            if usage_before.balance_cu is not None and usage_during.balance_cu is not None:
                post_alloc_spent = max(0.0, usage_before.balance_cu - usage_during.balance_cu)
            elif latest_known_rate is not None and latest_known_rate > 0:
                post_alloc_spent = max(0.0, ((time.monotonic() - job_started_mono) / 3600.0) * latest_known_rate)
            if post_alloc_spent is not None and post_alloc_spent >= cu_budget:
                budget_exceeded = True
                record["cu_budget_exceeded"] = True
                record["cu_budget_exceeded_stage"] = "post_allocation"
                print(
                    f"[ablator-colab] CU budget already reached after allocation "
                    f"({post_alloc_spent:.2f} >= {cu_budget:.2f}); skipping repository upload and stopping session.",
                    file=sys.stderr,
                )
                return 124

        print(f"[ablator-colab] Syncing repository to {REMOTE_REPO_DIR}...")
        up_check, up_timeout, up_poll = _make_transfer_budget_guard(stage="sync_up")
        try:
            _call_runner_transfer(
                runner.sync_up,
                repo_root,
                sess,
                remote_repo_dir=REMOTE_REPO_DIR,
                timeout=up_timeout,
                budget_check=up_check,
                poll_interval=up_poll,
            )
        except ColabBudgetExceededError as bud_exc:
            budget_exceeded = True
            record["cu_budget_exceeded"] = True
            record["cu_budget_exceeded_stage"] = "sync_up"
            record["error"] = str(bud_exc)
            print(f"[ablator-colab] {bud_exc}; stopping session.", file=sys.stderr)
            return 124
        if cu_budget is not None and _check_pipeline_cu_budget(stage="sync_up"):
            budget_exceeded = True
            record["cu_budget_exceeded"] = True
            record["cu_budget_exceeded_stage"] = "sync_up"
            print(
                "[ablator-colab] CU budget reached during repository upload; skipping remote job launch and stopping session.",
                file=sys.stderr,
            )
            return 124

        if detach:
            need_remote_token = bool(hf_token and (will_publish or hf_token_all_phases))
            if need_remote_token and hf_token:
                remote_env = {"HF_TOKEN": hf_token, "HUGGING_FACE_HUB_TOKEN": hf_token}
                remote_env_upload_attempted = True
                try:
                    _write_remote_env_file_via_ssh(
                        runner,
                        sess,
                        _format_env_file(remote_env),
                        upload_nonce=env_upload_nonce,
                    )
                except Exception:
                    _scrub_remote_env_file(retry_on_failure=True)
                    raise
            _write_remote_file_via_ssh(runner, sess, REMOTE_DRIVER_SCRIPT, driver_script, mode="700")

            if normalized_drive_dir:
                chk = runner.ssh_run(sess, "test -d /content/drive/MyDrive", timeout=30)
                if chk.returncode != 0:
                    print("[ablator-colab] Mounting Google Drive on Colab VM for lightweight artifact backup...")
                    runner.drivemount(sess, "/content/drive")

            setup_elapsed = max(0.0, time.monotonic() - job_started_mono)
            effective_pull_max = DEFAULT_PULL_IN_PROGRESS_MAX_SECONDS
            raw_budget_secs: float | None = None
            if cu_budget is not None and usage_during.rate_cu_per_hour and usage_during.rate_cu_per_hour > 0:
                raw_budget_secs = (float(cu_budget) / float(usage_during.rate_cu_per_hour)) * 3600.0 * 0.95
                # Cap pull_in_progress extension to at most 10% of the CU budget (or 1800s) and reserve it
                # so total VM wall time (setup + job + Drive flush + grace + pull extension) stays within --cu-budget.
                effective_pull_max = min(DEFAULT_PULL_IN_PROGRESS_MAX_SECONDS, max(60, int(raw_budget_secs * 0.10)))
            post_job_wait = float(max(effective_grace, effective_pull_max) if effective_self_unassign else 0)
            drive_copy_timeout = (
                (120.0 if cu_budget is not None else float(DEFAULT_DRIVE_BACKUP_TIMEOUT_SECONDS))
                if normalized_drive_dir
                else float(DEFAULT_DRIVE_BACKUP_TIMEOUT_SECONDS)
            )
            drive_flush_timeout = float(DEFAULT_DRIVE_FLUSH_TIMEOUT_SECONDS)
            drive_reserve = (drive_copy_timeout + drive_flush_timeout) if normalized_drive_dir else 30.0
            shutdown_margin = 90.0  # driver termination grace (30s) + unassign timeout (30s) + buffer
            reserve_secs = setup_elapsed + post_job_wait + drive_reserve + shutdown_margin
            wall_only_seconds = compute_effective_max_wall_seconds(
                max_wall_hours=max_wall_hours,
                cu_budget=None,
                rate_cu_per_hour=usage_during.rate_cu_per_hour,
                detach=True,
                strict_budget=False,
                reserve_seconds=reserve_secs,
            )
            effective_wall_seconds = compute_effective_max_wall_seconds(
                max_wall_hours=max_wall_hours,
                cu_budget=cu_budget,
                rate_cu_per_hour=usage_during.rate_cu_per_hour,
                detach=True,
                strict_budget=cu_budget is not None,
                reserve_seconds=reserve_secs,
            )
            max_wall_bound_by_budget = bool(
                cu_budget is not None
                and effective_wall_seconds is not None
                and (wall_only_seconds is None or effective_wall_seconds < wall_only_seconds - 1e-6)
            )
            # Full CU budget deadline BEFORE subtracting post_job_wait so a publish failure near
            # max_wall_seconds still retains its reserved recovery transfer window without exceeding --cu-budget.
            budget_hard_wall_seconds: float | None = None
            if cu_budget is not None and effective_wall_seconds is not None:
                budget_hard_wall_seconds = effective_wall_seconds + post_job_wait
                if raw_budget_secs is not None:
                    budget_hard_wall_seconds = min(
                        budget_hard_wall_seconds,
                        max(effective_wall_seconds, raw_budget_secs - setup_elapsed - drive_reserve - shutdown_margin),
                    )
            min_recovery_hold = 1800.0
            hard_ceil_hold = max(0.0, (23.75 * 3600.0) - setup_elapsed)
            base_hold = max(0.0, (MAX_DETACH_WALL_HOURS * 3600.0) - setup_elapsed - 300.0)
            if effective_wall_seconds is not None:
                base_hold = min(hard_ceil_hold, max(base_hold, effective_wall_seconds + min_recovery_hold))
            recovery_hold_seconds = (
                base_hold
                if ((not effective_self_unassign and not discard_artifacts) or (will_publish and cu_budget is None))
                else 0.0
            )
            record["max_wall_seconds"] = effective_wall_seconds
            record["max_wall_bound_by_budget"] = max_wall_bound_by_budget
            record["budget_hard_wall_seconds"] = budget_hard_wall_seconds
            record["pull_in_progress_max_seconds"] = effective_pull_max
            record["drive_backup_timeout_seconds"] = drive_copy_timeout
            record["drive_flush_timeout_seconds"] = drive_flush_timeout
            kernel_runner_script = build_remote_kernel_runner_script(
                remote_run_dir=f"{REMOTE_REPO_DIR}/{run_rel_dir}",
                session_name=sess,
                self_unassign=effective_self_unassign,
                self_unassign_grace_seconds=effective_grace,
                pull_in_progress_max_seconds=effective_pull_max,
                drive_backup_timeout_seconds=drive_copy_timeout,
                drive_flush_timeout_seconds=drive_flush_timeout,
                max_wall_seconds=effective_wall_seconds,
                budget_hard_wall_seconds=budget_hard_wall_seconds,
                recovery_hold_seconds=recovery_hold_seconds,
                drive_backup_dir=normalized_drive_dir,
                will_publish=will_publish,
                discard_artifacts=discard_artifacts,
                cu_budget_enforced=cu_budget is not None,
                max_wall_bound_by_budget=max_wall_bound_by_budget,
            )
            _write_remote_file_via_ssh(runner, sess, REMOTE_KERNEL_RUNNER, kernel_runner_script, mode="700")

            print(f"[ablator-colab] Starting Jupyter-kernel background job on {sess}...")
            kernel_launch_attempted = True
            remote_pid = runner.launch_kernel_runner(
                sess,
                runner_path=REMOTE_KERNEL_RUNNER,
                handshake_timeout=effective_handshake_timeout,
            )
            record["remote_pid"] = remote_pid
            record["detached_at"] = datetime.now(timezone.utc).isoformat()
            record["session_stopped"] = False
            detached_successfully = True

            wall_desc = f"{effective_wall_seconds / 3600.0:.2f}h" if effective_wall_seconds is not None else "none"
            print(f"[ablator-colab] Detached successfully (session={sess}, remote_pid={remote_pid}).")
            print(
                f"[ablator-colab] Safe to shut down or sleep this host: Colab Jupyter kernel will continue running "
                f"(max_wall={wall_desc}, self_unassign={effective_self_unassign})."
            )
            if normalized_drive_dir:
                print(f"[ablator-colab] Lightweight backup target: {normalized_drive_dir}/{sess}")
            print(f"[ablator-colab] Local session record: {session_record_path}")
            print(f"[ablator-colab] Check status: ./run_colab.sh status --session {sess}")
            print(f"[ablator-colab] Reattach log: ./run_colab.sh attach --session {sess}")
            print(f"[ablator-colab] Manual stop : ./run_colab.sh stop --session {sess}")
            return 0

        phase_a_succeeded = False
        publish_succeeded = False

        if two_phase_token_isolation and hf_token:
            # Phase A: run all model / trust_remote_code / eval / report phases WITHOUT HF_TOKEN on the VM.
            pre_driver = build_remote_driver_script(
                model=model,
                run_rel_dir=run_rel_dir,
                run_sh_args=run_sh_args,
                capability_tasks=capability_tasks,
                capability_limit=capability_limit,
                capability_purpose=capability_purpose,
                capability_backend=capability_backend,
                capability_batch_size=capability_batch_size,
                capability_args=capability_args,
                reasoning_effort=reasoning_effort,
                trust_remote_code=trust_remote_code,
                setup_mode=setup_mode,
                torch_backend=torch_backend,
                no_publish=no_publish,
                publish_repo=publish_repo,
                publish_public=publish_public,
                hf_token_all_phases=False,
                skip_publish_stage=True,
                source_commit=source_commit,
                source_checkout_state=source_checkout_state,
            )
            phase_a_nonce = secrets.token_hex(16)
            active_driver_nonce = phase_a_nonce
            active_driver_label = "Phase A driver"
            active_driver_prefix = "driver"
            active_driver_stop_verified = False
            active_driver_launched = True
            print(f"[ablator-colab] Remote job started (token-isolated pre-publish); streaming log to {local_log_path}...")
            try:
                job_rc, budget_exceeded = _launch_and_monitor_driver(
                    pre_driver,
                    started_mono=job_started_mono,
                    snapshot_procs_file=REMOTE_PRE_PHASE_A_PROCS_FILE,
                    extra_env={REMOTE_DRIVER_NONCE_ENV: phase_a_nonce},
                )
            except Exception as phase_a_exc:  # noqa: BLE001
                record["monitor_error"] = str(phase_a_exc)
                session_lost_on_server = "no longer active on the server" in str(phase_a_exc)
                print(
                    f"[ablator-colab] ERROR while monitoring Phase A: {phase_a_exc}"
                    + (
                        "; session is no longer active on server."
                        if session_lost_on_server
                        else "; verifying Phase A stop and attempting artifact recovery."
                    ),
                    file=sys.stderr,
                )
                job_rc = 1
                budget_exceeded = False
            if job_rc == 0:
                phase_a_succeeded = True
            if job_rc == 0 and not budget_exceeded:
                # Route ANY Phase B setup/reap/upload/launch/monitor failure into artifact recovery
                # instead of jumping to teardown and destroying completed Phase A model weights.
                phase_a_reap_confirmed = False
                phase_b_env_uploaded = False
                phase_b_launched = False
                phase_b_nonce = secrets.token_hex(16)

                def _stop_phase_b_verified() -> bool:
                    if not phase_b_launched:
                        return True
                    return _stop_driver_verified(
                        phase_b_nonce,
                        phase_label="Phase B publish driver",
                        record_prefix="phase_b",
                    )

                def _scrub_phase_b_env() -> None:
                    if phase_b_env_uploaded:
                        _scrub_remote_env_file(retry_on_failure=True)

                try:
                    # Enforce --cu-budget BEFORE uploading HF_TOKEN or launching Phase B so a run that
                    # finished Phase A past its cap does not proceed to publish.
                    if cu_budget is not None:
                        cur_rate = usage_during.rate_cu_per_hour if usage_during else None
                        pre_b_spent: float | None = None
                        try:
                            cur_u = runner.usage()
                            if cur_u.rate_cu_per_hour is not None and cur_u.rate_cu_per_hour > 0:
                                cur_rate = cur_u.rate_cu_per_hour
                            if cur_u.balance_cu is not None and usage_before.balance_cu is not None:
                                pre_b_spent = max(0.0, usage_before.balance_cu - cur_u.balance_cu)
                        except Exception as u_exc:  # noqa: BLE001
                            print(f"[ablator-colab] warning: pre-publish CU check failed: {u_exc}", file=sys.stderr)
                        if pre_b_spent is None and cur_rate is not None and cur_rate > 0:
                            pre_b_spent = max(0.0, ((time.monotonic() - job_started_mono) / 3600.0) * cur_rate)
                        if pre_b_spent is not None and pre_b_spent >= cu_budget:
                            print(
                                f"[ablator-colab] CU budget reached before [7] publish "
                                f"({pre_b_spent:.2f} >= {cu_budget:.2f}); skipping publish and recovering weights.",
                                file=sys.stderr,
                            )
                            job_rc = 124
                            budget_exceeded = True
                            record.setdefault("cu_budget_exceeded_stage", "pre_publish")
                            # Verify no surviving Phase A child is still writing before recovery pull.
                            _stop_driver_verified(
                                phase_a_nonce, phase_label="Phase A driver", record_prefix="driver"
                            )

                    if not budget_exceeded:
                        # Fail-closed descendant cleanup via pure-Python /proc inspection: kills and verifies
                        # exit of processes attributable to Phase A (validated PID/starttime tree OR unique
                        # launch nonce in /proc/<pid>/environ) BEFORE uploading HF_TOKEN, without touching
                        # unrelated Colab services, reused PIDs, or interactive user shells.
                        reap_py = _build_remote_phase_a_reap_script(
                            driver_nonce=phase_a_nonce,
                            launch_lock_file=REMOTE_LAUNCH_LOCK_FILE,
                            launch_cancel_dir=REMOTE_LAUNCH_CANCEL_DIR,
                        )
                        try:
                            reap_proc = runner.ssh_run(sess, "python3 -", stdin_text=reap_py, timeout=45)
                        except Exception as reap_exc:
                            detail = str(reap_exc).strip()
                            if "no longer active on the server" in detail:
                                session_lost_on_server = True
                            else:
                                driver_stop_unverified = True
                                unverified_stop_label = "Phase A driver"
                                record["driver_stop_verified"] = False
                                record["driver_stop_error"] = detail[:200]
                            raise RuntimeError(
                                f"Refusing to upload HF_TOKEN because Phase A descendant cleanup could not be "
                                f"confirmed ({detail[:200]})"
                            ) from reap_exc
                        reap_stdout = reap_proc.stdout or ""
                        if reap_proc.returncode != 0 or "__ABLATOR_REAP_CLEAN__" not in reap_stdout:
                            detail = (reap_proc.stderr or reap_stdout or f"rc={reap_proc.returncode}").strip()
                            if "no longer active on the server" in detail:
                                session_lost_on_server = True
                            else:
                                driver_stop_unverified = True
                                unverified_stop_label = "Phase A driver"
                                record["driver_stop_verified"] = False
                                record["driver_stop_error"] = detail[:200]
                            raise RuntimeError(
                                f"Refusing to upload HF_TOKEN because Phase A descendant cleanup could not be "
                                f"confirmed ({detail[:200]})"
                            )
                        phase_a_reap_confirmed = True
                        active_driver_stop_verified = True
                        for line in reap_stdout.splitlines():
                            if line.startswith("__ABLATOR_REAP_CLEAN__"):
                                payload_s = line[len("__ABLATOR_REAP_CLEAN__") :].strip()
                                if payload_s:
                                    try:
                                        reap_info = json.loads(payload_s)
                                        record["phase_a_reap"] = reap_info
                                        if reap_info.get("reaped"):
                                            print(
                                                f"[ablator-colab] Reaped Phase A residual processes before publish: "
                                                f"{reap_info['reaped']}"
                                            )
                                        if reap_info.get("other_new"):
                                            print(
                                                f"[ablator-colab] Note: {len(reap_info['other_new'])} unrelated new "
                                                f"process(es) observed on VM during Phase A (left untouched): "
                                                f"{reap_info['other_new'][:10]}",
                                                file=sys.stderr,
                                            )
                                    except json.JSONDecodeError:
                                        pass
                                break
                        # Phase B: deliver HF_TOKEN strictly after earlier phases and descendants have exited.
                        # Mark uploaded BEFORE writing so any timeout/failure after partial creation still scrubs
                        # REMOTE_ENV_FILE on the VM (critical if the session is later retained for recovery).
                        remote_env = {"HF_TOKEN": hf_token, "HUGGING_FACE_HUB_TOKEN": hf_token}
                        remote_env_upload_attempted = True
                        phase_b_env_uploaded = True
                        _write_remote_env_file_via_ssh(
                            runner,
                            sess,
                            _format_env_file(remote_env),
                            upload_nonce=env_upload_nonce,
                        )
                        pub_driver = build_remote_driver_script(
                            model=model,
                            run_rel_dir=run_rel_dir,
                            run_sh_args=run_sh_args,
                            reasoning_effort=reasoning_effort,
                            trust_remote_code=trust_remote_code,
                            setup_mode=setup_mode,
                            torch_backend=torch_backend,
                            no_publish=False,
                            publish_repo=publish_repo,
                            publish_public=publish_public,
                            publish_only_stage=True,
                            source_commit=source_commit,
                            source_checkout_state=source_checkout_state,
                        )
                        print("[ablator-colab] Delivering HF_TOKEN for isolated [7] publish stage...")
                        active_driver_nonce = phase_b_nonce
                        active_driver_label = "Phase B publish driver"
                        active_driver_prefix = "phase_b"
                        active_driver_stop_verified = False
                        active_driver_launched = True
                        active_token_driver_nonce = phase_b_nonce
                        token_driver_stop_verified = False
                        phase_b_launched = True
                        token_driver_launched = True
                        # Pass initial_last_usage_check=-inf so Phase B immediately checks combined CU budget using
                        # the original job_started_mono even on hosts with uptime < usage_poll_seconds.
                        job_rc, budget_exceeded = _launch_and_monitor_driver(
                            pub_driver,
                            started_mono=job_started_mono,
                            initial_last_usage_check=float("-inf"),
                            extra_env={REMOTE_DRIVER_NONCE_ENV: phase_b_nonce},
                        )
                        # If [7] publish itself exited 0, the upload already succeeded on Hub even if the
                        # completion budget check noticed the cap was reached — do NOT waste CU re-pulling weights.
                        # Always verify Phase B descendants have exited before pulling artifacts so no surviving
                        # writer races pull_run_dir (and no token-bearing child survives on a retained/unstopped VM).
                        publish_succeeded = job_rc == 0
                        _stop_phase_b_verified()
                        if not publish_succeeded:
                            _scrub_phase_b_env()
                except Exception as phase_b_exc:  # noqa: BLE001
                    record["phase_b_error"] = str(phase_b_exc)
                    if "no longer active on the server" in str(phase_b_exc):
                        session_lost_on_server = True
                    print(
                        f"[ablator-colab] ERROR during isolated [7] publish stage: {phase_b_exc}"
                        + (
                            "; session is no longer active on server."
                            if session_lost_on_server
                            else "; stopping remote publish driver and falling back to local weight recovery."
                        ),
                        file=sys.stderr,
                    )
                    if not session_lost_on_server:
                        if not phase_a_reap_confirmed and not phase_b_launched and not driver_stop_unverified:
                            driver_stop_unverified = True
                            unverified_stop_label = "Phase A driver"
                            record["driver_stop_verified"] = False
                            record["driver_stop_error"] = str(phase_b_exc)[:200]
                        _stop_phase_b_verified()
                        _scrub_phase_b_env()
                    job_rc = 1
                    publish_succeeded = False
            else:
                # Phase A ended non-zero, hit budget cutoff, or errored during monitoring; verify full stop
                # before pulling artifacts so no concurrent writer races pull_run_dir.
                _stop_driver_verified(phase_a_nonce, phase_label="Phase A driver", record_prefix="driver")
        else:
            need_remote_token = bool(hf_token and (will_publish or hf_token_all_phases))
            if need_remote_token and hf_token:
                remote_env = {"HF_TOKEN": hf_token, "HUGGING_FACE_HUB_TOKEN": hf_token}
                remote_env_upload_attempted = True
                try:
                    _write_remote_env_file_via_ssh(
                        runner,
                        sess,
                        _format_env_file(remote_env),
                        upload_nonce=env_upload_nonce,
                    )
                except Exception:
                    _scrub_remote_env_file(retry_on_failure=True)
                    raise
            single_nonce = secrets.token_hex(16)
            active_driver_nonce = single_nonce
            active_driver_label = "remote driver"
            active_driver_prefix = "driver"
            active_driver_stop_verified = False
            active_driver_launched = True
            if need_remote_token:
                active_token_driver_nonce = single_nonce
                token_driver_stop_verified = False
                token_driver_launched = True
            print(f"[ablator-colab] Remote job started; streaming log to {local_log_path}...")
            try:
                job_rc, budget_exceeded = _launch_and_monitor_driver(
                    driver_script,
                    started_mono=job_started_mono,
                    extra_env={REMOTE_DRIVER_NONCE_ENV: single_nonce},
                )
            except Exception as mon_exc:  # noqa: BLE001
                record["monitor_error"] = str(mon_exc)
                session_lost_on_server = "no longer active on the server" in str(mon_exc)
                print(
                    f"[ablator-colab] ERROR while monitoring remote job: {mon_exc}"
                    + (
                        "; session is no longer active on server."
                        if session_lost_on_server
                        else "; verifying remote driver stop and attempting artifact recovery."
                    ),
                    file=sys.stderr,
                )
                job_rc = 1
                budget_exceeded = False
            publish_succeeded = bool(will_publish and job_rc == 0)
            # Always verify single-phase driver and descendants have fully exited (TERM -> KILL)
            # before pulling artifacts so no surviving background writer races pull_run_dir (and
            # any token-bearing descendants are reaped even after rc=0).
            _stop_driver_verified(single_nonce, phase_label="remote driver", record_prefix="driver")
            if need_remote_token and (job_rc != 0 or budget_exceeded):
                _scrub_remote_env_file(retry_on_failure=True)

        record["remote_exit_code"] = job_rc
        record["cu_budget_exceeded"] = budget_exceeded
        if budget_exceeded:
            record.setdefault("cu_budget_exceeded_stage", "monitor")
        record["publish_succeeded"] = publish_succeeded

        if session_lost_on_server:
            record["session_lost_on_server"] = True
            record["pull_skipped_session_lost"] = True
            print(
                f"[ablator-colab] WARNING: session {sess!r} is no longer active on the server before artifact "
                "pull could complete; local run artifacts were NOT retrieved.",
                file=sys.stderr,
            )
            return 124 if budget_exceeded else (job_rc if job_rc != 0 else 1)

        if driver_stop_unverified:
            record["recovery_skipped_unverified_stop"] = True
            if phase_b_stop_unverified:
                record["recovery_skipped_unverified_phase_b_stop"] = True
            if not budget_exceeded and not publish_succeeded and not discard_artifacts:
                preserve_for_pull_recovery = True
                record["session_preserved_for_pull_recovery"] = True
                print(
                    f"[ablator-colab] CRITICAL: could not confirm {unverified_stop_label} stopped on {sess!r}; "
                    f"skipping concurrent artifact pull and preserving session {sess!r} for manual intervention "
                    f"(verify/stop remote process, pull artifacts, then run: colab stop -s {sess}).",
                    file=sys.stderr,
                )
            elif budget_exceeded:
                if not publish_succeeded and not discard_artifacts:
                    record["unpublished_weights_lost_on_budget_stop"] = True
                print(
                    f"[ablator-colab] CRITICAL: --cu-budget was exceeded and {unverified_stop_label} stop could "
                    f"not be verified; skipping concurrent artifact pull and stopping session {sess!r} to honor "
                    "--cu-budget.",
                    file=sys.stderr,
                )
            else:
                action_note = (
                    f"leaving session {sess!r} retained due to --keep-session"
                    if keep_session
                    else f"stopping session {sess!r}"
                )
                print(
                    f"[ablator-colab] WARNING: could not confirm {unverified_stop_label} stopped on {sess!r}; "
                    f"skipping concurrent artifact pull and {action_note} "
                    "(no unpublished weights require VM retention).",
                    file=sys.stderr,
                )
            return 124 if (budget_exceeded and job_rc == 0) else (job_rc if job_rc != 0 else 1)

        remote_run_dir = f"{REMOTE_REPO_DIR}/{run_rel_dir}"
        if cu_budget is not None and not budget_exceeded and _check_pipeline_cu_budget(stage="pre_pull"):
            budget_exceeded = True
            record["cu_budget_exceeded"] = True
            record["cu_budget_exceeded_stage"] = "pre_pull"
        # Even when --cu-budget stopped [7] publish after Phase A (or export) succeeded, still pull
        # exported weights locally before stopping the VM so completed GPU compute is not silently lost.
        has_unpublished_weights = bool(
            not publish_succeeded
            and not discard_artifacts
            and (
                phase_a_succeeded
                or (job_rc == 0 and not will_publish)
                or (_probe_remote_exported_artifacts(runner, sess, remote_run_dir) is not False)
            )
        )

        if has_unpublished_weights and not effective_pull_artifacts and (not keep_session or budget_exceeded):
            effective_pull_artifacts = True
            record["pull_artifacts"] = True
            record["pull_upgraded_after_publish_failure"] = True
            print(
                f"[ablator-colab] WARNING: exported weights were NOT published to Hugging Face "
                f"(rc={job_rc}, budget_exceeded={budget_exceeded}); "
                "upgrading local pull to include exported model weights so compute is not lost.",
                file=sys.stderr,
            )

        print(
            f"[ablator-colab] Pulling run artifacts to {local_run_dir} "
            f"(pull_artifacts={effective_pull_artifacts})..."
        )

        def _mark_pull_budget_exceeded(stage_name: str) -> None:
            nonlocal budget_exceeded
            budget_exceeded = True
            record["cu_budget_exceeded"] = True
            record.setdefault("cu_budget_exceeded_stage", stage_name)
            if stage_name == "pull_run_dir_recovery":
                record["bounded_weight_recovery_budget_exceeded"] = True

        def _run_pull_attempts(
            *,
            pull_artifacts_flag: bool,
            recovery_mode: bool,
            stage: str,
        ) -> tuple[bool, Exception | None]:
            attempts = 3 if pull_artifacts_flag else 1
            p_check, p_timeout, p_poll = _make_transfer_budget_guard(
                stage=stage,
                recovery_mode=recovery_mode,
                pull_artifacts_mode=pull_artifacts_flag,
            )
            p_deadline = (time.monotonic() + float(p_timeout)) if p_timeout is not None else None
            last_exc: Exception | None = None
            for attempt in range(attempts):
                attempt_timeout = max(0.0, p_deadline - time.monotonic()) if p_deadline is not None else None
                try:
                    _call_runner_transfer(
                        runner.pull_run_dir,
                        remote_run_dir,
                        local_run_dir,
                        sess,
                        pull_artifacts=pull_artifacts_flag,
                        timeout=attempt_timeout,
                        budget_check=p_check,
                        poll_interval=p_poll,
                    )
                    return True, None
                except ColabBudgetExceededError as bud_exc:
                    last_exc = bud_exc
                    _mark_pull_budget_exceeded(stage)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if p_deadline is not None and time.monotonic() >= p_deadline:
                        _mark_pull_budget_exceeded(stage)
                        break
                    if cu_budget is not None and not recovery_mode and _check_pipeline_cu_budget(stage=stage):
                        _mark_pull_budget_exceeded(stage)
                        break
                    if recovery_mode and p_check is not None and p_check():
                        _mark_pull_budget_exceeded(stage)
                        break
                    if attempt + 1 < attempts:
                        print(
                            f"[ablator-colab] Pull attempt {attempt + 1}/{attempts} failed ({exc}); "
                            "refreshing Colab proxy token and retrying...",
                            file=sys.stderr,
                        )
                        try:
                            runner.sessions()
                        except Exception as refresh_exc:  # noqa: BLE001
                            print(
                                f"[ablator-colab] Note: session refresh before pull retry failed: {refresh_exc}",
                                file=sys.stderr,
                            )
                        if poll_seconds > 0:
                            sleep_s = min(3.0, poll_seconds)
                            if p_deadline is not None:
                                sleep_s = min(sleep_s, max(0.0, p_deadline - time.monotonic()))
                            if sleep_s > 0:
                                time.sleep(sleep_s)
            return False, last_exc

        pull_recovery_mode = bool(budget_exceeded)
        initial_bounded_weight_recovery = bool(
            pull_recovery_mode and has_unpublished_weights and effective_pull_artifacts and not discard_artifacts
        )
        if initial_bounded_weight_recovery:
            record["bounded_weight_recovery_attempted"] = True
        max_pull_attempts = 3 if effective_pull_artifacts else 1
        pull_ok, last_pull_exc = _run_pull_attempts(
            pull_artifacts_flag=effective_pull_artifacts,
            recovery_mode=pull_recovery_mode,
            stage="pull_run_dir_recovery" if initial_bounded_weight_recovery else "pull_run_dir",
        )
        if cu_budget is not None and not budget_exceeded and _check_pipeline_cu_budget(stage="pull_run_dir"):
            _mark_pull_budget_exceeded("pull_run_dir")

        # If --cu-budget was crossed during/after an initial under-budget pull while unpublished exported
        # weights still need to be pulled (either because --keep-session skipped weights on the initial pull
        # or because the tight remaining normal budget cut the weight pull short), transition ONCE to a
        # bounded weight recovery pull before stopping the VM so completed GPU compute is not lost.
        if (
            not pull_recovery_mode
            and budget_exceeded
            and has_unpublished_weights
            and not discard_artifacts
            and (not pull_ok or not effective_pull_artifacts)
        ):
            upgraded_from_lightweight = not effective_pull_artifacts
            effective_pull_artifacts = True
            max_pull_attempts = 3
            record["pull_artifacts"] = True
            if upgraded_from_lightweight:
                record["pull_upgraded_after_budget_override"] = True
            record["bounded_weight_recovery_attempted"] = True
            print(
                f"[ablator-colab] WARNING: --cu-budget was reached during pull while unpublished exported weights "
                f"remain on {sess!r}; attempting a bounded recovery pull of exported weights before stopping the VM.",
                file=sys.stderr,
            )
            pull_ok, last_pull_exc = _run_pull_attempts(
                pull_artifacts_flag=True,
                recovery_mode=True,
                stage="pull_run_dir_recovery",
            )

        if not pull_ok and last_pull_exc is not None:
            record["pull_error"] = str(last_pull_exc)
            print(f"[ablator-colab] WARNING: failed to pull remote run_dir: {last_pull_exc}", file=sys.stderr)
            if has_unpublished_weights and effective_pull_artifacts and not discard_artifacts:
                if not budget_exceeded:
                    preserve_for_pull_recovery = True
                    record["session_preserved_for_pull_recovery"] = True
                    print(
                        f"[ablator-colab] CRITICAL: exported weights are NOT on Hugging Face and all {max_pull_attempts} "
                        f"pull attempts failed. Keeping session {sess!r} alive so weights are not destroyed; "
                        f"recover manually and then stop with: colab stop -s {sess}",
                        file=sys.stderr,
                    )
                else:
                    record["unpublished_weights_lost_on_budget_stop"] = True
                    print(
                        f"[ablator-colab] CRITICAL: --cu-budget was exceeded and recovery pull did not complete; "
                        f"stopping session {sess!r} to honor --cu-budget — unpublished model "
                        "weights on the VM were NOT recovered!",
                        file=sys.stderr,
                    )
            if job_rc == 0:
                job_rc = 124 if budget_exceeded else 1
        record["cu_budget_exceeded"] = budget_exceeded
        return 124 if (budget_exceeded and job_rc == 0) else job_rc
    except KeyboardInterrupt:
        record["interrupted"] = True
        if received_signal is not None:
            return 128 + received_signal
        return 130
    except Exception as exc:  # noqa: BLE001 - top-level session boundary must always run finally cleanup
        record["error"] = str(exc)
        print(f"[ablator-colab] ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        # Defer SIGINT, SIGTERM, and SIGHUP atomically before teardown starts so a second signal cannot leak the VM.
        in_teardown = True
        prev_sigint = None
        if in_main:
            prev_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
            for sig in handled_sigs:
                signal.signal(sig, signal.SIG_IGN)
        try:
            if detached_successfully:
                _write_session_record(session_record_path, record, repo_root=repo_root)
            else:
                should_stop_sess = allocated
                indeterminate_orphan = False
                if not should_stop_sess and allocation_attempted:
                    # Reconcile server-side state in case `colab new` timed out, failed mid-retry, or was interrupted
                    # after creating the VM. Auto-generated names carry a fresh 32-bit random nonce so ownership is
                    # unambiguous; explicit user-supplied `--session` names cannot be distinguished from a concurrent
                    # client after a failed allocation, so they are reported for manual reconciliation instead of stopped.
                    lookup_ok = False
                    found_orphan = False
                    last_lookup_err: Exception | None = None
                    max_checks = 3 if alloc_may_still_be_inflight else 2
                    for attempt in range(max_checks):
                        try:
                            if any(s.name == sess for s in runner.sessions()):
                                found_orphan = True
                                lookup_ok = True
                                break
                            lookup_ok = True
                            if not alloc_may_still_be_inflight:
                                break
                        except Exception as exc:  # noqa: BLE001
                            last_lookup_err = exc
                        if attempt + 1 < max_checks and poll_seconds > 0:
                            time.sleep(min(2.0, poll_seconds))
                    if explicit_session_name:
                        if lookup_ok and found_orphan:
                            record["ambiguous_orphan_detected"] = True
                            record["ambiguous_orphan_manual_stop_required"] = True
                            print(
                                f"[ablator-colab] CRITICAL: allocation of explicit session {sess!r} failed/timed out "
                                f"and a session named {sess!r} is now active on the server. Because --session was "
                                "explicitly supplied, ownership cannot be distinguished from a concurrent client; "
                                f"NOT stopping automatically. Inspect with `colab sessions` and stop if created by "
                                f"this run: colab stop -s {sess}",
                                file=sys.stderr,
                            )
                        elif not lookup_ok:
                            record["orphan_check_error"] = str(last_lookup_err)
                            record["ambiguous_orphan_manual_stop_required"] = True
                            print(
                                f"[ablator-colab] CRITICAL: allocation of explicit session {sess!r} failed/timed out "
                                f"and `colab sessions` check failed ({last_lookup_err}); NOT issuing blind stop for an "
                                f"explicitly named session. Verify with `colab sessions` and stop if orphaned: colab stop -s {sess}",
                                file=sys.stderr,
                            )
                        elif alloc_may_still_be_inflight:
                            record["ambiguous_orphan_manual_stop_required"] = True
                            print(
                                f"[ablator-colab] CRITICAL: allocation of explicit session {sess!r} timed out/interrupted "
                                "while provisioning may still be in flight; NOT issuing blind stop for an explicitly named "
                                f"session. Verify shortly with `colab sessions` and stop if created by this run: colab stop -s {sess}",
                                file=sys.stderr,
                            )
                    elif lookup_ok and found_orphan:
                        record["orphaned_allocation_detected"] = True
                        if keep_session:
                            print(
                                f"[ablator-colab] WARNING: --keep-session set and session {sess!r} appears active on "
                                f"server despite allocation error; stop with: colab stop -s {sess}",
                                file=sys.stderr,
                            )
                        else:
                            should_stop_sess = True
                    elif not lookup_ok:
                        indeterminate_orphan = True
                        record["orphan_check_error"] = str(last_lookup_err)
                        print(
                            f"[ablator-colab] WARNING: could not verify whether timed-out/failed allocation {sess!r} "
                            f"exists on server ({last_lookup_err}); check `colab sessions` and stop with: colab stop -s {sess}",
                            file=sys.stderr,
                        )
                        if not keep_session:
                            should_stop_sess = True
                    elif alloc_may_still_be_inflight:
                        # Server provisioning may finish slightly after a client-side timeout or Ctrl-C; attempt an
                        # idempotent stop anyway so a late-arriving VM does not bill unattended.
                        indeterminate_orphan = True
                        record["orphan_inflight_stop_attempted"] = True
                        if keep_session:
                            print(
                                f"[ablator-colab] WARNING: allocation {sess!r} timed out/interrupted while --keep-session "
                                f"is set; check `colab sessions` and stop with: colab stop -s {sess}",
                                file=sys.stderr,
                            )
                        else:
                            should_stop_sess = True

                if should_stop_sess:
                    kernel_launch_unconfirmed = bool(kernel_launch_attempted and not detached_successfully)
                    if kernel_launch_unconfirmed:
                        record["kernel_launch_unconfirmed"] = True
                    retain_session = (keep_session or preserve_for_pull_recovery) and not budget_exceeded
                    if retain_session:
                        # Verify any uploaded credential file is removed AND any interrupted active
                        # driver (token-bearing or tokenless) has stopped before leaving the session running.
                        if remote_env_upload_attempted and env_scrub_verified is not True:
                            _scrub_remote_env_file(retry_on_failure=True)
                        if (
                            active_driver_launched
                            and not active_driver_stop_verified
                            and active_driver_nonce is not None
                            and not driver_stop_unverified
                        ):
                            _stop_driver_verified(
                                active_driver_nonce,
                                phase_label=active_driver_label,
                                record_prefix=active_driver_prefix,
                            )
                        token_driver_unverified = bool(
                            (token_driver_launched and not token_driver_stop_verified) or kernel_launch_unconfirmed
                        )
                        active_driver_unverified = bool(active_driver_launched and not active_driver_stop_verified)
                        if remote_env_upload_attempted and (env_scrub_verified is not True or token_driver_unverified):
                            record["token_possibly_resident"] = True
                            print(
                                f"[ablator-colab] CRITICAL SECURITY WARNING: HF_TOKEN may still be resident on "
                                f"retained session {sess!r} (env_scrub_verified={env_scrub_verified}, "
                                f"token_driver_stop_verified={not token_driver_unverified}, "
                                f"kernel_launch_unconfirmed={kernel_launch_unconfirmed}). Scrub {REMOTE_ENV_FILE}, "
                                f"rotate the token if compromised, and stop with: colab stop -s {sess}",
                                file=sys.stderr,
                            )
                        elif active_driver_unverified:
                            record["active_driver_possibly_running"] = True
                            print(
                                f"[ablator-colab] WARNING: could not confirm {active_driver_label} stopped on "
                                f"retained session {sess!r}; remote job may still be running and mutating artifacts. "
                                f"Inspect processes or stop with: colab stop -s {sess}",
                                file=sys.stderr,
                            )
                        if keep_session:
                            print(
                                f"[ablator-colab] --keep-session set; session {sess!r} left running. "
                                f"Remember to stop it with: colab stop -s {sess}",
                                file=sys.stderr,
                            )
                    else:
                        if keep_session and budget_exceeded:
                            record["keep_session_overridden_by_budget"] = True
                            print(
                                f"[ablator-colab] --cu-budget was exceeded; overriding --keep-session and stopping "
                                f"session {sess!r} to prevent further CU spend.",
                                file=sys.stderr,
                            )
                        # If launch/execution aborted after credential upload before remote driver finished
                        # (including failed detached kernel launch), scrub credentials BEFORE stopping so a
                        # failed stop cannot leave HF_TOKEN behind on the VM.
                        if (
                            remote_env_upload_attempted
                            and env_scrub_verified is not True
                            and record.get("remote_exit_code") is None
                        ):
                            _scrub_remote_env_file(retry_on_failure=True)
                        print(f"[ablator-colab] Stopping Colab session {sess!r}...")
                        try:
                            stopped = runner.stop_session(sess)
                        except Exception as stop_exc:  # noqa: BLE001
                            stopped = False
                            record["session_stop_error"] = str(stop_exc)[:200]
                            print(
                                f"[ablator-colab] WARNING: `colab stop` raised an exception for {sess!r}: {stop_exc}",
                                file=sys.stderr,
                            )
                        record["session_stopped"] = stopped
                        if not stopped:
                            if indeterminate_orphan:
                                print(
                                    f"[ablator-colab] WARNING: allocation {sess!r} timed out/failed with unverified server "
                                    f"state and idempotent stop was not confirmed; verify shortly with `colab sessions` "
                                    f"and run `colab stop -s {sess}` if the VM finished provisioning.",
                                    file=sys.stderr,
                                )
                            else:
                                print(
                                    f"[ablator-colab] WARNING: failed to confirm stop of {sess!r}; "
                                    f"verify with `colab sessions` and run `colab stop -s {sess}`",
                                    file=sys.stderr,
                                )
                            if remote_env_upload_attempted and env_scrub_verified is not True:
                                _scrub_remote_env_file(retry_on_failure=True)
                            if (
                                active_driver_launched
                                and not active_driver_stop_verified
                                and active_driver_nonce is not None
                                and not driver_stop_unverified
                            ):
                                _stop_driver_verified(
                                    active_driver_nonce,
                                    phase_label=active_driver_label,
                                    record_prefix=active_driver_prefix,
                                )
                            token_driver_unverified = bool(
                                (token_driver_launched and not token_driver_stop_verified) or kernel_launch_unconfirmed
                            )
                            active_driver_unverified = bool(active_driver_launched and not active_driver_stop_verified)
                            if remote_env_upload_attempted and (env_scrub_verified is not True or token_driver_unverified):
                                record["token_possibly_resident"] = True
                                print(
                                    f"[ablator-colab] CRITICAL SECURITY WARNING: VM stop of {sess!r} was NOT confirmed "
                                    f"and HF_TOKEN removal could not be verified (env_scrub_verified={env_scrub_verified}, "
                                    f"token_driver_stop_verified={not token_driver_unverified}, "
                                    f"kernel_launch_unconfirmed={kernel_launch_unconfirmed}). "
                                    f"Verify with `colab sessions`, scrub {REMOTE_ENV_FILE}, and stop with: colab stop -s {sess}",
                                    file=sys.stderr,
                                )
                            elif active_driver_unverified:
                                record["active_driver_possibly_running"] = True
                                print(
                                    f"[ablator-colab] WARNING: VM stop of {sess!r} was NOT confirmed and "
                                    f"{active_driver_label} stop could not be verified; verify with `colab sessions` "
                                    f"and stop with: colab stop -s {sess}",
                                    file=sys.stderr,
                                )
                try:
                    usage_after = runner.usage()
                    record["usage_after"] = asdict(usage_after)
                    if usage_before.balance_cu is not None and usage_after.balance_cu is not None:
                        spent = round(max(0.0, usage_before.balance_cu - usage_after.balance_cu), 4)
                        record["cu_spent"] = spent
                        print(
                            f"[ablator-colab] Post-run usage: balance={usage_after.balance_cu:.2f} CU "
                            f"(spent={spent:.2f} CU, active={usage_after.active_assignments})"
                        )
                except Exception as exc:  # noqa: BLE001
                    record["usage_after_error"] = str(exc)
                record["finished_at"] = datetime.now(timezone.utc).isoformat()
                _write_session_record(session_record_path, record, repo_root=repo_root)
        finally:
            if in_main:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                for sig, prev in prev_signals.items():
                    signal.signal(sig, prev)


def _add_common_colab_auth_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--auth", choices=["oauth2", "adc"], default="oauth2")
    subparser.add_argument("--colab-config", default=None)
    subparser.add_argument("--public-api", action="store_true")
    subparser.add_argument("--identity", default=None)
    subparser.add_argument("--colab-bin", default="colab")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ablator colab",
        description=(
            "Run the ablator pipeline remotely on a Google Colab GPU VM via google-colab-cli. "
            "Default GPU is a100-highmem; h100 and g4 are opt-in only; no GPU fallback is ever performed."
        ),
    )
    sub = p.add_subparsers(dest="colab_action", required=True)

    p_profiles = sub.add_parser("profiles", help="list supported Colab GPU profiles (strict, no fallback)")
    p_profiles.set_defaults(colab_action="profiles")

    p_check = sub.add_parser("check", help="check local colab CLI, SSH key, HF_TOKEN, and CU balance")
    _add_common_colab_auth_args(p_check)

    p_status = sub.add_parser("status", help="show active Colab sessions, CU usage, and remote job status")
    p_status.add_argument("--session", "-s", default=None, help="Colab session name")
    p_status.add_argument("--run-dir", default=None, help="local run directory containing colab_session.json")
    p_status.add_argument("--tail", type=int, default=15, help="number of remote log tail lines to show")
    _add_common_colab_auth_args(p_status)

    p_attach = sub.add_parser("attach", help="reattach to a detached Colab session and stream logs")
    p_attach.add_argument("--session", "-s", default=None, help="Colab session name")
    p_attach.add_argument("--run-dir", default=None, help="local run directory containing colab_session.json")
    p_attach.add_argument(
        "--pull-artifacts",
        dest="pull_artifacts",
        action="store_true",
        default=None,
        help="also rsync large BF16 artifacts/ on completion (defaults to the setting recorded at launch)",
    )
    p_attach.add_argument(
        "--no-pull-artifacts",
        dest="pull_artifacts",
        action="store_false",
        help="exclude large BF16 artifacts/ on completion even if recorded at launch",
    )
    p_attach.add_argument("--stop-on-exit", action="store_true", help="also call `colab stop` after remote job finishes")
    p_attach.add_argument("--poll-seconds", type=float, default=DEFAULT_REMOTE_POLL_SECONDS)
    p_attach.add_argument("--cu-budget", type=float, default=None, help="override CU budget cap while attached")
    _add_common_colab_auth_args(p_attach)

    p_pull = sub.add_parser("pull", help="pull lightweight artifacts and logs from an active Colab session")
    p_pull.add_argument("--session", "-s", default=None, help="Colab session name")
    p_pull.add_argument("--run-dir", default=None, help="local run directory containing colab_session.json")
    p_pull.add_argument(
        "--pull-artifacts",
        dest="pull_artifacts",
        action="store_true",
        default=None,
        help="also rsync large BF16 artifacts/ (defaults to the setting recorded at launch or publish-recovery state)",
    )
    p_pull.add_argument(
        "--no-pull-artifacts",
        dest="pull_artifacts",
        action="store_false",
        help="exclude large BF16 artifacts/ even if recorded at launch",
    )
    _add_common_colab_auth_args(p_pull)

    p_stop = sub.add_parser("stop", help="terminate a Colab session and verify CU billing stopped")
    p_stop.add_argument("--session", "-s", default=None, help="Colab session name")
    p_stop.add_argument("--run-dir", default=None, help="local run directory containing colab_session.json")
    _add_common_colab_auth_args(p_stop)

    p_run = sub.add_parser("run", help="provision a strict Colab GPU VM, run ablator remotely, publish to HF, and stop")
    p_run.add_argument("model", help="Hugging Face model id (e.g. meta-models/Muse-Glimmer-1.5-30B)")
    p_run.add_argument(
        "--gpu",
        default=DEFAULT_GPU_PROFILE,
        help="strict Colab GPU profile: a100-highmem (default), h100, g4, l4, or t4 (no fallback)",
    )
    p_run.add_argument("--run-dir", default=None, help="relative run directory (default: runs/<model>/<ts>-<rand5>)")
    p_run.add_argument("--session", default=None, help="explicit Colab session name")
    p_run.add_argument("--reasoning-effort", default=None, help="reasoning effort forwarded to run.sh & capability")
    p_run.add_argument("--setup", default="dev", help="run.sh --setup mode on Colab (default: dev)")
    p_run.add_argument("--torch-backend", default="auto", help="run.sh --torch-backend on Colab (default: auto)")
    p_run.add_argument("--no-trust-remote-code", action="store_true", help="disable trust_remote_code on Colab")
    p_run.add_argument("--no-publish", action="store_true", help="skip [7] publish (HF direct upload)")
    p_run.add_argument("--publish-repo", default=None, help="explicit HF repo id for [7] publish")
    p_run.add_argument("--publish-public", action="store_true", help="publish as a public HF repo (default: private)")
    p_run.add_argument(
        "--capability-tasks",
        default=None,
        help="comma-separated lm-eval tasks run after [5] export and before [6] report/[7] publish "
             "(e.g. leaderboard_mmlu_pro or mmlu_pro)",
    )
    p_run.add_argument("--capability-limit", type=int, default=None, help="--limit for ablator capability")
    p_run.add_argument(
        "--capability-purpose",
        choices=["screening", "final_report"],
        default=None,
        help="--purpose for ablator capability",
    )
    p_run.add_argument("--capability-backend", choices=["hf", "vllm", "auto"], default="hf")
    p_run.add_argument("--capability-batch-size", default="auto")
    p_run.add_argument("--capability-args", default=None, help="extra arguments passed to ablator capability")
    p_run.add_argument(
        "--hf-token-all-phases",
        action="store_true",
        help="expose HF_TOKEN to all phases (required only for gated base models; default scopes HF_TOKEN to [7] publish only)",
    )
    p_run.add_argument("--pull-artifacts", action="store_true", help="also rsync large BF16 artifacts/ back locally")
    p_run.add_argument(
        "--discard-artifacts",
        action="store_true",
        help="skip automatic local pull of exported weights when --no-publish is set",
    )
    p_run.add_argument("--keep-session", action="store_true", help="keep Colab VM running after completion (debugging)")
    p_run.add_argument(
        "--detach",
        action="store_true",
        help="run inside Colab's Jupyter kernel so the job survives local host shutdown, and auto-unassign on exit",
    )
    p_run.add_argument(
        "--max-wall-hours",
        type=float,
        default=None,
        help=f"remote wall-clock safety cap in hours (default in --detach: {DEFAULT_DETACH_MAX_WALL_HOURS:g})",
    )
    p_run.add_argument(
        "--no-self-unassign",
        action="store_true",
        help="disable automatic google.colab.runtime.unassign() at the end of a --detach run",
    )
    p_run.add_argument(
        "--self-unassign-grace-seconds",
        type=int,
        default=None,
        help=f"seconds to wait for local attach/pull before self-unassigning (--detach only; default: {DEFAULT_SELF_UNASSIGN_GRACE_SECONDS})",
    )
    p_run.add_argument(
        "--drive-backup-dir",
        default=None,
        help="optional remote backup directory under /content/drive/ (e.g. /content/drive/MyDrive/ablator-runs) copied before self-unassign (--detach only)",
    )
    p_run.add_argument(
        "--kernel-handshake-timeout",
        type=float,
        default=None,
        help=f"seconds to wait for detached Jupyter kernel launch handshake (--detach only; default: {DEFAULT_KERNEL_HANDSHAKE_TIMEOUT:g})",
    )
    p_run.add_argument("--cu-budget", type=float, default=None, help="stop remote job if spent CU reaches this cap")
    p_run.add_argument("--min-vram-mib", type=int, default=None, help="override minimum GPU VRAM check (MiB)")
    p_run.add_argument("--min-ram-gib", type=int, default=None, help="override minimum system RAM check (GiB)")
    p_run.add_argument("--assign-retries", type=int, default=DEFAULT_ASSIGN_RETRIES, help="same-GPU assign retries (default: 0)")
    p_run.add_argument("--request-timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT)
    p_run.add_argument("--poll-seconds", type=float, default=DEFAULT_REMOTE_POLL_SECONDS)
    _add_common_colab_auth_args(p_run)
    p_run.add_argument("--dry-run", action="store_true", help="print commands and remote driver script without allocating")
    return p


def _split_passthrough(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split CLI argv on the first ``--`` separator into (cli_args, run_sh_passthrough_args)."""
    items = list(argv)
    if "--" in items:
        idx = items.index("--")
        return items[:idx], items[idx + 1 :]
    return items, []


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    cli_args, extra = _split_passthrough(raw)
    args = parser.parse_args(cli_args)

    if args.colab_action in ("profiles", "check", "status", "attach", "pull", "stop") and extra:
        print(
            f"INPUT ERROR: `{args.colab_action}` does not accept pass-through arguments after `--`",
            file=sys.stderr,
        )
        return 2

    if args.colab_action == "profiles":
        for name, prof in GPU_PROFILES.items():
            default_tag = " [default]" if name == DEFAULT_GPU_PROFILE else ""
            hm = " --high-mem" if prof.high_mem else ""
            print(
                f"{name}{default_tag}: colab new --gpu {prof.colab_gpu}{hm} "
                f"(min_vram>={prof.min_vram_mib} MiB, min_ram>={prof.min_ram_gib} GiB) - {prof.description}"
            )
        return 0

    if args.colab_action == "check":
        missing = [b for b in (args.colab_bin, "ssh", "rsync") if shutil.which(b) is None]
        if missing:
            print(f"MISSING executables: {', '.join(missing)}", file=sys.stderr)
            return 1
        try:
            key = resolve_ssh_identity(args.identity)
            print(f"ssh_identity: {key}")
        except FileNotFoundError as exc:
            print(f"MISSING SSH key: {exc}", file=sys.stderr)
            return 1
        print(f"hf_token: {'set' if read_local_hf_token() else 'not set'}")
        runner = ColabCliRunner(
            colab_bin=args.colab_bin,
            auth=args.auth,
            colab_config=args.colab_config,
            public_api=args.public_api,
            identity=key,
        )
        try:
            usage = runner.usage()
            sessions = runner.sessions()
        except Exception as exc:  # noqa: BLE001
            print(f"Colab check failed: {exc}", file=sys.stderr)
            return 1
        print(
            f"colab_usage: balance={usage.balance_cu} CU, rate={usage.rate_cu_per_hour}/hr, "
            f"active={usage.active_assignments}"
        )
        print(f"active_sessions: {len(sessions)}")
        return 0

    try:
        if args.colab_action == "status":
            return colab_status(
                session_name=args.session,
                run_dir=args.run_dir,
                log_tail_lines=args.tail,
                colab_bin=args.colab_bin,
                auth=args.auth,
                colab_config=args.colab_config,
                public_api=args.public_api,
                identity=args.identity,
            )
        if args.colab_action == "attach":
            return colab_attach(
                session_name=args.session,
                run_dir=args.run_dir,
                pull_artifacts=args.pull_artifacts,
                stop_on_exit=args.stop_on_exit,
                poll_seconds=args.poll_seconds,
                cu_budget=args.cu_budget,
                colab_bin=args.colab_bin,
                auth=args.auth,
                colab_config=args.colab_config,
                public_api=args.public_api,
                identity=args.identity,
            )
        if args.colab_action == "pull":
            return colab_pull(
                session_name=args.session,
                run_dir=args.run_dir,
                pull_artifacts=args.pull_artifacts,
                colab_bin=args.colab_bin,
                auth=args.auth,
                colab_config=args.colab_config,
                public_api=args.public_api,
                identity=args.identity,
            )
        if args.colab_action == "stop":
            return colab_stop(
                session_name=args.session,
                run_dir=args.run_dir,
                colab_bin=args.colab_bin,
                auth=args.auth,
                colab_config=args.colab_config,
                public_api=args.public_api,
                identity=args.identity,
            )

        return run_colab_pipeline(
            model=args.model,
            gpu=args.gpu,
            run_dir=args.run_dir,
            session_name=args.session,
            run_sh_args=extra,
            capability_tasks=args.capability_tasks,
            capability_limit=args.capability_limit,
            capability_purpose=args.capability_purpose,
            capability_backend=args.capability_backend,
            capability_batch_size=args.capability_batch_size,
            capability_args=args.capability_args,
            reasoning_effort=args.reasoning_effort,
            trust_remote_code=not args.no_trust_remote_code,
            setup_mode=args.setup,
            torch_backend=args.torch_backend,
            no_publish=args.no_publish,
            publish_repo=args.publish_repo,
            publish_public=args.publish_public,
            hf_token_all_phases=args.hf_token_all_phases,
            pull_artifacts=args.pull_artifacts,
            discard_artifacts=args.discard_artifacts,
            keep_session=args.keep_session,
            detach=args.detach,
            max_wall_hours=args.max_wall_hours,
            self_unassign=False if args.no_self_unassign else None,
            self_unassign_grace_seconds=args.self_unassign_grace_seconds,
            drive_backup_dir=args.drive_backup_dir,
            kernel_handshake_timeout=args.kernel_handshake_timeout,
            cu_budget=args.cu_budget,
            min_vram_mib=args.min_vram_mib,
            min_ram_gib=args.min_ram_gib,
            assign_retries=args.assign_retries,
            request_timeout=args.request_timeout,
            poll_seconds=args.poll_seconds,
            colab_bin=args.colab_bin,
            auth=args.auth,
            colab_config=args.colab_config,
            public_api=args.public_api,
            identity=args.identity,
            dry_run=args.dry_run,
        )
    except ValueError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
