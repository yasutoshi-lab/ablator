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
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REMOTE_WORK_ROOT = "/content"
REMOTE_REPO_DIR = "/content/ablator"
REMOTE_ENV_FILE = "/content/.ablator_colab_env"
REMOTE_DRIVER_SCRIPT = "/content/ablator_colab_driver.sh"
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
    ".git/",
    ".venv/",
    "runs/",
    "/vendor/*/",
    "ablation-research/",
    ".env",
    ".env.*",
    *(
        _ci_rsync_pattern(name)
        for name in sorted(_SYNC_EXCLUDED_SENSITIVE_NAMES)
    ),
    _ci_rsync_pattern(".env.*"),
    *(
        _ci_rsync_pattern(f"*{suffix}")
        for suffix in _SYNC_EXCLUDED_SENSITIVE_SUFFIXES
    ),
    *(
        f"{_ci_rsync_pattern(d)}/"
        for d in sorted(_SYNC_EXCLUDED_DIR_NAMES - {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"})
    ),
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    ".ruff_cache/",
    ".mypy_cache/",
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
        "  printf '%s\\n' \"$FINAL_RC\" > \"${RC_FILE}.tmp\" && mv -f \"${RC_FILE}.tmp\" \"$RC_FILE\"",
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
    ) -> None:
        self.colab_bin = colab_bin
        self.auth = auth
        self.colab_config = colab_config
        self.public_api = public_api
        self.identity = identity
        self.assign_retries = max(0, int(assign_retries))
        self.request_timeout = float(request_timeout)
        self._run = run_subprocess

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
    proc_root: str = "/proc",
) -> str:
    """Build a pure-Python remote script that sends ``SIGTERM`` only after validating process identity.

    Verifies ``pid_file`` against ``pid_meta_file`` (``pid``, ``starttime``, and optional ``driver_nonce``)
    and ``/proc/<pid>/stat`` before signaling so a reused PID is never killed (the same negligible
    residual edge case as ``_build_remote_phase_a_reap_script`` applies if an entire PGID/SID exits and
    an unrelated ``setsid()`` daemon reuses the PID and exits first). Never falls back to an unvalidated
    single-PID ``kill -TERM <pid>``.
    """
    if driver_nonce is not None and (not driver_nonce or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", driver_nonce)):
        raise ValueError(f"invalid driver_nonce: {driver_nonce!r}")
    nonce_entry = (
        f"{REMOTE_DRIVER_NONCE_ENV}={driver_nonce}".encode("ascii") if driver_nonce is not None else None
    )
    return f"""import json, os, signal, sys
from pathlib import Path

PID_FILE = Path({pid_file!r})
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
    offset = 0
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
            term_py = _build_remote_validated_term_script(driver_nonce=driver_nonce)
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
                # Re-check rc file once in case it landed right after the process exited.
                try:
                    recheck = runner.ssh_run(
                        session_name,
                        f"if [ -f {shlex.quote(REMOTE_RC_FILE)} ]; then cat {shlex.quote(REMOTE_RC_FILE)}; fi",
                        timeout=30,
                    )
                except subprocess.TimeoutExpired:
                    recheck = subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="timeout")
                if recheck.returncode == 0 and recheck.stdout.strip():
                    budget_over = _enforce_cu_budget(force=True, kill_remote=False)
                    return int(recheck.stdout.strip()), budget_over
                raise RuntimeError(
                    f"Remote driver process on session {session_name!r} exited without writing an exit code"
                )

            if _enforce_cu_budget():
                return 124, True

            time.sleep(poll_seconds)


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
    """Provision a strict Colab GPU runtime, run the remote pipeline end-to-end, and clean up."""
    profile = resolve_gpu_profile(gpu)
    if cu_budget is not None and (not math.isfinite(cu_budget) or cu_budget <= 0):
        raise ValueError(f"--cu-budget must be a finite positive number, got {cu_budget!r}")
    if not math.isfinite(request_timeout) or request_timeout <= 0:
        raise ValueError(f"--request-timeout must be a finite positive number, got {request_timeout!r}")
    if not math.isfinite(poll_seconds) or poll_seconds < 0:
        raise ValueError(f"--poll-seconds must be a finite non-negative number, got {poll_seconds!r}")
    if pull_artifacts and discard_artifacts:
        raise ValueError("cannot combine --pull-artifacts with --discard-artifacts")

    run_rel_dir = _resolve_repo_relative_run_dir(run_dir, model, repo_root)
    explicit_session_name = bool(session_name)
    sess = validate_session_name(session_name) if session_name else default_session_name(profile)
    _has_custom_range, has_non_publish, custom_includes_publish, _non_pub_pt = _classify_custom_phase_range(
        run_sh_args, no_publish=no_publish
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
    )

    if dry_run:
        will_publish_dry = (not no_publish) and custom_includes_publish
        two_phase_dry = (not hf_token_all_phases) and will_publish_dry and has_non_publish
        eff_pull_dry = pull_artifacts or ((not will_publish_dry) and not discard_artifacts and not keep_session)
        new_cmd = build_new_session_cmd(
            profile, sess, colab_bin=colab_bin, auth=auth, colab_config=colab_config, public_api=public_api
        )
        print(f"[dry-run] GPU profile: {profile.name} ({profile.description})")
        print(f"[dry-run] Fallback policy: DISABLED (strictly {profile.name} only)")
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
        for bin_name in (colab_bin, "ssh", "rsync"):
            if shutil.which(bin_name) is None:
                raise RuntimeError(f"Required executable not found on PATH: {bin_name}")
        ssh_key = resolve_ssh_identity(identity)
        runner = ColabCliRunner(
            colab_bin=colab_bin,
            auth=auth,
            colab_config=colab_config,
            public_api=public_api,
            identity=ssh_key,
            assign_retries=assign_retries,
            request_timeout=request_timeout,
        )

    hf_token = read_local_hf_token()
    will_publish = (not no_publish) and custom_includes_publish and bool(hf_token)
    two_phase_token_isolation = (not hf_token_all_phases) and will_publish and has_non_publish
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
        "cu_budget": cu_budget,
        "usage_before": asdict(usage_before),
        "hf_token_supplied": bool(hf_token and (will_publish or hf_token_all_phases)),
        "hf_token_scope": token_scope,
        "no_publish": no_publish,
        "pull_artifacts": effective_pull_artifacts,
        "capability_tasks": capability_tasks,
        "capability_limit": capability_limit,
        "reasoning_effort": reasoning_effort,
        "source_commit": source_commit,
    }

    allocation_attempted = False
    alloc_may_still_be_inflight = False
    allocated = False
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
                    token_driver_unverified = bool(token_driver_launched and not token_driver_stop_verified)
                    active_driver_unverified = bool(active_driver_launched and not active_driver_stop_verified)
                    if remote_env_upload_attempted and (env_scrub_verified is not True or token_driver_unverified):
                        record["token_possibly_resident"] = True
                        print(
                            f"[ablator-colab] CRITICAL SECURITY WARNING: HF_TOKEN may still be resident on "
                            f"retained session {sess!r} (env_scrub_verified={env_scrub_verified}, "
                            f"token_driver_stop_verified={not token_driver_unverified}). Scrub {REMOTE_ENV_FILE}, "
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
                    # If launch/execution aborted after credential upload before remote driver finished,
                    # scrub credentials BEFORE stopping so a failed stop cannot leave HF_TOKEN on the VM.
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
                        token_driver_unverified = bool(token_driver_launched and not token_driver_stop_verified)
                        active_driver_unverified = bool(active_driver_launched and not active_driver_stop_verified)
                        if remote_env_upload_attempted and (env_scrub_verified is not True or token_driver_unverified):
                            record["token_possibly_resident"] = True
                            print(
                                f"[ablator-colab] CRITICAL SECURITY WARNING: VM stop of {sess!r} was NOT confirmed "
                                f"and HF_TOKEN removal could not be verified (env_scrub_verified={env_scrub_verified}, "
                                f"token_driver_stop_verified={not token_driver_unverified}). "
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
            try:
                session_record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            except OSError:
                pass
        finally:
            if in_main:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                for sig, prev in prev_signals.items():
                    signal.signal(sig, prev)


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
    p_check.add_argument("--auth", choices=["oauth2", "adc"], default="oauth2")
    p_check.add_argument("--colab-config", default=None)
    p_check.add_argument("--public-api", action="store_true")
    p_check.add_argument("--identity", default=None)
    p_check.add_argument("--colab-bin", default="colab")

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
    p_run.add_argument("--cu-budget", type=float, default=None, help="stop remote job if spent CU reaches this cap")
    p_run.add_argument("--min-vram-mib", type=int, default=None, help="override minimum GPU VRAM check (MiB)")
    p_run.add_argument("--min-ram-gib", type=int, default=None, help="override minimum system RAM check (GiB)")
    p_run.add_argument("--assign-retries", type=int, default=DEFAULT_ASSIGN_RETRIES, help="same-GPU assign retries (default: 0)")
    p_run.add_argument("--request-timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT)
    p_run.add_argument("--poll-seconds", type=float, default=DEFAULT_REMOTE_POLL_SECONDS)
    p_run.add_argument("--auth", choices=["oauth2", "adc"], default="oauth2")
    p_run.add_argument("--colab-config", default=None)
    p_run.add_argument("--public-api", action="store_true")
    p_run.add_argument("--identity", default=None)
    p_run.add_argument("--colab-bin", default="colab")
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

    if args.colab_action == "profiles":
        if extra:
            print("INPUT ERROR: `profiles` does not accept pass-through arguments after `--`", file=sys.stderr)
            return 2
        for name, prof in GPU_PROFILES.items():
            default_tag = " [default]" if name == DEFAULT_GPU_PROFILE else ""
            hm = " --high-mem" if prof.high_mem else ""
            print(
                f"{name}{default_tag}: colab new --gpu {prof.colab_gpu}{hm} "
                f"(min_vram>={prof.min_vram_mib} MiB, min_ram>={prof.min_ram_gib} GiB) - {prof.description}"
            )
        return 0

    if args.colab_action == "check":
        if extra:
            print("INPUT ERROR: `check` does not accept pass-through arguments after `--`", file=sys.stderr)
            return 2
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
