"""CUDA out of memory as a phase's outcome, so the runner can retry the phase with the offload on (issue #1349).

run.sh first runs a phase with the whole model on the GPU. A phase that ends on a CUDA allocation the card could not
make, or whose weights did not fit on the GPU at load, exits with `EXIT_CUDA_OOM`; run.sh then turns the offload on and
runs the same phase again. An allocation a phase absorbs on its own (a trial batch halved, the layer-gradient fit
halved) never reaches here.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

# EX_TEMPFAIL: a failure a retry under other settings can get past, apart from 1 (a phase failed) and 2 (a wrong call).
EXIT_CUDA_OOM = 75
# Dedicated safety-stop exit code when an offload or model load would exceed the configured RAM limit without
# automatically raising the limit (issue #1488). Distinct from EXIT_CUDA_OOM so run.sh never retries it.
EXIT_RAM_LIMIT_EXCEEDED = 76
# Set by run.sh on the first attempt: load the whole model on the GPU, and fail instead of spilling to CPU or disk.
GPU_ONLY_ENV = "ABULATOR_GPU_ONLY"
# Set by run.sh on the retry: why the offload was turned on, so the record can name it.
FALLBACK_ENV = "ABULATOR_OFFLOAD_FALLBACK"
# Set by run.sh while offload fallback is armed: if a phase turns the offload on in-process (after an irreversible
# external step such as releasing a generation server), it writes the budget and reason here so run.sh keeps the
# offload for later phases and reports it in the summary (PR #1352 codex and agy review round 14).
FALLBACK_STATE_FILE_ENV = "ABULATOR_OFFLOAD_FALLBACK_STATE_FILE"
# Set by run.sh by default (issue #1353): refuse silent disk offload unless the caller explicitly opts in with
# --allow-disk-offload or ABULATOR_ALLOW_DISK_OFFLOAD=1.
NO_DISK_OFFLOAD_ENV = "ABULATOR_NO_DISK_OFFLOAD"
ALLOW_DISK_OFFLOAD_ENV = "ABULATOR_ALLOW_DISK_OFFLOAD"
OFFLOAD_FOLDER_ENV = "ABULATOR_OFFLOAD_FOLDER"
# Set by run.sh when cgroup v2 process-wide RAM limiting is active (issue #1488).
RAM_LIMIT_BYTES_ENV = "ABULATOR_RAM_LIMIT_BYTES"
RAM_LIMIT_PCT_ENV = "ABULATOR_RAM_LIMIT_PCT"
RAM_LIMIT_ENV = "ABULATOR_RAM_LIMIT"
RAM_LIMIT_SOURCE_ENV = "ABULATOR_RAM_LIMIT_SOURCE"
RAM_TOTAL_BYTES_ENV = "ABULATOR_RAM_TOTAL_BYTES"
RAM_EFFECTIVE_TOTAL_BYTES_ENV = "ABULATOR_RAM_EFFECTIVE_TOTAL_BYTES"
RAM_PARENT_CGROUP_MAX_BYTES_ENV = "ABULATOR_RAM_PARENT_CGROUP_MAX_BYTES"
RAM_ALLOW_SWAP_ENV = "ABULATOR_ALLOW_RAM_SWAP"
RAM_SWAP_ALLOWED_ENV = "ABULATOR_RAM_SWAP_ALLOWED"
NO_RAM_LIMIT_ENV = "ABULATOR_NO_RAM_LIMIT"
# Set by run.sh when a phase retries with a halved --batch-size after CUDA OOM under RAM offload (issue #1492).
# Re-exported from event_log.py so torch-free loggers can read them without importing torch.
from .event_log import (
    BATCH_SIZE_FALLBACK_CURRENT_ENV,
    BATCH_SIZE_FALLBACK_HISTORY_ENV,
    BATCH_SIZE_FALLBACK_INITIAL_ENV,
    BATCH_SIZE_FALLBACK_PHASE_ENV,
    BATCH_SIZE_FALLBACK_RETRIES_ENV,
    batch_size_fallback_info,
)

# Set by run.sh while fallback is armed: cli.main() writes the OOM stage (`model_load`, `batch_search`, or
# `inference`) here before exiting with EXIT_CUDA_OOM so run.sh skips pointless --batch-size halving when OOM
# happened during model loading rather than batched inference (issue #1492, Claude R1 P2 #3).
OOM_STAGE_FILE_ENV = "ABULATOR_OOM_STAGE_FILE"

# Working buffer overhead added on top of offloaded weights when pre-checking against the RAM limit (issue #1488):
# accounts for staging buffers, pinned host allocator power-of-2 rounding, and Python/PyTorch host runtime overhead.
RAM_OFFLOAD_BUFFER_FRACTION = 0.15
RAM_OFFLOAD_BASE_OVERHEAD_BYTES = 2 << 30


class GpuOnlyLoadDoesNotFit(RuntimeError):
    """The weights did not fit on the GPU when the run asked for the whole model there (issue #1349)."""


class DiskOffloadNotAllowed(RuntimeError):
    """The weights did not fit in GPU + CPU memory and spilled to disk while disk offload is disabled (issue #1353)."""


class RamLimitExceeded(RuntimeError):
    """Estimated RAM required for model loading/offload exceeds the active RAM limit (issue #1488).

    Never automatically raises the RAM limit; stops safely with guidance so the caller can decide whether to
    override `--ram-limit-pct` / `--ram-limit` or enable `--allow-disk-offload`.
    """

    def __init__(
        self,
        message: str,
        *,
        required_bytes: int,
        limit_bytes: int,
        total_ram_bytes: int | None = None,
        effective_total_bytes: int | None = None,
        offload_weight_bytes: int = 0,
        working_buffer_bytes: int = 0,
        gpu_budget_bytes: int = 0,
        model_bytes: int = 0,
        phase: str | None = None,
        run_dir: str | None = None,
        exceeds_total_ram: bool = False,
    ) -> None:
        super().__init__(message)
        self.required_bytes = int(required_bytes)
        self.limit_bytes = int(limit_bytes)
        self.total_ram_bytes = None if total_ram_bytes is None else int(total_ram_bytes)
        self.effective_total_bytes = None if effective_total_bytes is None else int(effective_total_bytes)
        self.offload_weight_bytes = int(offload_weight_bytes)
        self.working_buffer_bytes = int(working_buffer_bytes)
        self.gpu_budget_bytes = int(gpu_budget_bytes)
        self.model_bytes = int(model_bytes)
        self.phase = phase
        self.run_dir = run_dir
        self.exceeds_total_ram = bool(exceeds_total_ram)


def gpu_only_requested() -> bool:
    return (os.environ.get(GPU_ONLY_ENV) or "").strip() == "1"


def disk_offload_allowed() -> bool:
    return (os.environ.get(ALLOW_DISK_OFFLOAD_ENV) or "").strip() == "1"


def disk_offload_disallowed() -> bool:
    if disk_offload_allowed():
        return False
    return (os.environ.get(NO_DISK_OFFLOAD_ENV) or "").strip() == "1"


def disk_offload_folder() -> str | None:
    """A per-load offload folder when disk offload is explicitly opted in (PR #1354 codex review round 1).

    Each load gets its own temporary subdirectory (cleaned up at process exit) so two models loaded in the same
    process (such as base and edited) cannot overwrite each other's offloaded tensors."""
    if disk_offload_disallowed():
        return None
    base = (os.environ.get(OFFLOAD_FOLDER_ENV) or "").strip() or None
    if not (disk_offload_allowed() or base):
        return None
    import atexit
    import shutil
    import tempfile

    if base:
        os.makedirs(base, exist_ok=True)
    path = tempfile.mkdtemp(prefix="ablator-offload-", dir=base)
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def offload_fallback_reason() -> str | None:
    return (os.environ.get(FALLBACK_ENV) or "").strip() or None


def tag_oom_stage(exc: BaseException, stage: str) -> None:
    """Attach the failing execution stage (`model_load` / `batch_search` / `inference`) to an OOM exception (#1492)."""
    try:
        setattr(exc, "_ablator_oom_stage", str(stage))
    except Exception:  # noqa: BLE001
        pass


def oom_stage_of(exc: BaseException | None) -> str | None:
    """Inspect `exc`'s cause/context chain for a tagged OOM stage (`model_load`, `batch_search`, or None; #1492)."""
    seen: set[int] = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        tagged = getattr(cur, "_ablator_oom_stage", None)
        if isinstance(tagged, str) and tagged.strip():
            return tagged.strip()
        if isinstance(cur, GpuOnlyLoadDoesNotFit):
            return "model_load"
        if isinstance(cur, BatchSearchOutOfMemory):
            return "batch_search"
        seen.add(id(cur))
        cur = cur.__cause__ or cur.__context__
    return None


def _parse_positive_int_env(name: str) -> int | None:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val > 0 else None


def ram_limit_bytes() -> int | None:
    """Active process-wide RAM limit in bytes propagated from `run.sh`, or None when unset (issue #1488)."""
    return _parse_positive_int_env(RAM_LIMIT_BYTES_ENV)


def _host_mem_available_bytes(meminfo: str = "/proc/meminfo") -> int | None:
    try:
        with open(meminfo, encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _host_mem_total_bytes(meminfo: str = "/proc/meminfo") -> int | None:
    try:
        with open(meminfo, encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _host_swap_free_bytes(meminfo: str = "/proc/meminfo") -> int | None:
    try:
        with open(meminfo, encoding="ascii") as fh:
            for line in fh:
                if line.startswith("SwapFree:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _cgroup_swap_bytes_left(root: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup") -> int | None:
    """Smallest finite swap allowance left on the cgroup v2 hierarchy, or None when swap is unbounded ('max')."""
    try:
        with open(proc_cgroup, encoding="ascii") as fh:
            rel = next((ln.strip().split("::", 1)[1] for ln in fh if ln.startswith("0::")), None)
    except OSError:
        return None
    if rel is None:
        return None
    parts = [p for p in rel.split("/") if p]
    smallest = None
    for depth in range(len(parts), -1, -1):
        base = root + ("/" + "/".join(parts[:depth]) if depth else "")
        try:
            with open(base + "/memory.swap.max", encoding="ascii") as fh:
                cap = fh.read().strip()
            if cap == "max":
                continue
            cap_int = int(cap)
            if cap_int <= 0:
                return 0
            with open(base + "/memory.swap.current", encoding="ascii") as fh:
                used = int(fh.read().strip())
        except (OSError, ValueError):
            continue
        left = max(cap_int - used, 0)
        smallest = left if smallest is None else min(smallest, left)
    return smallest


def _available_swap_bytes() -> int:
    """Usable swap headroom bounded by host SwapFree and any finite cgroup v2 memory.swap.max (Codex R7 P2)."""
    host_swap = _host_swap_free_bytes()
    cg_swap = _cgroup_swap_bytes_left()
    if host_swap is None and cg_swap is None:
        return 0
    if host_swap is None:
        return max(0, int(cg_swap or 0))
    if cg_swap is None:
        return max(0, int(host_swap))
    return max(0, min(int(host_swap), int(cg_swap)))


def ram_limit_info() -> dict[str, object]:
    """Structured snapshot of the active RAM limit propagated by `run.sh` (issue #1488)."""
    limit = ram_limit_bytes()
    source = (os.environ.get(RAM_LIMIT_SOURCE_ENV) or "").strip() or None
    total = _parse_positive_int_env(RAM_TOTAL_BYTES_ENV) or _host_mem_total_bytes()
    effective_total = _parse_positive_int_env(RAM_EFFECTIVE_TOTAL_BYTES_ENV) or total
    parent_max = _parse_positive_int_env(RAM_PARENT_CGROUP_MAX_BYTES_ENV)
    swap_raw = (os.environ.get(RAM_SWAP_ALLOWED_ENV) or "").strip()
    if swap_raw in ("0", "1"):
        swap_allowed: bool | None = swap_raw == "1"
    elif (os.environ.get(RAM_ALLOW_SWAP_ENV) or "").strip() == "1":
        swap_allowed = True
    elif limit is not None:
        swap_allowed = False
    else:
        swap_allowed = None
    pct = round(limit * 100.0 / effective_total, 2) if (limit is not None and effective_total) else None
    return {
        "enabled": limit is not None,
        "limit_bytes": limit,
        "total_bytes": total,
        "effective_total_bytes": effective_total,
        "parent_cgroup_max_bytes": parent_max,
        "pct": pct,
        "source": source,
        "swap_allowed": swap_allowed,
    }


def find_ram_limit_exceeded(exc: BaseException | None) -> RamLimitExceeded | None:
    """Return the first `RamLimitExceeded` in `exc`'s `__cause__`/`__context__` chain, or None (issue #1488)."""
    seen: set[int] = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        if isinstance(cur, RamLimitExceeded):
            return cur
        seen.add(id(cur))
        cur = cur.__cause__ or cur.__context__
    return None


def caused_by_ram_limit(exc: BaseException) -> bool:
    """True when `exc` is or was caused by `RamLimitExceeded` (issue #1488)."""
    return find_ram_limit_exceeded(exc) is not None


def _fmt_gib(nbytes: int) -> str:
    return f"{nbytes / (1 << 30):.2f} GiB"


def format_ram_limit_guidance(
    *,
    required_bytes: int,
    limit_bytes: int,
    total_ram_bytes: int | None = None,
    effective_total_bytes: int | None = None,
    offload_weight_bytes: int = 0,
    working_buffer_bytes: int = 0,
    gpu_budget_bytes: int = 0,
    model_bytes: int = 0,
    phase: str | None = None,
    run_dir: str | None = None,
    reason: str | None = None,
    mem_available_bytes: int | None = None,
    cpu_budget_constrained_only: bool = False,
) -> tuple[str, bool]:
    """Build actionable user guidance when an offload/load exceeds the configured RAM limit (issue #1488)."""
    import math
    import shlex

    base_total = effective_total_bytes or total_ram_bytes
    limit_pct = (limit_bytes * 100.0 / base_total) if base_total else None
    req_pct = (required_bytes * 100.0 / base_total) if base_total else None
    exceeds_total = bool(base_total and required_bytes > base_total)

    lines = [
        "RAM LIMIT EXCEEDED (safety stop — limit was NOT automatically raised; issue #1488):",
    ]
    if reason:
        lines.append(f"  reason: {reason}")
    if base_total:
        limit_desc = f"{limit_pct:.1f}% = {_fmt_gib(limit_bytes)}"
        total_desc = _fmt_gib(base_total)
        if total_ram_bytes and effective_total_bytes and effective_total_bytes < total_ram_bytes:
            total_desc += f" (parent cgroup cap; host MemTotal {_fmt_gib(total_ram_bytes)})"
        lines.append(f"  total RAM: {total_desc}; current RAM limit: {limit_desc}")
    else:
        lines.append(f"  current RAM limit: {_fmt_gib(limit_bytes)}")

    req_desc = _fmt_gib(required_bytes)
    if req_pct is not None:
        req_desc += f" ({req_pct:.1f}% of total RAM)"
    detail_parts: list[str] = []
    if model_bytes > 0:
        detail_parts.append(f"model BF16 weights ~{_fmt_gib(model_bytes)}")
    if gpu_budget_bytes > 0:
        detail_parts.append(f"GPU weight budget ~{_fmt_gib(gpu_budget_bytes)}")
    if offload_weight_bytes > 0:
        detail_parts.append(f"offloaded weights ~{_fmt_gib(offload_weight_bytes)}")
    if working_buffer_bytes > 0:
        detail_parts.append(f"working buffer ~{_fmt_gib(working_buffer_bytes)}")
    if detail_parts:
        req_desc += f" [{', '.join(detail_parts)}]"
    lines.append(f"  estimated required RAM: {req_desc}")

    resume_suffix = ""
    if phase:
        resume_suffix += f" --from {shlex.quote(phase)}"
    if run_dir:
        resume_suffix += f" --run-dir {shlex.quote(run_dir)}"

    lines.append("  next steps (re-run only after verifying free host RAM):")
    if cpu_budget_constrained_only and mem_available_bytes is not None and mem_available_bytes < limit_bytes:
        lines.append(
            f"    - Current MemAvailable ({_fmt_gib(mem_available_bytes)}) is below the RAM limit "
            f"({_fmt_gib(limit_bytes)}); other processes are occupying host RAM, so raising --ram-limit-pct alone "
            "may not free enough CPU offload budget."
        )
        lines.append(
            "    - Free host RAM used by other processes and retry, or allow disk offload explicitly:"
        )
        lines.append(
            f"    - ./run.sh <MODEL> --allow-disk-offload{resume_suffix}"
        )
    elif exceeds_total or (req_pct is not None and req_pct > 98.0):
        lines.append(
            "    - Estimated RAM exceeds total available RAM (or >98% safe ceiling)."
        )
        lines.append(
            f"    - To allow disk offload explicitly: ./run.sh <MODEL> --allow-disk-offload{resume_suffix}"
        )
        lines.append(
            "    - Or run on a host with more RAM/VRAM, or reduce resident memory (--base-reading precomputed)."
        )
    else:
        suggestions: list[str] = []
        target_bytes = required_bytes
        if cpu_budget_constrained_only and offload_weight_bytes > 0:
            # CPU offload weight budget is FALLBACK_CPU_FRACTION * host_free, so compute the RAM limit needed to
            # accommodate `offload_weight_bytes` inside that fraction.
            target_bytes = max(required_bytes, int(math.ceil(offload_weight_bytes / FALLBACK_CPU_FRACTION)))
        target_pct = (target_bytes * 100.0 / base_total) if base_total else req_pct
        if target_pct is not None and target_pct > 98.0:
            lines.append(
                f"    - CPU offload weight budget ({int(FALLBACK_CPU_FRACTION * 100)}% of RAM limit) requires "
                f"~{_fmt_gib(target_bytes)} ({target_pct:.1f}% > 98% ceiling)."
            )
            lines.append(
                f"    - To allow disk offload explicitly: ./run.sh <MODEL> --allow-disk-offload{resume_suffix}"
            )
            return "\n".join(lines), exceeds_total
        if target_pct is not None:
            needed_pct = min(98, int(math.ceil(target_pct)) + 1)
            for cand in (90, 95, needed_pct):
                if (limit_pct is None or cand > limit_pct) and cand >= needed_pct and cand <= 98:
                    opt = f"--ram-limit-pct {cand}"
                    if opt not in suggestions:
                        suggestions.append(opt)
            if not suggestions and needed_pct <= 98:
                suggestions.append(f"--ram-limit-pct {needed_pct}")
        needed_gib = max(1, int(math.ceil(target_bytes / (1 << 30))))
        if base_total:
            max_gib = int(base_total // (1 << 30))
            if max_gib >= 1:
                needed_gib = min(needed_gib, max_gib)
        for opt in suggestions[:2]:
            lines.append(f"    - ./run.sh <MODEL> {opt}{resume_suffix}")
        lines.append(f"    - ./run.sh <MODEL> --ram-limit {needed_gib}GiB{resume_suffix}")
    return "\n".join(lines), exceeds_total


def estimate_offload_working_buffer_bytes(offload_weight_bytes: int, model_bytes: int = 0) -> int:
    """Working buffer allowance on top of offloaded weights (staging, pinned rounding, host runtime; issue #1488)."""
    if offload_weight_bytes <= 0:
        return 0
    scale_base = model_bytes if model_bytes > 0 else offload_weight_bytes
    base_overhead = min(RAM_OFFLOAD_BASE_OVERHEAD_BYTES, int(scale_base * 0.10))
    return int(offload_weight_bytes * RAM_OFFLOAD_BUFFER_FRACTION) + base_overhead


def check_offload_ram_budget(
    *,
    model_bytes: int,
    gpu_budget_bytes: int,
    limit_bytes: int | None = None,
    total_ram_bytes: int | None = None,
    effective_total_bytes: int | None = None,
    cgroup_bytes_left: int | None = None,
    current_cgroup_used: int | None = None,
    cpu_budget_bytes: int | None = None,
    forced_cpu_bytes: int = 0,
    is_offload: bool = True,
    mem_available_bytes: int | None = None,
    phase: str | None = None,
    run_dir: str | None = None,
    allow_disk_offload: bool | None = None,
    allow_swap: bool | None = None,
    swap_free_bytes: int | None = None,
) -> dict[str, object]:
    """Verify offloaded weights + working buffer fit inside the active RAM limit without auto-raising (issue #1488).

    Raises `RamLimitExceeded` when the offload would overflow the active RAM limit (plus available swap when
    `--allow-ram-swap` is enabled) or spill past the RAM-bounded CPU budget while disk offload is disabled.
    """
    info = ram_limit_info()
    eff_limit = limit_bytes if limit_bytes is not None else info["limit_bytes"]
    if not isinstance(eff_limit, int) or eff_limit <= 0:
        return {"checked": False, "reason": "no_ram_limit"}
    disk_ok = disk_offload_allowed() if allow_disk_offload is None else bool(allow_disk_offload)
    if disk_ok:
        return {"checked": False, "reason": "disk_offload_allowed"}
    if model_bytes <= 0:
        return {"checked": False, "reason": "unknown_model_bytes"}

    swap_ok = bool(info["swap_allowed"]) if allow_swap is None else bool(allow_swap)
    swap_headroom = (
        max(0, int(swap_free_bytes)) if swap_free_bytes is not None else _available_swap_bytes()
    ) if swap_ok else 0

    gpu_budget = max(0, int(gpu_budget_bytes))
    forced_cpu = max(0, min(int(forced_cpu_bytes), int(model_bytes)))
    gpu_eligible_bytes = max(0, int(model_bytes) - forced_cpu)
    offload_weight_bytes = forced_cpu + max(0, gpu_eligible_bytes - gpu_budget)
    if offload_weight_bytes == 0:
        return {
            "checked": True,
            "fits": True,
            "limit_bytes": eff_limit,
            "required_bytes": 0,
            "offload_weight_bytes": 0,
            "working_buffer_bytes": 0,
        }

    # Pure CPU-resident loads (device="cpu") do not incur GPU<->CPU pinned staging bounce overhead.
    working_buffer_bytes = (
        estimate_offload_working_buffer_bytes(offload_weight_bytes, model_bytes=int(model_bytes))
        if is_offload else 0
    )
    if current_cgroup_used is not None:
        used_bytes = max(0, int(current_cgroup_used))
    else:
        cg_left = cgroup_bytes_left if cgroup_bytes_left is not None else _cgroup_bytes_left()
        used_bytes = max(0, eff_limit - int(cg_left)) if (cg_left is not None and cg_left <= eff_limit) else 0

    required_bytes = used_bytes + offload_weight_bytes + working_buffer_bytes
    eff_total = effective_total_bytes if effective_total_bytes is not None else info["effective_total_bytes"]
    host_total = total_ram_bytes if total_ram_bytes is not None else info["total_bytes"]

    effective_capacity = eff_limit + swap_headroom
    exceeds_limit = required_bytes > effective_capacity
    exceeds_cpu_budget = cpu_budget_bytes is not None and offload_weight_bytes > max(0, int(cpu_budget_bytes))
    if exceeds_limit or exceeds_cpu_budget:
        if exceeds_limit:
            if swap_headroom > 0:
                reason = (
                    f"offloaded weights + working buffer ({_fmt_gib(required_bytes)}) exceed active RAM limit "
                    f"+ available swap ({_fmt_gib(eff_limit)} + {_fmt_gib(swap_headroom)} = {_fmt_gib(effective_capacity)})"
                )
            else:
                reason = (
                    f"offloaded weights + working buffer ({_fmt_gib(required_bytes)}) exceed active RAM limit "
                    f"({_fmt_gib(eff_limit)})"
                )
        else:
            reason = (
                f"offloaded weights ({_fmt_gib(offload_weight_bytes)}) exceed CPU offload weight budget "
                f"({_fmt_gib(int(cpu_budget_bytes or 0))}) under RAM limit ({_fmt_gib(eff_limit)}), "
                "which would require disk offload while disk offload is disabled"
            )
        mem_avail = mem_available_bytes if mem_available_bytes is not None else _host_mem_available_bytes()
        msg, exceeds_total = format_ram_limit_guidance(
            required_bytes=required_bytes,
            limit_bytes=eff_limit,
            total_ram_bytes=host_total if isinstance(host_total, int) else None,
            effective_total_bytes=eff_total if isinstance(eff_total, int) else None,
            offload_weight_bytes=offload_weight_bytes,
            working_buffer_bytes=working_buffer_bytes,
            gpu_budget_bytes=gpu_budget,
            model_bytes=int(model_bytes),
            phase=phase,
            run_dir=run_dir,
            reason=reason,
            mem_available_bytes=mem_avail,
            cpu_budget_constrained_only=(exceeds_cpu_budget and not exceeds_limit),
        )
        raise RamLimitExceeded(
            msg,
            required_bytes=required_bytes,
            limit_bytes=eff_limit,
            total_ram_bytes=host_total if isinstance(host_total, int) else None,
            effective_total_bytes=eff_total if isinstance(eff_total, int) else None,
            offload_weight_bytes=offload_weight_bytes,
            working_buffer_bytes=working_buffer_bytes,
            gpu_budget_bytes=gpu_budget,
            model_bytes=int(model_bytes),
            phase=phase,
            run_dir=run_dir,
            exceeds_total_ram=exceeds_total,
        )

    return {
        "checked": True,
        "fits": True,
        "limit_bytes": eff_limit,
        "required_bytes": required_bytes,
        "offload_weight_bytes": offload_weight_bytes,
        "working_buffer_bytes": working_buffer_bytes,
    }


def estimate_model_weight_bytes(
    source: str | os.PathLike[str],
    *,
    config=None,
    auto_cls=None,
    dtype: torch.dtype = torch.bfloat16,
    revision: str | None = None,
    trust_remote_code: bool | None = None,
) -> int | None:
    """Best-effort BF16 parameter footprint estimate without loading weights into RAM (issue #1488)."""
    import json

    elem_size = int(torch.empty((), dtype=dtype).element_size())
    cfg = config
    loader = auto_cls

    # Resolve config locally without network calls when caller did not pass one.
    if cfg is None:
        try:
            from transformers import AutoConfig

            from .provenance import _trust_remote_code_kwargs

            cfg = AutoConfig.from_pretrained(
                str(source),
                revision=revision,
                local_files_only=True,
                **_trust_remote_code_kwargs(trust_remote_code),
            )
        except Exception:  # noqa: BLE001
            cfg = None

    # 1. Exact parameter count via accelerate.init_empty_weights() (accurate even for MXFP4/NVFP4 -> BF16).
    if cfg is not None:
        try:
            from accelerate import init_empty_weights

            from .provenance import _auto_model_loader_for_config, _resolve_concrete_model_class

            if loader is None:
                loader, _ = _auto_model_loader_for_config(cfg)
            model_cls = _resolve_concrete_model_class(loader, cfg)
            if model_cls is not None:
                with init_empty_weights():
                    empty = model_cls(cfg)
                try:
                    nbytes = sum(int(p.numel()) for p in empty.parameters()) * elem_size
                finally:
                    del empty
                if nbytes > 0:
                    return nbytes
        except Exception:  # noqa: BLE001
            pass

    # 2. Local checkpoint metadata fallback (only when unquantized, so FP4 disk sizes do not underestimate BF16,
    #    and always accounting for on-disk tensor/checkpoint dtype so FP32 files are not counted at 2x BF16 size;
    #    Codex R6 P2).
    has_quant = False
    cfg_dict: dict[str, Any] | None = None
    if cfg is not None:
        has_quant = bool(getattr(cfg, "quantization_config", None))
    if not has_quant:
        src_path: Path | None = None
        cand = Path(str(source))
        if cand.is_dir():
            src_path = cand
            cfg_file = src_path / "config.json"
            if cfg_file.is_file():
                try:
                    loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        cfg_dict = loaded
                        if cfg_dict.get("quantization_config"):
                            has_quant = True
                except (OSError, ValueError, TypeError):
                    pass
        else:
            try:
                from .environment import load_model_config_local

                cfg_dict, cfg_loc = load_model_config_local(str(source), revision=revision)
                if isinstance(cfg_dict, dict):
                    if cfg_dict.get("quantization_config"):
                        has_quant = True
                    else:
                        p = Path(cfg_loc)
                        if p.is_file():
                            src_path = p.parent
            except Exception:  # noqa: BLE001
                src_path = None
        if not has_quant and src_path is not None and src_path.is_dir():
            idx_data: dict[str, Any] | None = None
            idx_path = src_path / "model.safetensors.index.json"
            if idx_path.is_file():
                try:
                    raw_idx = json.loads(idx_path.read_text(encoding="utf-8"))
                    if isinstance(raw_idx, dict):
                        idx_data = raw_idx
                except (OSError, ValueError, TypeError):
                    idx_data = None

            # 2a. Parse safetensors JSON headers directly (exact numel * target elem_size, independent of disk dtype).
            #     Do NOT call resolve() on the shard itself because HF cache snapshots symlink into ../../blobs/
            #     (Claude R7 P2); reject path separators / traversal components directly instead.
            shard_paths: list[Path] = []
            weight_map = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
            if isinstance(weight_map, dict) and weight_map:
                names = sorted({str(v) for v in weight_map.values() if isinstance(v, str) and v})
                cand_paths: list[Path] = []
                all_present = True
                for name in names:
                    if Path(name).name != name or name in {".", ".."}:
                        all_present = False
                        break
                    p = src_path / name
                    if p.is_file():
                        cand_paths.append(p)
                    else:
                        all_present = False
                        break
                if all_present and cand_paths:
                    shard_paths = cand_paths
            else:
                shard_paths = sorted(p for p in src_path.glob("*.safetensors") if p.is_file())

            if shard_paths:
                st_bytes = _safetensors_target_dtype_bytes(shard_paths, elem_size)
                if st_bytes is not None and st_bytes > 0:
                    return st_bytes

            # 2b. Index metadata total_size fallback: only apply when the checkpoint's floating dtype is explicitly
            #     known, scaling by target elem_size / checkpoint elem_size.
            if isinstance(idx_data, dict):
                total_size = (idx_data.get("metadata") or {}).get("total_size")
                src_elem = _config_float_elem_size(cfg, cfg_dict)
                if isinstance(total_size, (int, float)) and int(total_size) > 0 and src_elem is not None:
                    scaled = int(round(int(total_size) * (elem_size / src_elem)))
                    if scaled > 0:
                        return scaled
    return None


def _config_float_elem_size(cfg: Any, cfg_dict: dict[str, Any] | None) -> int | None:
    """Return byte width for an explicitly declared floating-point checkpoint dtype, or None if unknown."""
    candidates: list[Any] = []
    if cfg is not None:
        candidates.extend([getattr(cfg, "dtype", None), getattr(cfg, "torch_dtype", None)])
    if isinstance(cfg_dict, dict):
        candidates.extend([cfg_dict.get("dtype"), cfg_dict.get("torch_dtype")])
    table = {
        "bfloat16": 2,
        "bf16": 2,
        "float16": 2,
        "fp16": 2,
        "float32": 4,
        "fp32": 4,
        "float64": 8,
        "fp64": 8,
    }
    for raw in candidates:
        if raw is None:
            continue
        if isinstance(raw, torch.dtype):
            if raw.is_floating_point:
                return int(torch.empty((), dtype=raw).element_size())
            continue
        name = str(raw).strip().lower()
        if name.startswith("torch."):
            name = name[len("torch."):]
        if name in table:
            return table[name]
    return None


def _safetensors_target_dtype_bytes(paths: list[Path], elem_size: int) -> int | None:
    """Compute target-dtype byte footprint from safetensors JSON headers without reading tensor payloads."""
    import json
    import math
    import struct

    float_dtypes = {"F16", "BF16", "F32", "F64"}
    nonfloat_widths = {
        "BOOL": 1, "I8": 1, "U8": 1, "I16": 2, "U16": 2, "I32": 4, "U32": 4, "I64": 8, "U64": 8,
    }
    max_header_bytes = 64 * 1024 * 1024
    total = 0
    for path in paths:
        try:
            with path.open("rb") as f:
                prefix = f.read(8)
                if len(prefix) != 8:
                    return None
                header_len = struct.unpack("<Q", prefix)[0]
                if header_len <= 0 or header_len > max_header_bytes:
                    return None
                header = json.loads(f.read(header_len).decode("utf-8"))
        except (OSError, ValueError, TypeError, struct.error):
            return None
        if not isinstance(header, dict):
            return None
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(meta, dict):
                return None
            st_dtype = str(meta.get("dtype") or "").upper()
            shape = meta.get("shape")
            if not isinstance(shape, list) or any(
                isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape
            ):
                return None
            numel = math.prod(shape)
            if st_dtype in float_dtypes:
                total += numel * elem_size
            elif st_dtype in nonfloat_widths:
                total += numel * nonfloat_widths[st_dtype]
            else:
                return None
    return total if total > 0 else None


# Set once a phase has made an irreversible external change (such as stopping a generation server): a CUDA out of
# memory after that point must not exit with EXIT_CUDA_OOM, or run.sh would rerun the phase from the start against a
# resource that is already gone (PR #1352 codex review round 13).
_PHASE_CANNOT_RESTART: str | None = None


def mark_phase_cannot_restart(reason: str) -> None:
    global _PHASE_CANNOT_RESTART
    _PHASE_CANNOT_RESTART = reason


def reset_phase_cannot_restart() -> None:
    global _PHASE_CANNOT_RESTART
    _PHASE_CANNOT_RESTART = None


def phase_cannot_restart() -> str | None:
    return _PHASE_CANNOT_RESTART


def clear_exception_frames(exc: BaseException) -> None:
    """Clear every frame in `exc`'s traceback chain so local references to a failed model or tensors do not keep
    VRAM pinned across an in-process retry (PR #1352 codex and agy review round 14)."""
    import traceback

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if cur.__traceback__ is not None:
            traceback.clear_frames(cur.__traceback__)
        cur = cur.__cause__ or cur.__context__


def _gpu_budget_bytes_for_device(budget: dict[Any, Any], device: Any = None) -> int:
    """Sum the GPU weight budget in `budget` that a load targeting `device` can actually use (issue #1509).

    - `device="cpu"` (or `"mps"` / `"mps:*"`): 0 GPU bytes (no CUDA weights).
    - `device="cuda"` / `"cuda:N"`: only that single GPU's budget, not all visible GPUs.
    - `"auto"`, `None`, multi-GPU maps, or other inferred maps: sum all visible GPU budgets.
    """
    from .provenance import _memory_bytes

    if isinstance(device, dict):
        referenced_gpus: set[int] = set()
        for target in device.values():
            if isinstance(target, int) and not isinstance(target, bool):
                referenced_gpus.add(target)
            elif isinstance(target, str):
                t = target.strip().lower()
                if t == "cuda":
                    referenced_gpus.add(int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
                elif t.startswith("cuda:"):
                    try:
                        referenced_gpus.add(int(t.split(":", 1)[1]))
                    except ValueError:
                        pass
        total = 0
        for idx in referenced_gpus:
            if idx in budget:
                total += int(_memory_bytes(budget[idx]))
            elif str(idx) in budget:
                total += int(_memory_bytes(budget[str(idx)]))
        return total

    dev = ("" if device is None else str(device)).strip().lower()
    if dev == "cpu" or dev == "mps" or dev.startswith("mps:"):
        return 0
    single_idx: int | None = None
    if dev == "cuda":
        single_idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
    elif dev.startswith("cuda:"):
        try:
            single_idx = int(dev.split(":", 1)[1])
        except ValueError:
            single_idx = None
    if single_idx is not None:
        if single_idx in budget:
            return int(_memory_bytes(budget[single_idx]))
        if str(single_idx) in budget:
            return int(_memory_bytes(budget[str(single_idx)]))
        return 0
    return sum(
        int(_memory_bytes(v))
        for k, v in budget.items()
        if (isinstance(k, int) and not isinstance(k, bool)) or (isinstance(k, str) and k.isdigit())
    )


def turn_offload_on_in_process(
    reason: str,
    *,
    model_bytes: int | None = None,
    device: Any = None,
    phase: str | None = None,
    run_dir: str | None = None,
) -> dict[str, str]:
    """Turn the offload on inside this process when a phase cannot be restarted from the start (PR #1352 codex review
    round 13)."""
    import gc
    import json

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    budget = fallback_max_memory()
    if model_bytes is not None and ram_limit_bytes() is not None:
        from .provenance import _memory_bytes

        gpu_budget_bytes = _gpu_budget_bytes_for_device(budget, device)
        cpu_budget_bytes = int(_memory_bytes(budget["cpu"])) if "cpu" in budget else None
        check_offload_ram_budget(
            model_bytes=model_bytes,
            gpu_budget_bytes=gpu_budget_bytes,
            cpu_budget_bytes=cpu_budget_bytes,
            phase=phase,
            run_dir=run_dir,
        )
    budget_json = json.dumps(budget)
    os.environ.pop(GPU_ONLY_ENV, None)
    os.environ["ABULATOR_MAX_MEMORY"] = budget_json
    os.environ["ABULATOR_EXPERT_OFFLOAD"] = "pinned"
    os.environ["ABULATOR_PIN_OFFLOADED"] = "1"
    os.environ[FALLBACK_ENV] = reason
    state_file = (os.environ.get(FALLBACK_STATE_FILE_ENV) or "").strip()
    if state_file:
        with open(state_file, "w", encoding="utf-8") as fh:
            fh.write(f"{budget_json}\n{reason.replace(chr(10), ' ')}\n")
    return budget


def run_with_in_process_offload_retry(
    step,
    *,
    cleanup=None,
    reason: str,
    model_bytes: int | None = None,
    device: Any = None,
    phase: str | None = None,
    run_dir: str | None = None,
):
    """Run `step()` once; when the first GPU-only attempt ends on a CUDA out of memory in a phase that cannot be
    restarted from the start, leave the exception handler so its frames release the failed load, turn the offload on
    in this process, and run `step()` once more (PR #1352 codex and agy review rounds 13 and 14)."""
    retry = False
    try:
        return step()
    except Exception as exc:  # noqa: BLE001 - only a CUDA out of memory is retried
        if not (gpu_only_requested() and caused_by_cuda_oom(exc)):
            raise
        clear_exception_frames(exc)
        retry = True
    if retry:
        if cleanup is not None:
            cleanup()
        budget = turn_offload_on_in_process(
            reason, model_bytes=model_bytes, device=device, phase=phase, run_dir=run_dir
        )
        import json

        print(f"== offload fallback: {reason}; loading again with ABULATOR_EXPERT_OFFLOAD=pinned, "
              f"ABULATOR_PIN_OFFLOADED=1, ABULATOR_MAX_MEMORY={json.dumps(budget)} ==")
        return step()


class BatchSearchOutOfMemory(RuntimeError):
    """The batch-size search measured no size because every size it tried ran out of GPU memory (issue #1349)."""


def is_weight_conversion_save_error(exc: BaseException) -> bool:
    """True when transformers' `save_pretrained` raised its weight-conversion revert RuntimeError on an offloaded
    model (issue #1375)."""
    return isinstance(exc, RuntimeError) and "could not revert some weight conversions" in str(exc).lower()


def is_cuda_oom(exc: BaseException) -> bool:
    """A CUDA allocation the card could not make, as torch raises it, or a GPU-only load that did not fit."""
    if isinstance(exc, (GpuOnlyLoadDoesNotFit, BatchSearchOutOfMemory)):
        return True
    oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if oom is not None and isinstance(exc, oom):
        return True
    return isinstance(exc, RuntimeError) and "cuda out of memory" in str(exc).lower()


def find_cuda_oom(exc: BaseException | None) -> BaseException | None:
    """Return the first CUDA out-of-memory exception in `exc`'s `__cause__`/`__context__` chain, or None."""
    seen: set[int] = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        if is_cuda_oom(cur):
            return cur
        seen.add(id(cur))
        cur = cur.__cause__ or cur.__context__
    return None


def caused_by_cuda_oom(exc: BaseException) -> bool:
    """The failure is a CUDA out of memory or was raised while handling one (`__cause__` / `__context__`).

    Only the exception that ended the phase is read: an out of memory a phase absorbed earlier (a batch halved) and
    a later failure of another kind are not tied together (PR #1352 codex review round 5).

    transformers' `save_pretrained` wraps any per-shard `revert_weight_conversion` failure in a generic
    `RuntimeError("We could not revert some weight conversions because of offlading...")`. A pure conversion
    failure has no CUDA OOM in its chain and returns `False`; a wrapped genuine CUDA OOM keeps its OOM
    classification so recovery still works (issue #1375, PR #1376 codex review round 2)."""
    return find_cuda_oom(exc) is not None


def gpu_only_max_memory() -> dict[int, int]:
    """A weight budget on every visible card and none on the CPU, read the way `max_memory_parts` reads a card: the
    free memory less a twentieth of the card for activations (issue #154). accelerate puts what does not fit on
    `disk` rather than failing, so the load is checked afterwards (`check_gpu_only_placement`)."""
    budget: dict[int, int] = {}
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        budget[index] = int(max(free - total // 20, 0))
    return budget


def check_gpu_only_placement(model) -> None:
    """Raise `GpuOnlyLoadDoesNotFit` when a GPU-only load put a module on the CPU or the disk."""
    placed = getattr(model, "hf_device_map", None) or {}
    spilled = sorted({str(name) for name, where in placed.items() if str(where) in ("cpu", "disk")})
    if spilled:
        raise GpuOnlyLoadDoesNotFit(
            f"the whole model was asked on the GPU ({GPU_ONLY_ENV}=1), and {len(spilled)} modules did not fit "
            f"(first: {spilled[0]}); run.sh retries the phase with the offload on (issue #1349)")


def check_no_disk_placement(model) -> None:
    """Raise `DiskOffloadNotAllowed` when a load put a module on disk while disk offload is disabled (issue #1353)."""
    placed = getattr(model, "hf_device_map", None) or {}
    on_disk = sorted({str(name) for name, where in placed.items() if str(where) == "disk"})
    if on_disk:
        limit = ram_limit_bytes()
        ram_note = (
            f" Active RAM limit is {_fmt_gib(limit)} (override with --ram-limit-pct / --ram-limit if host RAM allows)."
            if limit is not None else ""
        )
        raise DiskOffloadNotAllowed(
            f"{len(on_disk)} modules did not fit in GPU + CPU memory and were placed on disk "
            f"(first: {on_disk[0]}), while disk offload is disabled ({NO_DISK_OFFLOAD_ENV}=1).{ram_note} "
            f"Pass --allow-disk-offload to run.sh (or set {ALLOW_DISK_OFFLOAD_ENV}=1) to enable disk offload, "
            f"or raise the host/GPU memory budget (issue #1353)")


_INFERRED_MAPS = ("auto", "balanced", "balanced_low_0", "sequential")


def plan_load(device, cap):
    """The device map, the weight budget and whether the load must stay on the GPU, for one model load (issue #1349).

    - The retry run.sh makes after a CUDA out of memory (`ABULATOR_OFFLOAD_FALLBACK` set, with a budget): a device
      named as it is (`cuda`, `cuda:N`) would put the whole model there again and ignore the budget, so the map is
      inferred instead, on that card and the CPU only (PR #1352 codex and agy review round 1).
    - The first attempt (`ABULATOR_GPU_ONLY=1`, no budget named): an inferred map gets a budget on the cards and none
      on the CPU; a named device loads as it is and runs out of memory there if the weights do not fit.
    """
    dev = str(device)
    single = dev == "cuda" or dev.startswith("cuda:")
    if offload_fallback_reason() and cap:
        cap = _gpu_bounded_now(_cpu_bounded_now(cap))
    if offload_fallback_reason() and cap and single and torch.cuda.is_available():
        index = int(dev.split(":", 1)[1]) if ":" in dev else torch.cuda.current_device()
        kept = {k: v for k, v in cap.items() if k == index or not isinstance(k, int)}
        if index not in kept:
            free, total = torch.cuda.mem_get_info(index)
            kept[index] = int(total * _fallback_gpu_fraction())
        return "auto", kept, False
    gpu_only = gpu_only_requested() and not cap and torch.cuda.is_available() and (single or dev in _INFERRED_MAPS)
    if gpu_only and dev in _INFERRED_MAPS:
        cap = {**gpu_only_max_memory(), "cpu": 0}
    return device, cap, gpu_only


def _host_bytes_free_with_swap() -> int | None:
    """Host memory left for offload fallback, including usable swap headroom when `--allow-ram-swap` is active
    (issue #1509)."""
    left = _host_bytes_free()
    if left is None:
        return None
    left = max(0, int(left))
    if ram_limit_info()["swap_allowed"] is True:
        left += max(0, int(_available_swap_bytes()))
    return left


def _cpu_bounded_now(cap):
    """The retry's CPU budget bounded by the host memory left at this load: a phase that holds a base and an edited
    copy loads twice, and the budget read before the phase would let the two together pass what the host or the
    cgroup allows (PR #1352 codex review round 8). Includes available swap headroom when `--allow-ram-swap` is active,
    consistent with `fallback_max_memory` (issue #1509)."""
    if "cpu" not in cap:
        return cap
    left = _host_bytes_free_with_swap()
    if left is None:
        return cap
    from .provenance import _memory_bytes

    bounded = dict(cap)
    bounded["cpu"] = int(min(_memory_bytes(cap["cpu"]), left * FALLBACK_CPU_FRACTION))
    return bounded


def _gpu_bounded_now(cap):
    """The retry's budget on each card bounded by the memory free on it at this load, less the activations' room: a
    phase that keeps a base and an edited copy on one card would otherwise leave the second load only the twentieth
    `max_memory_for_load` keeps (PR #1352 codex review round 11)."""
    if not torch.cuda.is_available():
        return cap
    fraction = _fallback_gpu_fraction()
    bounded = dict(cap)
    for key, value in cap.items():
        if not isinstance(key, int):
            continue
        free, total = torch.cuda.mem_get_info(key)
        from .provenance import _memory_bytes

        bounded[key] = int(max(min(_memory_bytes(value), free - total * (1 - fraction)), 0))
    return bounded


# What a GPU-only load is read under, for the record: the budget is set at the load from each card's free memory,
# so the rule is named rather than a number read again after the load (PR #1352 codex review round 8).
GPU_ONLY_BUDGET_RECORD = {"cpu": 0, "cuda": "each card's free memory at the load, less a twentieth of the card"}


def _is_disk_offload_value_error(exc: ValueError) -> bool:
    """True when transformers/accelerate refused the load because weights would be dispatched to disk without an
    `offload_folder`, avoiding unrelated ValueErrors whose model path happens to contain 'disk' or 'offload'
    (PR #1354 agy review round 1)."""
    text = str(exc).lower()
    return ("offload_folder" in text
            or "offload_dir" in text
            or "to the disk" in text
            or "on the disk" in text
            or "dispatched to disk" in text
            or "offload to disk" in text)


def load_checked(load, gpu_only: bool):
    """Run `load()`, turn a GPU-only spill into `GpuOnlyLoadDoesNotFit`, and refuse silent disk offload when
    `ABULATOR_NO_DISK_OFFLOAD=1` (issues #1349, #1353).

    accelerate puts what does not fit on `disk`, and transformers refuses some of those loads with a ValueError that
    asks for an `offload_folder` before any weight is read; both are a model that did not fit on the GPU (PR #1352
    codex review round 1)."""
    disallow_disk = not gpu_only and disk_offload_disallowed()
    try:
        model = load()
    except ValueError as exc:
        if gpu_only and _is_disk_offload_value_error(exc):
            raise GpuOnlyLoadDoesNotFit(
                f"the whole model was asked on the GPU ({GPU_ONLY_ENV}=1), and the load would put weights on disk: "
                f"{exc}") from exc
        if disallow_disk and _is_disk_offload_value_error(exc):
            raise DiskOffloadNotAllowed(
                f"the weights did not fit in GPU + CPU memory and would spill to disk ({NO_DISK_OFFLOAD_ENV}=1): "
                f"{exc}. Pass --allow-disk-offload to run.sh (or set {ALLOW_DISK_OFFLOAD_ENV}=1) to enable disk "
                f"offload (issue #1353)") from exc
        raise
    except Exception as exc:
        if caused_by_cuda_oom(exc):
            tag_oom_stage(exc, "model_load")
        raise
    if gpu_only:
        try:
            check_gpu_only_placement(model)
        except GpuOnlyLoadDoesNotFit:
            del model
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise
    elif disallow_disk:
        try:
            check_no_disk_placement(model)
        except DiskOffloadNotAllowed:
            del model
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise
    return model


# Share of each card's total the retry loads weights onto; the rest is left for activations (generation at batch 64
# on a 35B MoE held ~40% of a 48 GB card on top of the weights). `ABULATOR_OFFLOAD_FALLBACK_GPU_FRACTION` replaces it.
FALLBACK_GPU_FRACTION = 0.6
FALLBACK_GPU_FRACTION_ENV = "ABULATOR_OFFLOAD_FALLBACK_GPU_FRACTION"
# Share of the host memory the retry may hold offloaded weights in, read as the smaller of what the host has free and
# what the cgroup the run is in still allows.
FALLBACK_CPU_FRACTION = 0.8


def _host_bytes_free() -> int | None:
    free = None
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    for left in (_cgroup_bytes_left(), _cgroup_v1_bytes_left(), ram_limit_bytes()):
        if left is not None:
            free = left if free is None else min(free, left)
    return free


def _reclaimable(base: str, keys: tuple[str, ...]) -> int:
    """The file cache a cgroup holds that the kernel can drop (`memory.stat`), 0 when it cannot be read. Both
    inactive and active file cache from the shards the failed first attempt read stay charged to the cgroup after
    the process exits (neither includes `shmem` such as pinned expert offload), so neither is read as used (PR #1352
    agy review round 11, issue #1353)."""
    total = 0
    try:
        with open(base + "/memory.stat", encoding="ascii") as fh:
            for line in fh:
                name, _, value = line.partition(" ")
                if name in keys:
                    total += int(value.strip())
    except (OSError, ValueError):
        pass
    return total


def _cgroup_v1_bytes_left(root: str = "/sys/fs/cgroup/memory",
                          proc_cgroup: str = "/proc/self/cgroup") -> int | None:
    """The smallest allowance left on the cgroup v1 memory controller the run is in and its parents (PR #1352 codex
    review round 10). A limit at or above 2**62 is v1's way of naming none."""
    try:
        with open(proc_cgroup, encoding="ascii") as fh:
            rel = None
            for line in fh:
                fields = line.strip().split(":", 2)
                if len(fields) == 3 and "memory" in fields[1].split(","):
                    rel = fields[2]
                    break
    except OSError:
        return None
    if rel is None:
        return None
    parts = [p for p in rel.split("/") if p]
    smallest = None
    for depth in range(len(parts), -1, -1):
        base = root + ("/" + "/".join(parts[:depth]) if depth else "")
        try:
            with open(base + "/memory.limit_in_bytes", encoding="ascii") as fh:
                cap = int(fh.read().strip())
            if cap >= 1 << 62:
                continue
            with open(base + "/memory.usage_in_bytes", encoding="ascii") as fh:
                used = int(fh.read().strip())
            used = max(used - _reclaimable(base, ("total_inactive_file", "total_active_file")), 0)
        except (OSError, ValueError):
            continue
        left = max(cap - used, 0)
        smallest = left if smallest is None else min(smallest, left)
    return smallest


def _cgroup_bytes_left(root: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup") -> int | None:
    """The smallest allowance left on the cgroup the run is in and on every cgroup above it: a nested cgroup whose
    own memory.max is `max` is still bound by its parent's (PR #1352 codex review round 3)."""
    try:
        with open(proc_cgroup, encoding="ascii") as fh:
            rel = next((ln.strip().split("::", 1)[1] for ln in fh if ln.startswith("0::")), None)
    except OSError:
        return None
    if rel is None:
        return None
    parts = [p for p in rel.split("/") if p]
    smallest = None
    # Down to depth 0: in a container with its own cgroup namespace the run reads `0::/`, and the container's limit
    # is on the root (PR #1352 codex and agy review round 4).
    for depth in range(len(parts), -1, -1):
        base = root + ("/" + "/".join(parts[:depth]) if depth else "")
        try:
            with open(base + "/memory.max", encoding="ascii") as fh:
                cap = fh.read().strip()
            if cap == "max":
                continue
            with open(base + "/memory.current", encoding="ascii") as fh:
                used = int(fh.read().strip())
            used = max(used - _reclaimable(base, ("inactive_file", "active_file")), 0)
        except (OSError, ValueError):
            continue
        left = max(int(cap) - used, 0)
        smallest = left if smallest is None else min(smallest, left)
    return smallest


def _fallback_gpu_fraction() -> float:
    raw = (os.environ.get(FALLBACK_GPU_FRACTION_ENV) or "").strip()
    fraction = float(raw) if raw else FALLBACK_GPU_FRACTION
    if not 0 < fraction <= 1:
        raise ValueError(f"{FALLBACK_GPU_FRACTION_ENV} must be in (0, 1], got {raw!r}")
    return fraction


def fallback_max_memory() -> dict[str, str]:
    """The `ABULATOR_MAX_MEMORY` run.sh exports on the retry: a share of every visible card's total and a share of the
    host memory left, so the weights that do not fit go to the CPU (issue #1349)."""
    fraction = _fallback_gpu_fraction()
    budget: dict[str, str] = {}
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        # The share of the card's total, bounded by what is free now less the same room for activations: on a card
        # another process holds part of, the weights go to the CPU instead of running out again (PR #1352 codex
        # review round 7). MiB keeps a small or zero budget from rounding up to a whole GiB.
        weights = max(min(total * fraction, free - total * (1 - fraction)), 0)
        budget[str(index)] = f"{int(weights) // (1 << 20)}MiB"
    host = _host_bytes_free_with_swap()
    if host is not None:
        # A cgroup with nothing left reads 0, which is a budget, not a measurement that failed: the CPU key stays, so
        # accelerate does not infer a larger host budget than the cgroup allows (PR #1352 codex review round 6). MiB
        # keeps a small allowance from rounding up to a whole GiB.
        budget["cpu"] = f"{int(host * FALLBACK_CPU_FRACTION) // (1 << 20)}MiB"
    return budget


def _cli_fallback_main(argv: list[str] | None = None) -> int:
    import argparse
    import contextlib
    import json
    import sys

    parser = argparse.ArgumentParser(prog="python -m ablator.cuda_oom")
    parser.add_argument("--model", default=None)
    parser.add_argument("--phase", default=None)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args(argv)

    # Keep stdout strictly reserved for the JSON budget so trust_remote_code or library prints cannot corrupt
    # ABULATOR_MAX_MEMORY (Claude R2 P2 #5).
    with contextlib.redirect_stdout(sys.stderr):
        budget = fallback_max_memory()
        if args.model and ram_limit_bytes() is not None:
            model_bytes = estimate_model_weight_bytes(
                args.model,
                revision=args.revision,
                trust_remote_code=True if args.trust_remote_code else None,
            )
            if model_bytes is not None:
                from .provenance import _memory_bytes

                gpu_budget_bytes = _gpu_budget_bytes_for_device(budget, args.device)
                cpu_budget_bytes = int(_memory_bytes(budget["cpu"])) if "cpu" in budget else None
                try:
                    check_offload_ram_budget(
                        model_bytes=model_bytes,
                        gpu_budget_bytes=gpu_budget_bytes,
                        cpu_budget_bytes=cpu_budget_bytes,
                        phase=args.phase,
                        run_dir=args.run_dir,
                    )
                except RamLimitExceeded as exc:
                    print(str(exc), file=sys.stderr)
                    return EXIT_RAM_LIMIT_EXCEEDED
    print(json.dumps(budget))
    return 0


if __name__ == "__main__":  # run.sh: python -m ablator.cuda_oom
    import sys

    sys.exit(_cli_fallback_main())
