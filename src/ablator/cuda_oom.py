"""CUDA out of memory as a phase's outcome, so the runner can retry the phase with the offload on (issue #1349).

run.sh first runs a phase with the whole model on the GPU. A phase that ends on a CUDA allocation the card could not
make, or whose weights did not fit on the GPU at load, exits with `EXIT_CUDA_OOM`; run.sh then turns the offload on and
runs the same phase again. An allocation a phase absorbs on its own (a trial batch halved, the layer-gradient fit
halved) never reaches here.
"""

from __future__ import annotations

import os

import torch

# EX_TEMPFAIL: a failure a retry under other settings can get past, apart from 1 (a phase failed) and 2 (a wrong call).
EXIT_CUDA_OOM = 75
# Set by run.sh on the first attempt: load the whole model on the GPU, and fail instead of spilling to CPU or disk.
GPU_ONLY_ENV = "ABULATOR_GPU_ONLY"
# Set by run.sh on the retry: why the offload was turned on, so the record can name it.
FALLBACK_ENV = "ABULATOR_OFFLOAD_FALLBACK"


class GpuOnlyLoadDoesNotFit(RuntimeError):
    """The weights did not fit on the GPU when the run asked for the whole model there (issue #1349)."""


def gpu_only_requested() -> bool:
    return (os.environ.get(GPU_ONLY_ENV) or "").strip() == "1"


def offload_fallback_reason() -> str | None:
    return (os.environ.get(FALLBACK_ENV) or "").strip() or None


def is_cuda_oom(exc: BaseException) -> bool:
    """A CUDA allocation the card could not make, as torch raises it, or a GPU-only load that did not fit."""
    if isinstance(exc, GpuOnlyLoadDoesNotFit):
        return True
    oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if oom is not None and isinstance(exc, oom):
        return True
    return isinstance(exc, RuntimeError) and "cuda out of memory" in str(exc).lower()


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


# Share of each card's total the retry loads weights onto; the rest is left for activations (generation at batch 64
# on a 35B MoE held ~40% of a 48 GB card on top of the weights). `ABULATOR_OFFLOAD_FALLBACK_GPU_FRACTION` replaces it.
FALLBACK_GPU_FRACTION = 0.6
FALLBACK_GPU_FRACTION_ENV = "ABULATOR_OFFLOAD_FALLBACK_GPU_FRACTION"
# Share of the host memory the retry may hold offloaded weights in, read as the smaller of what the host has free and
# what the cgroup the run is in still allows.
FALLBACK_CPU_FRACTION = 0.8


def _gib(n: float) -> str:
    return f"{max(int(n) // (1 << 30), 1)}GiB"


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
    try:
        with open("/proc/self/cgroup", encoding="ascii") as fh:
            rel = next((ln.strip().split("::", 1)[1] for ln in fh if ln.startswith("0::")), None)
        if rel is not None:
            base = "/sys/fs/cgroup" + rel.rstrip("/")
            with open(base + "/memory.max", encoding="ascii") as fh:
                cap = fh.read().strip()
            if cap != "max":
                with open(base + "/memory.current", encoding="ascii") as fh:
                    used = int(fh.read().strip())
                left = max(int(cap) - used, 0)
                free = left if free is None else min(free, left)
    except (OSError, ValueError, StopIteration):
        pass
    return free


def fallback_max_memory() -> dict[str, str]:
    """The `ABULATOR_MAX_MEMORY` run.sh exports on the retry: a share of every visible card's total and a share of the
    host memory left, so the weights that do not fit go to the CPU (issue #1349)."""
    raw = (os.environ.get(FALLBACK_GPU_FRACTION_ENV) or "").strip()
    fraction = float(raw) if raw else FALLBACK_GPU_FRACTION
    if not 0 < fraction <= 1:
        raise ValueError(f"{FALLBACK_GPU_FRACTION_ENV} must be in (0, 1], got {raw!r}")
    budget: dict[str, str] = {}
    for index in range(torch.cuda.device_count()):
        _free, total = torch.cuda.mem_get_info(index)
        budget[str(index)] = _gib(total * fraction)
    host = _host_bytes_free()
    if host:
        budget["cpu"] = _gib(host * FALLBACK_CPU_FRACTION)
    return budget


if __name__ == "__main__":  # run.sh: python -m ablator.cuda_oom
    import json

    print(json.dumps(fallback_max_memory()))
