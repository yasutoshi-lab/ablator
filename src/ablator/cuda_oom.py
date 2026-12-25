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
# Set by run.sh while offload fallback is armed: if a phase turns the offload on in-process (after an irreversible
# external step such as releasing a generation server), it writes the budget and reason here so run.sh keeps the
# offload for later phases and reports it in the summary (PR #1352 codex and agy review round 14).
FALLBACK_STATE_FILE_ENV = "ABULATOR_OFFLOAD_FALLBACK_STATE_FILE"
# Set by run.sh by default (issue #1353): refuse silent disk offload unless the caller explicitly opts in with
# --allow-disk-offload or ABULATOR_ALLOW_DISK_OFFLOAD=1.
NO_DISK_OFFLOAD_ENV = "ABULATOR_NO_DISK_OFFLOAD"
ALLOW_DISK_OFFLOAD_ENV = "ABULATOR_ALLOW_DISK_OFFLOAD"
OFFLOAD_FOLDER_ENV = "ABULATOR_OFFLOAD_FOLDER"


class GpuOnlyLoadDoesNotFit(RuntimeError):
    """The weights did not fit on the GPU when the run asked for the whole model there (issue #1349)."""


class DiskOffloadNotAllowed(RuntimeError):
    """The weights did not fit in GPU + CPU memory and spilled to disk while disk offload is disabled (issue #1353)."""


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


def turn_offload_on_in_process(reason: str) -> dict[str, str]:
    """Turn the offload on inside this process when a phase cannot be restarted from the start (PR #1352 codex review
    round 13)."""
    import gc
    import json

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    budget = fallback_max_memory()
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


def run_with_in_process_offload_retry(step, *, cleanup=None, reason: str):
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
        budget = turn_offload_on_in_process(reason)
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
        raise DiskOffloadNotAllowed(
            f"{len(on_disk)} modules did not fit in GPU + CPU memory and were placed on disk "
            f"(first: {on_disk[0]}), while disk offload is disabled ({NO_DISK_OFFLOAD_ENV}=1). "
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


def _cpu_bounded_now(cap):
    """The retry's CPU budget bounded by the host memory left at this load: a phase that holds a base and an edited
    copy loads twice, and the budget read before the phase would let the two together pass what the host or the
    cgroup allows (PR #1352 codex review round 8)."""
    if "cpu" not in cap:
        return cap
    left = _host_bytes_free()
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
    for left in (_cgroup_bytes_left(), _cgroup_v1_bytes_left()):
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
    host = _host_bytes_free()
    if host is not None:
        # A cgroup with nothing left reads 0, which is a budget, not a measurement that failed: the CPU key stays, so
        # accelerate does not infer a larger host budget than the cgroup allows (PR #1352 codex review round 6). MiB
        # keeps a small allowance from rounding up to a whole GiB.
        budget["cpu"] = f"{int(host * FALLBACK_CPU_FRACTION) // (1 << 20)}MiB"
    return budget


if __name__ == "__main__":  # run.sh: python -m ablator.cuda_oom
    import json

    print(json.dumps(fallback_max_memory()))
