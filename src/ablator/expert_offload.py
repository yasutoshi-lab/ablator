"""Offloaded MoE experts read from pinned memory, the routed experts only (issue #763, #1111).

accelerate's offload hook puts a module's whole weight on the GPU before every forward, from pageable memory: a
fused expert tensor (`experts.gate_up_proj`, `experts.down_proj`, all of a layer's experts in one tensor) crosses
PCIe whole for every generated token, at the speed pageable memory allows. This module takes the fused expert
modules off that hook and holds their weights pinned on the CPU; before each forward it copies the rows of the
experts the router picked into a pre-allocated per-device ping-pong staging buffer (falling back to dynamic
`torch.empty` if a slice exceeds the configured cap or pre-allocation hits OOM) on a dedicated CUDA copy stream,
synchronizing with the compute stream via `torch.cuda.Event`, and runs the module's own forward on it. The forward
is transformers' own, reading only the experts the router picked, so the numbers are the hook's bit for bit.

The pinned tensor is the one the offload map holds (the map's entry is replaced by it), so a write through the map
and a write through the parameter land in the same storage, and the weights are not held twice.

`ABULATOR_EXPERT_OFFLOAD=pinned` turns it on at load. Unset leaves accelerate's hook as it was.
"""

from __future__ import annotations

import math
import os
import types
from typing import Any

import torch

ENV = "ABULATOR_EXPERT_OFFLOAD"
STAGING_MB_ENV = "ABULATOR_EXPERT_OFFLOAD_STAGING_MB"
MODES = ("hook", "pinned", "pageable")
NUM_STAGING_SLOTS = 2
STAGING_ALIGN_BYTES = 256
DEFAULT_MAX_STAGING_BYTES = 512 * 1024 * 1024  # 512 MiB total per device (256 MiB per ping-pong slot)


def _align_up(nbytes: int, align: int = STAGING_ALIGN_BYTES) -> int:
    """Round `nbytes` up to a multiple of `align` (power of two) for DMA-friendly typed views."""
    return (nbytes + align - 1) & ~(align - 1)


def _resolve_max_staging_bytes(max_staging_bytes: int | None) -> int:
    """Resolve the per-device staging budget in bytes from the explicit argument or environment."""
    if max_staging_bytes is None:
        raw = os.environ.get(STAGING_MB_ENV)
        if raw is not None and raw.strip():
            try:
                mb = int(raw.strip())
            except ValueError as exc:
                raise ValueError(f"{STAGING_MB_ENV}={raw!r}: expected non-negative integer MiB") from exc
            if mb < 0:
                raise ValueError(f"{STAGING_MB_ENV}={raw!r}: expected non-negative integer MiB")
            return mb * 1024 * 1024
        return DEFAULT_MAX_STAGING_BYTES
    if max_staging_bytes < 0:
        raise ValueError(f"max_staging_bytes must be >= 0, got {max_staging_bytes}")
    return int(max_staging_bytes)


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


class _DeviceStagingPool:
    """Per-device ping-pong staging buffers and dedicated CUDA copy stream/events (issue #1111).

    Two flat `uint8` staging slots are shared across all offloaded expert modules executing on `device`. Each
    forward claims one slot (`next_slot`), slices aligned typed views for its parameters, and (on CUDA) enqueues
    H2D copies on `copy_stream` guarded by per-slot `ready_events` / `done_events` so DMA overlaps with
    `compute_stream` index-remapping / input preparation without per-step `torch.empty` churn or overwriting a
    slot still in flight on the compute stream.
    """

    def __init__(self, device: torch.device, slot_bytes: int) -> None:
        self.device = device
        self.slots: list[torch.Tensor] = []
        self.slot_bytes: int = 0
        self.next_slot: int = 0
        self.copy_stream: Any = None
        self.ready_events: list[Any] = []
        self.done_events: list[Any] = []
        self.slot_in_use: list[bool] = [False] * NUM_STAGING_SLOTS

        if slot_bytes > 0:
            aligned_slot = _align_up(slot_bytes)
            allocated: list[torch.Tensor] = []
            try:
                for _ in range(NUM_STAGING_SLOTS):
                    allocated.append(torch.empty(aligned_slot, dtype=torch.uint8, device=device))
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                if not _is_oom_error(exc):
                    raise
                allocated.clear()
            else:
                self.slots = allocated
                self.slot_bytes = aligned_slot

        if device.type == "cuda":
            self.copy_stream = torch.cuda.Stream(device=device)
            if self.slots:
                # Slots were allocated on the current stream; establish a cross-stream dependency before
                # copy_stream's first write in case the caching allocator reused memory with pending work.
                self.copy_stream.wait_stream(torch.cuda.current_stream(device))
                for slot in self.slots:
                    if slot.is_cuda:
                        slot.record_stream(self.copy_stream)
            self.ready_events = [torch.cuda.Event() for _ in range(NUM_STAGING_SLOTS)]
            self.done_events = [torch.cuda.Event() for _ in range(NUM_STAGING_SLOTS)]

    @property
    def total_bytes(self) -> int:
        return sum(s.numel() * s.element_size() for s in self.slots)

    def acquire_slot(self) -> int:
        idx = self.next_slot
        self.next_slot = (idx + 1) % NUM_STAGING_SLOTS
        return idx

    def slice_from_slot(self, slot_idx: int, offset: int, shape: tuple[int, ...],
                        dtype: torch.dtype, elem_size: int) -> tuple[torch.Tensor | None, int]:
        """Return a contiguous typed view from `slots[slot_idx]` if it fits, else `(None, offset)`."""
        if not self.slots:
            return None, offset
        nbytes = math.prod(shape) * elem_size
        if offset + nbytes > self.slot_bytes:
            return None, offset
        raw = self.slots[slot_idx]
        view = raw[offset:offset + nbytes].view(dtype).view(shape)
        return view, _align_up(offset + nbytes)

    def release(self) -> int:
        """Release all staging buffers and CUDA stream/event references so VRAM is cleanly freed."""
        released = self.total_bytes
        if self.copy_stream is not None:
            for slot in self.slots:
                if slot.is_cuda:
                    slot.record_stream(self.copy_stream)
        self.slots.clear()
        self.slot_bytes = 0
        self.next_slot = 0
        self.copy_stream = None
        self.ready_events.clear()
        self.done_events.clear()
        self.slot_in_use = [False] * NUM_STAGING_SLOTS
        return released


def requested_mode() -> str:
    """The mode the environment names: `hook` (accelerate's, the default), `pinned` (page-locked CPU weights,
    routed experts copied), or `pageable` (same routed-expert path without `pin_memory()`, issue #1071)."""
    mode = (os.environ.get(ENV) or "hook").strip().lower()
    if mode not in MODES:
        raise SystemExit(f"{ENV}={mode!r}: name one of {', '.join(MODES)} (issue #763)")
    return mode


def _offloaded_experts(model) -> list[tuple[str, Any]]:
    """The fused expert modules accelerate offloaded: every direct parameter indexed by expert along dim 0."""
    found = []
    for name, module in model.named_modules():
        hook = getattr(module, "_hf_hook", None)
        if hook is None or not getattr(hook, "offload", False) or not type(module).__name__.endswith("Experts"):
            continue
        params = dict(module.named_parameters(recurse=False))
        if not params or any(len(list(child.parameters())) for child in module.children()):
            continue
        if not _takes_routed_indices(module):
            # A shared-expert module takes weights, not the router's indices, as its second argument (PR #1062
            # review round 1): only the routed experts are read row by row.
            continue
        count = getattr(module, "num_experts", None) or next(iter(params.values())).shape[0]
        if all(p.dim() >= 2 and p.shape[0] == count for p in params.values()):
            found.append((name, module))
    return found


def _takes_routed_indices(module) -> bool:
    """Whether the module's forward takes the router's expert indices second, as transformers' routed experts do
    (`hidden_states, top_k_index, top_k_weights`)."""
    import inspect

    try:
        names = list(inspect.signature(type(module).forward).parameters)
    except (TypeError, ValueError):
        return False
    if len(names) < 3:
        return False
    second = names[2].lower()
    return any(word in second for word in ("index", "indices", "selected_experts"))


def _read(weights_map, key: str) -> tuple[torch.Tensor, dict | None, str]:
    """The tensor the offload map holds for `key`, the dict it sits in (to put the pinned one back), and its key."""
    if isinstance(weights_map, dict):
        # A hook whose map is itself a plain dict (ablator's own rekey, `edit/weights.py`) holds the key unprefixed
        # (PR #1062 review round 3).
        if key in weights_map:
            return weights_map[key], weights_map, key
    dataset = getattr(weights_map, "dataset", None)
    prefix = getattr(weights_map, "prefix", "")
    # A loader holds the tensors in its `state_dict`; `accelerate.cpu_offload` hands the hook a plain dict (PR #1062
    # review round 1). Either way the entry is put back, so the weights are not held twice.
    state = dataset if isinstance(dataset, dict) else getattr(dataset, "state_dict", None)
    full = prefix + key
    if isinstance(state, dict) and full in state:
        return state[full], state, full
    return weights_map[key], None, full


def pin_offloaded_experts(model, *, pin: bool = True, max_staging_bytes: int | None = None) -> dict[str, Any]:
    """Move the offloaded fused experts off accelerate's hook and read only the routed ones (issue #763, #1071, #1111).

    When `pin` is True (default, `ABULATOR_EXPERT_OFFLOAD=pinned`), CPU weights are placed in page-locked memory on
    CUDA hosts; when `pin` is False (`ABULATOR_EXPERT_OFFLOAD=pageable`), the same routed-expert forward runs from
    pageable RAM so pinning can be weighed apart from hook removal and selective copy.

    Pre-allocates a per-device ping-pong staging pool (2 slots per device, bounded by `max_staging_bytes` total per
    device) and, on CUDA devices, a dedicated copy stream + events so H2D copies overlap with compute without
    per-step `torch.empty` allocator churn. If a requested slice exceeds the slot capacity or pre-allocation hits
    OOM, `_routed_forward` automatically falls back to dynamic `torch.empty`.

    Returns the record of what was moved. A model with no offloaded fused experts is left as it was.
    """
    from accelerate.hooks import remove_hook_from_module

    budget_bytes = _resolve_max_staging_bytes(max_staging_bytes)
    per_slot_cap = (budget_bytes // NUM_STAGING_SLOTS) & ~(STAGING_ALIGN_BYTES - 1)

    modules = _offloaded_experts(model)
    mode = "pinned" if pin else "pageable"
    pinned_bytes = 0
    device_modules: dict[torch.device, list[Any]] = {}
    device_max_aligned: dict[torch.device, int] = {}

    for name, module in modules:
        hook = module._hf_hook
        device = torch.device(hook.execution_device if not isinstance(hook.execution_device, int)
                              else f"cuda:{hook.execution_device}")
        weights_map = hook.weights_map
        held = {}
        module_aligned_bytes = 0
        for pname, _ in list(module.named_parameters(recurse=False)):
            tensor, state, full = _read(weights_map, pname)
            stored = tensor.detach().to("cpu").contiguous()
            # Pinning needs a CUDA driver; `pageable` skips `pin_memory()` intentionally (issue #1071).
            if pin and torch.cuda.is_available():
                stored = stored.pin_memory()
            if state is not None:
                # The map holds the stored tensor from now on: one storage for the map and the parameter.
                state[full] = stored
            held[pname] = torch.nn.Parameter(stored, requires_grad=False)
            nbytes = stored.numel() * stored.element_size()
            pinned_bytes += nbytes
            module_aligned_bytes += _align_up(nbytes)
        remove_hook_from_module(module)
        for pname, param in held.items():
            module._parameters[pname] = param
        module._ablator_orig_hook = hook
        module._ablator_pinned = {"device": device, "names": list(held)}
        module._ablator_forward = module.forward
        module.forward = types.MethodType(_routed_forward, module)
        device_modules.setdefault(device, []).append(module)
        device_max_aligned[device] = max(device_max_aligned.get(device, 0), module_aligned_bytes)

    pools: dict[torch.device, _DeviceStagingPool] = {}
    for device, mods in device_modules.items():
        slot_bytes = min(device_max_aligned[device], per_slot_cap)
        pool = _DeviceStagingPool(device, slot_bytes)
        pools[device] = pool
        for mod in mods:
            mod._ablator_staging = pool

    if pools:
        model._ablator_staging_pools = pools

    staging_bytes = sum(p.total_bytes for p in pools.values())
    staging_slots = NUM_STAGING_SLOTS if staging_bytes > 0 else 0

    return {"mode": mode, "modules": len(modules), "pinned_bytes": int(pinned_bytes) if pin else 0,
            "stored_bytes": int(pinned_bytes),
            # The most one forward holds on the GPU at once: the largest expert module's tensors, made for the forward.
            "gpu_bytes_per_forward": int(max((sum(t.numel() * t.element_size() for t in m.parameters(recurse=False))
                                               for _, m in modules), default=0)),
            "staging_bytes": int(staging_bytes),
            "staging_slots": staging_slots,
            "named_by": (f"{ENV}={mode}: the offloaded fused experts are held in "
                         f"{'pinned' if pin else 'pageable'} CPU memory and only the experts the router picked are "
                         "copied to the GPU before each forward (issue #763, #1071, #1111)")}


def unpin_offloaded_experts(model) -> dict[str, int]:
    """Restore patched expert forwards/offload hooks and release all staging buffers and CUDA streams/events (issue #1111)."""
    from accelerate.hooks import add_hook_to_module

    released_bytes = 0
    seen_pools: set[int] = set()
    unpinned_modules = 0

    for module in model.modules():
        pool = getattr(module, "_ablator_staging", None)
        if pool is not None:
            if id(pool) not in seen_pools:
                seen_pools.add(id(pool))
                released_bytes += pool.release()
            delattr(module, "_ablator_staging")
        if hasattr(module, "_ablator_pinned"):
            original_forward = getattr(module, "_ablator_forward", None)
            if original_forward is not None:
                module.forward = original_forward
                delattr(module, "_ablator_forward")
            orig_hook = getattr(module, "_ablator_orig_hook", None)
            if hasattr(module, "_ablator_orig_hook"):
                delattr(module, "_ablator_orig_hook")
            delattr(module, "_ablator_pinned")
            if orig_hook is not None:
                add_hook_to_module(module, orig_hook)
            unpinned_modules += 1

    model_pools = getattr(model, "_ablator_staging_pools", None)
    if isinstance(model_pools, dict):
        for pool in model_pools.values():
            if id(pool) not in seen_pools:
                seen_pools.add(id(pool))
                released_bytes += pool.release()
        model_pools.clear()
        delattr(model, "_ablator_staging_pools")

    return {"modules": unpinned_modules, "released_bytes": int(released_bytes)}


def _contiguous_runs(indices: list[int]) -> list[tuple[int, int]]:
    """Merge sorted expert indices into contiguous `[start, stop)` slices to reduce copy calls (issue #1071)."""
    if not indices:
        return []
    runs: list[tuple[int, int]] = []
    start = prev = indices[0]
    for idx in indices[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            runs.append((start, prev + 1))
            start = prev = idx
    runs.append((start, prev + 1))
    return runs


def _routed_forward(self, hidden_states, top_k_index, *args, **kwargs):
    """Copy the routed experts' rows into GPU buffers for this forward and run the module's own forward on them.

    - Uses a pre-allocated per-device ping-pong staging pool when available, falling back to `torch.empty` if a
      slice exceeds the slot capacity or staging is disabled (issue #1111).
    - On CUDA devices, H2D copies are enqueued on a dedicated `copy_stream` immediately after routed indices are
      resolved so DMA overlaps with `compute_stream` input transfers and index remapping, synchronized via
      per-slot ready/done `torch.cuda.Event`s before compute reads and before a ping-pong slot is reused.
    - When nearly all experts are routed (`len(picked) * 4 >= count * 3`), copy the full tensor in one contiguous
      DMA transfer instead of issuing per-expert `copy_` calls (issue #1071).
    - Otherwise, allocate/slice a compact `(len(picked), ...)` buffer, copy contiguous index runs, and remap
      `top_k_index` to `0..len(picked)-1` so GPU buffer VRAM scales with the routed experts rather than all experts.
    """
    state = self._ablator_pinned
    device = state["device"]
    pool: _DeviceStagingPool | None = getattr(self, "_ablator_staging", None)
    top_k_index = top_k_index.to(device)
    if top_k_index.is_floating_point():
        raise TypeError(f"{type(self).__name__} was handed floating-point values where the router's expert indices "
                        "go, so the routed rows cannot be read (issue #763)")
    count = self._parameters[state["names"][0]].shape[0]
    picked_t = torch.unique(top_k_index)
    picked_t = picked_t[(picked_t >= 0) & (picked_t < count)]
    n_picked = int(picked_t.numel())
    use_bulk = n_picked * 4 >= count * 3
    use_compact = (not use_bulk) and n_picked > 0
    runs = _contiguous_runs(picked_t.tolist()) if use_compact else []

    target_shapes = {
        pname: ((n_picked, *self._parameters[pname].shape[1:]) if use_compact else self._parameters[pname].shape)
        for pname in state["names"]
    }
    use_cuda_stream = device.type == "cuda" and pool is not None and pool.copy_stream is not None
    compute_stream = torch.cuda.current_stream(device) if use_cuda_stream else None
    # When autograd is active on grad-requiring inputs, ops may save weight buffers for backward; fall back to
    # dedicated per-forward allocations so subsequent ping-pong forwards cannot overwrite saved weights.
    needs_autograd_lifetime = torch.is_grad_enabled() and (
        hidden_states.requires_grad
        or any(torch.is_tensor(a) and a.requires_grad for a in args)
        or any(torch.is_tensor(v) and v.requires_grad for v in kwargs.values())
    )
    can_use_slot = (
        not needs_autograd_lifetime
        and pool is not None
        and pool.slot_bytes > 0
        and any(math.prod(target_shapes[pname]) * self._parameters[pname].element_size() <= pool.slot_bytes
                for pname in state["names"])
    )
    slot_idx = pool.acquire_slot() if (pool is not None and (can_use_slot or use_cuda_stream)) else 0

    held = {}
    had_num_experts = hasattr(self, "num_experts")
    saved_num_experts = getattr(self, "num_experts", None)
    slot_dispatched = False

    def _prepare_buffers() -> bool:
        offset = 0
        used_slot = False
        for pname in state["names"]:
            source = self._parameters[pname]
            held[pname] = source
            shape = target_shapes[pname]
            buffer = None
            if can_use_slot and pool is not None:
                buffer, offset = pool.slice_from_slot(slot_idx, offset, shape, source.dtype, source.element_size())
                if buffer is not None:
                    used_slot = True
            if buffer is None:
                buffer = torch.empty(shape, dtype=source.dtype, device=device)
                if use_cuda_stream and buffer.is_cuda:
                    buffer.record_stream(compute_stream)
            if use_bulk:
                buffer.copy_(source.data, non_blocking=True)
            elif use_compact:
                dst = 0
                for lo, hi in runs:
                    width = hi - lo
                    buffer[dst:dst + width].copy_(source.data[lo:hi], non_blocking=True)
                    dst += width
            self._parameters[pname] = torch.nn.Parameter(buffer, requires_grad=False)
        return used_slot

    def _prepare_inputs():
        dev_hidden = hidden_states.to(device)
        dev_args = tuple(a.to(device) if torch.is_tensor(a) else a for a in args)
        if use_compact:
            remap = torch.empty(count, dtype=top_k_index.dtype, device=device)
            remap[picked_t] = torch.arange(n_picked, dtype=top_k_index.dtype, device=device)
            in_range = (top_k_index >= 0) & (top_k_index < count)
            # Also remap the skipped-expert sentinel (`count`) to `n_picked` so experts using
            # `one_hot(..., num_classes=self.num_experts + 1)` stay in range (PR #1092 review round 1).
            fwd_index = torch.where(in_range, remap[top_k_index.clamp(0, count - 1)],
                                    torch.where(top_k_index == count,
                                                torch.full_like(top_k_index, n_picked), top_k_index))
        else:
            fwd_index = top_k_index
        return dev_hidden, fwd_index, dev_args

    try:
        # The preparation is inside the restore's scope: a buffer that fails to allocate (out of memory) after an
        # earlier one was put in place still leaves the module holding its CPU weights (PR #1062 review round 3).
        if use_cuda_stream and pool is not None:
            copy_stream = pool.copy_stream
            ready_event = pool.ready_events[slot_idx]
            with torch.cuda.stream(copy_stream):
                if can_use_slot and pool.slot_in_use[slot_idx]:
                    copy_stream.wait_event(pool.done_events[slot_idx])
                used_slot = _prepare_buffers()
                if used_slot and pool.slots[slot_idx].is_cuda:
                    pool.slots[slot_idx].record_stream(copy_stream)
                ready_event.record(copy_stream)
            # Run input transfers and index remapping on compute_stream while copy_stream executes H2D DMA.
            hidden_states, forward_index, args = _prepare_inputs()
            compute_stream.wait_event(ready_event)
            if used_slot and pool.slots[slot_idx].is_cuda:
                pool.slots[slot_idx].record_stream(compute_stream)
            slot_dispatched = used_slot
        else:
            _prepare_buffers()
            hidden_states, forward_index, args = _prepare_inputs()
        if use_compact and had_num_experts:
            self.num_experts = n_picked
        return self._ablator_forward(hidden_states, forward_index, *args, **kwargs)
    finally:
        if slot_dispatched and pool is not None:
            pool.done_events[slot_idx].record(compute_stream)
            pool.slot_in_use[slot_idx] = True
        if had_num_experts:
            self.num_experts = saved_num_experts
        for pname, source in held.items():
            self._parameters[pname] = source
