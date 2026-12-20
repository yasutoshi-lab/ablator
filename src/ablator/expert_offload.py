"""Offloaded MoE experts read from pinned memory, the routed experts only (issue #763).

accelerate's offload hook puts a module's whole weight on the GPU before every forward, from pageable memory: a
fused expert tensor (`experts.gate_up_proj`, `experts.down_proj`, all of a layer's experts in one tensor) crosses
PCIe whole for every generated token, at the speed pageable memory allows. This module takes the fused expert
modules off that hook and holds their weights pinned on the CPU; before each forward it copies the rows of the
experts the router picked into a GPU buffer made for that forward (and given back after it), and runs the module's own forward
on it. The forward is transformers' own, reading only the experts the router picked, so the numbers are the hook's.

The pinned tensor is the one the offload map holds (the map's entry is replaced by it), so a write through the map
and a write through the parameter land in the same storage, and the weights are not held twice.

`ABULATOR_EXPERT_OFFLOAD=pinned` turns it on at load. Unset leaves accelerate's hook as it was.
"""

from __future__ import annotations

import os
import types
from typing import Any

import torch

ENV = "ABULATOR_EXPERT_OFFLOAD"
MODES = ("hook", "pinned", "pageable")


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


def pin_offloaded_experts(model, *, pin: bool = True) -> dict[str, Any]:
    """Move the offloaded fused experts off accelerate's hook and read only the routed ones (issue #763, #1071).

    When `pin` is True (default, `ABULATOR_EXPERT_OFFLOAD=pinned`), CPU weights are placed in page-locked memory on
    CUDA hosts; when `pin` is False (`ABULATOR_EXPERT_OFFLOAD=pageable`), the same routed-expert forward runs from
    pageable RAM so pinning can be weighed apart from hook removal and selective copy.

    Returns the record of what was moved. A model with no offloaded fused experts is left as it was.
    """
    from accelerate.hooks import remove_hook_from_module

    modules = _offloaded_experts(model)
    mode = "pinned" if pin else "pageable"
    pinned_bytes = 0
    for name, module in modules:
        hook = module._hf_hook
        device = torch.device(hook.execution_device if not isinstance(hook.execution_device, int)
                              else f"cuda:{hook.execution_device}")
        weights_map = hook.weights_map
        held = {}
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
            pinned_bytes += stored.numel() * stored.element_size()
        remove_hook_from_module(module)
        for pname, param in held.items():
            module._parameters[pname] = param
        module._ablator_pinned = {"device": device, "names": list(held)}
        module._ablator_forward = module.forward
        module.forward = types.MethodType(_routed_forward, module)
    return {"mode": mode, "modules": len(modules), "pinned_bytes": int(pinned_bytes) if pin else 0,
            "stored_bytes": int(pinned_bytes),
            # The most one forward holds on the GPU at once: the largest expert module's tensors, made for the forward.
            "gpu_bytes_per_forward": int(max((sum(t.numel() * t.element_size() for t in m.parameters(recurse=False))
                                               for _, m in modules), default=0)),
            "named_by": (f"{ENV}={mode}: the offloaded fused experts are held in "
                         f"{'pinned' if pin else 'pageable'} CPU memory and only the experts the router picked are "
                         "copied to the GPU before each forward (issue #763, #1071)")}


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
    """Copy the routed experts' rows into GPU buffers made for this forward and run the module's own forward on them.

    - When nearly all experts are routed (`len(picked) * 4 >= count * 3`), copy the full tensor in one contiguous
      DMA transfer instead of issuing per-expert `copy_` calls (issue #1071).
    - Otherwise, allocate a compact `(len(picked), ...)` buffer, copy contiguous index runs, and remap
      `top_k_index` to `0..len(picked)-1` so GPU buffer VRAM scales with the routed experts rather than all experts.
    """
    state = self._ablator_pinned
    device = state["device"]
    hidden_states = hidden_states.to(device)
    top_k_index = top_k_index.to(device)
    if top_k_index.is_floating_point():
        raise TypeError(f"{type(self).__name__} was handed floating-point values where the router's expert indices "
                        "go, so the routed rows cannot be read (issue #763)")
    args = tuple(a.to(device) if torch.is_tensor(a) else a for a in args)
    count = self._parameters[state["names"][0]].shape[0]
    picked_t = torch.unique(top_k_index)
    picked_t = picked_t[(picked_t >= 0) & (picked_t < count)]
    n_picked = int(picked_t.numel())
    use_bulk = n_picked * 4 >= count * 3
    use_compact = (not use_bulk) and n_picked > 0
    if use_compact:
        runs = _contiguous_runs(picked_t.tolist())
        remap = torch.empty(count, dtype=top_k_index.dtype, device=device)
        remap[picked_t] = torch.arange(n_picked, dtype=top_k_index.dtype, device=device)
        in_range = (top_k_index >= 0) & (top_k_index < count)
        # Also remap the skipped-expert sentinel (`count`) to `n_picked` so experts using
        # `one_hot(..., num_classes=self.num_experts + 1)` stay in range (PR #1092 review round 1).
        forward_index = torch.where(in_range, remap[top_k_index.clamp(0, count - 1)],
                                    torch.where(top_k_index == count,
                                                torch.full_like(top_k_index, n_picked), top_k_index))
    else:
        runs = []
        forward_index = top_k_index
    held = {}
    had_num_experts = hasattr(self, "num_experts")
    saved_num_experts = getattr(self, "num_experts", None)
    try:
        # The preparation is inside the restore's scope: a buffer that fails to allocate (out of memory) after an
        # earlier one was put in place still leaves the module holding its CPU weights (PR #1062 review round 3).
        for pname in state["names"]:
            source = self._parameters[pname]
            held[pname] = source
            if use_bulk:
                buffer = torch.empty(source.shape, dtype=source.dtype, device=device)
                buffer.copy_(source.data, non_blocking=True)
            elif use_compact:
                buffer = torch.empty((n_picked, *source.shape[1:]), dtype=source.dtype, device=device)
                dst = 0
                for lo, hi in runs:
                    width = hi - lo
                    buffer[dst:dst + width].copy_(source.data[lo:hi], non_blocking=True)
                    dst += width
            else:
                buffer = torch.empty(source.shape, dtype=source.dtype, device=device)
            self._parameters[pname] = torch.nn.Parameter(buffer, requires_grad=False)
        if use_compact and had_num_experts:
            self.num_experts = n_picked
        return self._ablator_forward(hidden_states, forward_index, *args, **kwargs)
    finally:
        if had_num_experts:
            self.num_experts = saved_num_experts
        for pname, source in held.items():
            self._parameters[pname] = source
