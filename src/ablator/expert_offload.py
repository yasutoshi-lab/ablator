"""Offloaded MoE experts read from pinned memory, the routed experts only (issue #763, #1111, #1112).

accelerate's offload hook puts a module's whole weight on the GPU before every forward, from pageable memory: a
fused expert tensor (`experts.gate_up_proj`, `experts.down_proj`, all of a layer's experts in one tensor) crosses
PCIe whole for every generated token, at the speed pageable memory allows. This module takes the fused expert
modules off that hook and holds their weights pinned on the CPU; before each forward it copies the rows of the
experts the router picked into a pre-allocated per-device ping-pong staging buffer (falling back to dynamic
`torch.empty` if a slice exceeds the configured cap or pre-allocation hits OOM) on a dedicated CUDA copy stream,
synchronizing with the compute stream via `torch.cuda.Event`, and runs the module's own forward on it.

Optionally, frequently routed ("hot") experts can be pinned directly on the execution device via
`populate_hot_experts` (bounded by an explicit or free-VRAM byte budget, with dynamic re-population / expansion
when VRAM frees up). Resident hot experts skip PCIe H2D transfers in `_routed_forward`, while non-resident ("cold")
experts still stream through the staging pool. Weight edits in `edit/weights.py` and `WeightUndo.restore()` call
`sync_hot_experts` so resident GPU copies never go stale. The forward is transformers' own, reading only the
experts the router picked in ascending expert-ID order, so the numbers are the hook's bit for bit.

The pinned tensor is the one the offload map holds (the map's entry is replaced by it), so a write through the map
and a write through the parameter land in the same storage, and the weights are not held twice.

`ABULATOR_EXPERT_OFFLOAD=pinned` turns it on at load. Unset leaves accelerate's hook as it was.
"""

from __future__ import annotations

import contextlib
import copy
import ctypes
import hashlib
import inspect
import json
import math
import os
import sys
import threading
import time
import types
import weakref
import zlib
from typing import Any

import torch

ENV = "ABULATOR_EXPERT_OFFLOAD"
STAGING_MB_ENV = "ABULATOR_EXPERT_OFFLOAD_STAGING_MB"
HOT_MB_ENV = "ABULATOR_EXPERT_OFFLOAD_HOT_MB"
PROMOTE_NON_EXPERTS_ENV = "ABULATOR_PROMOTE_OFFLOADED_NON_EXPERTS"
NON_EXPERT_RESERVE_MB_ENV = "ABULATOR_NON_EXPERT_RESERVE_MB"
OVERLAP_MODE_ENV = "ABULATOR_EXPERT_OFFLOAD_OVERLAP"
CHUNK_EXPERTS_ENV = "ABULATOR_EXPERT_OFFLOAD_CHUNK_EXPERTS"
PREFETCH_ENV = "ABULATOR_EXPERT_OFFLOAD_PREFETCH"
EVICTION_POLICY_ENV = "ABULATOR_EXPERT_OFFLOAD_EVICTION"
SPECULATIVE_PREFETCH_ENV = "ABULATOR_EXPERT_OFFLOAD_SPECULATIVE_PREFETCH"
WAVE_WIDTH_ENV = "ABULATOR_EXPERT_OFFLOAD_WAVE_WIDTH"
CUDA_GRAPH_ENV = "ABULATOR_EXPERT_OFFLOAD_CUDA_GRAPH"
MOE_SUIKA_ENV = "ABULATOR_MOE_SUIKA"
MOE_SUIKA_LAYOUT_ENV = "ABULATOR_MOE_SUIKA_LAYOUT"
MOE_SUIKA_MODE_ENV = "ABULATOR_MOE_SUIKA_MODE"
MOE_SUIKA_PHASE_ENV = "ABULATOR_MOE_SUIKA_PHASE"
MODES = ("hook", "pinned", "pageable")
OVERLAP_MODES = ("auto", "two_stage", "chunked", "wave", "off")
VALID_EVICTION_POLICIES = ("anchor_lru", "lru", "static_hot")
FORBIDDEN_EVICTION_POLICIES = frozenset({"lfu"})
NUM_STAGING_SLOTS = 2
STAGING_ALIGN_BYTES = 256
PINNED_ROW_ALIGN_BYTES = 4096  # 4 KiB page-aligned contiguous pinned expert rows (ESPA/LUMI, issue #1415)
DEFAULT_MAX_STAGING_BYTES = 512 * 1024 * 1024  # 512 MiB total per device (256 MiB per ping-pong slot)
DEFAULT_HOT_RESERVE_BYTES = 512 * 1024 * 1024  # Reserve 512 MiB free VRAM when sizing dynamically
DEFAULT_HOT_FREE_VRAM_FRACTION = 0.5
DEFAULT_NON_EXPERT_MIN_RESERVE_BYTES = 1024 * 1024 * 1024  # At least 1 GiB headroom beyond KV cache estimate
_QUANTIZED_PARAM_CLASSES = frozenset({"Int8Params", "FP4Params", "Params4bit", "QTensor", "QBitsTensor"})
_QUANTIZED_MODULE_CLASSES = frozenset({"Linear8bitLt", "Linear4bit"})


def estimate_kv_cache_bytes(
    model: Any,
    *,
    batch_size: int = 32,
    max_seq_len: int = 2048,
    dtype_bytes: int | None = None,
) -> int:
    """Estimate worst-case KV cache bytes for `model` at `(batch_size, max_seq_len)` (issues #1189, #1190).

    Respects hybrid `layer_types` (e.g. LFM2.5 conv + full_attention, Qwen3.6 linear_attention + full_attention)
    and sliding-window caps so linear-attention layers do not inflate the KV estimate.
    """
    cfg = getattr(model, "config", None)
    if cfg is None or batch_size <= 0 or max_seq_len <= 0:
        return 0
    cfg = getattr(cfg, "text_config", None) or cfg
    num_layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", None) or 0
    num_attn_heads = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head", None) or 0
    num_kv_heads = getattr(cfg, "num_key_value_heads", None) or num_attn_heads
    hidden_size = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None) or 0
    head_dim = getattr(cfg, "head_dim", None) or (hidden_size // num_attn_heads if hidden_size and num_attn_heads else 0)
    if not num_layers or not num_kv_heads or not head_dim:
        return 0

    if dtype_bytes is None:
        elem_bytes = 2
        try:
            for p in model.parameters():
                if p.is_floating_point():
                    elem_bytes = int(p.element_size())
                    break
        except Exception:  # noqa: BLE001
            elem_bytes = 2
    else:
        elem_bytes = int(dtype_bytes)

    layer_types = getattr(cfg, "layer_types", None)
    sliding_window = getattr(cfg, "sliding_window", None)
    total = 0
    if isinstance(layer_types, (list, tuple)) and layer_types:
        for ltype in layer_types:
            name = str(ltype).lower()
            if "full_attention" in name or name == "attention":
                seq = int(max_seq_len)
            elif "sliding" in name:
                seq = min(int(max_seq_len), int(sliding_window)) if sliding_window else int(max_seq_len)
            else:
                # conv / linear_attention / mamba layers hold constant-size recurrent states, not a growing KV cache.
                continue
            total += 2 * int(batch_size) * int(num_kv_heads) * seq * int(head_dim) * elem_bytes
    else:
        seq = int(max_seq_len)
        total = int(num_layers) * 2 * int(batch_size) * int(num_kv_heads) * seq * int(head_dim) * elem_bytes
    return int(total)


def _normalize_device_fallback(dev: Any) -> Any:
    if isinstance(dev, int):
        return torch.device(f"cuda:{dev}")
    if isinstance(dev, str):
        return torch.device(dev)
    return dev


def _set_tensor_extra_kwargs(set_fn: Any, *, clear_cache: bool, non_blocking: bool) -> dict[str, Any]:
    """Pass `clear_cache` and `non_blocking` only if the installed accelerate supports them."""
    try:
        params = inspect.signature(set_fn).parameters
    except (TypeError, ValueError):
        return {}
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    extra: dict[str, Any] = {}
    if has_var_kw or "clear_cache" in params:
        extra["clear_cache"] = clear_cache
    if has_var_kw or "non_blocking" in params:
        extra["non_blocking"] = non_blocking
    return extra


def _make_fast_align_hook_class():
    from accelerate import hooks as accel_hooks
    from accelerate.hooks import AlignDevicesHook
    from accelerate.utils import named_module_tensors, set_module_tensor_to_device

    normalize_dev = getattr(accel_hooks, "normalize_device", _normalize_device_fallback)

    class FastAlignDevicesHook(AlignDevicesHook):
        """Drop-in `AlignDevicesHook` subclass that avoids per-parameter `torch.cuda.empty_cache()` stalls
        and uses `non_blocking=True` when transferring pinned CPU tensors to GPU (issue #1189)."""

        @classmethod
        def from_existing(cls, hook: AlignDevicesHook) -> FastAlignDevicesHook:
            if isinstance(hook, cls):
                return hook
            fast = cls.__new__(cls)
            fast.__dict__.update(hook.__dict__)
            return fast

        def prefetch_to_device(self, module, stream: Any = None) -> int:
            """Asynchronously stage offloaded tensors onto `execution_device` on `stream` before forward
            (issue #1193)."""
            if not getattr(self, "offload", False) or self.weights_map is None:
                return 0
            execution_device = normalize_dev(self.execution_device)
            is_accel = (
                execution_device is not None
                and str(execution_device) not in ("cpu", "meta")
                and getattr(execution_device, "type", None) not in ("cpu", "meta")
            )
            prefetched: dict[str, torch.Tensor] = {}
            ctx = torch.cuda.stream(stream) if (stream is not None and is_accel) else None
            if ctx is not None:
                ctx.__enter__()
            try:
                for name, _ in named_module_tensors(
                    module,
                    include_buffers=self.offload_buffers,
                    recurse=self.place_submodules,
                    remove_non_persistent=True,
                ):
                    if name in getattr(self, "tied_params_names", ()):
                        continue
                    value = self.weights_map[name]
                    if not isinstance(value, torch.Tensor):
                        continue
                    can_async = bool(is_accel and value.is_pinned())
                    prefetched[name] = value.to(execution_device, non_blocking=can_async)
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)
            self._prefetched_tensors = prefetched
            self._prefetch_stream = stream
            return len(prefetched)

        def _onload_weights(self, module):
            self.tied_pointers_to_remove = set()
            execution_device = normalize_dev(self.execution_device)
            is_accel = (
                execution_device is not None
                and str(execution_device) not in ("cpu", "meta")
                and getattr(execution_device, "type", None) not in ("cpu", "meta")
            )
            prefetched = getattr(self, "_prefetched_tensors", None)
            prefetch_stream = getattr(self, "_prefetch_stream", None)
            if prefetched and prefetch_stream is not None and is_accel:
                torch.cuda.current_stream(execution_device).wait_stream(prefetch_stream)
            self._prefetched_tensors = None
            self._prefetch_stream = None

            for name, _ in named_module_tensors(
                module,
                include_buffers=self.offload_buffers,
                recurse=self.place_submodules,
                remove_non_persistent=True,
            ):
                raw_value = self.weights_map[name]
                value = prefetched[name] if (prefetched and name in prefetched) else raw_value
                fp16_statistics = self._maybe_get_fp16_statistics(name, raw_value)

                if name in self.tied_params_names and raw_value.data_ptr() not in self.tied_params_map:
                    self.tied_params_map[raw_value.data_ptr()] = {}

                if (
                    raw_value is not None
                    and self.tied_params_map is not None
                    and raw_value.data_ptr() in self.tied_params_map
                    and execution_device not in self.tied_params_map[raw_value.data_ptr()]
                ):
                    self.tied_pointers_to_remove.add((raw_value.data_ptr(), execution_device))

                can_async = bool(is_accel and isinstance(value, torch.Tensor) and value.is_pinned())
                extra = _set_tensor_extra_kwargs(
                    set_module_tensor_to_device, clear_cache=False, non_blocking=can_async
                )
                set_module_tensor_to_device(
                    module,
                    name,
                    execution_device,
                    value=value,
                    fp16_statistics=fp16_statistics,
                    tied_params_map=self.tied_params_map,
                    **extra,
                )

            # Enqueue inter-layer prefetch for the next offloaded non-expert module while this module executes
            # on the compute stream (issue #1193).
            next_pair = getattr(self, "_next_offload", None)
            if next_pair is not None and is_accel and _prefetch_enabled():
                next_mod_ref, next_hook_ref = next_pair
                next_mod = next_mod_ref()
                next_hook = next_hook_ref()
                next_hf = getattr(next_mod, "_hf_hook", None) if next_mod is not None else None
                next_attached = (
                    next_hf is next_hook
                    or (next_hf is not None and next_hook in getattr(next_hf, "hooks", ()))
                )
                if (
                    next_mod is not None
                    and next_hook is not None
                    and next_attached
                    and not getattr(next_hook, "_prefetched_tensors", None)
                ):
                    p_stream = getattr(self, "_prefetch_stream_shared", None)
                    if p_stream is None and hasattr(torch, "cuda"):
                        p_stream = torch.cuda.Stream(device=execution_device)
                        self._prefetch_stream_shared = p_stream
                        next_hook._prefetch_stream_shared = p_stream
                    if p_stream is not None:
                        next_hook.prefetch_to_device(next_mod, stream=p_stream)

        def _offload_weights(self, module):
            self._prefetched_tensors = None
            self._prefetch_stream = None
            extra = _set_tensor_extra_kwargs(
                set_module_tensor_to_device, clear_cache=False, non_blocking=False
            )
            for name, _ in named_module_tensors(
                module,
                include_buffers=self.offload_buffers,
                recurse=self.place_submodules,
                remove_non_persistent=True,
            ):
                set_module_tensor_to_device(module, name, "meta", **extra)
                if type(module).__name__ == "Linear8bitLt":
                    module.state.CB = None
                    module.state.SCB = None
                    module.state.CxB = None

            for value_pointer, device in self.tied_pointers_to_remove:
                if device in self.tied_params_map[value_pointer]:
                    del self.tied_params_map[value_pointer][device]
            self.tied_pointers_to_remove = set()

    return FastAlignDevicesHook


_FAST_ALIGN_HOOK_CLS: type | None = None


def _fast_align_hook_cls() -> type:
    global _FAST_ALIGN_HOOK_CLS
    if _FAST_ALIGN_HOOK_CLS is None:
        _FAST_ALIGN_HOOK_CLS = _make_fast_align_hook_class()
    return _FAST_ALIGN_HOOK_CLS


def patch_offload_hooks(model: Any) -> dict[str, int]:
    """Replace every offloading `AlignDevicesHook` on `model` with `FastAlignDevicesHook` so forward passes
    never call `torch.cuda.empty_cache()` per parameter and pinned tensors transfer with `non_blocking=True`
    (issue #1189). Idempotent."""
    try:
        from accelerate.hooks import AlignDevicesHook, SequentialHook
    except ImportError:
        return {"patched": 0, "already_patched": 0}

    fast_cls = _fast_align_hook_cls()
    patched = 0
    already = 0
    fast_pairs: list[tuple[Any, Any]] = []
    for module in model.modules():
        hook = getattr(module, "_hf_hook", None)
        if hook is None:
            continue
        if isinstance(hook, fast_cls):
            already += 1
            fast_pairs.append((module, hook))
            continue
        if isinstance(hook, AlignDevicesHook) and getattr(hook, "offload", False):
            fast = fast_cls.from_existing(hook)
            module._hf_hook = fast
            patched += 1
            fast_pairs.append((module, fast))
            continue
        if isinstance(hook, SequentialHook):
            new_hooks = []
            changed = False
            for sub in hook.hooks:
                if isinstance(sub, fast_cls):
                    already += 1
                    new_hooks.append(sub)
                    fast_pairs.append((module, sub))
                elif isinstance(sub, AlignDevicesHook) and getattr(sub, "offload", False):
                    fast = fast_cls.from_existing(sub)
                    new_hooks.append(fast)
                    fast_pairs.append((module, fast))
                    patched += 1
                    changed = True
                else:
                    new_hooks.append(sub)
            if changed:
                hook.hooks = tuple(new_hooks)
    # Chain consecutive offloaded non-expert FastAlignDevicesHook modules on the same device for async prefetch.
    by_dev: dict[str, list[tuple[Any, Any]]] = {}
    for mod, fh in fast_pairs:
        if getattr(fh, "offload", False) and not hasattr(mod, "_ablator_pinned"):
            dev_key = str(getattr(fh, "execution_device", ""))
            by_dev.setdefault(dev_key, []).append((mod, fh))
    for group in by_dev.values():
        for i, (_, fh) in enumerate(group):
            if i + 1 < len(group):
                nxt_mod, nxt_fh = group[i + 1]
                fh._next_offload = (weakref.ref(nxt_mod), weakref.ref(nxt_fh))
            else:
                fh._next_offload = None
    return {"patched": patched, "already_patched": already}


def _should_promote_non_experts(explicit: bool | None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(PROMOTE_NON_EXPERTS_ENV)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _resolve_non_expert_reserve_bytes(model: Any, reserve_bytes: int | None) -> int:
    if reserve_bytes is not None:
        if reserve_bytes < 0:
            raise ValueError(f"reserve_bytes must be >= 0, got {reserve_bytes}")
        return int(reserve_bytes)
    raw = os.environ.get(NON_EXPERT_RESERVE_MB_ENV)
    if raw is not None and raw.strip():
        try:
            mb = int(raw.strip())
        except ValueError as exc:
            raise ValueError(f"{NON_EXPERT_RESERVE_MB_ENV}={raw!r}: expected non-negative integer MiB") from exc
        if mb < 0:
            raise ValueError(f"{NON_EXPERT_RESERVE_MB_ENV}={raw!r}: expected non-negative integer MiB")
        return mb * 1024 * 1024
    kv_est = estimate_kv_cache_bytes(model)
    return max(DEFAULT_NON_EXPERT_MIN_RESERVE_BYTES, kv_est + DEFAULT_HOT_RESERVE_BYTES)


def _is_routed_expert_candidate(module: Any) -> bool:
    if hasattr(module, "_ablator_pinned"):
        return True
    if not type(module).__name__.endswith("Experts"):
        return False
    params = dict(module.named_parameters(recurse=False))
    if not params or any(len(list(child.parameters())) for child in module.children()):
        return False
    if not _takes_routed_indices(module):
        return False
    count = getattr(module, "num_experts", None) or next(iter(params.values())).shape[0]
    return all(p.dim() >= 2 and p.shape[0] == count for p in params.values())


def promote_offloaded_non_experts(
    model: Any,
    *,
    max_bytes: int | None = None,
    reserve_bytes: int | None = None,
    free_vram_fn: Any = None,
) -> dict[str, Any]:
    """Move lightweight non-expert offloaded modules directly onto their execution device when they fit inside
    available VRAM headroom (leaving KV-cache + safety reserve), removing their offloading `AlignDevicesHook`
    (issue #1189).

    Modules with tied parameters or quantized parameter classes are left on their offload hook (which
    `patch_offload_hooks` upgrades to `FastAlignDevicesHook` with `clear_cache=False`).
    """
    try:
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
        from accelerate.utils import named_module_tensors, set_module_tensor_to_device
    except ImportError:
        return {"promoted_modules": 0, "promoted_bytes": 0, "skipped_modules": 0, "budget_bytes": 0}

    if max_bytes is not None and max_bytes < 0:
        raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")

    reserve = _resolve_non_expert_reserve_bytes(model, reserve_bytes)

    # Discover all execution devices across hooks so single-device models can drop hooks completely while
    # multi-device models keep a lightweight non-offloading alignment hook.
    distinct_exec_devices: set[torch.device] = set()
    for mod in model.modules():
        h = getattr(mod, "_hf_hook", None)
        exec_dev = getattr(h, "execution_device", None) if h is not None else None
        if exec_dev is not None and str(exec_dev) != "meta":
            try:
                distinct_exec_devices.add(_normalize_device_fallback(exec_dev))
            except (TypeError, ValueError, RuntimeError):
                continue

    by_device: dict[torch.device, list[tuple[int, str, Any, AlignDevicesHook, list[str]]]] = {}
    skipped = 0

    for name, module in model.named_modules():
        hook = getattr(module, "_hf_hook", None)
        if not isinstance(hook, AlignDevicesHook) or not getattr(hook, "offload", False):
            continue
        if _is_routed_expert_candidate(module):
            continue
        if type(module).__name__ in _QUANTIZED_MODULE_CLASSES or hook.weights_map is None:
            skipped += 1
            continue
        if hook.execution_device is None or str(hook.execution_device) == "meta":
            skipped += 1
            continue
        dev = _normalize_device_fallback(hook.execution_device)
        if max_bytes is None and dev.type != "cuda":
            skipped += 1
            continue

        tensor_entries = list(named_module_tensors(
            module,
            include_buffers=hook.offload_buffers,
            recurse=hook.place_submodules,
            remove_non_persistent=True,
        ))
        if not tensor_entries:
            # Buffer-only / parameterless modules (e.g. RotaryEmbedding with offload_buffers=False) already keep
            # their buffers on `execution_device`, so dropping the offload hook costs 0 bytes.
            by_device.setdefault(dev, []).append((0, name, module, hook, []))
            continue

        # Skip modules with tied weights or special quantized parameter classes.
        tied_map = hook.tied_params_map
        tied_names = getattr(hook, "tied_params_names", None) or ()
        mod_bytes = 0
        seen_ptrs: set[int] = set()
        eligible = True
        tensor_names: list[str] = []
        for tname, existing in tensor_entries:
            if type(existing).__name__ in _QUANTIZED_PARAM_CLASSES:
                eligible = False
                break
            if tname in tied_names:
                eligible = False
                break
            try:
                val = hook.weights_map[tname]
            except Exception:  # noqa: BLE001
                eligible = False
                break
            if not isinstance(val, torch.Tensor):
                eligible = False
                break
            if tied_map is not None and val.data_ptr() in tied_map:
                eligible = False
                break
            if val.data_ptr() not in seen_ptrs:
                seen_ptrs.add(val.data_ptr())
                mod_bytes += val.numel() * val.element_size()
            tensor_names.append(tname)
        if not eligible:
            skipped += 1
            continue
        by_device.setdefault(dev, []).append((mod_bytes, name, module, hook, tensor_names))

    total_budget = 0
    promoted_modules = 0
    promoted_bytes = 0
    extra_no_clear = _set_tensor_extra_kwargs(set_module_tensor_to_device, clear_cache=False, non_blocking=False)

    for dev, candidates in by_device.items():
        if max_bytes is not None:
            budget = int(max_bytes)
        elif free_vram_fn is not None:
            budget = max(0, int(free_vram_fn(dev)) - reserve)
        elif dev.type == "cuda" and torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info(dev)
            cached_free = max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
            budget = max(0, int(free_bytes + cached_free - reserve))
        else:
            budget = 0
        total_budget += budget
        if budget <= 0:
            skipped += len(candidates)
            continue

        # Promote smallest modules first to eliminate the maximum number of hook calls per byte of VRAM;
        # when all non-expert modules fit (e.g. LFM2.5 ~350 MiB), every one is promoted.
        candidates.sort(key=lambda item: (item[0], item[1]))
        used = 0
        for mod_bytes, _name, module, hook, tensor_names in candidates:
            if used + mod_bytes > budget:
                skipped += 1
                continue
            moved: list[str] = []
            try:
                for tname in tensor_names:
                    val = hook.weights_map[tname]
                    set_module_tensor_to_device(
                        module,
                        tname,
                        dev,
                        value=val,
                        tied_params_map=hook.tied_params_map,
                        **extra_no_clear,
                    )
                    moved.append(tname)
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                if not _is_oom_error(exc):
                    raise
                for tname in moved:
                    set_module_tensor_to_device(module, tname, "meta", **extra_no_clear)
                skipped += 1
                break

            # Detach the offloading hook without running detach_hook's CPU restore.
            if hasattr(module, "_old_forward"):
                module.forward = module._old_forward
                delattr(module, "_old_forward")
            if hasattr(module, "_hf_hook"):
                delattr(module, "_hf_hook")
            if hook.io_same_device or len(distinct_exec_devices) > 1:
                add_hook_to_module(
                    module,
                    AlignDevicesHook(
                        execution_device=hook.execution_device,
                        offload=False,
                        io_same_device=hook.io_same_device,
                        skip_keys=hook.skip_keys,
                    ),
                )
            used += mod_bytes
            promoted_modules += 1
            promoted_bytes += mod_bytes

    return {
        "promoted_modules": promoted_modules,
        "promoted_bytes": int(promoted_bytes),
        "skipped_modules": skipped,
        "budget_bytes": int(total_budget),
        "reserve_bytes": int(reserve),
    }


def _align_up(nbytes: int, align: int = STAGING_ALIGN_BYTES) -> int:
    """Round `nbytes` up to a multiple of `align` (power of two) for DMA-friendly typed views."""
    return (nbytes + align - 1) & ~(align - 1)


def allocate_aligned_pinned_rows(
    tensor: torch.Tensor,
    *,
    pin: bool = True,
    align_bytes: int = PINNED_ROW_ALIGN_BYTES,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Allocate a contiguous CPU tensor whose base address is aligned to ``align_bytes`` (default 4 KiB) and
    page-locked when ``pin=True`` on CUDA hosts (ESPA/LUMI contiguous 4 KiB-aligned pinned expert rows, issue #1415).

    To avoid PyTorch's ``CachingHostAllocator`` power-of-two rounding doubling non-swappable pinned RAM on exact
    power-of-two expert tensors (e.g. 1 GiB ``gate_up_proj`` + 512 MiB ``down_proj`` on Qwen3.6-35B-A3B), pinned
    allocations first request exact ``src.shape`` directly via ``pin_memory=True`` and only over-allocate padding if
    the returned base address is not aligned to ``align_bytes``. Already-contiguous CPU tensors whose base address is
    aligned to ``max(align_bytes, element_size)`` and whose pinned state already matches the requested mode are reused
    with zero copy (issue #1506).
    """
    if isinstance(align_bytes, bool) or not isinstance(align_bytes, int) or align_bytes < 1 or (
        align_bytes & (align_bytes - 1)
    ) != 0:
        raise ValueError(f"align_bytes must be a positive power of two, got {align_bytes!r} (issue #1415)")
    src = tensor.detach().to("cpu").contiguous()
    elem_size = int(src.element_size())
    nbytes = int(src.numel() * elem_size)
    per_expert_bytes = int(src[0].numel() * elem_size) if src.dim() >= 1 and src.shape[0] > 0 else nbytes
    if nbytes == 0:
        return src, {
            "align_bytes": int(align_bytes),
            "base_aligned": True,
            "per_expert_bytes": int(per_expert_bytes),
            "every_row_aligned": True,
            "pinned": bool(src.is_pinned()),
            "backing_nbytes": 0,
        }
    eff_align = max(int(align_bytes), elem_size)
    want_pin = bool(pin and torch.cuda.is_available())
    aligned: torch.Tensor | None = None
    if (int(src.data_ptr()) % eff_align) == 0 and bool(src.is_pinned()) == want_pin:
        aligned = src
    elif want_pin:
        try:
            direct = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=True)
            if (int(direct.data_ptr()) % eff_align) == 0:
                direct.copy_(src)
                aligned = direct
            else:
                del direct
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom_error(exc):
                raise
            aligned = None
        if aligned is None:
            try:
                raw = torch.empty(nbytes + eff_align, dtype=torch.uint8, device="cpu", pin_memory=True)
                base_ptr = int(raw.data_ptr())
                pad = (eff_align - (base_ptr % eff_align)) % eff_align
                view = raw[pad : pad + nbytes].view(src.dtype).view(src.shape)
                view.copy_(src)
                aligned = view
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                if not _is_oom_error(exc):
                    raise
                aligned = src.pin_memory()
    else:
        try:
            raw = torch.empty(nbytes + eff_align, dtype=torch.uint8, device="cpu")
            base_ptr = int(raw.data_ptr())
            pad = (eff_align - (base_ptr % eff_align)) % eff_align
            view = raw[pad : pad + nbytes].view(src.dtype).view(src.shape)
            view.copy_(src)
            aligned = view
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom_error(exc):
                raise
            aligned = src
    aligned_ptr = int(aligned.data_ptr())
    base_aligned = (aligned_ptr % align_bytes) == 0
    every_row_aligned = base_aligned and (per_expert_bytes % align_bytes == 0)
    backing_nbytes = int(aligned.untyped_storage().nbytes())
    return aligned, {
        "align_bytes": int(align_bytes),
        "base_aligned": bool(base_aligned),
        "per_expert_bytes": int(per_expert_bytes),
        "every_row_aligned": bool(every_row_aligned),
        "pinned": bool(aligned.is_pinned()),
        "backing_nbytes": backing_nbytes,
    }


def _module_is_oversubscribed(mod: Any) -> bool:
    """Whether one pinned offloaded expert module has fewer resident GPU bytes than total CPU expert bytes."""
    state = getattr(mod, "_ablator_pinned", None)
    if state is None:
        return False
    total_pinned_bytes = 0
    for pname in state["names"]:
        p = mod._parameters[pname]
        total_pinned_bytes += int(p.numel() * p.element_size())
    total_resident_bytes = 0
    hot = getattr(mod, "_ablator_hot", None)
    if hot is not None:
        total_resident_bytes += int(hot.total_bytes)
    anchor = getattr(mod, "_ablator_anchor", None)
    if anchor is not None and anchor.buffers:
        hot_ids = set(hot.hot_ids) if hot is not None else set()
        if anchor.anchor_expert_id not in hot_ids:
            total_resident_bytes += int(anchor.total_bytes)
    return total_pinned_bytes > total_resident_bytes


def is_oversubscribed_offload(model: Any) -> bool:
    """Whether ``model`` has CPU-offloaded MoE experts that exceed resident GPU anchor/hot memory (issue #1415)."""
    pinned = _iter_pinned_modules(model)
    if not pinned:
        return False
    return any(_module_is_oversubscribed(mod) for _, mod in pinned)


def validate_offload_policy(
    *,
    oversubscribed: bool,
    eviction_policy: str | None = None,
    speculative_prefetch: bool | None = None,
    cpu_expert_fallback: bool = False,
    environ: Any = None,
) -> dict[str, Any]:
    """Enforce ESPA/LUMI (arXiv:2612.29160 Table 6) empirical guards for oversubscribed MoE offloading (issue #1415).

    Forbids:
      1. ``eviction_policy="lfu"`` (causes +78% decode latency degradation vs LRU / anchor-LRU in Table 6).
      2. ``speculative_prefetch=True`` under ``oversubscribed=True`` (1–2% double-miss hit rate, ~20% slower decode).
    Warns when ``cpu_expert_fallback=True`` (negligible gain on narrow-bandwidth consumer GPUs due to bus contention).
    """
    env = os.environ if environ is None else environ
    raw_evict = eviction_policy if eviction_policy is not None else (env.get(EVICTION_POLICY_ENV) or "anchor_lru")
    norm_evict = str(raw_evict).strip().lower()
    if norm_evict in FORBIDDEN_EVICTION_POLICIES:
        raise ValueError(
            f"eviction_policy={norm_evict!r} is forbidden for MoE expert offloading: ESPA/LUMI (arXiv:2612.29160 "
            "Table 6) demonstrates LFU degrades oversubscribed decode latency by +78% vs LRU/anchor-LRU. "
            f"Use one of {VALID_EVICTION_POLICIES} (issue #1415)."
        )
    if norm_evict not in VALID_EVICTION_POLICIES:
        raise ValueError(
            f"eviction_policy must be one of {VALID_EVICTION_POLICIES}, got {raw_evict!r} (issue #1415)"
        )

    if speculative_prefetch is None:
        raw_spec = (env.get(SPECULATIVE_PREFETCH_ENV) or "").strip().lower()
        eff_spec = raw_spec in ("1", "true", "yes", "on")
    else:
        eff_spec = bool(speculative_prefetch)

    if oversubscribed and eff_spec:
        raise ValueError(
            "speculative_prefetch=True is forbidden in oversubscribed MoE offload mode: ESPA/LUMI "
            "(arXiv:2612.29160 Table 6) demonstrates speculative prefetch has only 1-2% double-miss hit rate and "
            "degrades decode latency by ~20%. Use wave prefill + per-layer anchor slots instead (issue #1415)."
        )

    warnings_list: list[str] = []
    if cpu_expert_fallback:
        warnings_list.append(
            "cpu_expert_fallback=True is discouraged on bandwidth-limited consumer GPUs/laptops: ESPA/LUMI "
            "(arXiv:2612.29160 Table 6) shows CPU expert execution causes DRAM bus contention with negligible gain "
            "(issue #1415)."
        )
    return {
        "rule": "espa_lumi_table6_offload_policy_v1",
        "reference": "arXiv:2612.29160",
        "oversubscribed": bool(oversubscribed),
        "eviction_policy": norm_evict,
        "speculative_prefetch": bool(eff_spec),
        "cpu_expert_fallback": bool(cpu_expert_fallback),
        "warnings": warnings_list,
    }


class _LayerAnchorSlot:
    """Fixed-address per-layer GPU anchor slot in a 2-tier inclusive cache (pinned host -> GPU, issue #1415).

    Holds the single hottest expert of one MoE layer at an invariant GPU memory address (`fixed_data_ptrs`) so
    cross-layer flat LRU eviction never thrashes the layer's anchor and captured CUDA Graphs always see stable
    device pointers. Phase 3 in-place edits and ``WeightUndo.restore()`` refresh the buffers in-place via
    ``sync_from()`` without changing GPU addresses.
    """

    def __init__(
        self,
        module: Any,
        device: torch.device,
        param_names: list[str],
        anchor_expert_id: int,
        *,
        copy_stream: Any = None,
    ) -> None:
        self.device = device
        self.param_names = list(param_names)
        self.anchor_expert_id = int(anchor_expert_id)
        self.buffers: dict[str, torch.Tensor] = {}
        self.fixed_data_ptrs: dict[str, int] = {}
        self.version: int = 1
        self.dirty: bool = False
        self.sync_count: int = 0

        try:
            with torch.no_grad():
                for pname in self.param_names:
                    source = module._parameters[pname]
                    buf = torch.empty((1, *source.shape[1:]), dtype=source.dtype, device=device)
                    buf[0].copy_(source.data[self.anchor_expert_id], non_blocking=False)
                    self.buffers[pname] = buf
                    self.fixed_data_ptrs[pname] = int(buf.data_ptr())
        except Exception:
            self.buffers.clear()
            self.fixed_data_ptrs.clear()
            raise
        if copy_stream is not None and device.type == "cuda":
            copy_stream.wait_stream(torch.cuda.current_stream(device))
            for buf in self.buffers.values():
                if buf.is_cuda:
                    buf.record_stream(copy_stream)

    @property
    def total_bytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for t in self.buffers.values())

    def bind_expert(self, module: Any, expert_id: int, *, copy_stream: Any = None) -> int:
        """Rebind this fixed-address slot to ``expert_id`` in-place, preserving every GPU ``data_ptr()``."""
        self.anchor_expert_id = int(expert_id)
        return self.sync_from(module, copy_stream=copy_stream)

    def mark_dirty(self) -> None:
        self.dirty = True

    def sync_from(self, module: Any, *, copy_stream: Any = None) -> int:
        """Write-through in-place refresh from authoritative pinned host parameters (preserves GPU ``data_ptr()``)."""
        if not self.buffers:
            return 0
        current_stream = (
            torch.cuda.current_stream(self.device)
            if (copy_stream is not None and self.device.type == "cuda")
            else None
        )
        if current_stream is not None:
            current_stream.wait_stream(copy_stream)
        with torch.no_grad():
            for pname, buf in self.buffers.items():
                source = module._parameters[pname]
                buf[0].copy_(source.data[self.anchor_expert_id], non_blocking=False)
        if current_stream is not None:
            copy_stream.wait_stream(current_stream)
            for buf in self.buffers.values():
                if buf.is_cuda:
                    buf.record_stream(copy_stream)
        self.version += 1
        self.dirty = False
        self.sync_count += 1
        return self.total_bytes

    def release(self, *, copy_stream: Any = None) -> int:
        released = self.total_bytes
        if copy_stream is not None and self.device.type == "cuda":
            for buf in self.buffers.values():
                if buf.is_cuda:
                    buf.record_stream(copy_stream)
        self.buffers.clear()
        self.fixed_data_ptrs.clear()
        self.dirty = False
        return released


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


def _parse_hot_mb_env() -> int | None:
    """Parse `ABULATOR_EXPERT_OFFLOAD_HOT_MB` as MiB (`None` when unset/blank, raising `ValueError` if invalid)."""
    raw = os.environ.get(HOT_MB_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        mb = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{HOT_MB_ENV}={raw!r}: expected non-negative integer MiB") from exc
    if mb < 0:
        raise ValueError(f"{HOT_MB_ENV}={raw!r}: expected non-negative integer MiB")
    return mb


def is_hot_pool_disabled() -> bool:
    """Return True when the hot-expert pool is explicitly disabled (`ABULATOR_EXPERT_OFFLOAD_HOT_MB=0`, issue #1190)."""
    return _parse_hot_mb_env() == 0


def _resolve_hot_budget_bytes(
    device: torch.device,
    max_bytes: int | None,
    *,
    free_vram_fraction: float = DEFAULT_HOT_FREE_VRAM_FRACTION,
    reserve_bytes: int = DEFAULT_HOT_RESERVE_BYTES,
) -> int:
    """Resolve the per-device hot-expert resident budget in bytes (issue #1112, #1190)."""
    if not (0.0 <= free_vram_fraction <= 1.0):
        raise ValueError(f"free_vram_fraction must be in [0, 1], got {free_vram_fraction}")
    if reserve_bytes < 0:
        raise ValueError(f"reserve_bytes must be >= 0, got {reserve_bytes}")
    if max_bytes is not None:
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
        return int(max_bytes)
    mb = _parse_hot_mb_env()
    if mb is not None:
        return mb * 1024 * 1024
    if device.type == "cuda" and torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info(device)
        # Include unallocated blocks held by PyTorch's caching allocator (e.g. just released by clear_hot_experts)
        # since `mem_get_info` only reports driver-level free memory (issue #1112).
        cached_free = max(0, int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)))
        return max(0, int((free_bytes + cached_free - reserve_bytes) * free_vram_fraction))
    return 0


class _ModuleHotExperts:
    """GPU-resident hot-expert slices for one offloaded fused expert module (issue #1112).

    Stores a single contiguous `(n_hot, ...)` tensor per fused parameter on `device` ordered by ascending expert ID.
    Because `hot_ids` is strictly increasing, any subset of resident experts preserves the exact ascending expert-ID
    order required for bit-for-bit equivalence with the uncached forward.
    """

    def __init__(
        self,
        module: Any,
        device: torch.device,
        param_names: list[str],
        num_experts: int,
        hot_ids: list[int],
        *,
        copy_stream: Any = None,
    ) -> None:
        sorted_ids = sorted(set(int(i) for i in hot_ids))
        self.device = device
        self.hot_ids: list[int] = sorted_ids
        self.n_hot: int = len(sorted_ids)
        self.hot_slot_map: dict[int, int] = {eid: slot for slot, eid in enumerate(sorted_ids)}
        self.cpu_copy_runs: list[tuple[int, int, int]] = []
        dst = 0
        for lo, hi in _contiguous_runs(sorted_ids):
            self.cpu_copy_runs.append((dst, lo, hi))
            dst += hi - lo

        slot_host = torch.full((num_experts,), -1, dtype=torch.int64)
        for eid, slot in self.hot_slot_map.items():
            slot_host[eid] = slot
        self.hot_slot_tensor: torch.Tensor = slot_host.to(device)

        resident: dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for pname in param_names:
                    source = module._parameters[pname]
                    buf = torch.empty((self.n_hot, *source.shape[1:]), dtype=source.dtype, device=device)
                    for dst_start, lo, hi in self.cpu_copy_runs:
                        width = hi - lo
                        buf[dst_start:dst_start + width].copy_(source.data[lo:hi], non_blocking=False)
                    resident[pname] = buf
        except Exception:
            resident.clear()
            raise
        self.resident = resident
        if copy_stream is not None and device.type == "cuda":
            copy_stream.wait_stream(torch.cuda.current_stream(device))
            for res in self.resident.values():
                if res.is_cuda:
                    res.record_stream(copy_stream)

    @property
    def total_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.resident.values())

    def sync_from(self, module: Any, *, copy_stream: Any = None) -> int:
        """Write-through refresh of resident GPU slices from the module's authoritative CPU parameters."""
        if not self.resident:
            return 0
        current_stream = (
            torch.cuda.current_stream(self.device)
            if (copy_stream is not None and self.device.type == "cuda")
            else None
        )
        if current_stream is not None:
            # Ensure any in-flight D2D reads on `copy_stream` complete before overwriting resident buffers.
            current_stream.wait_stream(copy_stream)
        with torch.no_grad():
            for pname, res in self.resident.items():
                source = module._parameters[pname]
                for dst_start, lo, hi in self.cpu_copy_runs:
                    width = hi - lo
                    res[dst_start:dst_start + width].copy_(source.data[lo:hi], non_blocking=False)
        if current_stream is not None:
            copy_stream.wait_stream(current_stream)
            for res in self.resident.values():
                if res.is_cuda:
                    res.record_stream(copy_stream)
        return self.total_bytes

    def release(self, *, copy_stream: Any = None) -> int:
        """Release resident GPU tensors cleanly."""
        released = self.total_bytes
        if copy_stream is not None and self.device.type == "cuda":
            for res in self.resident.values():
                if res.is_cuda:
                    res.record_stream(copy_stream)
        self.resident.clear()
        self.hot_ids.clear()
        self.hot_slot_map.clear()
        self.cpu_copy_runs.clear()
        self.n_hot = 0
        return released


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
        self.stage_ready_events: list[Any] = []
        self.slot_in_use: list[bool] = [False] * NUM_STAGING_SLOTS
        self.prefetched: dict[str, Any] | None = None
        self.stats: dict[str, int] = {
            "staging_hits": 0,
            "staging_fallbacks": 0,
            "two_stage_forwards": 0,
            "chunked_forwards": 0,
            "prefetch_hits": 0,
            "unique_syncs_skipped": 0,
        }
        self.wave_stats: dict[str, float | int] = {
            "wave_prefill_forwards": 0,
            "wave_prefill_waves_total": 0,
            "wave_prefill_active_experts": 0,
            "wave_prefill_skipped_experts": 0,
            "wave_prefill_anchor_hits": 0,
            "wave_prefill_hot_hits": 0,
            "wave_prefill_cold_transfers": 0,
            "wave_prefill_bytes_transferred": 0,
            "wave_prefill_full_layer_bytes": 0,
            "wave_prefill_ttft_ms_total": 0.0,
        }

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

    def get_stage_ready_event(self, slot_idx: int) -> Any:
        """Lazily allocate per-slot stage-1 ready events for 2-stage gate_up/down overlap (issue #1193)."""
        if not self.stage_ready_events and self.device.type == "cuda":
            self.stage_ready_events = [torch.cuda.Event() for _ in range(NUM_STAGING_SLOTS)]
        return self.stage_ready_events[slot_idx] if self.stage_ready_events else None

    def clear_prefetch(self) -> None:
        self.prefetched = None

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
        self.prefetched = None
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
        self.stage_ready_events.clear()
        self.slot_in_use = [False] * NUM_STAGING_SLOTS
        return released


def _offload_like_post_forward(hook: Any, module: Any, named_module_tensors: Any) -> None:
    """Offload one module's weights as its hook's `post_forward` would (PR #1346 codex review round 2).

    accelerate 1.x and this repository's fast hook carry `_offload_weights`; an older accelerate, which the
    dependency range still admits, inlines the same steps in `post_forward`. Those steps are put here for it: every
    tensor the hook onloads goes back to `meta`, and the tied pointers the onload added are dropped.
    """
    if not hasattr(hook, "tied_pointers_to_remove"):
        hook.tied_pointers_to_remove = set()
    if callable(getattr(hook, "_offload_weights", None)):
        hook._offload_weights(module)
        return
    from accelerate.utils import set_module_tensor_to_device

    for name, _ in named_module_tensors(module, include_buffers=hook.offload_buffers,
                                        recurse=hook.place_submodules, remove_non_persistent=True):
        set_module_tensor_to_device(module, name, "meta")
        if type(module).__name__ == "Linear8bitLt":
            module.state.CB = None
            module.state.SCB = None
            module.state.CxB = None
    tied = getattr(hook, "tied_params_map", None)
    for value_pointer, device in hook.tied_pointers_to_remove:
        if tied is not None and device in tied.get(value_pointer, {}):
            del tied[value_pointer][device]
    hook.tied_pointers_to_remove = set()


def release_after_failed_forward(model: Any) -> dict[str, int]:
    """Put back what a forward that raised left on the device (issue #1345, PR #1346 agy review round 1).

    accelerate's hook onloads an offloaded module's weights before its forward and offloads them only when the
    forward returns, so a forward that raises (a CUDA out-of-memory, for one) leaves them on the card: the cache
    cannot free them, and a later edit would write the onloaded copy, which the next forward replaces from the
    unedited weights map. Each offloaded module whose tensors are not on `meta` is offloaded the way its hook
    offloads it, the hook's prefetched tensors are dropped, and every staging pool's prefetch is cleared. A module no
    hook offloads is left as it is. Returns how many modules were offloaded and how many prefetches dropped.
    """
    try:
        from accelerate.hooks import AlignDevicesHook
        from accelerate.utils import named_module_tensors
    except ImportError:  # pragma: no cover - accelerate is a dependency; a model without hooks needs nothing
        return {"modules_offloaded": 0, "prefetches_dropped": 0}
    offloaded = dropped = 0
    for module in model.modules():
        top = getattr(module, "_hf_hook", None)
        if top is None:
            continue
        for hook in (list(getattr(top, "hooks", ()) or ()) or [top]):
            if not isinstance(hook, AlignDevicesHook) or not getattr(hook, "offload", False):
                continue
            if getattr(hook, "_prefetched_tensors", None):
                dropped += 1
            if hasattr(hook, "_prefetched_tensors"):
                hook._prefetched_tensors = None
                hook._prefetch_stream = None
            onloaded = any(
                t is not None and getattr(t, "device", None) is not None and t.device.type != "meta"
                for _, t in named_module_tensors(module, include_buffers=hook.offload_buffers,
                                                 recurse=hook.place_submodules, remove_non_persistent=True))
            if onloaded:
                _offload_like_post_forward(hook, module, named_module_tensors)
                offloaded += 1
    for pool in (getattr(model, "_ablator_staging_pools", None) or {}).values():
        if getattr(pool, "prefetched", None):
            dropped += 1
        pool.clear_prefetch()
    return {"modules_offloaded": offloaded, "prefetches_dropped": dropped}


def requested_mode() -> str:
    """The mode the environment names: `hook` (accelerate's, the default), `pinned` (page-locked CPU weights,
    routed experts copied), or `pageable` (same routed-expert path without `pin_memory()`, issue #1071)."""
    mode = (os.environ.get(ENV) or "hook").strip().lower()
    if mode not in MODES:
        raise SystemExit(f"{ENV}={mode!r}: name one of {', '.join(MODES)} (issue #763)")
    return mode


_UNIFIED_MEMORY_GPU_MARKERS = ("gb10", "gh200", "grace", "jetson", "orin", "thor")


def is_unified_memory_gpu(
    device_index: int = 0,
    *,
    cuda_available: bool | None = None,
    device_props_fn: Any = None,
) -> tuple[bool, str | None]:
    """Detect whether the CUDA device shares physical Unified Memory with the host CPU (e.g. NVIDIA GB10,
    Grace-Hopper GH200, Jetson) so CPU offloading causes redundant copies within the same DRAM (issue #1196)."""
    has_cuda = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    if not has_cuda:
        return False, None
    query = torch.cuda.get_device_properties if device_props_fn is None else device_props_fn
    try:
        props = query(device_index)
    except Exception:  # noqa: BLE001
        return False, None
    name = str(getattr(props, "name", "") or "")
    if bool(getattr(props, "is_integrated", False)):
        return True, f"integrated Unified Memory GPU ({name or f'cuda:{device_index}'})"
    lower = name.lower()
    if any(tok in lower for tok in _UNIFIED_MEMORY_GPU_MARKERS):
        return True, f"Unified Memory GPU ({name})"
    return False, None


def _has_cpu_offload(model: Any) -> bool:
    if not hasattr(model, "modules"):
        return False
    for mod in model.modules():
        if hasattr(mod, "_ablator_pinned"):
            return True
        if getattr(getattr(mod, "_hf_hook", None), "offload", False):
            return True
    return False


def diagnose_offload_configuration(
    model: Any,
    *,
    environ: Any = None,
    cuda_available: bool | None = None,
    device_props_fn: Any = None,
    emit: bool = True,
) -> list[str]:
    """Check for silent offload misconfigurations at model load and emit actionable warnings (issue #1196).

    Catches:
    1. MoE models with CPU-offloaded fused experts running under accelerate's full-tensor hook (`ABULATOR_EXPERT_OFFLOAD`
       unset or `hook`), especially when `ABULATOR_PIN_OFFLOADED=1` is set alone.
    2. CPU offloading active on a Unified Memory GPU (e.g. GB10 / Grace-Hopper), which copies tensors across the
       same physical DRAM on every token.
    """
    env = os.environ if environ is None else environ
    warnings_out: list[str] = []

    offload_env = (env.get(ENV) or "").strip().lower()
    pin_env = (env.get("ABULATOR_PIN_OFFLOADED") or "").strip()
    offloaded_fused = _offloaded_experts(model) if hasattr(model, "named_modules") else []
    if offloaded_fused and offload_env in ("", "hook"):
        total_bytes = 0
        for _, mod in offloaded_fused:
            hook = getattr(mod, "_hf_hook", None)
            wmap = getattr(hook, "weights_map", None)
            for pname, _ in mod.named_parameters(recurse=False):
                try:
                    t = _read(wmap, pname)[0] if wmap is not None else mod._parameters[pname]
                    total_bytes += t.numel() * t.element_size()
                except Exception:  # noqa: BLE001
                    continue
        gib = total_bytes / (2**30)
        if pin_env == "1":
            warnings_out.append(
                f"WARNING: {len(offloaded_fused)} offloaded MoE fused expert modules ({gib:.2f} GiB) are running "
                f"under accelerate's full-tensor AlignDevicesHook because {ENV} is "
                f"{'unset' if not offload_env else repr(offload_env)} while ABULATOR_PIN_OFFLOADED=1 is set. "
                f"ABULATOR_PIN_OFFLOADED=1 alone does not enable routed-only expert transfers; set "
                f"{ENV}=pinned to copy only routed experts per token (issue #1196)."
            )
        else:
            warnings_out.append(
                f"WARNING: {len(offloaded_fused)} offloaded MoE fused expert modules ({gib:.2f} GiB) are running "
                f"under accelerate's full-tensor AlignDevicesHook ({ENV}="
                f"{'unset' if not offload_env else offload_env}). Set {ENV}=pinned to transfer only routed "
                f"experts per token (issue #1196)."
            )

    if _has_cpu_offload(model):
        is_uma, uma_reason = is_unified_memory_gpu(
            0, cuda_available=cuda_available, device_props_fn=device_props_fn
        )
        if is_uma:
            max_mem = env.get("ABULATOR_MAX_MEMORY")
            cap_note = f" (ABULATOR_MAX_MEMORY={max_mem!r})" if max_mem else ""
            warnings_out.append(
                f"WARNING: CPU offloading is active on a {uma_reason}{cap_note}. Offloading copies weights "
                f"across the same physical Unified Memory DRAM on every forward; unset or raise "
                f"ABULATOR_MAX_MEMORY so the model stays resident on GPU (issue #1196)."
            )

    if emit:
        for msg in warnings_out:
            print(msg, file=sys.stderr)
    return warnings_out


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


def _tensor_content_digest(tensor: torch.Tensor) -> bytes:
    """Return a deterministic SHA-256 digest of ``tensor``'s raw bytes, shape, and dtype (issue #1506)."""
    t_cpu = tensor.detach().to(device="cpu").contiguous()
    h = hashlib.sha256()
    h.update(f"{tuple(t_cpu.shape)}|{t_cpu.dtype}|".encode("ascii"))
    if t_cpu.numel() > 0:
        h.update(memoryview(t_cpu.reshape(-1).view(torch.uint8).numpy()))
    return h.digest()


def _read(weights_map, key: str) -> tuple[torch.Tensor, dict | None, str]:
    """The tensor the offload map holds for `key`, the dict it sits in (to put the pinned one back), and its key."""
    if isinstance(weights_map, dict):
        # A hook whose map is itself a plain dict (ablator's own rekey, `edit/weights.py`) holds the key unprefixed
        # (PR #1062 review round 3). For `_OverlayWeightsMap`, check only keys actually held in the overlay dict
        # itself so unedited disk-backed entries delegate to `weights_map.base` instead of being materialized into
        # host RAM permanently on re-pin (issue #1506).
        if dict.__contains__(weights_map, key):
            return weights_map[key], weights_map, key
        base = getattr(weights_map, "base", None)
        if base is not None:
            return _read(base, key)
    dataset = getattr(weights_map, "dataset", None)
    prefix = getattr(weights_map, "prefix", "")
    # A loader holds the tensors in its `state_dict`; `accelerate.cpu_offload` hands the hook a plain dict (PR #1062
    # review round 1). Either way the entry is put back, so the weights are not held twice.
    state = dataset if isinstance(dataset, dict) else getattr(dataset, "state_dict", None)
    full = prefix + key
    if isinstance(state, dict) and full in state:
        return state[full], state, full
    return weights_map[key], None, full


def pin_offloaded_experts(
    model,
    *,
    pin: bool = True,
    max_staging_bytes: int | None = None,
    track_frequencies: bool | None = None,
    promote_non_experts: bool | None = None,
    non_expert_max_bytes: int | None = None,
    non_expert_reserve_bytes: int | None = None,
    phase: str | None = None,
    moe_suika: bool | None = None,
    moe_suika_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Move the offloaded fused experts off accelerate's hook and read only the routed ones (issue #763, #1071, #1111, #1112).

    When `pin` is True (default, `ABULATOR_EXPERT_OFFLOAD=pinned`), CPU weights are placed in page-locked memory on
    CUDA hosts; when `pin` is False (`ABULATOR_EXPERT_OFFLOAD=pageable`), the same routed-expert forward runs from
    pageable RAM so pinning can be weighed apart from hook removal and selective copy.

    Pre-allocates a per-device ping-pong staging pool (2 slots per device, bounded by `max_staging_bytes` total per
    device) and, on CUDA devices, a dedicated copy stream + events so H2D copies overlap with compute without
    per-step `torch.empty` allocator churn. If a requested slice exceeds the slot capacity or pre-allocation hits
    OOM, `_routed_forward` automatically falls back to dynamic `torch.empty`.

    When `track_frequencies` is True (default), each pinned expert module maintains a zero-sync per-expert routing
    hit counter on its execution device so `populate_hot_experts` can pin the hottest experts on GPU.

    Returns the record of what was moved. A model with no offloaded fused experts is left as it was.
    """
    from accelerate.hooks import remove_hook_from_module

    # Validate MoE-Suika opt-in config, kwargs signature/numerics, candidate expert grad flags, AND FULL Phase-4
    # boundary BEFORE mutating/pinning any modules so invalid calls never leave partially pinned state (#1416).
    modules = _offloaded_experts(model)
    suika_cfg: dict[str, Any] | None = None
    want_suika = False
    extra_suika_kw: dict[str, Any] = dict(moe_suika_kwargs or {})
    kw_phase = extra_suika_kw.pop("phase", None)
    kw_stage = extra_suika_kw.pop("stage", None)
    if moe_suika is False:
        want_suika = False
    elif moe_suika is True:
        want_suika = True
        suika_cfg = requested_moe_suika_config(
            force_validate=True,
            ignore_enable_flag=True,
            validate_layout=("layout" not in extra_suika_kw),
            validate_mode=("mode" not in extra_suika_kw),
        )
    else:
        suika_cfg = requested_moe_suika_config()
        want_suika = bool(suika_cfg["enabled"])

    eff_suika_phase: str | None = (
        phase
        if phase is not None
        else (kw_phase if kw_phase is not None else (suika_cfg["phase"] if suika_cfg is not None else None))
    )
    eff_suika_stage: str | None = kw_stage
    if want_suika:
        from . import moe_suika as _moe_suika_mod

        # Validate every keyword argument name & numeric range BEFORE touching any module!
        inspect.signature(enable_moe_suika_offload).bind(
            model, phase=eff_suika_phase, stage=eff_suika_stage, **extra_suika_kw
        )
        eff_layout = str(
            extra_suika_kw.get("layout", suika_cfg["layout"] if suika_cfg is not None else "marlin_g128")
        ).strip().lower()
        if eff_layout not in _moe_suika_mod.SUPPORTED_LAYOUTS:
            raise ValueError(
                f"Unsupported layout {eff_layout!r}; expected one of {_moe_suika_mod.SUPPORTED_LAYOUTS}"
            )
        eff_mode = str(
            extra_suika_kw.get("mode", suika_cfg["mode"] if suika_cfg is not None else "auto")
        ).strip().lower()
        if eff_mode not in ("auto", *_moe_suika_mod.SUPPORTED_FORMATS):
            raise ValueError(
                f"Unsupported mode {eff_mode!r}; expected 'auto' or one of {_moe_suika_mod.SUPPORTED_FORMATS}"
            )
        for int_k in (
            "total_vram_bytes",
            "available_vram_bytes",
            "trunk_bytes",
            "kv_cache_bytes",
            "headroom_bytes",
            "available_host_ram_bytes",
            "host_headroom_bytes",
        ):
            if extra_suika_kw.get(int_k) is not None:
                _moe_suika_mod._validate_non_negative_int(extra_suika_kw[int_k], int_k)
        if extra_suika_kw.get("cache_hit_rate_h0") is not None:
            h0_v = float(extra_suika_kw["cache_hit_rate_h0"])
            if isinstance(extra_suika_kw["cache_hit_rate_h0"], bool) or not math.isfinite(h0_v) or not (0.0 <= h0_v <= 1.0):
                raise ValueError(f"cache_hit_rate_h0 must be in [0, 1], got {extra_suika_kw['cache_hit_rate_h0']!r}")
        if extra_suika_kw.get("pcie_bandwidth_bps") is not None:
            _moe_suika_mod._validate_positive_finite(extra_suika_kw["pcie_bandwidth_bps"], "pcie_bandwidth_bps")
        if extra_suika_kw.get("r_io_threshold") is not None:
            _moe_suika_mod._validate_positive_finite(extra_suika_kw["r_io_threshold"], "r_io_threshold")

        if eff_suika_phase is not None or eff_suika_stage is not None:
            _moe_suika_mod.require_phase4_boundary(
                phase=eff_suika_phase,
                stage=eff_suika_stage,
                editing_active=bool(extra_suika_kw.get("editing_active", False)),
                mutable_weights=bool(extra_suika_kw.get("mutable_weights", False)),
                weights_frozen=bool(extra_suika_kw.get("weights_frozen", True)),
                model=model,
            )

    should_promote = _should_promote_non_experts(promote_non_experts)
    if should_promote:
        if non_expert_max_bytes is not None and non_expert_max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {non_expert_max_bytes}")
        _resolve_non_expert_reserve_bytes(model, non_expert_reserve_bytes)

    had_prior_pools = hasattr(model, "_ablator_staging_pools")
    prior_pools = getattr(model, "_ablator_staging_pools", None)
    budget_bytes = _resolve_max_staging_bytes(max_staging_bytes)
    per_slot_cap = (budget_bytes // NUM_STAGING_SLOTS) & ~(STAGING_ALIGN_BYTES - 1)
    # Disable per-forward frequency scatter_add_ when hot-expert pool is explicitly disabled (HOT_MB=0, issue #1190).
    effective_track_freq = (not is_hot_pool_disabled()) if track_frequencies is None else bool(track_frequencies)

    policy_rec = validate_offload_policy(oversubscribed=bool(modules))
    mode = "pinned" if pin else "pageable"
    pinned_bytes = 0
    max_expert_param_bytes = 0
    all_bases_4k = True
    all_rows_4k = True
    from .edit.undo import rebind_undo_storage

    device_modules: dict[torch.device, list[Any]] = {}
    device_max_aligned: dict[torch.device, int] = {}
    orig_map_entries_by_mod: list[tuple[Any, list[tuple[dict[Any, Any], str, torch.Tensor, torch.Tensor]]]] = []

    for name, module in modules:
        hook = module._hf_hook
        device = torch.device(hook.execution_device if not isinstance(hook.execution_device, int)
                              else f"cuda:{hook.execution_device}")
        weights_map = hook.weights_map
        held = {}
        pinned_meta: dict[str, dict[str, Any]] = {}
        host_bindings: dict[str, tuple[dict | None, str, torch.Tensor]] = {}
        disk_base_digests: dict[str, bytes] = {}
        mod_orig_map_entries: list[tuple[dict[Any, Any], str, torch.Tensor, torch.Tensor]] = []
        module_aligned_bytes = 0
        for pname, _ in list(module.named_parameters(recurse=False)):
            tensor, state, full = _read(weights_map, pname)
            # Allocate 4 KiB-aligned contiguous pinned/pageable host rows (ESPA/LUMI, issue #1415).
            stored, row_meta = allocate_aligned_pinned_rows(tensor, pin=pin, align_bytes=PINNED_ROW_ALIGN_BYTES)
            all_bases_4k = all_bases_4k and bool(row_meta["base_aligned"])
            all_rows_4k = all_rows_4k and bool(row_meta["every_row_aligned"])
            if state is not None:
                mod_orig_map_entries.append((state, full, tensor, stored))
                # The map holds the stored tensor from now on: one storage for the map and the parameter.
                state[full] = stored
                if stored.data_ptr() != tensor.data_ptr():
                    rebind_undo_storage(tensor, stored)
            else:
                # Disk-offloaded parameter (`state is None`): record a content digest so `unpin_offloaded_experts()`
                # preserves in-place edits via `_OverlayWeightsMap` without retaining unmodified disk tensors in RAM
                # (issue #1506).
                disk_base_digests[pname] = _tensor_content_digest(stored)
            held[pname] = torch.nn.Parameter(stored, requires_grad=False)
            pinned_meta[pname] = row_meta
            host_bindings[pname] = (state, full, stored)
            nbytes = stored.numel() * stored.element_size()
            pinned_bytes += nbytes
            max_expert_param_bytes = max(max_expert_param_bytes, nbytes)
            module_aligned_bytes += _align_up(nbytes)
        orig_map_entries_by_mod.append((module, mod_orig_map_entries))
        remove_hook_from_module(module)
        for pname, param in held.items():
            module._parameters[pname] = param
        count = next(iter(held.values())).shape[0]
        module._ablator_orig_hook = hook
        module._ablator_pinned = {"device": device, "names": list(held)}
        module._ablator_pinned_meta = pinned_meta
        module._ablator_host_bindings = host_bindings
        module._ablator_disk_base_digests = disk_base_digests
        module._ablator_full_aligned_bytes = int(module_aligned_bytes)
        module._ablator_module_name = name
        module._ablator_freq_counts = torch.zeros(count, dtype=torch.int64, device=device)
        module._ablator_freq_enabled = effective_track_freq
        module._ablator_hot = None
        module._ablator_anchor = None
        module._ablator_wave_enabled = False
        module._ablator_wave_width = None
        module._ablator_graph_runner = None
        module._ablator_moe_suika = None
        module._ablator_baseline_logical_bytes = 0
        module._ablator_baseline_cuda_h2d_bytes = 0
        module._ablator_forward = module.forward
        module.forward = types.MethodType(_routed_forward, module)
        device_modules.setdefault(device, []).append(module)
        device_max_aligned[device] = max(device_max_aligned.get(device, 0), module_aligned_bytes)

    pools: dict[torch.device, _DeviceStagingPool] = {}
    for device, mods in device_modules.items():
        slot_bytes = min(device_max_aligned[device], per_slot_cap)
        pool = _DeviceStagingPool(device, slot_bytes)
        pools[device] = pool
        for idx_m, mod in enumerate(mods):
            mod._ablator_staging = pool
            mod._ablator_next_expert = weakref.ref(mods[idx_m + 1]) if idx_m + 1 < len(mods) else None

    if pools:
        model._ablator_staging_pools = pools

    staging_bytes = sum(p.total_bytes for p in pools.values())
    staging_slots = NUM_STAGING_SLOTS if staging_bytes > 0 else 0
    staging_slot_shortfall = bool(modules and per_slot_cap > 0 and max_expert_param_bytes > per_slot_cap)
    if staging_slot_shortfall:
        rec_mb = math.ceil((max_expert_param_bytes * NUM_STAGING_SLOTS) / (2**20))
        print(
            f"WARNING: {STAGING_MB_ENV} per-slot cap ({per_slot_cap / 2**20:.1f} MiB/slot) is smaller than the "
            f"largest offloaded expert parameter ({max_expert_param_bytes / 2**20:.1f} MiB); large routed slices "
            f"will fall back to dynamic torch.empty allocations. Raise {STAGING_MB_ENV}>={rec_mb} if VRAM allows "
            f"(issue #1196).",
            file=sys.stderr,
        )

    # Connect ABULATOR_MOE_SUIKA=1 env opt-in (or explicit moe_suika=True) with fail-closed Phase-4 gating BEFORE
    # promoting non-experts or patching offload hooks so a failed activation leaves zero promoted GPU modules (#1416).
    suika_result: dict[str, Any] | None = None
    if want_suika and (modules or _iter_pinned_modules(model)):
        if eff_suika_phase is None and eff_suika_stage is None:
            req_src = "moe_suika=True" if moe_suika is True else f"{MOE_SUIKA_ENV}=1"
            print(
                f"WARNING: {req_src} requested without explicit phase='phase4'/'frozen_eval', stage='frozen_eval', "
                f"or {MOE_SUIKA_PHASE_ENV}=phase4; refusing automatic activation to protect Phase 3 editing "
                "(issue #1416).",
                file=sys.stderr,
            )
            suika_result = {
                "enabled": False,
                "fallback_mode": "standard_bf16_offload",
                "reason": "phase4_not_confirmed_pass_phase_phase4",
            }
        else:
            if suika_cfg is not None:
                extra_suika_kw.setdefault("layout", suika_cfg["layout"])
                extra_suika_kw.setdefault("mode", suika_cfg["mode"])
            try:
                suika_result = enable_moe_suika_offload(
                    model, phase=eff_suika_phase, stage=eff_suika_stage, **extra_suika_kw
                )
            except BaseException:
                # Roll back ONLY the modules and pools created by this call so previously pinned modules
                # (and their hot pools, anchors, graph runners, staging pools, and policy) remain untouched (#1416).
                if modules:
                    from accelerate.hooks import add_hook_to_module

                    for pool in pools.values():
                        pool.release()
                    if had_prior_pools:
                        model._ablator_staging_pools = prior_pools
                    elif hasattr(model, "_ablator_staging_pools"):
                        delattr(model, "_ablator_staging_pools")
                    for mod, orig_map_entries in reversed(orig_map_entries_by_mod):
                        st_mod = getattr(mod, "_ablator_moe_suika", None)
                        if st_mod is not None:
                            st_mod.release()
                        for attr in (
                            "_ablator_staging",
                            "_ablator_hot",
                            "_ablator_anchor",
                            "_ablator_pinned_meta",
                            "_ablator_host_bindings",
                            "_ablator_disk_base_digests",
                            "_ablator_wave_enabled",
                            "_ablator_wave_width",
                            "_ablator_graph_runner",
                            "_ablator_moe_suika",
                            "_ablator_baseline_logical_bytes",
                            "_ablator_baseline_cuda_h2d_bytes",
                            "_ablator_freq_counts",
                            "_ablator_freq_enabled",
                            "_ablator_module_name",
                            "_ablator_full_aligned_bytes",
                            "_ablator_next_expert",
                        ):
                            if hasattr(mod, attr):
                                delattr(mod, attr)
                        orig_fwd = getattr(mod, "_ablator_forward", None)
                        if orig_fwd is not None:
                            mod.forward = orig_fwd
                            delattr(mod, "_ablator_forward")
                        orig_hook = getattr(mod, "_ablator_orig_hook", None)
                        if hasattr(mod, "_ablator_orig_hook"):
                            delattr(mod, "_ablator_orig_hook")
                        if hasattr(mod, "_ablator_pinned"):
                            delattr(mod, "_ablator_pinned")
                        for state_d, full_k, orig_t, stored_t in reversed(orig_map_entries):
                            state_d[full_k] = orig_t
                            if stored_t.data_ptr() != orig_t.data_ptr():
                                rebind_undo_storage(stored_t, orig_t)
                        if orig_hook is not None:
                            add_hook_to_module(mod, orig_hook)
                raise

    promoted = (
        promote_offloaded_non_experts(
            model,
            max_bytes=non_expert_max_bytes,
            reserve_bytes=non_expert_reserve_bytes,
        )
        if should_promote
        else {"promoted_modules": 0, "promoted_bytes": 0, "skipped_modules": 0, "budget_bytes": 0}
    )
    hook_patch = patch_offload_hooks(model)

    model._ablator_offload_policy = policy_rec
    align_desc = "4 KiB-aligned " if all_bases_4k else ""
    result: dict[str, Any] = {
            "mode": mode, "modules": len(modules), "pinned_bytes": int(pinned_bytes) if pin else 0,
            "stored_bytes": int(pinned_bytes),
            # The most one forward holds on the GPU at once: the largest expert module's tensors, made for the forward.
            "gpu_bytes_per_forward": int(max((sum(t.numel() * t.element_size() for t in m.parameters(recurse=False))
                                               for _, m in modules), default=0)),
            "staging_bytes": int(staging_bytes),
            "staging_slots": staging_slots,
            "staging_slot_shortfall": staging_slot_shortfall,
            "max_expert_param_bytes": int(max_expert_param_bytes),
            "track_frequencies": effective_track_freq,
            "promoted_non_expert_modules": int(promoted["promoted_modules"]),
            "promoted_non_expert_bytes": int(promoted["promoted_bytes"]),
            "patched_offload_hooks": int(hook_patch["patched"]),
            "pinned_row_align_bytes": int(PINNED_ROW_ALIGN_BYTES),
            "all_bases_4k_aligned": bool(all_bases_4k),
            "all_rows_4k_aligned": bool(all_rows_4k),
            "offload_policy": policy_rec,
            "named_by": (f"{ENV}={mode}: the offloaded fused experts are held in {align_desc}"
                         f"{'pinned' if pin else 'pageable'} CPU memory and only the experts the router picked are "
                         "copied to the GPU before each forward (issue #763, #1071, #1111, #1112, #1189, #1415)")}
    if suika_result is not None:
        result["moe_suika"] = suika_result
    return result


def _iter_pinned_modules(model) -> list[tuple[str, Any]]:
    """Return `(name, module)` pairs for all modules currently managed by `pin_offloaded_experts`."""
    if not hasattr(model, "named_modules"):
        return []
    found: list[tuple[str, Any]] = []
    for name, module in model.named_modules():
        if hasattr(module, "_ablator_pinned"):
            found.append((name or getattr(module, "_ablator_module_name", ""), module))
    return found


def _select_target_modules(model, target: Any = None) -> list[tuple[str, Any]]:
    """Resolve `target` (None, module name, or module instance) to pinned `(name, module)` pairs."""
    pinned = _iter_pinned_modules(model)
    if target is None:
        return pinned
    if isinstance(target, str):
        return [(name, mod) for name, mod in pinned if name == target]
    return [(name, mod) for name, mod in pinned if mod is target]


def set_frequency_tracking(model, enabled: bool) -> None:
    """Enable or disable routing frequency collection on all pinned expert modules (issue #1112)."""
    for _, module in _iter_pinned_modules(model):
        module._ablator_freq_enabled = bool(enabled)


def reset_expert_frequencies(model) -> None:
    """Zero out accumulated per-expert routing hit counters on all pinned expert modules (issue #1112)."""
    for _, module in _iter_pinned_modules(model):
        freq = getattr(module, "_ablator_freq_counts", None)
        if freq is not None:
            freq.zero_()


def get_expert_frequencies(model) -> dict[str, list[int]]:
    """Return `{module_name: per_expert_hit_counts}` collected during `_routed_forward` (issue #1112)."""
    out: dict[str, list[int]] = {}
    for name, module in _iter_pinned_modules(model):
        freq = getattr(module, "_ablator_freq_counts", None)
        if freq is not None:
            out[name] = [int(v) for v in freq.detach().to("cpu").tolist()]
        else:
            state = module._ablator_pinned
            count = module._parameters[state["names"][0]].shape[0]
            out[name] = [0] * count
    return out


def _normalize_module_counts(raw: Any, num_experts: int) -> list[int]:
    if raw is None:
        return [0] * num_experts
    if isinstance(raw, dict):
        vals = [int(raw.get(i, 0)) for i in range(num_experts)]
    elif torch.is_tensor(raw):
        vals = [int(v) for v in raw.detach().to("cpu").reshape(-1).tolist()]
    else:
        vals = [int(v) for v in raw]
    if len(vals) != num_experts:
        raise ValueError(f"Expected {num_experts} expert counts, got {len(vals)}")
    if any(v < 0 for v in vals):
        raise ValueError("Expert frequency counts must be non-negative")
    return vals


def clear_hot_experts(model, module: Any = None) -> dict[str, int]:
    """Release GPU-resident hot-expert buffers for `module` (or all pinned modules) (issue #1112)."""
    cleared = 0
    released_bytes = 0
    for _, mod in _select_target_modules(model, module):
        pool = getattr(mod, "_ablator_staging", None)
        if pool is not None:
            pool.clear_prefetch()
        hot: _ModuleHotExperts | None = getattr(mod, "_ablator_hot", None)
        if hot is not None:
            copy_stream = pool.copy_stream if pool is not None else None
            released_bytes += hot.release(copy_stream=copy_stream)
            mod._ablator_hot = None
            cleared += 1
    return {"modules": cleared, "released_bytes": int(released_bytes)}


def invalidate_hot_experts(model, module: Any = None) -> dict[str, int]:
    """Invalidate (drop) GPU-resident hot-expert buffers so subsequent forwards read CPU weights (issue #1112)."""
    return clear_hot_experts(model, module=module)


def _runner_shares_anchor_buffers(runner: Any, anchor: _LayerAnchorSlot | None) -> bool:
    """True only when ``runner``'s Slot 0 pointers actually alias ``anchor.buffers`` at the same GPU addresses."""
    if runner is None or anchor is None or not anchor.buffers:
        return False
    if not getattr(runner, "_shares_anchor_slot", False):
        return False
    if not getattr(runner, "static_slot_gate_up", None) or not getattr(runner, "static_slot_down", None):
        return False
    gu_buf = anchor.buffers.get("gate_up_proj")
    dn_buf = anchor.buffers.get("down_proj")
    if gu_buf is None or dn_buf is None:
        return False
    return (
        int(runner.static_slot_gate_up[0].data_ptr()) == int(gu_buf[0].data_ptr())
        and int(runner.static_slot_down[0].data_ptr()) == int(dn_buf[0].data_ptr())
    )


def clear_anchor_slots(model, module: Any = None) -> dict[str, int]:
    """Release per-layer fixed-address GPU anchor slots for ``module`` (or all pinned modules) (issue #1415)."""
    cleared = 0
    released_bytes = 0
    for _, mod in _select_target_modules(model, module):
        pool = getattr(mod, "_ablator_staging", None)
        runner = getattr(mod, "_ablator_graph_runner", None)
        if runner is not None and getattr(runner, "_shares_anchor_slot", False):
            # Runner now owns its Slot 0 tensors independently; future repopulate/sync must write into them.
            runner._shares_anchor_slot = False
        anchor: _LayerAnchorSlot | None = getattr(mod, "_ablator_anchor", None)
        if anchor is not None:
            copy_stream = pool.copy_stream if pool is not None else None
            released_bytes += anchor.release(copy_stream=copy_stream)
            mod._ablator_anchor = None
            cleared += 1
    return {"modules": cleared, "released_bytes": int(released_bytes)}


def populate_anchor_slots(
    model,
    *,
    counts: dict[Any, Any] | None = None,
    anchor_expert_ids: dict[Any, int] | None = None,
    eviction_policy: str | None = None,
    oversubscribed: bool | None = None,
    speculative_prefetch: bool | None = None,
) -> dict[str, Any]:
    """Pin 1 fixed-address GPU anchor slot per offloaded MoE layer (ESPA/LUMI 2-tier inclusive cache, issue #1415).

    Selects the highest-frequency expert per layer (or explicit ``anchor_expert_ids``) and binds it into a fixed
    GPU address that survives flat cross-layer LRU churn and stays address-invariant across rebinds and Phase 3
    dirty syncs. Enforces arXiv:2612.29160 Table 6 policy guards (forbidding LFU and oversubscribed speculative
    prefetch).
    """
    pinned = _iter_pinned_modules(model)
    eff_over = is_oversubscribed_offload(model) if oversubscribed is None else bool(oversubscribed)
    policy = validate_offload_policy(
        oversubscribed=eff_over,
        eviction_policy=eviction_policy,
        speculative_prefetch=speculative_prefetch,
    )
    if not pinned:
        return {
            "modules": 0,
            "anchor_bytes": 0,
            "by_module": {},
            "fixed_data_ptrs": {},
            "addresses_preserved": True,
            "policy": policy,
        }

    total_bytes = 0
    by_module: dict[str, int] = {}
    ptrs_by_module: dict[str, dict[str, int]] = {}
    addresses_preserved = True

    for name, mod in pinned:
        state = mod._ablator_pinned
        device = state["device"]
        names = state["names"]
        num_experts = int(mod._parameters[names[0]].shape[0])
        if anchor_expert_ids is not None and (mod in anchor_expert_ids or name in anchor_expert_ids):
            eid = int(anchor_expert_ids.get(mod, anchor_expert_ids.get(name)))
            if not (0 <= eid < num_experts):
                raise ValueError(f"anchor expert id {eid} out of range [0, {num_experts}) for {name} (issue #1415)")
        else:
            if counts is not None:
                raw = counts.get(mod, counts.get(name))
                mod_counts = _normalize_module_counts(raw, num_experts)
            else:
                freq = getattr(mod, "_ablator_freq_counts", None)
                mod_counts = (
                    [int(v) for v in freq.detach().to("cpu").tolist()]
                    if freq is not None
                    else [0] * num_experts
                )
            eid = max(range(num_experts), key=lambda idx: (mod_counts[idx], -idx))

        pool = getattr(mod, "_ablator_staging", None)
        copy_stream = pool.copy_stream if pool is not None else None
        existing: _LayerAnchorSlot | None = getattr(mod, "_ablator_anchor", None)
        if existing is not None and existing.buffers:
            prev_ptrs = dict(existing.fixed_data_ptrs)
            existing.bind_expert(mod, eid, copy_stream=copy_stream)
            if existing.fixed_data_ptrs != prev_ptrs:
                addresses_preserved = False
            anchor = existing
        else:
            anchor = _LayerAnchorSlot(mod, device, names, eid, copy_stream=copy_stream)
            mod._ablator_anchor = anchor
        total_bytes += anchor.total_bytes
        by_module[name] = int(anchor.anchor_expert_id)
        ptrs_by_module[name] = dict(anchor.fixed_data_ptrs)
        runner = getattr(mod, "_ablator_graph_runner", None)
        if runner is not None and getattr(runner, "_anchor_pinned", False):
            runner.anchor_expert_id = int(anchor.anchor_expert_id)
            runner.sync_after_weight_edit(
                anchor_already_synced=_runner_shares_anchor_buffers(runner, anchor)
            )

    return {
        "modules": len(by_module),
        "anchor_bytes": int(total_bytes),
        "by_module": by_module,
        "fixed_data_ptrs": ptrs_by_module,
        "addresses_preserved": bool(addresses_preserved),
        "policy": policy,
    }


def _ensure_pinned_host_coherent(mod: Any) -> int:
    """Verify that ``mod._parameters[pname]`` still shares its authoritative pinned host storage with ``weights_map``
    and ``WeightUndo`` (issue #1415).

    Pinned offloaded expert modules MUST be edited in-place (via ``edit_param`` / ``apply_edit`` / ``WeightUndo``).
    Replacing a parameter object out-of-place breaks ``WeightUndo.restore()`` views and ``weights_map`` sharing, so
    this raises ``RuntimeError`` rather than silently re-binding storage.
    """
    bindings = getattr(mod, "_ablator_host_bindings", None)
    if not isinstance(bindings, dict):
        return 0
    resynced = 0
    mod_name = getattr(mod, "_ablator_module_name", type(mod).__name__)
    for pname, (state, full, backing) in list(bindings.items()):
        cur = mod._parameters.get(pname)
        if cur is None:
            continue
        cur_data = cur.detach()
        if cur_data.data_ptr() != backing.data_ptr():
            raise RuntimeError(
                f"Pinned offloaded expert parameter {mod_name}.{pname} was replaced out-of-place "
                f"(data_ptr {cur_data.data_ptr()} != authoritative backing {backing.data_ptr()}). "
                "Pinned expert parameters only support in-place edits so WeightUndo.restore() and weights_map "
                "stay coherent (issue #1415)."
            )
        if state is not None and (state.get(full) is None or state[full].data_ptr() != backing.data_ptr()):
            state[full] = backing
            resynced += 1
    return resynced


def sync_hot_experts(model, module: Any = None) -> dict[str, int]:
    """Refresh pinned host bindings, fixed-address GPU anchor slots, GPU-resident hot-expert slices, and 2-split
    CUDA Graph static slot caches in-place from authoritative CPU weights (issue #1112, #1415).

    Called automatically after Phase 3 weight edits (`edit/weights.py`) and `WeightUndo.restore()` so neither
    fixed-address GPU anchor slots, dynamic GPU hot pools, pinned host maps, nor captured CUDA Graph slots can
    ever serve stale weights. Also invalidates any inter-layer prefetched staging slot (issue #1193).
    """
    synced_modules = 0
    synced_experts = 0
    synced_bytes = 0
    anchor_slots_synced = 0
    anchor_bytes_synced = 0
    pinned_host_resynced = 0
    graph_caches_invalidated = 0
    if model is not None and hasattr(model, "modules"):
        for mod in model.modules():
            hook = getattr(mod, "_hf_hook", None)
            if hook is None:
                continue
            for h in (hook, *getattr(hook, "hooks", ())):
                if hasattr(h, "_prefetched_tensors"):
                    h._prefetched_tensors = None
                    h._prefetch_stream = None
    for _, mod in _select_target_modules(model, module):
        if getattr(mod, "_ablator_moe_suika", None) is not None:
            from .moe_suika import MoESuikaPhaseBoundaryError

            mod_label = getattr(mod, "_ablator_module_name", type(mod).__name__)
            # Fail safe BEFORE raising: detach MoE-Suika AND discard every derived resident GPU cache
            # (hot pool, anchor slots, 2-split CUDA Graph runners, prefetches) so subsequent forwards—both
            # immediately after catching this error and after WeightUndo.restore()—always read authoritative
            # host BF16 weights rather than stale GPU copies (issue #1416).
            _invalidate_moe_suika_and_derived_caches(
                model,
                module=mod,
                reason="weight_edit_sync_while_moe_suika_active",
            )
            raise MoESuikaPhaseBoundaryError(
                "sync_hot_experts() was invoked while Phase-4 MoE-Suika lossless BF16 offload was active on "
                f"{mod_label}. MoE-Suika and all derived resident expert caches have been invalidated and detached; "
                "MoE-Suika requires frozen Phase 4 weights and is incompatible with Phase 3 weight edits/undo "
                "(issue #1416).",
                phase="phase3",
                reason="weight_edit_sync_while_moe_suika_active",
            )
        pinned_host_resynced += _ensure_pinned_host_coherent(mod)
        pool = getattr(mod, "_ablator_staging", None)
        if pool is not None:
            pool.clear_prefetch()
        copy_stream = pool.copy_stream if pool is not None else None
        anchor: _LayerAnchorSlot | None = getattr(mod, "_ablator_anchor", None)
        anchor_refreshed = False
        if anchor is not None and anchor.buffers:
            anchor.mark_dirty()
            anchor_bytes_synced += anchor.sync_from(mod, copy_stream=copy_stream)
            anchor_slots_synced += 1
            anchor_refreshed = True
        hot: _ModuleHotExperts | None = getattr(mod, "_ablator_hot", None)
        if hot is not None and hot.n_hot > 0:
            synced_bytes += hot.sync_from(mod, copy_stream=copy_stream)
            synced_modules += 1
            synced_experts += hot.n_hot
        runner = getattr(mod, "_ablator_graph_runner", None)
        if runner is not None and hasattr(runner, "sync_after_weight_edit"):
            shared_synced = bool(
                anchor_refreshed
                and _runner_shares_anchor_buffers(runner, anchor)
                and anchor is not None
                and runner.anchor_expert_id == anchor.anchor_expert_id
            )
            runner.sync_after_weight_edit(anchor_already_synced=shared_synced)
            graph_caches_invalidated += 1
    return {
        "modules": synced_modules,
        "hot_experts": synced_experts,
        "synced_bytes": int(synced_bytes),
        "anchor_slots_synced": anchor_slots_synced,
        "anchor_bytes_synced": int(anchor_bytes_synced),
        "pinned_host_resynced": pinned_host_resynced,
        "graph_caches_invalidated": graph_caches_invalidated,
    }


def populate_hot_experts(
    model,
    *,
    max_bytes: int | None = None,
    counts: dict[Any, Any] | None = None,
    min_hits: int = 1,
    anchor_per_module: int = 0,
    free_vram_fraction: float = DEFAULT_HOT_FREE_VRAM_FRACTION,
    reserve_bytes: int | None = None,
    batch_size: int | None = None,
    max_seq_len: int | None = None,
) -> dict[str, Any]:
    """Pin the globally hottest routed experts on their execution device within `max_bytes` (issues #1112, #1190).

    - Replaces any existing hot-expert resident pool on `model` (freeing old buffers first so dynamic re-sizing /
      slot expansion does not double peak VRAM).
    - When `reserve_bytes` is None, reserves `DEFAULT_HOT_RESERVE_BYTES + estimate_kv_cache_bytes(model, ...)` so
      growing KV caches during long generation do not trigger late-step OOM (explicit `ABULATOR_EXPERT_OFFLOAD_HOT_MB`
      or `max_bytes` still takes precedence).
    - When `counts` is None, uses the routing frequencies collected automatically during `_routed_forward`.
      Otherwise accepts `{module_or_name: counts}` (list, 1D tensor, or `{expert_id: hits}` dict).
    - When `anchor_per_module > 0`, reserves up to `anchor_per_module` highest-frequency eligible experts per module
      before filling the remaining budget globally by descending hit count.
    - Handles allocation OOM gracefully by keeping whatever modules fit cleanly.
    """
    if min_hits < 0:
        raise ValueError(f"min_hits must be >= 0, got {min_hits}")
    if anchor_per_module < 0:
        raise ValueError(f"anchor_per_module must be >= 0, got {anchor_per_module}")
    validate_offload_policy(oversubscribed=bool(_iter_pinned_modules(model)))

    if reserve_bytes is None:
        kv_est = estimate_kv_cache_bytes(
            model,
            batch_size=32 if batch_size is None else int(batch_size),
            max_seq_len=2048 if max_seq_len is None else int(max_seq_len),
        )
        effective_reserve_bytes = DEFAULT_HOT_RESERVE_BYTES + kv_est
    else:
        effective_reserve_bytes = int(reserve_bytes)

    # Free any existing resident buffers first so dynamic expansion/re-population does not double peak VRAM.
    clear_hot_experts(model)

    pinned = _iter_pinned_modules(model)
    if not pinned:
        return {
            "modules": 0,
            "hot_experts": 0,
            "total_experts": 0,
            "resident_bytes": 0,
            "budget_bytes": 0,
            "by_module": {},
        }

    # Group pinned modules by execution device so budgets are enforced per device.
    by_device: dict[torch.device, list[tuple[int, str, Any, int, int, list[int]]]] = {}
    total_experts = 0
    for mod_idx, (name, mod) in enumerate(pinned):
        state = mod._ablator_pinned
        device = state["device"]
        names = state["names"]
        num_experts = int(mod._parameters[names[0]].shape[0])
        total_experts += num_experts
        expert_bytes = sum(
            mod._parameters[p][0].numel() * mod._parameters[p].element_size() for p in names
        )
        if counts is not None:
            raw = counts.get(mod, counts.get(name))
            mod_counts = _normalize_module_counts(raw, num_experts)
        else:
            freq = getattr(mod, "_ablator_freq_counts", None)
            mod_counts = (
                [int(v) for v in freq.detach().to("cpu").tolist()]
                if freq is not None
                else [0] * num_experts
            )
        by_device.setdefault(device, []).append((mod_idx, name, mod, num_experts, expert_bytes, mod_counts))

    total_budget_bytes = 0
    total_resident_bytes = 0
    total_hot_experts = 0
    modules_with_hot = 0
    by_module: dict[str, list[int]] = {}

    for device, entries in by_device.items():
        budget = _resolve_hot_budget_bytes(
            device, max_bytes, free_vram_fraction=free_vram_fraction, reserve_bytes=effective_reserve_bytes
        )
        total_budget_bytes += budget
        if budget <= 0:
            continue

        selected: dict[int, list[int]] = {mod_idx: [] for mod_idx, *_ in entries}
        selected_pairs: set[tuple[int, int]] = set()
        used_bytes = 0

        # Phase 1: optional per-module anchor slots (highest-frequency eligible experts per module).
        if anchor_per_module > 0:
            for mod_idx, _, _, num_experts, expert_bytes, mod_counts in entries:
                if expert_bytes <= 0:
                    continue
                eligible = sorted(
                    ((mod_counts[eid], eid) for eid in range(num_experts) if mod_counts[eid] >= min_hits),
                    key=lambda item: (-item[0], item[1]),
                )
                taken = 0
                for _, eid in eligible:
                    if taken >= anchor_per_module:
                        break
                    if used_bytes + expert_bytes > budget:
                        break
                    selected[mod_idx].append(eid)
                    selected_pairs.add((mod_idx, eid))
                    used_bytes += expert_bytes
                    taken += 1

        # Phase 2: fill remaining budget with globally hottest (module, expert_id) pairs.
        candidates: list[tuple[int, int, int, int]] = []
        for mod_idx, _, _, num_experts, expert_bytes, mod_counts in entries:
            if expert_bytes <= 0:
                continue
            for eid, hits in enumerate(mod_counts):
                if hits >= min_hits and (mod_idx, eid) not in selected_pairs:
                    candidates.append((hits, mod_idx, eid, expert_bytes))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _, mod_idx, eid, expert_bytes in candidates:
            if used_bytes + expert_bytes <= budget:
                selected[mod_idx].append(eid)
                selected_pairs.add((mod_idx, eid))
                used_bytes += expert_bytes

        # Allocate resident buffers per module, stopping gracefully on OOM.
        for mod_idx, name, mod, num_experts, _, _ in entries:
            hot_ids = sorted(selected[mod_idx])
            if not hot_ids:
                continue
            pool = getattr(mod, "_ablator_staging", None)
            copy_stream = pool.copy_stream if pool is not None else None
            try:
                hot_pool = _ModuleHotExperts(
                    mod,
                    device,
                    mod._ablator_pinned["names"],
                    num_experts,
                    hot_ids,
                    copy_stream=copy_stream,
                )
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                if not _is_oom_error(exc):
                    raise
                break
            mod._ablator_hot = hot_pool
            modules_with_hot += 1
            total_hot_experts += hot_pool.n_hot
            total_resident_bytes += hot_pool.total_bytes
            by_module[name] = list(hot_pool.hot_ids)

    return {
        "modules": modules_with_hot,
        "hot_experts": total_hot_experts,
        "total_experts": total_experts,
        "resident_bytes": int(total_resident_bytes),
        "budget_bytes": int(total_budget_bytes),
        "reserve_bytes": int(effective_reserve_bytes),
        "by_module": by_module,
    }


def maybe_populate_hot_experts(
    model,
    *,
    batch_size: int | None = None,
    max_seq_len: int | None = None,
    max_bytes: int | None = None,
    min_hits: int = 1,
    anchor_per_module: int = 0,
    free_vram_fraction: float = DEFAULT_HOT_FREE_VRAM_FRACTION,
    reserve_bytes: int | None = None,
) -> dict[str, Any] | None:
    """One-shot automatic wiring of `populate_hot_experts(model)` after initial routing forwards (issue #1190).

    Intended to be called from production inference/search paths (e.g. `StrengthSearch` right after `first_token_kl`
    or `read_base_first`):
    - No-op if `model` has no pinned offloaded expert modules or was already auto-populated.
    - No-op (and disables frequency tracking) when `ABULATOR_EXPERT_OFFLOAD_HOT_MB=0` and `max_bytes is None`.
    - Defers until at least one pinned module has recorded routing hits (`freq_counts.sum() > 0`).
    - Populates hot experts using a KV-cache-aware VRAM reserve, then disables further `scatter_add_` frequency
      collection so steady-state decode pays zero tracking overhead.
    """
    if getattr(model, "_ablator_hot_auto_populated", False):
        return None
    pinned = _iter_pinned_modules(model)
    if not pinned:
        return None
    if max_bytes is None and is_hot_pool_disabled():
        model._ablator_hot_auto_populated = True
        set_frequency_tracking(model, False)
        return None
    has_hits = False
    for _, mod in pinned:
        freq = getattr(mod, "_ablator_freq_counts", None)
        if freq is not None and int(freq.sum().item()) > 0:
            has_hits = True
            break
    if not has_hits:
        return None
    rec = populate_hot_experts(
        model,
        max_bytes=max_bytes,
        min_hits=min_hits,
        anchor_per_module=anchor_per_module,
        free_vram_fraction=free_vram_fraction,
        reserve_bytes=reserve_bytes,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
    )
    model._ablator_hot_auto_populated = True
    model._ablator_hot_pool_record = rec
    set_frequency_tracking(model, False)
    if rec["hot_experts"] > 0:
        print(
            f"expert offload hot pool: pinned {rec['hot_experts']}/{rec['total_experts']} experts "
            f"across {rec['modules']} modules ({rec['resident_bytes'] / 2**20:.1f} MiB resident, "
            f"reserve {rec['reserve_bytes'] / 2**20:.1f} MiB, issue #1190)"
        )
    return rec


def _persist_pinned_edits_to_hook(
    module: Any,
    orig_hook: Any,
    *,
    pinned_names: Any,
    host_bindings: dict[str, tuple[dict | None, str, torch.Tensor]] | None,
    disk_base_digests: dict[str, bytes] | None,
) -> None:
    """Preserve in-place edits made to pinned disk-offloaded experts before re-attaching ``orig_hook`` (issue #1506).

    For RAM-offloaded experts (`state is not None`), `state[full]` already shares storage with the pinned parameter.
    For disk-offloaded experts (`state is None`), `orig_hook.weights_map` points back to the read-only disk shard, so
    re-attaching `orig_hook` moves parameters back to `meta` and would silently discard edits. Any modified disk-backed
    parameter is stored in `_OverlayWeightsMap` wrapping `orig_hook.weights_map` (sharing CPU storage so any active
    `WeightUndo` still restores it cleanly); unmodified or reverted disk parameters stay off RAM on disk.
    """
    if not getattr(orig_hook, "offload", False):
        return
    weights_map = getattr(orig_hook, "weights_map", None)
    if weights_map is None:
        return
    from .edit.weights import _OverlayWeightsMap, _plain_weights_map

    bindings = host_bindings or {}
    base_digests = disk_base_digests or {}
    for pname in pinned_names:
        cur = module._parameters.get(pname)
        if cur is None or cur.device.type == "meta":
            continue
        cur_cpu = cur.detach() if cur.device.type == "cpu" else cur.detach().to("cpu")
        state, full, _backing = bindings.get(pname, (None, pname, None))
        if state is None:
            base_digest = base_digests.get(pname)
            if base_digest is None or _tensor_content_digest(cur_cpu) != base_digest:
                plain = _plain_weights_map(orig_hook, module)
                orig_hook.weights_map = plain
                plain[pname] = cur_cpu
                if isinstance(plain, _OverlayWeightsMap) and base_digest is not None:
                    overlay_digests = getattr(plain, "_ablator_disk_base_digests", None)
                    if overlay_digests is None:
                        overlay_digests = {}
                        plain._ablator_disk_base_digests = overlay_digests
                    overlay_digests.setdefault(pname, base_digest)
        elif isinstance(orig_hook.weights_map, _OverlayWeightsMap) and state is orig_hook.weights_map:
            overlay = orig_hook.weights_map
            overlay_digests = getattr(overlay, "_ablator_disk_base_digests", None)
            orig_digest = overlay_digests.get(pname) if isinstance(overlay_digests, dict) else None
            if orig_digest is not None and _tensor_content_digest(cur_cpu) == orig_digest:
                dict.pop(overlay, pname, None)
                if isinstance(overlay_digests, dict):
                    overlay_digests.pop(pname, None)
            else:
                overlay[pname] = cur_cpu
        else:
            existing = state.get(full)
            if existing is None or existing.data_ptr() != cur_cpu.data_ptr():
                state[full] = cur_cpu

    if isinstance(orig_hook.weights_map, _OverlayWeightsMap) and len(orig_hook.weights_map) == 0:
        orig_hook.weights_map = orig_hook.weights_map.base


def unpin_offloaded_experts(model) -> dict[str, int]:
    """Restore patched expert forwards/offload hooks and release all staging buffers, hot-expert pools, frequency
    counters, and CUDA streams/events (issue #1111, #1112)."""
    from accelerate.hooks import add_hook_to_module

    released_bytes = clear_hot_experts(model)["released_bytes"]
    released_bytes += clear_anchor_slots(model)["released_bytes"]
    released_bytes += disable_two_split_cuda_graph(model, clear_record=True)["released_bytes"]
    released_bytes += disable_moe_suika_offload(model, clear_record=True)["released_bytes"]
    seen_pools: set[int] = set()
    unpinned_modules = 0

    for module in model.modules():
        pool = getattr(module, "_ablator_staging", None)
        if pool is not None:
            if id(pool) not in seen_pools:
                seen_pools.add(id(pool))
                released_bytes += pool.release()
            delattr(module, "_ablator_staging")
        pinned_info = getattr(module, "_ablator_pinned", None)
        host_bindings = getattr(module, "_ablator_host_bindings", None)
        disk_base_digests = getattr(module, "_ablator_disk_base_digests", None)
        for attr in ("_ablator_hot", "_ablator_anchor", "_ablator_pinned_meta", "_ablator_host_bindings",
                     "_ablator_disk_base_digests",
                     "_ablator_wave_enabled", "_ablator_wave_width", "_ablator_graph_runner",
                     "_ablator_moe_suika", "_ablator_baseline_logical_bytes", "_ablator_baseline_cuda_h2d_bytes",
                     "_ablator_freq_counts", "_ablator_freq_enabled",
                     "_ablator_module_name", "_ablator_full_aligned_bytes", "_ablator_next_expert"):
            if hasattr(module, attr):
                delattr(module, attr)
        if pinned_info is not None:
            original_forward = getattr(module, "_ablator_forward", None)
            if original_forward is not None:
                module.forward = original_forward
                delattr(module, "_ablator_forward")
            orig_hook = getattr(module, "_ablator_orig_hook", None)
            if hasattr(module, "_ablator_orig_hook"):
                delattr(module, "_ablator_orig_hook")
            delattr(module, "_ablator_pinned")
            if orig_hook is not None:
                _persist_pinned_edits_to_hook(
                    module,
                    orig_hook,
                    pinned_names=pinned_info.get("names") or (),
                    host_bindings=host_bindings if isinstance(host_bindings, dict) else None,
                    disk_base_digests=disk_base_digests if isinstance(disk_base_digests, dict) else None,
                )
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
    for attr in ("_ablator_hot_auto_populated", "_ablator_hot_pool_record",
                 "_ablator_two_split_graph_record", "_ablator_offload_policy",
                 "_ablator_moe_suika_record"):
        if hasattr(model, attr):
            delattr(model, attr)

    return {"modules": unpinned_modules, "released_bytes": int(released_bytes)}


def release_runtime_buffers(model: Any) -> dict[str, int]:
    """Release inference-only GPU buffers on `model` without altering parameters or offload hooks (issue #1375).

    Drops GPU-resident hot-expert copies, fixed-address anchor slots, 2-split CUDA Graph buffers (preserving
    verification provenance on ``model``), per-device ping-pong staging pools, prefetched offload tensors, and any
    offloaded weights left on GPU by a failed forward. Pinned CPU expert parameters and accelerate hooks stay intact
    so ``save_pretrained`` can still read every weight cleanly.
    """
    hot = clear_hot_experts(model)
    anchors = clear_anchor_slots(model)
    graphs = disable_two_split_cuda_graph(model, clear_record=False)
    suika = disable_moe_suika_offload(model, clear_record=False)
    failed = release_after_failed_forward(model)
    seen_pools: set[int] = set()
    staging_bytes = 0

    if hasattr(model, "modules"):
        for module in model.modules():
            pool = getattr(module, "_ablator_staging", None)
            if pool is not None and id(pool) not in seen_pools:
                seen_pools.add(id(pool))
                staging_bytes += pool.release()

    model_pools = getattr(model, "_ablator_staging_pools", None)
    if isinstance(model_pools, dict):
        for pool in model_pools.values():
            if pool is not None and id(pool) not in seen_pools:
                seen_pools.add(id(pool))
                staging_bytes += pool.release()

    return {
        "hot_bytes": int(hot["released_bytes"]),
        "anchor_bytes": int(anchors["released_bytes"]),
        "graph_bytes": int(graphs["released_bytes"]),
        "moe_suika_bytes": int(suika["released_bytes"]),
        "staging_bytes": int(staging_bytes),
        "modules_offloaded": int(failed["modules_offloaded"]),
        "prefetches_dropped": int(failed["prefetches_dropped"]),
    }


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


def _split_hot_cold_runs(
    picked_ids: list[int],
    hot_slot_map: dict[int, int],
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Partition sorted `picked_ids` into contiguous `(dst_start, src_lo, src_hi)` runs for cold (CPU) and hot (GPU)
    experts while preserving exact ascending expert-ID order in the compact destination buffer (issue #1112)."""
    cold_runs: list[tuple[int, int, int]] = []
    hot_runs: list[tuple[int, int, int]] = []
    for dst, eid in enumerate(picked_ids):
        slot = hot_slot_map.get(eid)
        if slot is None:
            if (
                cold_runs
                and cold_runs[-1][0] + (cold_runs[-1][2] - cold_runs[-1][1]) == dst
                and cold_runs[-1][2] == eid
            ):
                d0, s0, _ = cold_runs[-1]
                cold_runs[-1] = (d0, s0, eid + 1)
            else:
                cold_runs.append((dst, eid, eid + 1))
        else:
            if (
                hot_runs
                and hot_runs[-1][0] + (hot_runs[-1][2] - hot_runs[-1][1]) == dst
                and hot_runs[-1][2] == slot
            ):
                d0, s0, _ = hot_runs[-1]
                hot_runs[-1] = (d0, s0, slot + 1)
            else:
                hot_runs.append((dst, slot, slot + 1))
    return cold_runs, hot_runs


def _resolve_overlap_mode() -> str:
    raw = (os.environ.get(OVERLAP_MODE_ENV) or "auto").strip().lower()
    if raw not in OVERLAP_MODES:
        raise ValueError(f"{OVERLAP_MODE_ENV}={raw!r}: expected one of {', '.join(OVERLAP_MODES)}")
    return raw


def _resolve_chunk_experts() -> int | None:
    raw = os.environ.get(CHUNK_EXPERTS_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{CHUNK_EXPERTS_ENV}={raw!r}: expected positive integer") from exc
    if val < 1:
        raise ValueError(f"{CHUNK_EXPERTS_ENV}={raw!r}: expected positive integer")
    return val


def _prefetch_enabled() -> bool:
    raw = os.environ.get(PREFETCH_ENV)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _swiglu_compatibility_reason(module: Any, state: dict[str, Any]) -> str | None:
    """Return None if ``module`` is a standard 3D eager SwiGLU fused experts module compatible with custom
    pipelined/wave/2-split-graph paths, else a human-readable incompatibility reason (issue #1193, #1266, #1415)."""
    if set(state["names"]) != {"gate_up_proj", "down_proj"}:
        return "non-SwiGLU expert parameters (expected gate_up_proj and down_proj)"
    if hasattr(module, "gate_up_proj_bias") or hasattr(module, "down_proj_bias"):
        return "biased SwiGLU expert module is not supported"
    if not callable(getattr(module, "act_fn", None)):
        return "missing callable act_fn"
    gu = module._parameters.get("gate_up_proj")
    dn = module._parameters.get("down_proj")
    if gu is None or dn is None or gu.dim() != 3 or dn.dim() != 3:
        return "non-3D fused expert parameters"
    if gu.shape[0] != dn.shape[0] or gu.shape[1] != 2 * dn.shape[2] or gu.shape[2] != dn.shape[1]:
        return f"incompatible SwiGLU parameter shapes gate_up_proj={tuple(gu.shape)} down_proj={tuple(dn.shape)}"
    # Transformers 5.x wraps routed experts with `@use_experts_implementation` (default `grouped_mm`).
    # Only allow the custom eager SwiGLU pipeline when the module's implementation is explicitly eager
    # (or unset on standalone test stubs) so eager and grouped_mm kernels never mix (issue #1266).
    experts_impl = getattr(getattr(module, "config", None), "_experts_implementation", None)
    if experts_impl is not None and str(experts_impl) != "eager":
        return f"experts_implementation={experts_impl!r} (requires eager)"
    orig_fwd = getattr(module, "_ablator_forward", None)
    if getattr(orig_fwd, "__func__", None) is not type(module).forward:
        return "custom or wrapped module.forward is incompatible with SwiGLU fast paths"
    return None


def _supports_swiglu_pipeline(module: Any, state: dict[str, Any], hidden_states: torch.Tensor,
                              args: tuple, kwargs: dict, needs_autograd_lifetime: bool) -> bool:
    """Whether `module` is a standard 3D SwiGLU fused experts module (`gate_up_proj`, `down_proj`, `act_fn`)
    that supports exact bit-for-bit 2-stage and chunked ping-pong pipelining (issue #1193)."""
    if needs_autograd_lifetime or len(args) != 1 or kwargs:
        return False
    if _swiglu_compatibility_reason(module, state) is not None:
        return False
    gu = module._parameters["gate_up_proj"]
    if hidden_states.dim() >= 1 and hidden_states.shape[-1] != gu.shape[2]:
        return False
    return True


def _record_execution_path(module: Any, path_name: str) -> None:
    counts = getattr(module, "_ablator_execution_paths", None)
    if counts is None:
        counts = {}
        module._ablator_execution_paths = counts
    counts[path_name] = int(counts.get(path_name, 0)) + 1


def get_expert_execution_provenance(model: Any) -> dict[str, Any]:
    """Return provenance of which offloaded expert execution paths ran on `model` (issue #1266)."""
    from .generation import is_deterministic_audit

    totals: dict[str, int] = {}
    per_module: dict[str, dict[str, int]] = {}
    for name, mod in _iter_pinned_modules(model):
        counts = getattr(mod, "_ablator_execution_paths", None) or {}
        if counts:
            per_module[name] = dict(counts)
            for k, v in counts.items():
                totals[k] = totals.get(k, 0) + int(v)
    return {
        "deterministic_audit": bool(is_deterministic_audit()),
        "paths_used": sorted(totals.keys()),
        "path_counts": totals,
        "per_module": per_module,
    }


def get_staging_stats(model: Any) -> dict[str, int]:
    """Return aggregate staging-pool telemetry across all offloaded expert devices on `model` (issue #1193)."""
    totals = {
        "staging_hits": 0,
        "staging_fallbacks": 0,
        "two_stage_forwards": 0,
        "chunked_forwards": 0,
        "prefetch_hits": 0,
        "unique_syncs_skipped": 0,
    }
    pools = getattr(model, "_ablator_staging_pools", None) or {}
    for pool in pools.values():
        for key in totals:
            totals[key] += int(pool.stats.get(key, 0))
    return totals


def _alloc_param_buffer(
    pool: _DeviceStagingPool | None,
    slot_idx: int,
    offset: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    elem_size: int,
    device: torch.device,
    *,
    can_use_slot: bool,
    use_cuda_stream: bool,
    compute_stream: Any,
) -> tuple[torch.Tensor, int, bool]:
    buffer = None
    used_slot = False
    if can_use_slot and pool is not None:
        buffer, offset = pool.slice_from_slot(slot_idx, offset, shape, dtype, elem_size)
        if buffer is not None:
            used_slot = True
            pool.stats["staging_hits"] += 1
    if buffer is None:
        if pool is not None:
            pool.stats["staging_fallbacks"] += 1
        buffer = torch.empty(shape, dtype=dtype, device=device)
        if use_cuda_stream and buffer.is_cuda:
            buffer.record_stream(compute_stream)
    return buffer, offset, used_slot


def _resolve_wave_width() -> int | None:
    raw = os.environ.get(WAVE_WIDTH_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{WAVE_WIDTH_ENV}={raw!r}: expected positive integer") from exc
    if val < 1:
        raise ValueError(f"{WAVE_WIDTH_ENV}={raw!r}: expected positive integer")
    return val


def _record_offload_copy_bytes(module: Any, nbytes: int, device: torch.device) -> None:
    if nbytes <= 0:
        return
    module._ablator_baseline_logical_bytes = int(getattr(module, "_ablator_baseline_logical_bytes", 0)) + int(nbytes)
    if device.type == "cuda":
        module._ablator_baseline_cuda_h2d_bytes = int(getattr(module, "_ablator_baseline_cuda_h2d_bytes", 0)) + int(
            nbytes
        )


def reset_offload_transfer_stats(model: Any) -> None:
    """Reset measured baseline host->device expert copy byte counters on all pinned modules (issue #1416)."""
    for _, mod in _iter_pinned_modules(model):
        mod._ablator_baseline_logical_bytes = 0
        mod._ablator_baseline_cuda_h2d_bytes = 0


def get_offload_transfer_stats(model: Any) -> dict[str, int]:
    """Return measured baseline host->device expert copy bytes across all pinned modules (issue #1416)."""
    logical = 0
    cuda_h2d = 0
    for _, mod in _iter_pinned_modules(model):
        logical += int(getattr(mod, "_ablator_baseline_logical_bytes", 0))
        cuda_h2d += int(getattr(mod, "_ablator_baseline_cuda_h2d_bytes", 0))
    return {"logical_copy_bytes": logical, "cuda_h2d_bytes": cuda_h2d}


def _copy_param_subset(
    buffer: torch.Tensor,
    source: torch.Tensor,
    hot_pool: _ModuleHotExperts | None,
    pname: str,
    ids: list[int],
    hot_slot_map: dict[int, int] | None,
    *,
    anchor_slot: _LayerAnchorSlot | None = None,
    use_bulk: bool = False,
) -> int:
    if use_bulk:
        buffer.copy_(source.data, non_blocking=True)
        return int(source.numel() * source.element_size())
    copied_cold_bytes = 0
    row_bytes = int(source[0].numel() * source.element_size()) if source.shape[0] > 0 else 0
    anchor_eid = (
        anchor_slot.anchor_expert_id
        if (anchor_slot is not None and anchor_slot.buffers and pname in anchor_slot.buffers)
        else None
    )
    if (hot_slot_map is not None and hot_pool is not None) or anchor_eid is not None:
        h_map = hot_slot_map or {}
        anchor_dsts: list[int] = []
        rem_cold: list[tuple[int, int]] = []
        rem_hot: list[tuple[int, int]] = []
        for dst, eid in enumerate(ids):
            if eid in h_map and hot_pool is not None:
                rem_hot.append((dst, h_map[eid]))
            elif anchor_eid is not None and eid == anchor_eid:
                anchor_dsts.append(dst)
            else:
                rem_cold.append((dst, eid))
        # Merge contiguous cold H2D runs.
        if rem_cold:
            c_runs: list[tuple[int, int, int]] = []
            for dst, eid in rem_cold:
                if c_runs and c_runs[-1][0] + (c_runs[-1][2] - c_runs[-1][1]) == dst and c_runs[-1][2] == eid:
                    d0, s0, _ = c_runs[-1]
                    c_runs[-1] = (d0, s0, eid + 1)
                else:
                    c_runs.append((dst, eid, eid + 1))
            for dst_start, lo, hi in c_runs:
                width = hi - lo
                buffer[dst_start:dst_start + width].copy_(source.data[lo:hi], non_blocking=True)
                copied_cold_bytes += width * row_bytes
        # Merge contiguous hot D2D runs.
        if rem_hot and hot_pool is not None:
            res = hot_pool.resident[pname]
            h_runs: list[tuple[int, int, int]] = []
            for dst, slot in rem_hot:
                if h_runs and h_runs[-1][0] + (h_runs[-1][2] - h_runs[-1][1]) == dst and h_runs[-1][2] == slot:
                    d0, s0, _ = h_runs[-1]
                    h_runs[-1] = (d0, s0, slot + 1)
                else:
                    h_runs.append((dst, slot, slot + 1))
            for dst_start, lo, hi in h_runs:
                width = hi - lo
                buffer[dst_start:dst_start + width].copy_(res[lo:hi], non_blocking=True)
        # Fixed-address GPU anchor slot D2D copy (0 PCIe H2D bytes).
        if anchor_dsts and anchor_slot is not None:
            abuf = anchor_slot.buffers[pname]
            for dst in anchor_dsts:
                buffer[dst:dst + 1].copy_(abuf, non_blocking=True)
    else:
        dst = 0
        for lo, hi in _contiguous_runs(ids):
            width = hi - lo
            buffer[dst:dst + width].copy_(source.data[lo:hi], non_blocking=True)
            copied_cold_bytes += width * row_bytes
            dst += width
    return copied_cold_bytes


def _try_enqueue_next_layer_prefetch(
    module: Any,
    pool: _DeviceStagingPool | None,
    total_assignments: int,
    *,
    use_cuda_stream: bool,
    compute_stream: Any,
) -> None:
    """Prefetch the next offloaded expert layer into the opposite staging slot on `copy_stream` while the
    current layer executes GEMMs, when full-expert routing is near-certain (issue #1193)."""
    if not _prefetch_enabled() or not use_cuda_stream or pool is None or pool.slot_bytes <= 0:
        return
    if pool.prefetched is not None:
        return
    next_ref = getattr(module, "_ablator_next_expert", None)
    next_mod = next_ref() if callable(next_ref) else next_ref
    if next_mod is None or not hasattr(next_mod, "_ablator_pinned"):
        return
    next_state = next_mod._ablator_pinned
    if next_state["device"] != pool.device:
        return
    if getattr(next_mod, "_ablator_hot", None) is not None:
        return
    if getattr(next_mod, "_ablator_anchor", None) is not None:
        return
    if getattr(next_mod, "_ablator_wave_enabled", False):
        return
    if (os.environ.get(OVERLAP_MODE_ENV) or "").strip().lower() == "wave":
        return
    next_runner = getattr(next_mod, "_ablator_graph_runner", None)
    if next_runner is not None and getattr(next_runner, "active", False):
        return
    if getattr(next_mod, "_ablator_moe_suika", None) is not None:
        return
    next_count = int(next_mod._parameters[next_state["names"][0]].shape[0])
    if next_count <= 0 or total_assignments < 4 * next_count:
        return
    next_full_bytes = getattr(next_mod, "_ablator_full_aligned_bytes", None)
    if next_full_bytes is None:
        next_full_bytes = sum(
            _align_up(next_mod._parameters[p].numel() * next_mod._parameters[p].element_size())
            for p in next_state["names"]
        )
    if next_full_bytes > pool.slot_bytes:
        return

    nxt_slot = pool.acquire_slot()
    copy_stream = pool.copy_stream
    ready_event = pool.ready_events[nxt_slot]
    nxt_bufs: dict[str, torch.Tensor] = {}
    used_slot = False
    with torch.cuda.stream(copy_stream):
        if pool.slot_in_use[nxt_slot]:
            copy_stream.wait_event(pool.done_events[nxt_slot])
        offset = 0
        for pname in next_state["names"]:
            src = next_mod._parameters[pname]
            buf, offset, hit = _alloc_param_buffer(
                pool, nxt_slot, offset, tuple(src.shape), src.dtype, src.element_size(), pool.device,
                can_use_slot=True, use_cuda_stream=True, compute_stream=compute_stream,
            )
            used_slot = used_slot or hit
            buf.copy_(src.data, non_blocking=True)
            _record_offload_copy_bytes(next_mod, int(src.numel() * src.element_size()), pool.device)
            nxt_bufs[pname] = buf
        if used_slot and pool.slots[nxt_slot].is_cuda:
            pool.slots[nxt_slot].record_stream(copy_stream)
        ready_event.record(copy_stream)
    pool.prefetched = {
        "module": next_mod,
        "slot_idx": nxt_slot,
        "buffers": nxt_bufs,
        "used_slot": used_slot,
    }


def _swiglu_wave_prefill(
    module: Any,
    dev_hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    dev_weights: torch.Tensor,
    active_ids: list[int],
    wave_width: int,
    *,
    count: int,
    device: torch.device,
    pool: _DeviceStagingPool | None,
    hot_pool: _ModuleHotExperts | None,
    hot_slot_map: dict[int, int] | None,
    anchor_slot: _LayerAnchorSlot | None,
    use_cuda_stream: bool,
    compute_stream: Any,
) -> torch.Tensor:
    """ESPA/LUMI ``wave`` prefill (arXiv:2612.29160 App. A.4, App. C.5, Table 6, issue #1415).

    Transfers ONLY experts actively routed in the current chunk (never unrouted experts), partitioned in strict
    ascending expert-ID order into GPU-pool-width waves:
      - Resident GPU anchor-slot and hot-pool experts are computed directly from their GPU buffers (0 PCIe H2D bytes).
      - Cold active experts in each wave stream asynchronously on ``copy_stream`` into ping-pong staging slots with
        initial-tile lead-load, next-wave lookahead, and CUDA event handoff (``ready_events`` / ``done_events``).
      - Strict ascending expert-ID accumulation guarantees exact BF16/FP32 bit-for-bit equivalence with eager inference.
    """
    t0 = time.perf_counter()
    gu_src = module._parameters["gate_up_proj"]
    dn_src = module._parameters["down_proj"]
    act_fn = module.act_fn
    per_expert_bytes = int(
        gu_src[0].numel() * gu_src.element_size() + dn_src[0].numel() * dn_src.element_size()
    )
    full_layer_bytes = int(count * per_expert_bytes)
    h_map = hot_slot_map or {}
    anchor_eid = anchor_slot.anchor_expert_id if (anchor_slot is not None and anchor_slot.buffers) else None

    eff_wave_width = max(1, int(wave_width))
    waves = [active_ids[i : i + eff_wave_width] for i in range(0, len(active_ids), eff_wave_width)]
    final_hidden_states = torch.zeros_like(dev_hidden)
    with torch.no_grad():
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=count + 1).permute(2, 1, 0)

    can_use_slot = pool is not None and pool.slot_bytes > 0
    anchor_hits = 0
    hot_hits = 0
    cold_transfers = 0

    def _classify_wave(wave_ids: list[int]) -> tuple[list[int], dict[int, int]]:
        cold_ids: list[int] = []
        cold_pos: dict[int, int] = {}
        for eid in wave_ids:
            if eid in h_map and hot_pool is not None:
                continue
            if anchor_eid is not None and eid == anchor_eid:
                continue
            cold_pos[eid] = len(cold_ids)
            cold_ids.append(eid)
        return cold_ids, cold_pos

    def _enqueue_wave_cold(
        cold_ids: list[int], slot_idx: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
        if not cold_ids:
            return None, None, False
        n_c = len(cold_ids)
        gu_shape = (n_c, *gu_src.shape[1:])
        dn_shape = (n_c, *dn_src.shape[1:])

        def _do_copy() -> tuple[torch.Tensor, torch.Tensor, bool]:
            offset = 0
            gu_buf, offset, hit1 = _alloc_param_buffer(
                pool, slot_idx, offset, gu_shape, gu_src.dtype, gu_src.element_size(), device,
                can_use_slot=can_use_slot, use_cuda_stream=use_cuda_stream, compute_stream=compute_stream,
            )
            dst = 0
            for lo, hi in _contiguous_runs(cold_ids):
                w = hi - lo
                gu_buf[dst : dst + w].copy_(gu_src.data[lo:hi], non_blocking=True)
                dst += w
            dn_buf, offset, hit2 = _alloc_param_buffer(
                pool, slot_idx, offset, dn_shape, dn_src.dtype, dn_src.element_size(), device,
                can_use_slot=can_use_slot, use_cuda_stream=use_cuda_stream, compute_stream=compute_stream,
            )
            dst = 0
            for lo, hi in _contiguous_runs(cold_ids):
                w = hi - lo
                dn_buf[dst : dst + w].copy_(dn_src.data[lo:hi], non_blocking=True)
                dst += w
            return gu_buf, dn_buf, (hit1 or hit2)

        if use_cuda_stream and pool is not None:
            copy_stream = pool.copy_stream
            with torch.cuda.stream(copy_stream):
                if can_use_slot and pool.slot_in_use[slot_idx]:
                    copy_stream.wait_event(pool.done_events[slot_idx])
                gu_buf, dn_buf, used_slot = _do_copy()
                if used_slot and pool.slots[slot_idx].is_cuda:
                    pool.slots[slot_idx].record_stream(copy_stream)
                else:
                    if gu_buf.is_cuda:
                        gu_buf.record_stream(copy_stream)
                    if dn_buf.is_cuda:
                        dn_buf.record_stream(copy_stream)
                pool.ready_events[slot_idx].record(copy_stream)
            return gu_buf, dn_buf, used_slot
        return _do_copy()

    # Initial-tile lead-load: enqueue Wave 0 cold experts immediately.
    cur_cold_ids, cur_cold_pos = _classify_wave(waves[0])
    cur_slot = pool.acquire_slot() if (pool is not None and cur_cold_ids) else 0
    cur_gu, cur_dn, cur_used = _enqueue_wave_cold(cur_cold_ids, cur_slot)

    for wi, wave_ids in enumerate(waves):
        nxt_cold_ids: list[int] = []
        nxt_cold_pos: dict[int, int] = {}
        nxt_slot = 0
        nxt_gu = nxt_dn = None
        nxt_used = False
        if wi + 1 < len(waves):
            nxt_cold_ids, nxt_cold_pos = _classify_wave(waves[wi + 1])
            if nxt_cold_ids:
                nxt_slot = pool.acquire_slot() if pool is not None else 0
                nxt_gu, nxt_dn, nxt_used = _enqueue_wave_cold(nxt_cold_ids, nxt_slot)

        try:
            waited_cold = False
            for eid in wave_ids:
                top_k_pos, token_idx = torch.where(expert_mask[eid])
                if token_idx.numel() == 0:
                    continue
                if eid in h_map and hot_pool is not None:
                    hslot = h_map[eid]
                    w_gu = hot_pool.resident["gate_up_proj"][hslot]
                    w_dn = hot_pool.resident["down_proj"][hslot]
                    hot_hits += 1
                elif anchor_eid is not None and eid == anchor_eid and anchor_slot is not None:
                    w_gu = anchor_slot.buffers["gate_up_proj"][0]
                    w_dn = anchor_slot.buffers["down_proj"][0]
                    anchor_hits += 1
                else:
                    if not waited_cold and cur_cold_ids and use_cuda_stream and pool is not None:
                        compute_stream.wait_event(pool.ready_events[cur_slot])
                        if cur_used and pool.slots[cur_slot].is_cuda:
                            pool.slots[cur_slot].record_stream(compute_stream)
                        waited_cold = True
                    local_c = cur_cold_pos[eid]
                    w_gu = cur_gu[local_c]
                    w_dn = cur_dn[local_c]
                    cold_transfers += 1
                current_state = dev_hidden[token_idx]
                gate, up = torch.nn.functional.linear(current_state, w_gu).chunk(2, dim=-1)
                act = act_fn(gate) * up
                out_e = torch.nn.functional.linear(act, w_dn)
                out_e = out_e * dev_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))
            # If cold experts were enqueued on `cur_slot` (even if skipped above), ensure wait before done_event.
            if not waited_cold and cur_cold_ids and use_cuda_stream and pool is not None:
                compute_stream.wait_event(pool.ready_events[cur_slot])
        finally:
            if cur_used and use_cuda_stream and pool is not None:
                pool.done_events[cur_slot].record(compute_stream)
                pool.slot_in_use[cur_slot] = True

        if wi + 1 < len(waves):
            cur_cold_ids, cur_cold_pos = nxt_cold_ids, nxt_cold_pos
            cur_slot, cur_gu, cur_dn, cur_used = nxt_slot, nxt_gu, nxt_dn, nxt_used

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_offload_copy_bytes(module, int(cold_transfers * per_expert_bytes), device)
    if pool is not None:
        ws = pool.wave_stats
        ws["wave_prefill_forwards"] = int(ws["wave_prefill_forwards"]) + 1
        ws["wave_prefill_waves_total"] = int(ws["wave_prefill_waves_total"]) + len(waves)
        ws["wave_prefill_active_experts"] = int(ws["wave_prefill_active_experts"]) + len(active_ids)
        ws["wave_prefill_skipped_experts"] = int(ws["wave_prefill_skipped_experts"]) + max(0, count - len(active_ids))
        ws["wave_prefill_anchor_hits"] = int(ws["wave_prefill_anchor_hits"]) + anchor_hits
        ws["wave_prefill_hot_hits"] = int(ws["wave_prefill_hot_hits"]) + hot_hits
        ws["wave_prefill_cold_transfers"] = int(ws["wave_prefill_cold_transfers"]) + cold_transfers
        ws["wave_prefill_bytes_transferred"] = int(ws["wave_prefill_bytes_transferred"]) + int(
            cold_transfers * per_expert_bytes
        )
        ws["wave_prefill_full_layer_bytes"] = int(ws["wave_prefill_full_layer_bytes"]) + full_layer_bytes
        ws["wave_prefill_ttft_ms_total"] = float(ws["wave_prefill_ttft_ms_total"]) + elapsed_ms
    return final_hidden_states


def enable_wave_prefill(
    model: Any,
    *,
    wave_width: int | None = None,
    eviction_policy: str | None = None,
    speculative_prefetch: bool | None = None,
) -> dict[str, Any]:
    """Enable ESPA/LUMI ``wave`` prefill across all pinned MoE expert modules on ``model`` (issue #1415).

    Enforces arXiv:2612.29160 Table 6 policy guards (rejects LFU and oversubscribed speculative prefetch).
    """
    if wave_width is not None and (isinstance(wave_width, bool) or int(wave_width) < 1):
        raise ValueError(f"wave_width must be a positive int or None, got {wave_width!r} (issue #1415)")
    pinned = _iter_pinned_modules(model)
    policy = validate_offload_policy(
        oversubscribed=is_oversubscribed_offload(model),
        eviction_policy=eviction_policy,
        speculative_prefetch=speculative_prefetch,
    )
    for _, mod in pinned:
        mod._ablator_wave_enabled = True
        mod._ablator_wave_width = (None if wave_width is None else int(wave_width))
    return {
        "enabled": True,
        "modules": len(pinned),
        "wave_width": (None if wave_width is None else int(wave_width)),
        "policy": policy,
    }


def disable_wave_prefill(model: Any) -> dict[str, Any]:
    """Disable ``wave`` prefill on all pinned MoE expert modules on ``model`` (issue #1415)."""
    pinned = _iter_pinned_modules(model)
    for _, mod in pinned:
        mod._ablator_wave_enabled = False
        mod._ablator_wave_width = None
    return {"enabled": False, "modules": len(pinned)}


def get_wave_prefill_stats(model: Any) -> dict[str, Any]:
    """Return aggregate ESPA/LUMI ``wave`` prefill telemetry (bytes transferred vs full layer, transfer reduction
    ratio, skipped unrouted experts, anchor/hot hits, and TTFT ms, issue #1415)."""
    totals: dict[str, float | int] = {
        "wave_prefill_forwards": 0,
        "wave_prefill_waves_total": 0,
        "wave_prefill_active_experts": 0,
        "wave_prefill_skipped_experts": 0,
        "wave_prefill_anchor_hits": 0,
        "wave_prefill_hot_hits": 0,
        "wave_prefill_cold_transfers": 0,
        "wave_prefill_bytes_transferred": 0,
        "wave_prefill_full_layer_bytes": 0,
        "wave_prefill_ttft_ms_total": 0.0,
    }
    pools = getattr(model, "_ablator_staging_pools", None) or {}
    for pool in pools.values():
        ws = getattr(pool, "wave_stats", None) or {}
        for k in totals:
            if k.endswith("_ms_total"):
                totals[k] = float(totals[k]) + float(ws.get(k, 0.0))
            else:
                totals[k] = int(totals[k]) + int(ws.get(k, 0))
    transferred = int(totals["wave_prefill_bytes_transferred"])
    full_bytes = int(totals["wave_prefill_full_layer_bytes"])
    zero_h2d = bool(transferred == 0 and full_bytes > 0)
    reduction_ratio: float | None = (
        round(full_bytes / transferred, 4) if transferred > 0 else (None if zero_h2d else 1.0)
    )
    return {
        **totals,
        "wave_prefill_ttft_ms_total": round(float(totals["wave_prefill_ttft_ms_total"]), 4),
        "transfer_reduction_ratio": reduction_ratio,
        "zero_h2d_transfers": zero_h2d,
        "timing_note": "host_wall_ms_unsynchronized_on_cuda",
    }


class TwoSplitLayerGraphRunner:
    """ESPA/LUMI per-layer 2-split CUDA Graph runner with fixed-address static buffers (arXiv:2612.29160 App. C.6,
    issue #1415).

    Splits a pinned single-token decode (``batch_tokens=1``) SwiGLU MoE layer at the PCIe H2D transfer boundary into
    two graphable segments:
      - Segment A (``attn_routing_graph``): optional attention + routing callable writing ``static_routed_hidden``,
        ``static_top_k_ids``, and ``static_top_k_weights``.
      - Transfer boundary (outside graph): sorts per-token routed expert IDs ascending, loads only missing experts
        (D2D from ``hot_pool`` if resident, else H2D from 4 KiB-aligned pinned host memory) into fixed-address GPU
        transfer slots according to ``eviction_policy`` (``anchor_lru`` pins Slot 0 permanently and shares
        ``_LayerAnchorSlot`` buffers when present), and updates ``static_slot_table``, ``static_sorted_slot_ids``,
        ``static_sorted_weights`` (preserving router ``weights_dtype``), and ``static_sorted_valid`` in-place.
      - Segment B (``expert_graph``): static-shape BF16/FP32 lossless SwiGLU computation reading fixed-address 2D GPU
        slot views with ZERO weight copies, zero dynamic allocations, and zero host-device syncs, accumulating in
        strict ascending expert-ID order with ``torch.where`` out-of-range guards for exact bitwise equivalence with
        the module's own eager forward. Note: Segment B evaluates all ``num_gpu_slots`` fixed slots unconditionally
        to keep weight reads zero-copy and graph-capturable, so ``num_gpu_slots`` defaults to the compact working set
        ``min(num_experts, 1 + top_k)`` and should be kept small (compute scales linearly with ``num_gpu_slots``).
    """

    def __init__(
        self,
        module: Any,
        *,
        batch_tokens: int = 1,
        top_k: int = 2,
        num_gpu_slots: int | None = None,
        anchor_expert_id: int | None = None,
        dtype: torch.dtype | None = None,
        weights_dtype: torch.dtype | None = None,
        eviction_policy: str | None = None,
        attn_routing_fn: Any = None,
    ) -> None:
        if not hasattr(module, "_ablator_pinned"):
            raise ValueError("TwoSplitLayerGraphRunner requires a pinned offloaded expert module (issue #1415)")
        if isinstance(batch_tokens, bool) or int(batch_tokens) != 1:
            raise ValueError(
                f"TwoSplitLayerGraphRunner supports single-token decode (batch_tokens=1) for bitwise equivalence "
                f"with eager batched GEMMs; got batch_tokens={batch_tokens!r}. Use wave prefill for multi-token "
                "chunks (issue #1415)."
            )
        if isinstance(top_k, bool) or int(top_k) < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")

        state = module._ablator_pinned
        incompat = _swiglu_compatibility_reason(module, state)
        if incompat is not None:
            raise ValueError(f"TwoSplitLayerGraphRunner incompatible module: {incompat} (issue #1415)")
        policy_rec = validate_offload_policy(
            oversubscribed=_module_is_oversubscribed(module),
            eviction_policy=eviction_policy,
        )
        gu_src = module._parameters["gate_up_proj"]
        dn_src = module._parameters["down_proj"]

        self._module_ref = weakref.ref(module)
        self.device: torch.device = state["device"]
        self.num_experts = int(gu_src.shape[0])
        self.hidden_size = int(gu_src.shape[2])
        self.batch_tokens = 1
        self.top_k = int(top_k)
        self.dtype = gu_src.dtype if dtype is None else dtype
        self.weights_dtype = self.dtype if weights_dtype is None else weights_dtype
        self.eviction_policy = str(policy_rec["eviction_policy"])
        self._anchor_pinned = self.eviction_policy != "lru"
        self.act_fn = module.act_fn
        self.attn_routing_fn = attn_routing_fn

        # Compact active slot count: 1 anchor slot + top_k dynamic slots by default (zero weight copy inside graph).
        min_slots = min(self.num_experts, max(1, (1 if self._anchor_pinned else 0) + self.top_k))
        eff_slots = min_slots if num_gpu_slots is None else max(min_slots, min(int(num_gpu_slots), self.num_experts))
        self.num_gpu_slots = int(eff_slots)

        existing_anchor: _LayerAnchorSlot | None = getattr(module, "_ablator_anchor", None)
        if anchor_expert_id is not None:
            self.anchor_expert_id = int(anchor_expert_id)
        elif existing_anchor is not None and existing_anchor.buffers:
            self.anchor_expert_id = int(existing_anchor.anchor_expert_id)
        else:
            freq = getattr(module, "_ablator_freq_counts", None)
            if freq is not None and int(freq.sum().item()) > 0:
                counts = [int(v) for v in freq.detach().to("cpu").tolist()]
                self.anchor_expert_id = max(range(self.num_experts), key=lambda idx: (counts[idx], -idx))
            else:
                self.anchor_expert_id = 0
        if not (0 <= self.anchor_expert_id < self.num_experts):
            raise ValueError(f"anchor_expert_id {self.anchor_expert_id} out of range [0, {self.num_experts})")

        # Pre-allocate fixed-address static device buffers.
        self.static_input_hidden = torch.zeros((1, self.hidden_size), dtype=self.dtype, device=self.device)
        self.static_routed_hidden = torch.zeros((1, self.hidden_size), dtype=self.dtype, device=self.device)
        self.static_top_k_ids = torch.zeros((1, self.top_k), dtype=torch.long, device=self.device)
        self.static_top_k_weights = torch.zeros((1, self.top_k), dtype=self.weights_dtype, device=self.device)
        self.static_sorted_slot_ids = torch.zeros((1, self.top_k), dtype=torch.long, device=self.device)
        self.static_sorted_weights = torch.zeros((1, self.top_k), dtype=self.weights_dtype, device=self.device)
        self.static_sorted_valid = torch.zeros((1, self.top_k), dtype=torch.bool, device=self.device)
        self.static_slot_table = torch.full((self.num_experts,), -1, dtype=torch.long, device=self.device)
        self.static_slot_raw_outputs = torch.zeros((self.num_gpu_slots, self.hidden_size), dtype=self.dtype, device=self.device)
        self.static_zero_hidden = torch.zeros((1, self.hidden_size), dtype=self.dtype, device=self.device)
        self.static_output = torch.zeros((1, self.hidden_size), dtype=self.dtype, device=self.device)

        # Share Slot 0 directly with `_LayerAnchorSlot` when present & matching to avoid duplicating anchor VRAM!
        self._shares_anchor_slot = bool(
            self._anchor_pinned
            and existing_anchor is not None
            and existing_anchor.buffers
            and existing_anchor.anchor_expert_id == self.anchor_expert_id
            and "gate_up_proj" in existing_anchor.buffers
            and "down_proj" in existing_anchor.buffers
        )
        self.static_slot_gate_up: list[torch.Tensor] = []
        self.static_slot_down: list[torch.Tensor] = []
        for s_idx in range(self.num_gpu_slots):
            if s_idx == 0 and self._shares_anchor_slot and existing_anchor is not None:
                self.static_slot_gate_up.append(existing_anchor.buffers["gate_up_proj"][0])
                self.static_slot_down.append(existing_anchor.buffers["down_proj"][0])
            else:
                self.static_slot_gate_up.append(
                    torch.zeros(gu_src.shape[1:], dtype=gu_src.dtype, device=self.device)
                )
                self.static_slot_down.append(
                    torch.zeros(dn_src.shape[1:], dtype=dn_src.dtype, device=self.device)
                )

        self.fixed_slot_ptrs = {
            "gate_up_proj": [int(t.data_ptr()) for t in self.static_slot_gate_up],
            "down_proj": [int(t.data_ptr()) for t in self.static_slot_down],
            "slot_table": int(self.static_slot_table.data_ptr()),
        }
        self._slot_resident_eid: list[int] = [-1] * self.num_gpu_slots
        self._lru_order: list[int] = (
            list(range(1, self.num_gpu_slots)) if self._anchor_pinned else list(range(self.num_gpu_slots))
        )
        self.attn_routing_graph: Any = None
        self.expert_graph: Any = None
        self.captured: bool = False
        self.uses_cuda_graph: bool = False
        self.active: bool = False
        self.dirty_sync_count: int = 0
        self.transfer_cold_loads: int = 0
        self.transfer_hot_d2d_loads: int = 0
        self.transfer_anchor_hits: int = 0
        self.transfer_slot_hits: int = 0
        self.verification: dict[str, Any] | None = None

        self._load_anchor_slot_in_place()

    @property
    def module(self) -> Any:
        mod = self._module_ref()
        if mod is None:
            raise RuntimeError("TwoSplitLayerGraphRunner's target module has been garbage-collected")
        return mod

    @property
    def total_bytes(self) -> int:
        """Bytes owned exclusively by this runner (excludes Slot 0 when shared with ``_LayerAnchorSlot``)."""
        owned: list[torch.Tensor] = [
            t
            for t in (
                self.static_input_hidden,
                self.static_routed_hidden,
                self.static_top_k_ids,
                self.static_top_k_weights,
                self.static_sorted_slot_ids,
                self.static_sorted_weights,
                self.static_sorted_valid,
                self.static_slot_table,
                self.static_slot_raw_outputs,
                self.static_zero_hidden,
                self.static_output,
            )
            if t is not None
        ]
        start_idx = 1 if self._shares_anchor_slot else 0
        owned.extend(self.static_slot_gate_up[start_idx:])
        owned.extend(self.static_slot_down[start_idx:])
        return sum(int(t.numel() * t.element_size()) for t in owned)

    def _load_anchor_slot_in_place(self, *, skip_copy: bool = False) -> None:
        mod = self.module
        gu_src = mod._parameters["gate_up_proj"]
        dn_src = mod._parameters["down_proj"]
        with torch.no_grad():
            self.static_slot_table.fill_(-1)
            self._slot_resident_eid = [-1] * self.num_gpu_slots
            if self._anchor_pinned and self.num_gpu_slots > 0:
                eid = self.anchor_expert_id
                if not skip_copy:
                    self.static_slot_gate_up[0].copy_(gu_src.data[eid], non_blocking=False)
                    self.static_slot_down[0].copy_(dn_src.data[eid], non_blocking=False)
                self.static_slot_table[eid] = 0
                self._slot_resident_eid[0] = eid
                self._lru_order = list(range(1, self.num_gpu_slots))
            else:
                self._lru_order = list(range(self.num_gpu_slots))

    def sync_after_weight_edit(self, *, anchor_already_synced: bool = False) -> None:
        """Invalidate all dynamic cold slots and refresh fixed anchor Slot 0 in-place from authoritative pinned host
        memory, preserving every static GPU pointer so captured CUDA Graphs stay valid without stale weights."""
        mod = self.module
        pool = getattr(mod, "_ablator_staging", None)
        copy_stream = pool.copy_stream if (pool is not None and self.device.type == "cuda") else None
        if copy_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(copy_stream)
        self._load_anchor_slot_in_place(skip_copy=bool(anchor_already_synced))
        if copy_stream is not None:
            copy_stream.wait_stream(torch.cuda.current_stream(self.device))
        self.dirty_sync_count += 1

    def _prepare_transfer_boundary(self) -> int:
        """Outside-graph transfer boundary: sort per-token expert IDs ascending, stage only missing experts into
        fixed GPU transfer slots (D2D from ``hot_pool`` if resident, else H2D from pinned host), and populate static
        slot/weight/valid buffers in-place."""
        mod = self.module
        ids = self.static_top_k_ids
        wts = self.static_top_k_weights
        in_range = (ids >= 0) & (ids < self.num_experts)
        safe_sort_keys = torch.where(in_range, ids, torch.full_like(ids, self.num_experts))
        order = torch.argsort(safe_sort_keys, dim=-1, stable=True)
        sorted_ids = ids.gather(-1, order)
        sorted_wts = wts.gather(-1, order)
        sorted_valid = (sorted_ids >= 0) & (sorted_ids < self.num_experts)
        safe_sorted_wts = torch.where(sorted_valid, sorted_wts, torch.zeros_like(sorted_wts))

        active_unique = torch.unique(sorted_ids[sorted_valid]).tolist()
        gu_src = mod._parameters["gate_up_proj"]
        dn_src = mod._parameters["down_proj"]
        hot_pool: _ModuleHotExperts | None = getattr(mod, "_ablator_hot", None)
        hot_map = hot_pool.hot_slot_map if (hot_pool is not None and hot_pool.n_hot > 0) else {}
        pool = getattr(mod, "_ablator_staging", None)
        use_cuda_stream = self.device.type == "cuda" and pool is not None and pool.copy_stream is not None

        protected = set(int(e) for e in active_unique)
        slot_copies: list[tuple[int, int, int | None]] = []  # (slot_idx, eid, hot_slot_or_none)
        slot_start = 1 if self._anchor_pinned else 0

        for eid in active_unique:
            eid_i = int(eid)
            if self._anchor_pinned and eid_i == self.anchor_expert_id:
                self.transfer_anchor_hits += 1
                continue
            existing_slot = None
            for s_idx in range(slot_start, self.num_gpu_slots):
                if self._slot_resident_eid[s_idx] == eid_i:
                    existing_slot = s_idx
                    break
            if existing_slot is not None:
                self.transfer_slot_hits += 1
                if existing_slot in self._lru_order:
                    self._lru_order.remove(existing_slot)
                    self._lru_order.append(existing_slot)
                continue
            # Pick eviction victim according to eviction_policy without evicting experts active in this step.
            if self.eviction_policy == "static_hot" and hot_map:
                victim_slot = next(
                    (
                        s
                        for s in self._lru_order
                        if self._slot_resident_eid[s] not in protected and self._slot_resident_eid[s] not in hot_map
                    ),
                    next(
                        (s for s in self._lru_order if self._slot_resident_eid[s] not in protected),
                        self._lru_order[0],
                    ),
                )
            else:
                victim_slot = next(
                    (s for s in self._lru_order if self._slot_resident_eid[s] not in protected),
                    self._lru_order[0],
                )
            prev_eid = self._slot_resident_eid[victim_slot]
            if 0 <= prev_eid < self.num_experts:
                self.static_slot_table[prev_eid] = -1
            self._slot_resident_eid[victim_slot] = eid_i
            self.static_slot_table[eid_i] = victim_slot
            self._lru_order.remove(victim_slot)
            self._lru_order.append(victim_slot)
            slot_copies.append((victim_slot, eid_i, hot_map.get(eid_i)))

        if slot_copies:
            cold_n = sum(1 for _, _, hslot in slot_copies if hslot is None)
            hot_n = len(slot_copies) - cold_n
            self.transfer_cold_loads += cold_n
            self.transfer_hot_d2d_loads += hot_n
            if cold_n > 0:
                per_e_bytes = int(
                    gu_src[0].numel() * gu_src.element_size() + dn_src[0].numel() * dn_src.element_size()
                )
                _record_offload_copy_bytes(mod, cold_n * per_e_bytes, self.device)

            def _do_slot_copies(non_blocking: bool) -> None:
                for slot_idx, eid_i, hslot in slot_copies:
                    if hslot is not None and hot_pool is not None:
                        self.static_slot_gate_up[slot_idx].copy_(
                            hot_pool.resident["gate_up_proj"][hslot], non_blocking=non_blocking
                        )
                        self.static_slot_down[slot_idx].copy_(
                            hot_pool.resident["down_proj"][hslot], non_blocking=non_blocking
                        )
                    else:
                        self.static_slot_gate_up[slot_idx].copy_(gu_src.data[eid_i], non_blocking=non_blocking)
                        self.static_slot_down[slot_idx].copy_(dn_src.data[eid_i], non_blocking=non_blocking)

            if use_cuda_stream:
                copy_stream = pool.copy_stream
                compute_stream = torch.cuda.current_stream(self.device)
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_stream(compute_stream)
                    _do_slot_copies(non_blocking=True)
                compute_stream.wait_stream(copy_stream)
            else:
                _do_slot_copies(non_blocking=False)

        safe_lookup_ids = torch.where(sorted_valid, sorted_ids, torch.zeros_like(sorted_ids))
        slot_ids = torch.where(
            sorted_valid,
            self.static_slot_table[safe_lookup_ids],
            torch.zeros_like(sorted_ids),
        )
        self.static_sorted_slot_ids.copy_(slot_ids)
        self.static_sorted_weights.copy_(safe_sorted_wts.to(self.weights_dtype))
        self.static_sorted_valid.copy_(sorted_valid)
        return len(slot_copies)

    def _run_attn_routing_segment_impl(self) -> None:
        if self.attn_routing_fn is None:
            return
        routed_h, top_k_ids, top_k_weights = self.attn_routing_fn(self.static_input_hidden)
        self.static_routed_hidden.copy_(routed_h)
        self.static_top_k_ids.copy_(top_k_ids)
        self.static_top_k_weights.copy_(top_k_weights)

    def _run_expert_segment_impl(self) -> None:
        """Pure fixed-shape static-buffer SwiGLU expert segment (100% CUDA Graph capturable, zero host syncs,
        ZERO GPU weight copies via fixed 2D slot views, and NaN-safe out-of-range guards)."""
        h_t = self.static_routed_hidden
        for s in range(self.num_gpu_slots):
            w_gu = self.static_slot_gate_up[s]
            w_dn = self.static_slot_down[s]
            gate, up = torch.nn.functional.linear(h_t, w_gu).chunk(2, dim=-1)
            raw_s = torch.nn.functional.linear(self.act_fn(gate) * up, w_dn)
            self.static_slot_raw_outputs[s : s + 1].copy_(raw_s)
        acc = torch.zeros_like(self.static_output)
        for k in range(self.top_k):
            raw_k = self.static_slot_raw_outputs.index_select(0, self.static_sorted_slot_ids[0, k : k + 1])
            # Keep 2-D `(1, 1)` weight slice (NOT 0-D scalar `[0, k]`) so PyTorch CUDA type promotion matches eager
            # `out_e * weights[tok, pos, None]` when `weights_dtype` is FP32 and expert weights are BF16 (issue #1415).
            weighted_k = (raw_k * self.static_sorted_weights[:, k : k + 1]).to(self.dtype)
            contrib_k = torch.where(self.static_sorted_valid[0, k], weighted_k, self.static_zero_hidden)
            acc = acc + contrib_k
        self.static_output.copy_(acc)

    def capture(
        self,
        sample_hidden: torch.Tensor,
        sample_top_k_ids: torch.Tensor | None = None,
        sample_top_k_weights: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Capture Segment A (attention+routing, when provided) and Segment B (expert compute) as CUDA Graphs on CUDA
        devices, or bind the identical static-buffer segments on CPU."""
        t0 = time.perf_counter()
        with torch.no_grad():
            self.static_input_hidden.copy_(sample_hidden.to(device=self.device, dtype=self.dtype))
            if self.attn_routing_fn is not None:
                self._run_attn_routing_segment_impl()
            else:
                self.static_routed_hidden.copy_(self.static_input_hidden)
                if sample_top_k_ids is not None:
                    self.static_top_k_ids.copy_(sample_top_k_ids.to(device=self.device, dtype=torch.long))
                if sample_top_k_weights is not None:
                    self.static_top_k_weights.copy_(
                        sample_top_k_weights.to(device=self.device, dtype=self.weights_dtype)
                    )
            self._prepare_transfer_boundary()

            has_cuda_graph_api = (
                self.device.type == "cuda"
                and hasattr(torch.cuda, "CUDAGraph")
                and hasattr(torch.cuda, "graph")
            )
            if has_cuda_graph_api:
                capture_stream = torch.cuda.Stream(device=self.device)
                capture_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        if self.attn_routing_fn is not None:
                            self._run_attn_routing_segment_impl()
                        self._run_expert_segment_impl()
                torch.cuda.current_stream(self.device).wait_stream(capture_stream)

                if self.attn_routing_fn is not None:
                    g_a = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_a, stream=capture_stream):
                        self._run_attn_routing_segment_impl()
                    self.attn_routing_graph = g_a
                g_b = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_b, stream=capture_stream):
                    self._run_expert_segment_impl()
                self.expert_graph = g_b
                self.uses_cuda_graph = True
            else:
                self._run_expert_segment_impl()
                self.attn_routing_graph = None
                self.expert_graph = None
                self.uses_cuda_graph = False

        self.captured = True
        self.active = True
        capture_s = time.perf_counter() - t0
        segments = 2 if self.attn_routing_fn is not None else 1
        return {
            "captured": True,
            "uses_cuda_graph": bool(self.uses_cuda_graph),
            "segments": segments,
            "capture_time_s": round(capture_s, 6),
            "num_gpu_slots": int(self.num_gpu_slots),
            "anchor_expert_id": int(self.anchor_expert_id),
            "eviction_policy": self.eviction_policy,
            "shares_anchor_slot": bool(self._shares_anchor_slot),
            "weights_dtype": str(self.weights_dtype),
            "fixed_slot_ptrs": dict(self.fixed_slot_ptrs),
        }

    def forward_layer(
        self,
        hidden_states: torch.Tensor,
        top_k_ids: torch.Tensor | None = None,
        top_k_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute Segment A -> Transfer Boundary -> Segment B and return a detached output copy."""
        if not self.captured:
            raise RuntimeError("TwoSplitLayerGraphRunner.capture() must be called before forward_layer()")
        with torch.no_grad():
            if self.attn_routing_fn is not None:
                self.static_input_hidden.copy_(hidden_states.to(device=self.device, dtype=self.dtype))
                if self.attn_routing_graph is not None:
                    self.attn_routing_graph.replay()
                else:
                    self._run_attn_routing_segment_impl()
            else:
                if top_k_ids is None or top_k_weights is None:
                    raise ValueError("top_k_ids and top_k_weights are required when attn_routing_fn is None")
                self.static_routed_hidden.copy_(hidden_states.to(device=self.device, dtype=self.dtype))
                self.static_top_k_ids.copy_(top_k_ids.to(device=self.device, dtype=torch.long))
                self.static_top_k_weights.copy_(top_k_weights.to(device=self.device, dtype=self.weights_dtype))
            self._prepare_transfer_boundary()
            if self.expert_graph is not None:
                self.expert_graph.replay()
            else:
                self._run_expert_segment_impl()
            return self.static_output.clone()

    def verify_and_benchmark(
        self,
        sample_hidden: torch.Tensor,
        sample_top_k_ids: torch.Tensor | None = None,
        sample_top_k_weights: torch.Tensor | None = None,
        *,
        benchmark_iters: int = 3,
        require_bitwise_exact: bool = True,
    ) -> dict[str, Any]:
        """Auto-verify BF16/FP32 bitwise logit equivalence against the module's OWN eager forward (loading ONLY the
        sample-routed experts onto GPU, never the full oversubscribed layer) and record non-movement timing telemetry
        (issue #1415)."""
        mod = self.module
        cap_rec = self.capture(sample_hidden, sample_top_k_ids, sample_top_k_weights)
        with torch.no_grad():
            if self.attn_routing_fn is not None:
                eager_h, eager_ids, eager_wts = self.attn_routing_fn(
                    sample_hidden.to(device=self.device, dtype=self.dtype)
                )
            else:
                eager_h = sample_hidden.to(device=self.device, dtype=self.dtype)
                eager_ids = sample_top_k_ids.to(device=self.device, dtype=torch.long)
                eager_wts = sample_top_k_weights.to(device=self.device)

            # 1) Authoritative reference via the module's OWN forward (graph runner & freq tracking bypassed).
            saved_runner = getattr(mod, "_ablator_graph_runner", None)
            saved_freq = getattr(mod, "_ablator_freq_enabled", True)
            try:
                mod._ablator_graph_runner = None
                mod._ablator_freq_enabled = False
                eager_out = mod(eager_h, eager_ids, eager_wts)
            finally:
                mod._ablator_graph_runner = saved_runner
                mod._ablator_freq_enabled = saved_freq

            graph_out = self.forward_layer(sample_hidden, sample_top_k_ids, sample_top_k_weights)
            bitwise_equal = bool(torch.equal(graph_out, eager_out))
            max_abs_diff = float((graph_out.float() - eager_out.float()).abs().max().item()) if eager_out.numel() else 0.0

            # 2) Eager non-movement timing using ONLY the compact subset of sample-routed experts (O(top_k) VRAM!).
            state = mod._ablator_pinned
            valid_ids = eager_ids[(eager_ids >= 0) & (eager_ids < self.num_experts)]
            selected_t = torch.unique(valid_ids)
            n_sel = int(selected_t.numel())
            selected_list = selected_t.tolist()
            compact_params: dict[str, torch.Tensor] = {}
            for pname in state["names"]:
                src_p = mod._parameters[pname]
                if n_sel > 0:
                    buf = torch.empty((n_sel, *src_p.shape[1:]), dtype=src_p.dtype, device=self.device)
                    for dst_i, eid in enumerate(selected_list):
                        buf[dst_i].copy_(src_p.data[eid], non_blocking=False)
                else:
                    buf = torch.empty((0, *src_p.shape[1:]), dtype=src_p.dtype, device=self.device)
                compact_params[pname] = buf
            if n_sel > 0:
                remap = torch.empty(self.num_experts, dtype=eager_ids.dtype, device=self.device)
                remap[selected_t] = torch.arange(n_sel, dtype=eager_ids.dtype, device=self.device)
                in_r = (eager_ids >= 0) & (eager_ids < self.num_experts)
                compact_ids = torch.where(
                    in_r,
                    remap[eager_ids.clamp(0, self.num_experts - 1)],
                    torch.where(eager_ids == self.num_experts, torch.full_like(eager_ids, n_sel), eager_ids),
                )
            else:
                compact_ids = eager_ids

            iters = max(1, int(benchmark_iters))
            held_p: dict[str, Any] = {}
            had_ne = hasattr(mod, "num_experts")
            saved_ne = getattr(mod, "num_experts", None)
            try:
                for pname, cbuf in compact_params.items():
                    held_p[pname] = mod._parameters[pname]
                    mod._parameters[pname] = torch.nn.Parameter(cbuf, requires_grad=False)
                if had_ne and n_sel > 0:
                    mod.num_experts = n_sel
                t_e0 = time.perf_counter()
                for _ in range(iters):
                    if self.attn_routing_fn is not None:
                        h_i, _, w_i = self.attn_routing_fn(
                            sample_hidden.to(device=self.device, dtype=self.dtype)
                        )
                        mod._ablator_forward(h_i, compact_ids, w_i)
                    else:
                        mod._ablator_forward(eager_h, compact_ids, eager_wts)
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
                eager_ms = ((time.perf_counter() - t_e0) * 1000.0) / iters
            finally:
                if had_ne:
                    mod.num_experts = saved_ne
                for pname, orig_p in held_p.items():
                    mod._parameters[pname] = orig_p
                compact_params.clear()

            # 3) Measure graph non-movement time (replay segments only, excluding H2D transfer boundary).
            t_g0 = time.perf_counter()
            for _ in range(iters):
                if self.attn_routing_fn is not None:
                    if self.attn_routing_graph is not None:
                        self.attn_routing_graph.replay()
                    else:
                        self._run_attn_routing_segment_impl()
                if self.expert_graph is not None:
                    self.expert_graph.replay()
                else:
                    self._run_expert_segment_impl()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            graph_ms = ((time.perf_counter() - t_g0) * 1000.0) / iters

        fallback_reason: str | None = None
        if require_bitwise_exact and not bitwise_equal:
            self.active = False
            fallback_reason = f"bf16_logit_mismatch(max_abs_diff={max_abs_diff:.3e})"

        rec = {
            **cap_rec,
            "active": bool(self.active),
            "dtype": str(self.dtype),
            "bitwise_equal": bitwise_equal,
            "max_abs_diff": max_abs_diff,
            "eager_non_movement_ms": round(eager_ms, 6),
            "graph_non_movement_ms": round(graph_ms, 6),
            "non_movement_speedup": (round(eager_ms / graph_ms, 4) if graph_ms > 0 else 1.0),
            "fallback_reason": fallback_reason,
        }
        self.verification = rec
        return rec

    def release(self) -> int:
        released = self.total_bytes
        self.attn_routing_graph = None
        self.expert_graph = None
        self.static_slot_gate_up.clear()
        self.static_slot_down.clear()
        self.static_input_hidden = None
        self.static_routed_hidden = None
        self.static_top_k_ids = None
        self.static_top_k_weights = None
        self.static_sorted_slot_ids = None
        self.static_sorted_weights = None
        self.static_sorted_valid = None
        self.static_slot_table = None
        self.static_slot_raw_outputs = None
        self.static_zero_hidden = None
        self.static_output = None
        self.captured = False
        self.active = False
        return released


def enable_two_split_cuda_graph(
    model: Any,
    *,
    batch_tokens: int = 1,
    top_k: int | None = None,
    num_gpu_slots: int | None = None,
    anchor_expert_ids: dict[Any, int] | None = None,
    weights_dtype: torch.dtype | None = None,
    eviction_policy: str | None = None,
    require_bitwise_exact: bool = True,
    benchmark_iters: int = 3,
    attn_routing_fns: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Opt-in / auto-verified per-layer 2-split CUDA Graph capture across all compatible pinned SwiGLU MoE layers
    on ``model`` (ESPA/LUMI App. C.6, issue #1415).

    Skips incompatible or OOM layers cleanly with an explicit ``skipped_layers`` record, auto-verifies BF16/FP32
    bitwise logit equivalence against each layer's own eager forward (never loading full oversubscribed layers to
    GPU), and records non-movement latency & bit-equality provenance on ``model._ablator_two_split_graph_record``.
    """
    if isinstance(batch_tokens, bool) or int(batch_tokens) != 1:
        raise ValueError(
            f"enable_two_split_cuda_graph supports single-token decode (batch_tokens=1); got {batch_tokens!r}. "
            "Use enable_wave_prefill for multi-token prefill (issue #1415)."
        )
    policy_rec = validate_offload_policy(
        oversubscribed=is_oversubscribed_offload(model),
        eviction_policy=eviction_policy,
    )
    pinned = _iter_pinned_modules(model)
    cfg = getattr(model, "config", None)
    cfg = getattr(cfg, "text_config", None) or cfg
    eff_top_k = int(top_k) if top_k is not None else int(getattr(cfg, "num_experts_per_tok", 2) or 2)

    per_layer: dict[str, dict[str, Any]] = {}
    skipped_layers: dict[str, str] = {}
    captured_layers = 0
    captured_segments = 0
    total_eager_ms = 0.0
    total_graph_ms = 0.0
    total_capture_s = 0.0
    max_abs_diff = 0.0
    all_bitwise = True

    for name, mod in pinned:
        state = mod._ablator_pinned
        incompat = _swiglu_compatibility_reason(mod, state)
        if incompat is not None:
            skipped_layers[name] = incompat
            continue
        gu = mod._parameters["gate_up_proj"]
        num_exp = int(gu.shape[0])
        hidden_sz = int(gu.shape[2])
        layer_top_k = min(eff_top_k, num_exp)
        eff_w_dtype = gu.dtype if weights_dtype is None else weights_dtype
        anchor_id = None
        if anchor_expert_ids is not None and (mod in anchor_expert_ids or name in anchor_expert_ids):
            anchor_id = int(anchor_expert_ids.get(mod, anchor_expert_ids.get(name)))
        ar_fn = (attn_routing_fns.get(mod, attn_routing_fns.get(name)) if attn_routing_fns else None)
        runner: TwoSplitLayerGraphRunner | None = None
        try:
            runner = TwoSplitLayerGraphRunner(
                mod,
                batch_tokens=1,
                top_k=layer_top_k,
                num_gpu_slots=num_gpu_slots,
                anchor_expert_id=anchor_id,
                dtype=gu.dtype,
                weights_dtype=eff_w_dtype,
                eviction_policy=policy_rec["eviction_policy"],
                attn_routing_fn=ar_fn,
            )
            gen = torch.Generator().manual_seed(1415)
            sample_h = torch.randn((1, hidden_sz), generator=gen, dtype=torch.float32).to(
                device=state["device"], dtype=gu.dtype
            )
            sample_ids = (torch.arange(layer_top_k, dtype=torch.long).reshape(1, layer_top_k) % num_exp).to(
                state["device"]
            )
            # Non-uniform routing weights so weight-dtype precision mismatches are exposed during verification!
            raw_w = torch.linspace(0.37, 0.83, steps=layer_top_k, dtype=torch.float32)
            sample_wts = (raw_w / raw_w.sum()).reshape(1, layer_top_k).to(device=state["device"], dtype=eff_w_dtype)
            vrec = runner.verify_and_benchmark(
                sample_h,
                sample_ids,
                sample_wts,
                benchmark_iters=benchmark_iters,
                require_bitwise_exact=require_bitwise_exact,
            )
        except (torch.OutOfMemoryError, RuntimeError, ValueError) as exc:
            if runner is not None:
                runner.release()
            mod._ablator_graph_runner = None
            skipped_layers[name] = f"capture_error({type(exc).__name__}: {exc})"
            continue

        per_layer[name] = vrec
        all_bitwise = all_bitwise and bool(vrec["bitwise_equal"])
        max_abs_diff = max(max_abs_diff, float(vrec["max_abs_diff"]))
        total_eager_ms += float(vrec["eager_non_movement_ms"])
        total_graph_ms += float(vrec["graph_non_movement_ms"])
        total_capture_s += float(vrec["capture_time_s"])
        if runner.active:
            mod._ablator_graph_runner = runner
            captured_layers += 1
            captured_segments += int(vrec["segments"])
        else:
            runner.release()
            mod._ablator_graph_runner = None
            skipped_layers[name] = str(vrec.get("fallback_reason") or "verification_failed")

    record = {
        "rule": "espa_lumi_two_split_cuda_graph_v1",
        "reference": "arXiv:2612.29160",
        "enabled": captured_layers > 0,
        "batch_tokens": 1,
        "top_k": int(eff_top_k),
        "weights_dtype": str(weights_dtype) if weights_dtype is not None else "model_dtype",
        "eviction_policy": policy_rec["eviction_policy"],
        "captured_layers": int(captured_layers),
        "captured_segments": int(captured_segments),
        "all_bitwise_equal": bool(all_bitwise),
        "max_abs_diff": max_abs_diff,
        "eager_non_movement_ms": round(total_eager_ms, 6),
        "graph_non_movement_ms": round(total_graph_ms, 6),
        "non_movement_speedup": (round(total_eager_ms / total_graph_ms, 4) if total_graph_ms > 0 else 1.0),
        "capture_time_s": round(total_capture_s, 6),
        "wave_prefill_stats": get_wave_prefill_stats(model),
        "per_layer": per_layer,
        "skipped_layers": skipped_layers,
    }
    model._ablator_two_split_graph_record = record
    return record


def disable_two_split_cuda_graph(model: Any, *, clear_record: bool = True) -> dict[str, int]:
    """Detach and release all per-layer 2-split CUDA Graph runners on ``model`` (issue #1415)."""
    released = 0
    released_bytes = 0
    for _, mod in _iter_pinned_modules(model):
        runner = getattr(mod, "_ablator_graph_runner", None)
        if runner is not None:
            if hasattr(runner, "release"):
                val = runner.release()
                if isinstance(val, int):
                    released_bytes += val
            mod._ablator_graph_runner = None
            released += 1
    if clear_record and hasattr(model, "_ablator_two_split_graph_record"):
        delattr(model, "_ablator_two_split_graph_record")
    return {"released_layers": released, "released_bytes": int(released_bytes)}


def get_two_split_cuda_graph_record(model: Any) -> dict[str, Any] | None:
    """Return the recorded 2-split CUDA Graph verification & non-movement/TTFT telemetry on ``model`` (issue #1415)."""
    rec = getattr(model, "_ablator_two_split_graph_record", None)
    if rec is None:
        return None
    out = dict(rec)
    out["wave_prefill_stats"] = get_wave_prefill_stats(model)
    return out


def _swiglu_chunked_ping_pong(
    module: Any,
    dev_hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    dev_weights: torch.Tensor,
    active_ids: list[int],
    chunk_size: int,
    *,
    count: int,
    device: torch.device,
    pool: _DeviceStagingPool | None,
    hot_pool: _ModuleHotExperts | None,
    hot_slot_map: dict[int, int] | None,
    anchor_slot: _LayerAnchorSlot | None = None,
    use_cuda_stream: bool,
    compute_stream: Any,
) -> torch.Tensor:
    """Execute SwiGLU experts in strictly ascending expert-ID chunks using 2-slot ping-pong staging so chunk c+1's
    H2D DMA overlaps with chunk c's GEMMs while keeping every chunk inside the staging slot (issue #1193)."""
    gu_src = module._parameters["gate_up_proj"]
    dn_src = module._parameters["down_proj"]
    act_fn = module.act_fn

    chunks = [active_ids[i:i + chunk_size] for i in range(0, len(active_ids), chunk_size)]
    final_hidden_states = torch.zeros_like(dev_hidden)
    with torch.no_grad():
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=count + 1).permute(2, 1, 0)

    can_use_slot = pool is not None and pool.slot_bytes > 0

    def _enqueue_chunk(chunk_ids: list[int], slot_idx: int) -> tuple[torch.Tensor, torch.Tensor, bool]:
        n_c = len(chunk_ids)
        gu_shape = (n_c, *gu_src.shape[1:])
        dn_shape = (n_c, *dn_src.shape[1:])

        def _do_copy() -> tuple[torch.Tensor, torch.Tensor, bool]:
            offset = 0
            gu_buf, offset, hit1 = _alloc_param_buffer(
                pool, slot_idx, offset, gu_shape, gu_src.dtype, gu_src.element_size(), device,
                can_use_slot=can_use_slot, use_cuda_stream=use_cuda_stream, compute_stream=compute_stream,
            )
            gu_copied = _copy_param_subset(
                gu_buf, gu_src, hot_pool, "gate_up_proj", chunk_ids, hot_slot_map, anchor_slot=anchor_slot,
            )
            dn_buf, offset, hit2 = _alloc_param_buffer(
                pool, slot_idx, offset, dn_shape, dn_src.dtype, dn_src.element_size(), device,
                can_use_slot=can_use_slot, use_cuda_stream=use_cuda_stream, compute_stream=compute_stream,
            )
            dn_copied = _copy_param_subset(
                dn_buf, dn_src, hot_pool, "down_proj", chunk_ids, hot_slot_map, anchor_slot=anchor_slot,
            )
            _record_offload_copy_bytes(module, gu_copied + dn_copied, device)
            return gu_buf, dn_buf, (hit1 or hit2)

        if use_cuda_stream and pool is not None:
            copy_stream = pool.copy_stream
            with torch.cuda.stream(copy_stream):
                if can_use_slot and pool.slot_in_use[slot_idx]:
                    copy_stream.wait_event(pool.done_events[slot_idx])
                gu_buf, dn_buf, used_slot = _do_copy()
                if used_slot and pool.slots[slot_idx].is_cuda:
                    pool.slots[slot_idx].record_stream(copy_stream)
                else:
                    if gu_buf.is_cuda:
                        gu_buf.record_stream(copy_stream)
                    if dn_buf.is_cuda:
                        dn_buf.record_stream(copy_stream)
                pool.ready_events[slot_idx].record(copy_stream)
            return gu_buf, dn_buf, used_slot
        return _do_copy()

    cur_slot = pool.acquire_slot() if pool is not None else 0
    cur_gu, cur_dn, cur_used = _enqueue_chunk(chunks[0], cur_slot)

    for ci, chunk_ids in enumerate(chunks):
        nxt_slot = 0
        nxt_gu = nxt_dn = None
        nxt_used = False
        if ci + 1 < len(chunks):
            nxt_slot = pool.acquire_slot() if pool is not None else 0
            nxt_gu, nxt_dn, nxt_used = _enqueue_chunk(chunks[ci + 1], nxt_slot)

        try:
            if use_cuda_stream and pool is not None:
                compute_stream.wait_event(pool.ready_events[cur_slot])
                if cur_used and pool.slots[cur_slot].is_cuda:
                    pool.slots[cur_slot].record_stream(compute_stream)
            for local_i, eid in enumerate(chunk_ids):
                top_k_pos, token_idx = torch.where(expert_mask[eid])
                if token_idx.numel() == 0:
                    continue
                current_state = dev_hidden[token_idx]
                gate, up = torch.nn.functional.linear(current_state, cur_gu[local_i]).chunk(2, dim=-1)
                act = act_fn(gate) * up
                out_e = torch.nn.functional.linear(act, cur_dn[local_i])
                out_e = out_e * dev_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))
        finally:
            if cur_used and use_cuda_stream and pool is not None:
                pool.done_events[cur_slot].record(compute_stream)
                pool.slot_in_use[cur_slot] = True

        if ci + 1 < len(chunks):
            cur_slot, cur_gu, cur_dn, cur_used = nxt_slot, nxt_gu, nxt_dn, nxt_used

    if pool is not None:
        pool.stats["chunked_forwards"] += 1
    return final_hidden_states


def _swiglu_two_stage_forward(
    module: Any,
    dev_hidden: torch.Tensor,
    fwd_index: torch.Tensor,
    dev_weights: torch.Tensor,
    *,
    eff_num_experts: int,
    device: torch.device,
    pool: _DeviceStagingPool | None,
    hot_pool: _ModuleHotExperts | None,
    hot_slot_map: dict[int, int] | None,
    anchor_slot: _LayerAnchorSlot | None = None,
    picked_ids: list[int] | None,
    use_bulk: bool,
    target_shapes: dict[str, tuple[int, ...]],
    can_use_slot: bool,
    use_cuda_stream: bool,
    compute_stream: Any,
    total_assignments: int,
) -> torch.Tensor:
    """Intra-layer 2-stage overlap (issue #1193): copies `gate_up_proj` first with its own ready event so
    `compute_stream` begins `gate_up` + `act_fn` immediately while `copy_stream` transfers `down_proj` in parallel.
    Preserves exact ascending expert-ID accumulation order (bit-for-bit identical)."""
    gu_src = module._parameters["gate_up_proj"]
    dn_src = module._parameters["down_proj"]
    act_fn = module.act_fn

    slot_idx = pool.acquire_slot() if (pool is not None and (can_use_slot or use_cuda_stream)) else 0
    slot_dispatched = False
    ids = picked_ids or []

    try:
        offset = 0
        if use_cuda_stream and pool is not None:
            copy_stream = pool.copy_stream
            stage1_event = pool.get_stage_ready_event(slot_idx)
            stage2_event = pool.ready_events[slot_idx]
            with torch.cuda.stream(copy_stream):
                if can_use_slot and pool.slot_in_use[slot_idx]:
                    copy_stream.wait_event(pool.done_events[slot_idx])
                gu_buf, offset, hit1 = _alloc_param_buffer(
                    pool, slot_idx, offset, target_shapes["gate_up_proj"], gu_src.dtype, gu_src.element_size(),
                    device, can_use_slot=can_use_slot, use_cuda_stream=True, compute_stream=compute_stream,
                )
                gu_copied = _copy_param_subset(
                    gu_buf, gu_src, hot_pool, "gate_up_proj", ids, hot_slot_map,
                    anchor_slot=anchor_slot, use_bulk=use_bulk,
                )
                if stage1_event is not None:
                    stage1_event.record(copy_stream)
                dn_buf, offset, hit2 = _alloc_param_buffer(
                    pool, slot_idx, offset, target_shapes["down_proj"], dn_src.dtype, dn_src.element_size(),
                    device, can_use_slot=can_use_slot, use_cuda_stream=True, compute_stream=compute_stream,
                )
                dn_copied = _copy_param_subset(
                    dn_buf, dn_src, hot_pool, "down_proj", ids, hot_slot_map,
                    anchor_slot=anchor_slot, use_bulk=use_bulk,
                )
                _record_offload_copy_bytes(module, gu_copied + dn_copied, device)
                used_slot = hit1 or hit2
                if used_slot and pool.slots[slot_idx].is_cuda:
                    pool.slots[slot_idx].record_stream(copy_stream)
                stage2_event.record(copy_stream)
            slot_dispatched = used_slot

            # Prepare expert mask while gate_up_proj finishes DMA.
            final_hidden_states = torch.zeros_like(dev_hidden)
            with torch.no_grad():
                expert_mask = torch.nn.functional.one_hot(fwd_index, num_classes=eff_num_experts + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

            # Stage 1 compute: gate_up + act_fn overlaps with down_proj DMA on copy_stream!
            if stage1_event is not None:
                compute_stream.wait_event(stage1_event)
            if used_slot and pool.slots[slot_idx].is_cuda:
                pool.slots[slot_idx].record_stream(compute_stream)
            staged_acts: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for entry in expert_hit:
                e_idx = int(entry[0].item())
                if e_idx == eff_num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                gate, up = torch.nn.functional.linear(dev_hidden[token_idx], gu_buf[e_idx]).chunk(2, dim=-1)
                staged_acts.append((e_idx, top_k_pos, token_idx, act_fn(gate) * up))

            # Enqueue inter-layer prefetch for layer L+1 into the opposite slot while layer L runs down_proj.
            _try_enqueue_next_layer_prefetch(
                module, pool, total_assignments, use_cuda_stream=True, compute_stream=compute_stream,
            )

            # Stage 2 compute: wait for down_proj DMA and accumulate in ascending expert order.
            compute_stream.wait_event(stage2_event)
            for e_idx, top_k_pos, token_idx, act in staged_acts:
                out_e = torch.nn.functional.linear(act, dn_buf[e_idx])
                out_e = out_e * dev_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))
        else:
            gu_buf, offset, _ = _alloc_param_buffer(
                pool, slot_idx, offset, target_shapes["gate_up_proj"], gu_src.dtype, gu_src.element_size(),
                device, can_use_slot=can_use_slot, use_cuda_stream=False, compute_stream=None,
            )
            gu_copied = _copy_param_subset(
                gu_buf, gu_src, hot_pool, "gate_up_proj", ids, hot_slot_map,
                anchor_slot=anchor_slot, use_bulk=use_bulk,
            )
            dn_buf, offset, _ = _alloc_param_buffer(
                pool, slot_idx, offset, target_shapes["down_proj"], dn_src.dtype, dn_src.element_size(),
                device, can_use_slot=can_use_slot, use_cuda_stream=False, compute_stream=None,
            )
            dn_copied = _copy_param_subset(
                dn_buf, dn_src, hot_pool, "down_proj", ids, hot_slot_map,
                anchor_slot=anchor_slot, use_bulk=use_bulk,
            )
            _record_offload_copy_bytes(module, gu_copied + dn_copied, device)

            final_hidden_states = torch.zeros_like(dev_hidden)
            with torch.no_grad():
                expert_mask = torch.nn.functional.one_hot(fwd_index, num_classes=eff_num_experts + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            staged_acts = []
            for entry in expert_hit:
                e_idx = int(entry[0].item())
                if e_idx == eff_num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                gate, up = torch.nn.functional.linear(dev_hidden[token_idx], gu_buf[e_idx]).chunk(2, dim=-1)
                staged_acts.append((e_idx, top_k_pos, token_idx, act_fn(gate) * up))
            for e_idx, top_k_pos, token_idx, act in staged_acts:
                out_e = torch.nn.functional.linear(act, dn_buf[e_idx])
                out_e = out_e * dev_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))
        if pool is not None:
            pool.stats["two_stage_forwards"] += 1
        return final_hidden_states
    finally:
        if slot_dispatched and use_cuda_stream and pool is not None:
            pool.done_events[slot_idx].record(compute_stream)
            pool.slot_in_use[slot_idx] = True


def _routed_forward(self, hidden_states, top_k_index, *args, **kwargs):
    """Copy the routed experts' rows into GPU buffers for this forward and run the module's own forward on them.

    - Uses GPU-resident hot-expert slices when populated via `populate_hot_experts` (issue #1112):
      - All-hot fast path (when not under autograd on grad-requiring inputs): binds resident GPU tensors directly
        with zero H2D/D2D copies and zero staging allocation.
      - Mixed hot+cold path: copies only cold experts via H2D from CPU and hot experts via D2D from the resident
        pool into a compact buffer in exact ascending expert-ID order.
    - Uses intra-layer 2-stage separation (`gate_up_proj` + `down_proj` independent ready events), active-expert
      chunked ping-pong across the 2 staging slots, inter-layer async prefetch, and `torch.unique` sync skipping
      when full-expert routing is certain (issue #1193).
    """
    state = self._ablator_pinned
    device = state["device"]
    pool: _DeviceStagingPool | None = getattr(self, "_ablator_staging", None)
    hot_pool: _ModuleHotExperts | None = getattr(self, "_ablator_hot", None)
    anchor_slot: _LayerAnchorSlot | None = getattr(self, "_ablator_anchor", None)
    graph_runner: TwoSplitLayerGraphRunner | None = getattr(self, "_ablator_graph_runner", None)
    top_k_index = top_k_index.to(device)
    if top_k_index.is_floating_point():
        raise TypeError(f"{type(self).__name__} was handed floating-point values where the router's expert indices "
                        "go, so the routed rows cannot be read (issue #763)")
    count = self._parameters[state["names"][0]].shape[0]

    # Lightweight zero-sync per-expert routing frequency accumulation (issue #1112).
    freq_counts = getattr(self, "_ablator_freq_counts", None)
    if freq_counts is not None and getattr(self, "_ablator_freq_enabled", True) and count > 0:
        flat_idx = top_k_index.reshape(-1)
        in_range_f = (flat_idx >= 0) & (flat_idx < count)
        freq_counts.scatter_add_(0, flat_idx.clamp(0, count - 1).to(torch.int64), in_range_f.to(torch.int64))

    # When autograd is active on grad-requiring inputs, ops may save weight buffers for backward; fall back to
    # dedicated per-forward allocations so subsequent ping-pong forwards or in-place hot-pool syncs cannot
    # overwrite saved weights.
    needs_autograd_lifetime = torch.is_grad_enabled() and (
        hidden_states.requires_grad
        or any(torch.is_tensor(a) and a.requires_grad for a in args)
        or any(torch.is_tensor(v) and v.requires_grad for v in kwargs.values())
    )

    use_cuda_stream = device.type == "cuda" and pool is not None and pool.copy_stream is not None
    compute_stream = torch.cuda.current_stream(device) if use_cuda_stream else None
    total_assignments = int(top_k_index.numel())
    from .generation import is_deterministic_audit

    audit_active = is_deterministic_audit()

    # Enforce ESPA/LUMI Table 6 guards even if forbidden env vars were set after pin_offloaded_experts().
    if os.environ.get(EVICTION_POLICY_ENV) or os.environ.get(SPECULATIVE_PREFETCH_ENV):
        validate_offload_policy(oversubscribed=_module_is_oversubscribed(self))

    # Phase-4-only MoE-Suika lossless BF16 draft-conditioned residual offload path (issue #1416).
    suika_state: _ModuleMoESuikaState | None = getattr(self, "_ablator_moe_suika", None)
    if suika_state is not None:
        if self.training or needs_autograd_lifetime:
            from .moe_suika import MoESuikaPhaseBoundaryError

            raise MoESuikaPhaseBoundaryError(
                "MoE-Suika lossless BF16 offload cannot execute under training mode or autograd-tracked inputs; "
                "it is strictly restricted to frozen Phase 4 evaluation/serving (issue #1416).",
                phase="phase3",
                reason="training_or_autograd_during_moe_suika_forward",
            )
        return _moe_suika_routed_forward(
            self,
            suika_state,
            hidden_states,
            top_k_index,
            args,
            kwargs,
            state=state,
            device=device,
            count=count,
            hot_pool=hot_pool,
            anchor_slot=anchor_slot,
        )

    # Per-layer 2-split CUDA Graph fast dispatch for matching static decode shape (ESPA/LUMI, issue #1415).
    # Disabled under --deterministic-audit so decode & prefill never diverge across execution paths (#1266).
    if (
        graph_runner is not None
        and graph_runner.active
        and not audit_active
        and graph_runner.attn_routing_fn is None
        and not needs_autograd_lifetime
        and len(args) == 1
        and not kwargs
        and torch.is_tensor(args[0])
        and args[0].dtype == graph_runner.weights_dtype
        and hidden_states.dim() == 2
        and top_k_index.dim() == 2
        and hidden_states.dtype == graph_runner.dtype
        and int(hidden_states.shape[0]) == graph_runner.batch_tokens
        and int(hidden_states.shape[1]) == graph_runner.hidden_size
        and int(top_k_index.shape[0]) == graph_runner.batch_tokens
        and int(top_k_index.shape[1]) == graph_runner.top_k
    ):
        dev_weights = args[0].to(device)
        _record_execution_path(self, "two_split_cuda_graph")
        return graph_runner.forward_layer(hidden_states, top_k_index, dev_weights)

    # Check inter-layer prefetched staging slot (issue #1193). Disabled under --deterministic-audit so hot-pool
    # / prefetch state never switches execution kernels across runs or batches (issue #1266).
    prefetched = pool.prefetched if pool is not None else None
    if prefetched is not None:
        pool.prefetched = None
        if not audit_active and prefetched["module"] is self and not needs_autograd_lifetime:
            p_slot = prefetched["slot_idx"]
            p_bufs = prefetched["buffers"]
            p_used = prefetched["used_slot"]
            held_p: dict[str, Any] = {}
            try:
                if use_cuda_stream:
                    compute_stream.wait_event(pool.ready_events[p_slot])
                    if p_used and pool.slots[p_slot].is_cuda:
                        pool.slots[p_slot].record_stream(compute_stream)
                for pname in state["names"]:
                    held_p[pname] = self._parameters[pname]
                    self._parameters[pname] = torch.nn.Parameter(p_bufs[pname], requires_grad=False)
                pool.stats["prefetch_hits"] += 1
                dev_hidden = hidden_states.to(device)
                dev_args = tuple(a.to(device) if torch.is_tensor(a) else a for a in args)
                _try_enqueue_next_layer_prefetch(
                    self, pool, total_assignments, use_cuda_stream=use_cuda_stream, compute_stream=compute_stream,
                )
                _record_execution_path(self, "prefetch")
                return self._ablator_forward(dev_hidden, top_k_index, *dev_args, **kwargs)
            finally:
                if p_used and use_cuda_stream:
                    pool.done_events[p_slot].record(compute_stream)
                    pool.slot_in_use[p_slot] = True
                for pname, source in held_p.items():
                    self._parameters[pname] = source

    hot_slot_map = hot_pool.hot_slot_map if (hot_pool is not None and hot_pool.n_hot > 0) else None
    has_anchor = anchor_slot is not None and bool(anchor_slot.buffers)
    anchor_eid = anchor_slot.anchor_expert_id if has_anchor else None
    full_aligned_bytes = getattr(self, "_ablator_full_aligned_bytes", None)
    if full_aligned_bytes is None:
        full_aligned_bytes = sum(
            _align_up(self._parameters[p].numel() * self._parameters[p].element_size()) for p in state["names"]
        )
    swiglu_capable = _supports_swiglu_pipeline(self, state, hidden_states, args, kwargs, needs_autograd_lifetime)
    overlap_mode = "off" if audit_active else (_resolve_overlap_mode() if swiglu_capable else "off")
    wave_requested = (
        swiglu_capable
        and not audit_active
        and (overlap_mode == "wave" or bool(getattr(self, "_ablator_wave_enabled", False)))
    )
    chunk_override = _resolve_chunk_experts() if (swiglu_capable and not audit_active) else None
    per_expert_raw_bytes = sum(
        self._parameters[p][0].numel() * self._parameters[p].element_size() for p in state["names"]
    )
    single_expert_aligned = sum(
        _align_up(self._parameters[p][0].numel() * self._parameters[p].element_size()) for p in state["names"]
    )

    # Skip `torch.unique` + `.numel()` CPU-GPU sync when hot pool & anchor slot are inactive, wave prefill is not
    # requested (wave prefill MUST transfer only active experts), and batch*top_k >= 4*num_experts (issue #1193).
    fits_full_slot = pool is None or pool.slot_bytes == 0 or full_aligned_bytes <= pool.slot_bytes
    can_chunk_without_unique = (
        swiglu_capable
        and not wave_requested
        and overlap_mode in ("auto", "chunked")
        and not audit_active
        and pool is not None
        and pool.slot_bytes >= single_expert_aligned
        and single_expert_aligned > 0
        and not fits_full_slot
    )
    skip_unique_sync = (
        hot_slot_map is None
        and not has_anchor
        and not wave_requested
        and count > 0
        and total_assignments >= 4 * count
        and not needs_autograd_lifetime
        and (fits_full_slot or can_chunk_without_unique)
    )

    if skip_unique_sync:
        if pool is not None:
            pool.stats["unique_syncs_skipped"] += 1
        picked_t = None
        picked_ids = list(range(count)) if can_chunk_without_unique else None
        n_picked = count
        n_cold = count
        cold_dst_runs: list[tuple[int, int, int]] = []
        hot_dst_runs: list[tuple[int, int, int]] = []
    else:
        picked_t = torch.unique(top_k_index)
        picked_t = picked_t[(picked_t >= 0) & (picked_t < count)]
        n_picked = int(picked_t.numel())
        if (hot_slot_map is not None or has_anchor) and n_picked > 0:
            picked_ids = picked_t.tolist()
            if hot_slot_map is not None:
                cold_dst_runs, hot_dst_runs = _split_hot_cold_runs(picked_ids, hot_slot_map)
                n_cold = sum(
                    1
                    for _, lo, hi in cold_dst_runs
                    for eid in range(lo, hi)
                    if (anchor_eid is None or eid != anchor_eid)
                )
            else:
                cold_dst_runs = []
                hot_dst_runs = []
                n_cold = sum(1 for eid in picked_ids if (anchor_eid is None or eid != anchor_eid))
        else:
            picked_ids = None
            cold_dst_runs = []
            hot_dst_runs = []
            n_cold = n_picked

    # Zero active experts (e.g. empty token batch or all-masked routing): short-circuit directly to exact zeros
    # without falling through to a full `(num_experts, ...)` GPU allocation (issue #1506).
    if n_picked == 0:
        _record_execution_path(self, "zero_picked")
        return torch.zeros(hidden_states.shape, dtype=hidden_states.dtype, device=device)

    # ESPA/LUMI wave prefill path: transfer ONLY active experts in GPU-pool-width waves with CUDA event sync
    # (arXiv:2612.29160 App. A.4, App. C.5, issue #1415).
    if wave_requested and n_picked > 0:
        active_ids = picked_ids if picked_ids is not None else picked_t.tolist()
        slot_cap = pool.slot_bytes if pool is not None else 0
        explicit_ww = getattr(self, "_ablator_wave_width", None) or _resolve_wave_width()
        if explicit_ww is not None:
            wave_w = int(explicit_ww)
        elif slot_cap >= single_expert_aligned and per_expert_raw_bytes > 0:
            wave_w = min(n_picked, max(1, slot_cap // per_expert_raw_bytes))
            while wave_w > 1 and sum(
                _align_up(wave_w * self._parameters[p][0].numel() * self._parameters[p].element_size())
                for p in state["names"]
            ) > slot_cap:
                wave_w -= 1
        else:
            wave_w = max(1, min(n_picked, 4))
        dev_hidden = hidden_states.to(device)
        dev_weights = args[0].to(device) if torch.is_tensor(args[0]) else args[0]
        _record_execution_path(self, "swiglu_wave_prefill")
        return _swiglu_wave_prefill(
            self,
            dev_hidden,
            top_k_index,
            dev_weights,
            active_ids,
            wave_w,
            count=count,
            device=device,
            pool=pool,
            hot_pool=hot_pool,
            hot_slot_map=hot_slot_map,
            anchor_slot=anchor_slot,
            use_cuda_stream=use_cuda_stream,
            compute_stream=compute_stream,
        )

    # All-anchor direct fast path: single routed expert matches fixed-address layer anchor slot -> zero copies!
    all_anchor_direct = (
        not audit_active
        and has_anchor
        and n_picked == 1
        and picked_ids == [anchor_eid]
        and (hot_pool is None or anchor_eid not in (hot_slot_map or {}))
        and not needs_autograd_lifetime
    )
    if all_anchor_direct and anchor_slot is not None:
        held_a = {}
        had_ne_a = hasattr(self, "num_experts")
        saved_ne_a = getattr(self, "num_experts", None)
        try:
            for pname in state["names"]:
                held_a[pname] = self._parameters[pname]
                self._parameters[pname] = torch.nn.Parameter(anchor_slot.buffers[pname], requires_grad=False)
            dev_hidden = hidden_states.to(device)
            dev_args = tuple(a.to(device) if torch.is_tensor(a) else a for a in args)
            in_range = (top_k_index >= 0) & (top_k_index < count)
            forward_index = torch.where(
                in_range,
                torch.zeros_like(top_k_index),
                torch.where(top_k_index == count, torch.ones_like(top_k_index), top_k_index),
            )
            if had_ne_a:
                self.num_experts = 1
            _record_execution_path(self, "all_anchor_direct")
            return self._ablator_forward(dev_hidden, forward_index, *dev_args, **kwargs)
        finally:
            if had_ne_a:
                self.num_experts = saved_ne_a
            for pname, source in held_a.items():
                self._parameters[pname] = source

    # All-hot fast path: every picked expert is already resident on `device` in hot_pool (without relying on anchor
    # slot alone) -> bind resident tensors directly with zero copies and zero staging overhead.
    # Disabled under --deterministic-audit so hot-pool population never switches execution paths (issue #1266).
    all_hot_direct = (
        not audit_active
        and hot_pool is not None
        and hot_pool.n_hot > 0
        and n_picked > 0
        and (hot_slot_map is not None and all(eid in hot_slot_map for eid in (picked_ids or ())))
        and not needs_autograd_lifetime
    )

    held = {}
    had_num_experts = hasattr(self, "num_experts")
    saved_num_experts = getattr(self, "num_experts", None)

    if all_hot_direct:
        try:
            for pname in state["names"]:
                held[pname] = self._parameters[pname]
                self._parameters[pname] = torch.nn.Parameter(hot_pool.resident[pname], requires_grad=False)
            dev_hidden = hidden_states.to(device)
            dev_args = tuple(a.to(device) if torch.is_tensor(a) else a for a in args)
            in_range = (top_k_index >= 0) & (top_k_index < count)
            slot_table = hot_pool.hot_slot_tensor
            if slot_table.dtype != top_k_index.dtype:
                slot_table = slot_table.to(top_k_index.dtype)
            forward_index = torch.where(
                in_range,
                slot_table[top_k_index.clamp(0, count - 1)],
                torch.where(top_k_index == count,
                            torch.full_like(top_k_index, hot_pool.n_hot), top_k_index),
            )
            if had_num_experts:
                self.num_experts = hot_pool.n_hot
            _record_execution_path(self, "all_hot_direct")
            return self._ablator_forward(dev_hidden, forward_index, *dev_args, **kwargs)
        finally:
            if had_num_experts:
                self.num_experts = saved_num_experts
            for pname, source in held.items():
                self._parameters[pname] = source

    # SwiGLU pipelined execution (issue #1193):
    # 1) Chunked ping-pong when active experts exceed one staging slot (or chunked mode is explicitly requested),
    #    eliminating torch.empty fallbacks and overlapping chunk c+1 H2D with chunk c GEMMs.
    # 2) Intra-layer 2-stage separation (gate_up_proj + down_proj separate ready events) on CUDA or explicit
    #    two_stage mode, preserving strict bit-for-bit addition order even under --deterministic-audit.
    if swiglu_capable and overlap_mode != "off" and n_picked > 0:
        active_aligned_bytes = sum(
            _align_up(n_picked * self._parameters[p][0].numel() * self._parameters[p].element_size())
            for p in state["names"]
        )
        slot_cap = pool.slot_bytes if pool is not None else 0

        def _max_experts_fitting_slot(cap: int) -> int:
            if cap < single_expert_aligned or per_expert_raw_bytes <= 0:
                return 0
            k = min(n_picked, cap // per_expert_raw_bytes)
            while k > 1 and sum(
                _align_up(k * self._parameters[p][0].numel() * self._parameters[p].element_size())
                for p in state["names"]
            ) > cap:
                k -= 1
            return k

        want_chunked = False
        chunk_size = n_picked
        if not audit_active and overlap_mode in ("auto", "chunked"):
            if chunk_override is not None and chunk_override < n_picked:
                want_chunked = True
                chunk_size = chunk_override
            elif slot_cap >= single_expert_aligned and active_aligned_bytes > slot_cap and single_expert_aligned > 0:
                fit_per_slot = _max_experts_fitting_slot(slot_cap)
                if 0 < fit_per_slot < n_picked:
                    want_chunked = True
                    chunk_size = fit_per_slot
            elif overlap_mode == "chunked" and n_picked >= 2:
                fit_per_slot = _max_experts_fitting_slot(slot_cap) if slot_cap >= single_expert_aligned else n_picked
                chunk_size = min(max(1, fit_per_slot), max(1, (n_picked + 1) // 2))
                want_chunked = chunk_size < n_picked

        if want_chunked:
            active_ids = picked_ids if picked_ids is not None else (
                picked_t.tolist() if picked_t is not None else list(range(count))
            )
            dev_hidden = hidden_states.to(device)
            dev_weights = args[0].to(device) if torch.is_tensor(args[0]) else args[0]
            _record_execution_path(self, "swiglu_chunked")
            return _swiglu_chunked_ping_pong(
                self, dev_hidden, top_k_index, dev_weights, active_ids, chunk_size,
                count=count, device=device, pool=pool, hot_pool=hot_pool, hot_slot_map=hot_slot_map,
                anchor_slot=anchor_slot, use_cuda_stream=use_cuda_stream, compute_stream=compute_stream,
            )

        if overlap_mode == "two_stage" or (overlap_mode == "auto" and use_cuda_stream):
            if pool is not None and pool.slot_bytes > 0:
                fits_bulk = full_aligned_bytes <= pool.slot_bytes
            else:
                fits_bulk = n_cold >= count
            use_bulk_2s = (
                hot_slot_map is None and not has_anchor and count > 0 and n_cold * 16 >= count * 15 and fits_bulk
            )
            use_compact_2s = not use_bulk_2s
            ids_2s = (
                (picked_ids if picked_ids is not None else picked_t.tolist())
                if use_compact_2s
                else None
            )
            t_shapes = {
                pname: ((n_picked, *self._parameters[pname].shape[1:]) if use_compact_2s
                        else self._parameters[pname].shape)
                for pname in state["names"]
            }
            can_slot_2s = (
                pool is not None
                and pool.slot_bytes > 0
                and any(math.prod(t_shapes[p]) * self._parameters[p].element_size() <= pool.slot_bytes
                        for p in state["names"])
            )
            dev_hidden = hidden_states.to(device)
            dev_weights = args[0].to(device) if torch.is_tensor(args[0]) else args[0]
            if use_compact_2s and picked_t is not None:
                remap = torch.empty(count, dtype=top_k_index.dtype, device=device)
                remap[picked_t] = torch.arange(n_picked, dtype=top_k_index.dtype, device=device)
                in_range = (top_k_index >= 0) & (top_k_index < count)
                fwd_idx = torch.where(in_range, remap[top_k_index.clamp(0, count - 1)],
                                      torch.where(top_k_index == count,
                                                  torch.full_like(top_k_index, n_picked), top_k_index))
                eff_n = n_picked
            else:
                fwd_idx = top_k_index
                eff_n = count
            _record_execution_path(self, "swiglu_two_stage")
            return _swiglu_two_stage_forward(
                self, dev_hidden, fwd_idx, dev_weights,
                eff_num_experts=eff_n, device=device, pool=pool, hot_pool=hot_pool,
                hot_slot_map=hot_slot_map, anchor_slot=anchor_slot, picked_ids=ids_2s, use_bulk=use_bulk_2s,
                target_shapes=t_shapes, can_use_slot=can_slot_2s,
                use_cuda_stream=use_cuda_stream, compute_stream=compute_stream,
                total_assignments=total_assignments,
            )

    # Strict bulk-copy condition (issue #1190): only copy the full expert tensor in one contiguous DMA when
    # no hot pool or anchor slot is active, >= 93.75% of experts (15/16) are cold & routed, and the full module
    # fits inside the staging slot (or 100% are routed when staging is disabled). Avoids transferring unselected
    # experts (+33% wasted PCIe at the old 75% threshold) and avoids overflowing staging into `torch.empty`.
    if pool is not None and pool.slot_bytes > 0:
        fits_bulk_staging = full_aligned_bytes <= pool.slot_bytes
    else:
        fits_bulk_staging = n_cold >= count
    use_bulk = (
        hot_slot_map is None
        and not has_anchor
        and count > 0
        and n_cold * 16 >= count * 15
        and fits_bulk_staging
    )
    use_compact = (not use_bulk) and n_picked > 0
    if use_compact and hot_slot_map is None:
        runs = _contiguous_runs(picked_t.tolist())
    else:
        runs = []

    target_shapes = {
        pname: ((n_picked, *self._parameters[pname].shape[1:]) if use_compact else self._parameters[pname].shape)
        for pname in state["names"]
    }
    can_use_slot = (
        not needs_autograd_lifetime
        and pool is not None
        and pool.slot_bytes > 0
        and any(math.prod(target_shapes[pname]) * self._parameters[pname].element_size() <= pool.slot_bytes
                for pname in state["names"])
    )
    slot_idx = pool.acquire_slot() if (pool is not None and (can_use_slot or use_cuda_stream)) else 0
    slot_dispatched = False

    def _prepare_buffers() -> bool:
        offset = 0
        used_slot = False
        for pname in state["names"]:
            source = self._parameters[pname]
            held[pname] = source
            shape = target_shapes[pname]
            buffer, offset, hit = _alloc_param_buffer(
                pool, slot_idx, offset, shape, source.dtype, source.element_size(), device,
                can_use_slot=can_use_slot, use_cuda_stream=use_cuda_stream, compute_stream=compute_stream,
            )
            used_slot = used_slot or hit
            if use_bulk:
                buffer.copy_(source.data, non_blocking=True)
                _record_offload_copy_bytes(self, int(source.numel() * source.element_size()), device)
            elif use_compact:
                if (hot_slot_map is not None and hot_pool is not None) or has_anchor:
                    copied_b = _copy_param_subset(
                        buffer,
                        source,
                        hot_pool,
                        pname,
                        picked_ids if picked_ids is not None else picked_t.tolist(),
                        hot_slot_map,
                        anchor_slot=anchor_slot,
                    )
                    _record_offload_copy_bytes(self, copied_b, device)
                else:
                    dst = 0
                    row_b = int(source[0].numel() * source.element_size()) if source.shape[0] > 0 else 0
                    copied_b = 0
                    for lo, hi in runs:
                        width = hi - lo
                        buffer[dst:dst + width].copy_(source.data[lo:hi], non_blocking=True)
                        copied_b += width * row_b
                        dst += width
                    _record_offload_copy_bytes(self, copied_b, device)
            self._parameters[pname] = torch.nn.Parameter(buffer, requires_grad=False)
        return used_slot

    def _prepare_inputs():
        dev_hidden = hidden_states.to(device)
        dev_args = tuple(a.to(device) if torch.is_tensor(a) else a for a in args)
        if use_compact and picked_t is not None:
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
            if not audit_active:
                _try_enqueue_next_layer_prefetch(
                    self, pool, total_assignments, use_cuda_stream=True, compute_stream=compute_stream,
                )
        else:
            _prepare_buffers()
            hidden_states, forward_index, args = _prepare_inputs()
        if use_compact and had_num_experts:
            self.num_experts = n_picked
        _record_execution_path(self, "standard_forward")
        return self._ablator_forward(hidden_states, forward_index, *args, **kwargs)
    finally:
        if slot_dispatched and pool is not None:
            pool.done_events[slot_idx].record(compute_stream)
            pool.slot_in_use[slot_idx] = True
        if had_num_experts:
            self.num_experts = saved_num_experts
        for pname, source in held.items():
            self._parameters[pname] = source


def requested_moe_suika_config(
    environ: Any = None,
    *,
    force_validate: bool = False,
    ignore_enable_flag: bool = False,
    validate_layout: bool = True,
    validate_mode: bool = True,
) -> dict[str, Any]:
    """Read and validate opt-in MoE-Suika environment variables (``ABULATOR_MOE_SUIKA*``, issue #1416).

    When MoE-Suika is disabled (``ABULATOR_MOE_SUIKA`` unset or ``0``) and ``force_validate=False``, returns
    defaults without raising on unrelated ``ABULATOR_MOE_SUIKA_LAYOUT`` / ``ABULATOR_MOE_SUIKA_MODE`` /
    ``ABULATOR_MOE_SUIKA_PHASE`` values so non-Suika model loads are never disrupted.

    In normal CLI/serving load paths (e.g. ``provenance.py`` calling ``pin_offloaded_experts(model)`` without a
    ``phase=`` argument), operators explicitly confirm frozen Phase 4 evaluation/serving by setting BOTH
    ``ABULATOR_MOE_SUIKA=1`` AND ``ABULATOR_MOE_SUIKA_PHASE=phase4`` (still fail-closed when unset).
    """
    from . import moe_suika

    env = os.environ if environ is None else environ
    if ignore_enable_flag:
        enabled = True
    else:
        raw_en = (env.get(MOE_SUIKA_ENV) or "").strip().lower()
        if raw_en in ("", "0", "false", "no", "off"):
            enabled = False
        elif raw_en in ("1", "true", "yes", "on"):
            enabled = True
        else:
            raise ValueError(f"{MOE_SUIKA_ENV}={raw_en!r}: expected boolean flag (0/1/true/false/on/off)")

    if not enabled and not force_validate:
        return {"enabled": False, "layout": "marlin_g128", "mode": "auto", "phase": None}

    layout = (env.get(MOE_SUIKA_LAYOUT_ENV) or "marlin_g128").strip().lower()
    if validate_layout and layout not in moe_suika.SUPPORTED_LAYOUTS:
        raise ValueError(
            f"{MOE_SUIKA_LAYOUT_ENV}={layout!r}: expected one of {moe_suika.SUPPORTED_LAYOUTS}"
        )
    mode = (env.get(MOE_SUIKA_MODE_ENV) or "auto").strip().lower()
    if validate_mode and mode not in ("auto", *moe_suika.SUPPORTED_FORMATS):
        raise ValueError(
            f"{MOE_SUIKA_MODE_ENV}={mode!r}: expected 'auto' or one of {moe_suika.SUPPORTED_FORMATS}"
        )
    raw_phase = (env.get(MOE_SUIKA_PHASE_ENV) or "").strip()
    phase_val: str | None = raw_phase if raw_phase else None
    return {"enabled": enabled, "layout": layout, "mode": mode, "phase": phase_val}


def _next_power_of_two(n: int) -> int:
    """Power-of-two allocation size used by PyTorch CUDA CachingHostAllocator for fallback ``pin_memory=True``."""
    return 0 if n <= 0 else (1 << (n - 1).bit_length())


_LIBCUDART_GET_LAST_ERROR_CACHE: tuple[bool, list[Any]] = (False, [])
_CUDA_HOST_REGISTER_CAPABLE: bool | None = None
_PAGEMAP_FD_CACHE: tuple[int | None, int | None, int] = (None, None, 4096)
_PAGEMAP_LOCK = threading.Lock()
_SOFT_DIRTY_RESET_LOCK = threading.Lock()
_SOFT_DIRTY_EPOCH = 0  # Monotonic seqlock: even = quiescent, odd = clear_refs reset in progress.
_SOFT_DIRTY_CAPABLE: tuple[int | None, bool] = (None, False)
_ACTIVE_SUIKA_STATES: weakref.WeakSet[Any] = weakref.WeakSet()


def _reset_pagemap_lock_in_child() -> None:
    """Re-create module locks and normalize seqlock parity in forked child processes."""
    global _PAGEMAP_LOCK, _SOFT_DIRTY_RESET_LOCK, _SOFT_DIRTY_EPOCH
    _PAGEMAP_LOCK = threading.Lock()
    _SOFT_DIRTY_RESET_LOCK = threading.Lock()
    if (_SOFT_DIRTY_EPOCH & 1) != 0:
        _SOFT_DIRTY_EPOCH += 1


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pagemap_lock_in_child)


def _get_libcudart_get_last_error_fns() -> list[Any]:
    """Locate ``cudaGetLastError`` across all loaded ``libcudart.so*`` libraries (prioritizing PyTorch's CUDA major)."""
    global _LIBCUDART_GET_LAST_ERROR_CACHE
    probed, cached_fns = _LIBCUDART_GET_LAST_ERROR_CACHE
    if probed:
        return cached_fns
    fns: list[Any] = []
    paths: list[str] = []
    seen: set[str] = set()
    with contextlib.suppress(OSError), open("/proc/self/maps", encoding="utf-8") as f:
        for ln in f:
            if "libcudart.so" in ln:
                parts = ln.split()
                if parts:
                    p = parts[-1]
                    if p not in seen:
                        seen.add(p)
                        paths.append(p)
    torch_cuda_ver = getattr(torch.version, "cuda", None) or ""
    cuda_major = torch_cuda_ver.split(".", 1)[0] if torch_cuda_ver else ""
    if cuda_major:
        preferred = f"libcudart.so.{cuda_major}"
        paths.sort(key=lambda p: (0 if preferred in os.path.basename(p) else 1, p))
    rtld_noload = getattr(os, "RTLD_NOLOAD", 0)
    for lib_path in paths:
        with contextlib.suppress(OSError, AttributeError):
            lib = ctypes.CDLL(lib_path, mode=rtld_noload) if rtld_noload else ctypes.CDLL(lib_path)
            cand = getattr(lib, "cudaGetLastError", None)
            if callable(cand):
                cand.restype = ctypes.c_int
                fns.append(cand)
    _LIBCUDART_GET_LAST_ERROR_CACHE = (True, fns)
    return fns


def _get_libcudart_get_last_error() -> Any:
    """Return the primary ``libcudart`` ``cudaGetLastError`` function, or ``None`` if unavailable."""
    fns = _get_libcudart_get_last_error_fns()
    return fns[0] if fns else None


def _clear_cuda_last_error() -> int | None:
    """Clear any sticky thread-local CUDA runtime error across loaded ``libcudart`` runtimes."""
    fns = _get_libcudart_get_last_error_fns()
    if not fns:
        return None
    first_nonzero: int | None = None
    last_rc: int | None = None
    for fn in fns:
        with contextlib.suppress(OSError, RuntimeError, AttributeError):
            rc = int(fn())
            last_rc = rc
            if rc != 0 and first_nonzero is None:
                first_nonzero = rc
    return first_nonzero if first_nonzero is not None else last_rc


def _get_pagemap_fd_and_pagesize() -> tuple[int | None, int]:
    """Open a PID-scoped cached read-only ``/proc/self/pagemap`` descriptor for thread-safe ``os.pread`` checks."""
    global _PAGEMAP_FD_CACHE
    cur_pid = os.getpid()
    cached_pid, fd, psize = _PAGEMAP_FD_CACHE
    if cached_pid == cur_pid:
        return fd, psize
    with _PAGEMAP_LOCK:
        cached_pid, fd, psize = _PAGEMAP_FD_CACHE
        if cached_pid == cur_pid:
            return fd, psize
        # If forked from a parent process, close the inherited parent pagemap fd and open the child's own pagemap!
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        page_size = 4096
        with contextlib.suppress(AttributeError, ValueError, OSError):
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
        opened_fd: int | None = None
        with contextlib.suppress(OSError):
            opened_fd = os.open("/proc/self/pagemap", os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        _PAGEMAP_FD_CACHE = (cur_pid, opened_fd, page_size)
        return opened_fd, page_size


def _latch_active_soft_dirty() -> None:
    """Preserve any already-dirty pre-existing-alias mutation on active states before resetting process PTEs.

    Checks only dirty PTEs (O(pages), avoiding full-model CRC32 scans on repeated resets); stale-epoch experts
    remain protected by ``_SOFT_DIRTY_EPOCH`` on their next forward or teardown.
    """
    for st in list(_ACTIVE_SUIKA_STATES):
        st.latch_if_soft_dirty(check_stale_epoch=False)


def _reset_soft_dirty_refs() -> int | None:
    """Latch active dirty PTEs, write ``4`` to ``/proc/self/clear_refs``, and advance ``_SOFT_DIRTY_EPOCH``.

    The seqlock epoch (odd while resetting, even once quiescent — restored in ``finally`` even on
    ``KeyboardInterrupt``/``BaseException``) guarantees that any concurrent pre-existing-alias write occurring
    between latching and ``clear_refs`` (or racing with a concurrent forward) cannot be lost: every previously
    armed state sees ``_SOFT_DIRTY_EPOCH != _armed_epoch`` and performs a one-time post-reset CRC32 check per
    routed expert before resuming O(1) pagemap scanning.
    """
    global _SOFT_DIRTY_EPOCH
    with _SOFT_DIRTY_RESET_LOCK:
        _latch_active_soft_dirty()
        ok = False
        try:
            _SOFT_DIRTY_EPOCH += 1  # Odd: reset in progress.
            with open("/proc/self/clear_refs", "w", encoding="utf-8") as f:
                f.write("4\n")
            ok = True
        except OSError:
            ok = False
        finally:
            if (_SOFT_DIRTY_EPOCH & 1) != 0:
                _SOFT_DIRTY_EPOCH += 1  # Always restore even parity (even on OSError or BaseException).
        return _SOFT_DIRTY_EPOCH if ok else None


def _pages_have_soft_dirty(first_page: int, n_pages: int) -> bool | None:
    """Return True if ANY PTE in ``[first_page, first_page + n_pages)`` has soft-dirty bit 55 set, False if all are
    clean, or ``None`` if ``/proc/self/pagemap`` is unavailable or read returns short/error (fail-closed -> CRC32).
    """
    if n_pages <= 0:
        return False
    fd, _ = _get_pagemap_fd_and_pagesize()
    if fd is None:
        return None
    try:
        raw = os.pread(fd, n_pages * 8, first_page * 8)
    except OSError:
        return None
    if len(raw) != n_pages * 8:
        return None
    # Soft-dirty bit is bit 55 -> bit 7 (0x80) of byte 6 of each 8-byte little-endian pagemap entry.
    # CPython's max() over bytes runs in C without per-byte Python bytecode overhead.
    return max(raw[6::8]) >= 0x80


def _soft_dirty_tracking_available() -> bool:
    """PID-scoped cached probe verifying Linux ``/proc/self/clear_refs`` + ``/proc/self/pagemap`` soft-dirty works.

    Note: ``clear_refs`` resets soft-dirty bits process-wide (incurring ~50-95 ms per reset/arm and incompatible
    with external soft-dirty consumers such as CRIU). DMA D2H writes directly into CUDA-pinned host memory bypass
    the CPU MMU and are caught at verification boundaries via :func:`audit_moe_suika_freshness`.
    """
    global _SOFT_DIRTY_CAPABLE
    cur_pid = os.getpid()
    cached_pid, capable = _SOFT_DIRTY_CAPABLE
    if cached_pid == cur_pid:
        return capable
    fd, page_size = _get_pagemap_fd_and_pagesize()
    if fd is None:
        _SOFT_DIRTY_CAPABLE = (cur_pid, False)
        return False
    probe = torch.empty(page_size * 2, dtype=torch.uint8, device="cpu")
    ptr = int(probe.data_ptr())
    aligned_page = (ptr + page_size - 1) // page_size
    offset_in_probe = aligned_page * page_size - ptr
    if _reset_soft_dirty_refs() is None:
        _SOFT_DIRTY_CAPABLE = (cur_pid, False)
        return False
    before = _pages_have_soft_dirty(aligned_page, 1)
    probe[offset_in_probe] = 1
    after = _pages_have_soft_dirty(aligned_page, 1)
    ok = (before is False) and (after is True)
    _SOFT_DIRTY_CAPABLE = (cur_pid, ok)
    return ok


def _arm_soft_dirty_tracking(new_states: list[Any]) -> None:
    """Clear MMU soft-dirty PTEs for ``new_states`` while protecting concurrent active states via seqlock epoch."""
    if not new_states or not _soft_dirty_tracking_available():
        return
    epoch = _reset_soft_dirty_refs()
    if epoch is None:
        return
    for st in new_states:
        # Empirically confirm tracked expert pages actually cleared soft-dirty (e.g. catches allocators like
        # PYTORCH_CUDA_ALLOC_CONF=pinned_use_cuda_host_register:True where kernel pte_is_pinned() skips
        # clear_refs on long-term pinned COW pages, leaving PTEs permanently dirty).
        clears_cleanly = True
        for ranges in st._expert_page_ranges.values():
            for p0, npages in ranges:
                if npages > 0:
                    if _pages_have_soft_dirty(p0, npages) is not False:
                        clears_cleanly = False
                    break
            if not clears_cleanly:
                break
        if clears_cleanly:
            st._armed_epoch = epoch
            st._verified_epochs.clear()
            st._soft_dirty_armed = True
            _ACTIVE_SUIKA_STATES.add(st)


def _cuda_host_register_available() -> bool:
    """One-time cached probe of whether ``cudaHostRegister`` + ``cudaGetLastError`` both work cleanly."""
    global _CUDA_HOST_REGISTER_CAPABLE
    if not torch.cuda.is_available():
        return False
    if _CUDA_HOST_REGISTER_CAPABLE is not None:
        return _CUDA_HOST_REGISTER_CAPABLE
    cudart_fn = getattr(torch.cuda, "cudart", None)
    if not callable(cudart_fn) or _get_libcudart_get_last_error() is None:
        _CUDA_HOST_REGISTER_CAPABLE = False
        return False
    try:
        cudart = cudart_fn()
    except Exception:  # noqa: BLE001
        _CUDA_HOST_REGISTER_CAPABLE = False
        return False
    if cudart is None or not callable(getattr(cudart, "cudaHostRegister", None)) or not callable(
        getattr(cudart, "cudaHostUnregister", None)
    ):
        _CUDA_HOST_REGISTER_CAPABLE = False
        return False
    probe = torch.empty(4096, dtype=torch.uint8, device="cpu")
    try:
        err = int(cudart.cudaHostRegister(int(probe.data_ptr()), 4096, 0))
    except Exception:  # noqa: BLE001
        _clear_cuda_last_error()
        _CUDA_HOST_REGISTER_CAPABLE = False
        return False
    if err != 0:
        _clear_cuda_last_error()
        _CUDA_HOST_REGISTER_CAPABLE = False
        return False
    ok = bool(probe.is_pinned())
    try:
        u_err = int(cudart.cudaHostUnregister(int(probe.data_ptr())))
        if u_err != 0:
            _clear_cuda_last_error()
            ok = False
    except Exception:  # noqa: BLE001
        _clear_cuda_last_error()
        ok = False
    _CUDA_HOST_REGISTER_CAPABLE = ok
    return ok


class _HostRegisteredSlab:
    """Owns a contiguous CPU uint8 payload slab pinned in-place via ``cudaHostRegister`` (exact size, zero bloat).

    Calls ``cudaHostUnregister`` BEFORE releasing the backing tensor both in :meth:`release` and ``__del__``.
    When ``cudaHostRegister`` is unavailable or rejected by the CUDA runtime, clears the sticky CUDA runtime error
    via ``libcudart.cudaGetLastError()`` and falls back to ``pin_memory=True`` with true power-of-two accounting.
    """

    def __init__(
        self,
        tensor: torch.Tensor | None,
        *,
        registered: bool,
        allocated_bytes: int,
        register_failed: bool = False,
        fallback_over_budget: bool = False,
    ) -> None:
        self.tensor: torch.Tensor | None = tensor
        self._ptr: int = int(tensor.data_ptr()) if (registered and tensor is not None and tensor.numel() > 0) else 0
        self._registered: bool = bool(registered and self._ptr != 0)
        self.allocated_bytes: int = int(allocated_bytes)
        self.register_failed: bool = bool(register_failed)
        self.fallback_over_budget: bool = bool(fallback_over_budget)

    def release(self) -> None:
        was_registered = self._registered
        if was_registered and self._ptr != 0 and self.tensor is not None:
            with contextlib.suppress(RuntimeError, OSError, AttributeError):
                cudart = torch.cuda.cudart()
                if cudart is not None:
                    u_err = int(cudart.cudaHostUnregister(self._ptr))
                    if u_err != 0:
                        _clear_cuda_last_error()
            self._registered = False
            self._ptr = 0
        was_caching_pinned = (not was_registered) and self.tensor is not None and self.tensor.is_pinned()
        self.tensor = None
        if was_caching_pinned:
            _release_host_pinned_cache_if_cuda()

    def __del__(self) -> None:
        self.release()


def _allocate_host_payload_slab(
    chunks: list[bytes],
    *,
    want_pin: bool,
    try_host_register: bool = True,
    max_fallback_peak_bytes: int | None = None,
    pin_alloc_bytes_fn: Any = None,
) -> _HostRegisteredSlab:
    """Pack ``chunks`` into ONE contiguous host uint8 slab pinned at exact byte size via ``cudaHostRegister``."""
    n = sum(len(c) for c in chunks)
    if n == 0:
        chunks.clear()
        return _HostRegisteredSlab(torch.empty(0, dtype=torch.uint8, device="cpu"), registered=False, allocated_bytes=0)

    slab = torch.empty(n, dtype=torch.uint8, device="cpu")
    slab_mv = memoryview(slab.numpy())
    copy_pos = 0
    for chunk in chunks:
        clen = len(chunk)
        if clen:
            slab_mv[copy_pos : copy_pos + clen] = chunk
            copy_pos += clen
    del slab_mv
    chunks.clear()

    def _override_alloc(base_alloc: int) -> int:
        return max(base_alloc, int(pin_alloc_bytes_fn(n))) if pin_alloc_bytes_fn is not None else base_alloc

    if want_pin:
        reg_failed = False
        if try_host_register and _cuda_host_register_available():
            try:
                cudart = torch.cuda.cudart()
                err = int(cudart.cudaHostRegister(int(slab.data_ptr()), int(n), 0))
                if err == 0 and slab.is_pinned():
                    return _HostRegisteredSlab(slab, registered=True, allocated_bytes=_override_alloc(n))
                if err == 0:
                    u_err = int(cudart.cudaHostUnregister(int(slab.data_ptr())))
                    if u_err != 0:
                        _clear_cuda_last_error()
                else:
                    _clear_cuda_last_error()
                reg_failed = True
            except Exception:  # noqa: BLE001
                _clear_cuda_last_error()
                reg_failed = True

        # Fallback to PyTorch CachingHostAllocator (`pin_memory=True`), accounting for power-of-two rounding
        # AND verifying peak simultaneous (pageable slab + rounded pinned copy) before allocating!
        pow2_alloc = _override_alloc(_next_power_of_two(n))
        if max_fallback_peak_bytes is not None and (pow2_alloc + n) > max_fallback_peak_bytes:
            del slab
            return _HostRegisteredSlab(
                None,
                registered=False,
                allocated_bytes=pow2_alloc,
                register_failed=reg_failed,
                fallback_over_budget=True,
            )
        pinned = torch.empty(n, dtype=torch.uint8, device="cpu", pin_memory=True)
        pinned.copy_(slab)
        del slab
        return _HostRegisteredSlab(
            pinned,
            registered=False,
            allocated_bytes=pow2_alloc,
            register_failed=reg_failed,
        )

    return _HostRegisteredSlab(slab, registered=False, allocated_bytes=_override_alloc(n))


def _find_mutation_guard_cb(obj: Any) -> Any:
    if isinstance(obj, _Phase4MutationGuardTensor):
        return obj._on_mutate
    if isinstance(obj, (list, tuple)):
        for item in obj:
            cb = _find_mutation_guard_cb(item)
            if cb is not None:
                return cb
    return None


class _Phase4MutationGuardTensor(torch.Tensor):
    """Zero-overhead ``__torch_dispatch__`` write-trap wrapper on frozen Phase-4 BF16 expert weights (issue #1416).

    Intercepts in-place PyTorch mutations through the wrapped parameter or views derived from it (including
    ``param.data[eid].copy_(...)``, ``param.data[eid, 3, 5] += 1.0``, ``param.data.mul_(...)``,
    ``param.view(torch.uint16)[...] = ...``, ``param.unbind(0)[eid].zero_()``) at write time, blocks ``param.data = new``
    reassignment loudly with :class:`MoESuikaPhaseBoundaryError`, and unwraps cleanly on ``deepcopy``/``pickle``.
    Pre-existing aliases captured before enabling are caught by original-Parameter ``_version`` + Linux MMU
    soft-dirty page-table checks.
    """

    @staticmethod
    def __new__(cls, elem: torch.Tensor, on_mutate: Any):
        r = torch.Tensor._make_wrapper_subclass(
            cls,
            elem.shape,
            strides=elem.stride(),
            storage_offset=elem.storage_offset(),
            dtype=elem.dtype,
            device=elem.device,
            requires_grad=False,
        )
        r._elem = elem
        r._on_mutate = on_mutate
        return r

    @property
    def data(self) -> Any:
        return torch.Tensor.data.__get__(self, type(self))

    @data.setter
    def data(self, new: Any) -> None:
        # Allow no-op same-storage re-binding (e.g. `model.to(torch.bfloat16)` when already bfloat16 on same device).
        if new is self:
            return
        if isinstance(new, torch.Tensor):
            new_elem = getattr(new, "_elem", new)
            if (
                int(new_elem.data_ptr()) == int(self._elem.data_ptr())
                and tuple(new_elem.shape) == tuple(self._elem.shape)
                and tuple(new_elem.stride()) == tuple(self._elem.stride())
                and new_elem.dtype == self._elem.dtype
                and new_elem.device == self._elem.device
                and int(new_elem.storage_offset()) == int(self._elem.storage_offset())
            ):
                return
        self._on_mutate("Tensor.data assignment (set_data)")
        from .moe_suika import MoESuikaPhaseBoundaryError

        raise MoESuikaPhaseBoundaryError(
            "Assigning .data on a frozen Phase-4 MoE-Suika expert parameter is not supported; pinned experts "
            "only accept in-place edits and MoE-Suika requires frozen Phase 4 weights (issue #1415/#1416).",
            phase="phase3",
            reason="set_data_on_guarded_param",
        )

    def data_ptr(self) -> int:
        return int(self._elem.data_ptr())

    def untyped_storage(self) -> Any:
        return self._elem.untyped_storage()

    def is_pinned(self, device: Any = None) -> bool:
        return bool(self._elem.is_pinned()) if device is None else bool(self._elem.is_pinned(device))

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        out = copy.deepcopy(self._elem, memo)
        if getattr(self, "_is_param", False):
            out = torch.nn.Parameter(out, requires_grad=self.requires_grad)
        memo[id(self)] = out
        return out

    def __reduce_ex__(self, protocol: int) -> Any:
        return self._elem.__reduce_ex__(protocol)

    @classmethod
    def __torch_dispatch__(cls, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        from torch.utils._pytree import tree_map

        kw = kwargs or {}
        schema = func._schema
        mutated_cb = None
        if schema.is_mutable:
            for idx, arg_spec in enumerate(schema.arguments):
                ai = arg_spec.alias_info
                if ai is not None and ai.is_write:
                    val = args[idx] if idx < len(args) else kw.get(arg_spec.name)
                    cb = _find_mutation_guard_cb(val)
                    if cb is not None:
                        mutated_cb = cb
                        break

        first_cb = None
        first_storage_ptr: int | None = None

        def _unwrap(x: Any) -> Any:
            nonlocal first_cb, first_storage_ptr
            if isinstance(x, _Phase4MutationGuardTensor):
                if first_cb is None:
                    first_cb = x._on_mutate
                    first_storage_ptr = int(x._elem.untyped_storage().data_ptr())
                return x._elem
            return x

        u_args = tree_map(_unwrap, args)
        u_kwargs = tree_map(_unwrap, kw)
        out = func(*u_args, **u_kwargs)

        if mutated_cb is not None:
            mutated_cb(str(func))

        active_cb = mutated_cb if mutated_cb is not None else first_cb
        if active_cb is not None and first_storage_ptr is not None:
            def _rewrap(x: Any) -> Any:
                if isinstance(x, torch.Tensor) and int(x.untyped_storage().data_ptr()) == first_storage_ptr:
                    return _Phase4MutationGuardTensor(x, active_cb)
                return x

            return tree_map(_rewrap, out)
        return out


def _expert_u16_crc32(expert_tensor: torch.Tensor) -> int:
    """Complete byte-level CRC32 over every BF16 element of one expert to catch any direct ``.data`` mutation."""
    base_t = getattr(expert_tensor, "_elem", expert_tensor)
    raw = base_t.detach().contiguous().view(torch.uint8).numpy()
    return int(zlib.crc32(memoryview(raw))) & 0xFFFFFFFF


def _release_host_pinned_cache_if_cuda() -> None:
    """Return freed page-locked host slabs to the OS when supported by PyTorch's CUDA CachingHostAllocator."""
    if torch.cuda.is_available():
        empty_fn = getattr(getattr(torch, "_C", None), "_host_emptyCache", None)
        if callable(empty_fn):
            try:
                empty_fn()
            except RuntimeError:
                pass


def _invalidate_moe_suika_and_derived_caches(
    model: Any,
    *,
    module: Any = None,
    reason: str,
) -> None:
    """Detach MoE-Suika AND discard every derived resident expert cache (hot, anchor, 2-split graph, prefetches).

    Discarding rather than re-syncing guarantees that even if an edit raised before ``WeightUndo`` registered its
    post-restore callback, subsequent forwards—both immediately and after ``WeightUndo.restore()``—read directly
    from authoritative pinned host BF16 weights (issue #1416).
    """
    if model is not None:
        disable_moe_suika_offload(
            model,
            clear_record=False,
            invalidated=True,
            invalidation_reason=reason,
        )
        clear_hot_experts(model)
        clear_anchor_slots(model)
        disable_two_split_cuda_graph(model, clear_record=False)
        for pool in (getattr(model, "_ablator_staging_pools", None) or {}).values():
            if pool is not None:
                pool.clear_prefetch()
        if hasattr(model, "modules"):
            for mod in model.modules():
                hook = getattr(mod, "_hf_hook", None)
                if hook is None:
                    continue
                for h in (hook, *getattr(hook, "hooks", ())):
                    if hasattr(h, "_prefetched_tensors"):
                        h._prefetched_tensors = None
                        h._prefetch_stream = None
        return

    if module is not None:
        st = getattr(module, "_ablator_moe_suika", None)
        if st is not None:
            st.release()
            module._ablator_moe_suika = None
        pool = getattr(module, "_ablator_staging", None)
        if pool is not None:
            pool.clear_prefetch()
        copy_stream = pool.copy_stream if pool is not None else None
        hot = getattr(module, "_ablator_hot", None)
        if hot is not None:
            hot.release(copy_stream=copy_stream)
            module._ablator_hot = None
        anchor = getattr(module, "_ablator_anchor", None)
        if anchor is not None:
            anchor.release(copy_stream=copy_stream)
            module._ablator_anchor = None
        runner = getattr(module, "_ablator_graph_runner", None)
        if runner is not None:
            if hasattr(runner, "release"):
                runner.release()
            module._ablator_graph_runner = None


class _ModuleMoESuikaState:
    """Per-module Phase-4 MoE-Suika device-resident W4 draft + single contiguous pinned payload slab (issue #1416)."""

    def __init__(
        self,
        *,
        model_ref: Any,
        module_name: str,
        device: torch.device,
        layout: str,
        mode: str,
        verify_on_forward: bool,
        entries: dict[str, list[tuple[Any, Any, torch.Tensor]]],
        slab_owner: _HostRegisteredSlab | None,
        dev_perms: dict[str, Any],
        param_versions: dict[str, int],
        param_ptrs: dict[str, int],
        expert_crc32s: dict[str, list[int]],
        reused_sidecars: int = 0,
        built_sidecars: int = 0,
    ) -> None:
        self.model_ref = model_ref
        self.module_name = module_name
        self.device = device
        self.layout = layout
        self.mode = mode
        self.verify_on_forward = bool(verify_on_forward)
        # entries[param_name][expert_id] = (DeviceW4Draft, SuikaEncodedTensor[payload=b""], slab_slice_u8)
        self.entries = entries
        self.slab_owner = slab_owner
        self.payload_slab: torch.Tensor | None = slab_owner.tensor if slab_owner is not None else None
        self.dev_perms = dev_perms
        self.param_versions = dict(param_versions)
        self._orig_param_versions = dict(param_versions)
        self.param_ptrs = dict(param_ptrs)
        self.expert_crc32s = expert_crc32s
        self.reused_sidecars = int(reused_sidecars)
        self.built_sidecars = int(built_sidecars)
        self._module_ref: Any = None
        self._orig_params: dict[str, torch.nn.Parameter] = {}
        self._guarded_params: dict[str, torch.nn.Parameter] = {}
        self._expert_page_ranges: dict[str, list[tuple[int, int]]] = {}
        self._soft_dirty_armed: bool = False
        self._armed_epoch: int = 0
        self._verified_epochs: dict[tuple[str, int], int] = {}
        self._mutated_reason: str | None = None

        self.draft_residency = "cuda" if device.type == "cuda" else "cpu"
        self.decode_backend = "torch_cuda" if device.type == "cuda" else "torch_cpu"
        self.w4_draft_bytes = sum(
            dev_draft.total_bytes for per_e in entries.values() for dev_draft, _, _ in per_e
        )
        self.compressed_sidecar_bytes = sum(
            enc.compressed_bytes for per_e in entries.values() for _, enc, _ in per_e
        )
        self.payload_slab_bytes = int(slab_owner.allocated_bytes) if slab_owner is not None else 0
        self.uncompressed_bf16_bytes = sum(
            enc.uncompressed_bytes for per_e in entries.values() for _, enc, _ in per_e
        )
        self.experts_encoded = sum(len(per_e) for per_e in entries.values())
        self.experts_verified = 0
        self.sha256_all_match: bool | None = None

        # Live runtime transfer & restore counters.
        self.actual_cuda_h2d_bytes = 0
        self.sidecar_payload_bytes = 0
        self.uncompressed_bf16_bytes_restored = 0
        self.experts_restored = 0
        self.hot_or_anchor_hits = 0
        self.sha256_checks_passed = 0
        self.restore_seconds_total = 0.0

    def __deepcopy__(self, memo: dict[int, Any]) -> None:
        """Detach MoE-Suika on ``copy.deepcopy(model)`` so copies run cleanly on standard offload without aliasing."""
        memo[id(self)] = None

    @property
    def total_bytes(self) -> int:
        return int(self.w4_draft_bytes + self.payload_slab_bytes)

    def reset_stats(self) -> None:
        self.actual_cuda_h2d_bytes = 0
        self.sidecar_payload_bytes = 0
        self.uncompressed_bf16_bytes_restored = 0
        self.experts_restored = 0
        self.hot_or_anchor_hits = 0
        self.sha256_checks_passed = 0
        self.restore_seconds_total = 0.0

    def install_guarded_params(self, module: Any) -> None:
        """Wrap frozen Phase-4 expert parameters with O(1) write-traps and record per-expert page ranges."""
        self._module_ref = weakref.ref(module)
        _, page_size = _get_pagemap_fd_and_pagesize()
        for pname in list(self.param_versions):
            param = module._parameters.get(pname)
            if param is None:
                continue
            if param is self._guarded_params.get(pname):
                continue
            self._orig_params[pname] = param
            self._orig_param_versions[pname] = int(param._version)

            base_t = getattr(param.data, "_elem", param.data)
            ranges: list[tuple[int, int]] = []
            num_e = int(base_t.shape[0])
            for eid in range(num_e):
                e_slice = base_t[eid]
                nbytes = int(e_slice.numel() * e_slice.element_size())
                if nbytes == 0:
                    ranges.append((0, 0))
                else:
                    e_ptr = int(e_slice.data_ptr())
                    p0 = e_ptr // page_size
                    npages = ((e_ptr + nbytes - 1) // page_size) - p0 + 1
                    ranges.append((p0, npages))
            self._expert_page_ranges[pname] = ranges

            def _make_cb(p_name: str) -> Any:
                def _on_mut(op_name: str) -> None:
                    if self._mutated_reason is None:
                        self._mutated_reason = (
                            f"in-place BF16 write ({op_name}) on {self.module_name}.{p_name}"
                        )

                return _on_mut

            guarded = _Phase4MutationGuardTensor(base_t, _make_cb(pname))
            wrapped = torch.nn.Parameter(guarded, requires_grad=False)
            self._guarded_params[pname] = wrapped
            self.param_versions[pname] = int(wrapped._version)
            self.param_ptrs[pname] = int(wrapped.data_ptr())
            module._parameters[pname] = wrapped

    def restore_guarded_params(self, module: Any | None = None) -> None:
        """Unwrap guarded expert parameters back to their exact original ``torch.nn.Parameter`` objects."""
        mod = module if module is not None else (self._module_ref() if callable(self._module_ref) else None)
        if mod is not None:
            for pname, orig_param in list(self._orig_params.items()):
                cur = mod._parameters.get(pname)
                if cur is self._guarded_params.get(pname):
                    mod._parameters[pname] = orig_param
        self._guarded_params.clear()
        self._soft_dirty_armed = False
        self._armed_epoch = 0
        self._verified_epochs.clear()
        _ACTIVE_SUIKA_STATES.discard(self)

    def latch_if_soft_dirty(self, *, fallback_crc: bool = False, check_stale_epoch: bool = False) -> None:
        """Check tracked experts and latch any confirmed edit before soft-dirty reset or teardown."""
        if self._mutated_reason is not None:
            return
        if not self._soft_dirty_armed and not fallback_crc:
            return
        for pname, orig in self._orig_params.items():
            if int(orig._version) != self._orig_param_versions[pname]:
                self._mutated_reason = (
                    f"parameter {self.module_name}.{pname} written through an alias of the original Parameter "
                    f"(version {self._orig_param_versions[pname]} -> {int(orig._version)})"
                )
                return
            crcs = self.expert_crc32s.get(pname)
            if crcs is None:
                continue
            if self._soft_dirty_armed:
                ranges = self._expert_page_ranges.get(pname)
                if ranges is None:
                    continue
                cur_epoch = _SOFT_DIRTY_EPOCH
                for eid, (p0, npages) in enumerate(ranges):
                    if npages <= 0:
                        continue
                    key = (pname, eid)
                    stale = check_stale_epoch and (
                        (cur_epoch & 1) != 0 or self._verified_epochs.get(key, self._armed_epoch) != cur_epoch
                    )
                    need_crc = stale or _pages_have_soft_dirty(p0, npages) is not False or (
                        check_stale_epoch and _SOFT_DIRTY_EPOCH != cur_epoch
                    )
                    if need_crc and _expert_u16_crc32(orig.data[eid]) != crcs[eid]:
                        self._mutated_reason = (
                            f"parameter {self.module_name}.{pname}[{eid}] BF16 data mutated through a pre-existing "
                            "alias (detected via MMU soft-dirty / epoch-guarded CRC32 check)"
                        )
                        return
            else:
                for eid, expected_crc in enumerate(crcs):
                    if _expert_u16_crc32(orig.data[eid]) != expected_crc:
                        self._mutated_reason = (
                            f"parameter {self.module_name}.{pname}[{eid}] BF16 data mutated through a pre-existing "
                            "alias (detected via CRC32 content check)"
                        )
                        return

    def has_pending_mutation(self) -> bool:
        """Fast check for whether any trapped or alias-driven mutation is already latched on this state."""
        if self._mutated_reason is not None:
            return True
        for pname, orig in self._orig_params.items():
            if int(orig._version) != self._orig_param_versions[pname]:
                return True
        return False

    def verify_weights_unmutated(
        self,
        module: Any,
        routed_eids: list[int],
        *,
        full_crc: bool = False,
    ) -> str | None:
        """Detect BF16 mutations across write-traps, original-Parameter aliases, MMU soft-dirty pages, and full CRC32."""
        if self._mutated_reason is not None:
            return self._mutated_reason
        # Catch writes through weights_map, _ablator_host_bindings backing, or pre-enable Parameter refs/views in O(1).
        for pname, orig in self._orig_params.items():
            if int(orig._version) != self._orig_param_versions[pname]:
                return (
                    f"parameter {self.module_name}.{pname} written through an alias of the original Parameter "
                    f"(version {self._orig_param_versions[pname]} -> {int(orig._version)})"
                )
            if int(orig.data_ptr()) != self.param_ptrs[pname]:
                return f"parameter {self.module_name}.{pname} original storage data_ptr changed"
        for pname, expected_ver in self.param_versions.items():
            param = module._parameters.get(pname)
            if param is None:
                return f"parameter {self.module_name}.{pname} missing"
            exp_v = (
                self._orig_param_versions[pname]
                if (pname in self._orig_params and param is self._orig_params[pname])
                else expected_ver
            )
            if int(param._version) != exp_v:
                return (
                    f"parameter {self.module_name}.{pname} version changed "
                    f"({exp_v} -> {int(param._version)})"
                )
            if int(param.data_ptr()) != self.param_ptrs[pname]:
                return f"parameter {self.module_name}.{pname} storage data_ptr changed"
            crcs = self.expert_crc32s.get(pname)
            if full_crc or not self._soft_dirty_armed:
                # Full CRC32 verification (explicit audit / verify_on_forward=True) OR safe content-check fallback
                # when OS soft-dirty page tracking (/proc/self/pagemap) is unavailable or ineffective (#1416).
                if crcs is not None:
                    for eid in routed_eids:
                        if _expert_u16_crc32(param.data[eid]) != crcs[eid]:
                            return (
                                f"parameter {self.module_name}.{pname}[{eid}] BF16 data mutated in-place "
                                "(detected via full-tensor CRC32)"
                            )
            elif crcs is not None:
                # Hardware MMU soft-dirty PTE scan guarded by _SOFT_DIRTY_EPOCH seqlock:
                # - At constant epoch, clean forwards run ONLY the O(pages) pagemap scan (0 CRC32s).
                # - If another model/probe resets process-wide clear_refs (advancing _SOFT_DIRTY_EPOCH), each
                #   routed expert runs a guaranteed one-time post-reset CRC32 check so concurrent alias writes
                #   during the reset window can never be missed. (DMA D2H writes are caught at audit boundaries.)
                ranges = self._expert_page_ranges.get(pname)
                if ranges is not None:
                    for eid in routed_eids:
                        p0, npages = ranges[eid]
                        if npages <= 0:
                            continue
                        key = (pname, eid)
                        e1 = _SOFT_DIRTY_EPOCH
                        need_crc = (e1 & 1) != 0 or self._verified_epochs.get(key, self._armed_epoch) != e1
                        if not need_crc:
                            dirty = _pages_have_soft_dirty(p0, npages)
                            e2 = _SOFT_DIRTY_EPOCH
                            need_crc = (e2 != e1) or (dirty is not False)
                        if need_crc:
                            e_crc_start = _SOFT_DIRTY_EPOCH
                            if _expert_u16_crc32(param.data[eid]) != crcs[eid]:
                                return (
                                    f"parameter {self.module_name}.{pname}[{eid}] BF16 data mutated through a "
                                    "pre-existing alias (detected via MMU soft-dirty / epoch-guarded CRC32 check)"
                                )
                            if (e_crc_start & 1) == 0 and _SOFT_DIRTY_EPOCH == e_crc_start:
                                self._verified_epochs[key] = e_crc_start
        return None

    def restore_expert_tensor(self, pname: str, expert_id: int, device: torch.device) -> torch.Tensor:
        from .moe_suika import restore_bf16_tensor_on_device

        dev_draft, encoded_meta, payload_host = self.entries[pname][expert_id]
        dev_perm = self.dev_perms[pname]
        t0 = time.perf_counter()
        restored, actual_h2d = restore_bf16_tensor_on_device(
            encoded_meta,
            dev_draft,
            payload_host=payload_host,
            dev_perm=dev_perm,
            verify_sha256=self.verify_on_forward,
        )
        self.restore_seconds_total += time.perf_counter() - t0
        self.actual_cuda_h2d_bytes += int(actual_h2d)
        self.sidecar_payload_bytes += int(encoded_meta.compressed_bytes)
        self.uncompressed_bf16_bytes_restored += int(encoded_meta.uncompressed_bytes)
        self.experts_restored += 1
        if self.verify_on_forward:
            self.sha256_checks_passed += 1
        return restored

    def release(self) -> int:
        released = self.total_bytes
        # Unwrap guarded parameters back to their exact original plain torch.nn.Parameter first!
        self.restore_guarded_params()
        self._orig_params.clear()
        self._orig_param_versions.clear()
        self._expert_page_ranges.clear()
        self._module_ref = None
        # Clear slice views BEFORE unregistering/dropping the backing slab!
        self.entries.clear()
        self.payload_slab = None
        if self.slab_owner is not None:
            self.slab_owner.release()
            self.slab_owner = None
        self.dev_perms.clear()
        self.param_versions.clear()
        self.param_ptrs.clear()
        self.expert_crc32s.clear()
        self.w4_draft_bytes = 0
        self.compressed_sidecar_bytes = 0
        self.payload_slab_bytes = 0
        self.uncompressed_bf16_bytes = 0
        return released


def audit_moe_suika_freshness(model: Any) -> dict[str, Any]:
    """Audit ALL active MoE-Suika modules against authoritative host BF16 weights using full-tensor CRC32 (#1416).

    Designed for verification boundaries (startup, benchmark end, periodic audit) so the hot Phase-4 forward path
    only pays O(1) write-trap + pagemap page-count soft-dirty scans (proportional to routed expert pages, or CRC32
    fallback when OS soft-dirty is unavailable) while even DMA D2H writes to pinned memory are caught with 100%
    byte coverage. On any mismatch, immediately detaches MoE-Suika AND derived GPU caches before raising
    :class:`MoESuikaPhaseBoundaryError`.
    """
    from .moe_suika import MoESuikaPhaseBoundaryError

    modules_checked = 0
    experts_checked = 0
    for _, mod in _iter_pinned_modules(model):
        st: _ModuleMoESuikaState | None = getattr(mod, "_ablator_moe_suika", None)
        if st is None:
            continue
        modules_checked += 1
        first_pname = next(iter(st.param_versions), None)
        n_e = int(mod._parameters[first_pname].shape[0]) if (first_pname and first_pname in mod._parameters) else 0
        all_eids = list(range(n_e))
        mutation_reason = st.verify_weights_unmutated(mod, all_eids, full_crc=True)
        if mutation_reason is not None:
            _invalidate_moe_suika_and_derived_caches(model, module=mod, reason=mutation_reason)
            raise MoESuikaPhaseBoundaryError(
                f"MoE-Suika freshness audit detected authoritative BF16 weight mutation ({mutation_reason}). "
                "MoE-Suika and all derived resident expert caches have been invalidated and detached (issue #1416).",
                phase="phase3",
                reason=mutation_reason,
            )
        experts_checked += sum(len(v) for v in st.expert_crc32s.values())
    return {"ok": True, "modules_checked": modules_checked, "experts_checked": experts_checked}


def _moe_suika_routed_forward(
    module: Any,
    suika_state: _ModuleMoESuikaState,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    state: dict[str, Any],
    device: torch.device,
    count: int,
    hot_pool: _ModuleHotExperts | None,
    anchor_slot: _LayerAnchorSlot | None,
) -> Any:
    """Phase-4 MoE-Suika routed forward transferring ONLY compressed sidecars and decoding BF16 on ``device``."""
    picked_t = torch.unique(top_k_index)
    picked_t = picked_t[(picked_t >= 0) & (picked_t < count)]
    n_picked = int(picked_t.numel())
    picked_ids = picked_t.tolist() if n_picked > 0 else []

    # Freshness check: write-trap + orig._version + pagemap page-count soft-dirty scan (or CRC32 when
    # verify_on_forward=True or soft-dirty tracking is unavailable).
    mutation_reason = suika_state.verify_weights_unmutated(
        module, picked_ids, full_crc=suika_state.verify_on_forward
    )
    if mutation_reason is not None:
        from .moe_suika import MoESuikaPhaseBoundaryError

        owner_model = suika_state.model_ref() if callable(suika_state.model_ref) else None
        if owner_model is not None and not any(m is module for _, m in _iter_pinned_modules(owner_model)):
            owner_model = None
        _invalidate_moe_suika_and_derived_caches(owner_model, module=module, reason=mutation_reason)
        raise MoESuikaPhaseBoundaryError(
            f"Authoritative BF16 weight mutation detected while Phase-4 MoE-Suika was active ({mutation_reason}). "
            "MoE-Suika and all derived resident expert caches have been invalidated and detached so subsequent "
            "forwards read authoritative BF16 weights (issue #1416).",
            phase="phase3",
            reason=mutation_reason,
        )

    hot_slot_map = hot_pool.hot_slot_map if (hot_pool is not None and hot_pool.n_hot > 0) else None
    has_anchor = anchor_slot is not None and bool(anchor_slot.buffers)
    anchor_eid = anchor_slot.anchor_expert_id if has_anchor else None

    held: dict[str, Any] = {}
    had_num_experts = hasattr(module, "num_experts")
    saved_num_experts = getattr(module, "num_experts", None)

    if n_picked == 0:
        _record_execution_path(module, f"moe_suika_{suika_state.mode}")
        return torch.zeros(hidden_states.shape, dtype=hidden_states.dtype, device=device)

    try:
        dev_hidden = hidden_states.to(device)
        dev_args = tuple(a.to(device) if torch.is_tensor(a) else a for a in args)

        for p_idx, pname in enumerate(state["names"]):
            source = module._parameters[pname]
            held[pname] = source
            buf = torch.empty((n_picked, *source.shape[1:]), dtype=source.dtype, device=device)
            for dst, eid in enumerate(picked_ids):
                if hot_slot_map is not None and eid in hot_slot_map and hot_pool is not None:
                    buf[dst].copy_(hot_pool.resident[pname][hot_slot_map[eid]], non_blocking=False)
                    if p_idx == 0:
                        suika_state.hot_or_anchor_hits += 1
                elif has_anchor and eid == anchor_eid and anchor_slot is not None and pname in anchor_slot.buffers:
                    buf[dst].copy_(anchor_slot.buffers[pname][0], non_blocking=False)
                    if p_idx == 0:
                        suika_state.hot_or_anchor_hits += 1
                else:
                    restored = suika_state.restore_expert_tensor(pname, eid, device)
                    buf[dst].copy_(restored, non_blocking=False)
            module._parameters[pname] = torch.nn.Parameter(buf, requires_grad=False)

        remap = torch.empty(count, dtype=top_k_index.dtype, device=device)
        remap[picked_t] = torch.arange(n_picked, dtype=top_k_index.dtype, device=device)
        in_range = (top_k_index >= 0) & (top_k_index < count)
        fwd_index = torch.where(
            in_range,
            remap[top_k_index.clamp(0, count - 1)],
            torch.where(
                top_k_index == count,
                torch.full_like(top_k_index, n_picked),
                top_k_index,
            ),
        )
        if had_num_experts:
            module.num_experts = n_picked
        _record_execution_path(module, f"moe_suika_{suika_state.mode}")
        return module._ablator_forward(dev_hidden, fwd_index, *dev_args, **kwargs)
    finally:
        if had_num_experts:
            module.num_experts = saved_num_experts
        for pname, source in held.items():
            module._parameters[pname] = source


def _estimate_trunk_bytes_by_residency(
    model: Any,
    pinned_modules: list[tuple[str, Any]],
) -> tuple[int, dict[torch.device, int], int]:
    """Return ``(total_trunk_bytes, resident_cuda_trunk_by_dev, offloaded_or_cpu_trunk_bytes)``.

    Uses ``id(p)`` (and non-zero ``data_ptr()`` for non-meta tied weights) so offloaded ``meta`` parameters
    whose ``data_ptr() == 0`` are never collapsed together, and separates already-resident CUDA parameters from
    offloaded CPU/meta parameters so live CUDA free-VRAM guards never double-count resident trunk weights.
    """
    if not hasattr(model, "named_parameters"):
        return 0, {}, 0
    expert_param_ids: set[int] = set()
    expert_param_ptrs: set[int] = set()
    for _, mod in pinned_modules:
        for p in mod.parameters(recurse=False):
            expert_param_ids.add(id(p))
            if p.device.type != "meta":
                ptr = int(p.data_ptr())
                if ptr != 0:
                    expert_param_ptrs.add(ptr)

    # Identify tied meta params via `accelerate` tied_params_map or shared Parameter object (`id(p)`).
    seen_ids: set[int] = set()
    seen_real_ptrs: set[int] = set()
    total = 0
    resident_by_dev: dict[torch.device, int] = {}
    offloaded_bytes = 0

    for _, p in model.named_parameters():
        pid = id(p)
        if pid in expert_param_ids or pid in seen_ids:
            continue
        seen_ids.add(pid)
        if p.device.type != "meta":
            ptr = int(p.data_ptr())
            if ptr != 0:
                if ptr in expert_param_ptrs or ptr in seen_real_ptrs:
                    continue
                seen_real_ptrs.add(ptr)
        nbytes = int(p.numel() * p.element_size())
        total += nbytes
        if p.device.type == "cuda":
            resident_by_dev[p.device] = resident_by_dev.get(p.device, 0) + nbytes
        else:
            offloaded_bytes += nbytes
    return total, resident_by_dev, offloaded_bytes


def _estimate_non_expert_trunk_bytes(model: Any, pinned_modules: list[tuple[str, Any]]) -> int:
    """Estimate total non-expert parameter bytes on ``model`` (excluding pinned routed expert modules)."""
    total, _, _ = _estimate_trunk_bytes_by_residency(model, pinned_modules)
    return total


def disable_moe_suika_offload(
    model: Any,
    *,
    clear_record: bool = True,
    invalidated: bool = False,
    invalidation_reason: str | None = None,
) -> dict[str, int]:
    """Detach and release Phase-4 MoE-Suika device drafts, pinned payload slabs, and device perm caches (issue #1416)."""
    from . import moe_suika

    disabled = 0
    released_bytes = 0
    had_pending_mutation = False
    touched_devs: set[torch.device] = set()
    pinned_mods = _iter_pinned_modules(model)
    has_derived_caches = (not invalidated) and (
        any(
            getattr(m, "_ablator_hot", None) is not None
            or getattr(m, "_ablator_anchor", None) is not None
            or getattr(m, "_ablator_graph_runner", None) is not None
            for _, m in pinned_mods
        )
        or any(
            getattr(pool, "prefetched", None) is not None
            for pool in (getattr(model, "_ablator_staging_pools", None) or {}).values()
            if pool is not None
        )
    )
    for _, mod in pinned_mods:
        st: _ModuleMoESuikaState | None = getattr(mod, "_ablator_moe_suika", None)
        if st is not None:
            if has_derived_caches and not had_pending_mutation:
                st.latch_if_soft_dirty(fallback_crc=True, check_stale_epoch=True)
            if st.has_pending_mutation():
                had_pending_mutation = True
            touched_devs.add(st.device)
            released_bytes += st.release()
            mod._ablator_moe_suika = None
            disabled += 1
    for dev in touched_devs:
        released_bytes += moe_suika.clear_device_permutation_cache(dev)
    # If a trapped mutation was already pending when disable() ran, discard derived resident GPU caches too so
    # subsequent forwards never serve stale hot/anchor/graph copies (#1416).
    if had_pending_mutation and not invalidated:
        clear_hot_experts(model)
        clear_anchor_slots(model)
        disable_two_split_cuda_graph(model, clear_record=False)
        for pool in (getattr(model, "_ablator_staging_pools", None) or {}).values():
            if pool is not None:
                pool.clear_prefetch()
    if clear_record:
        if hasattr(model, "_ablator_moe_suika_record"):
            delattr(model, "_ablator_moe_suika_record")
    elif hasattr(model, "_ablator_moe_suika_record") and isinstance(model._ablator_moe_suika_record, dict):
        model._ablator_moe_suika_record["enabled"] = False
        if invalidated:
            model._ablator_moe_suika_record["invalidated"] = True
            model._ablator_moe_suika_record["invalidation_reason"] = invalidation_reason
        elif disabled > 0:
            model._ablator_moe_suika_record["released"] = True
    return {"modules": disabled, "released_bytes": int(released_bytes)}


def reset_moe_suika_stats(model: Any) -> None:
    """Reset live MoE-Suika H2D transfer and restore counters across all enabled modules (issue #1416)."""
    for _, mod in _iter_pinned_modules(model):
        st: _ModuleMoESuikaState | None = getattr(mod, "_ablator_moe_suika", None)
        if st is not None:
            st.reset_stats()


def get_moe_suika_stats(model: Any) -> dict[str, Any]:
    """Aggregate live MoE-Suika actual H2D bytes, sidecar payload bytes, restore counts, and SHA-256 checks."""
    enabled_modules = 0
    actual_cuda_h2d = 0
    sidecar_payload_bytes = 0
    uncompressed_restored = 0
    experts_restored = 0
    hot_or_anchor_hits = 0
    sha256_passed = 0
    restore_s = 0.0
    w4_draft_bytes = 0
    sidecar_bytes = 0
    payload_slab_bytes = 0
    uncompressed_bytes = 0
    modes: set[str] = set()
    layouts: set[str] = set()
    residencies: set[str] = set()
    backends: set[str] = set()

    for _, mod in _iter_pinned_modules(model):
        st: _ModuleMoESuikaState | None = getattr(mod, "_ablator_moe_suika", None)
        if st is None:
            continue
        enabled_modules += 1
        actual_cuda_h2d += int(st.actual_cuda_h2d_bytes)
        sidecar_payload_bytes += int(st.sidecar_payload_bytes)
        uncompressed_restored += int(st.uncompressed_bf16_bytes_restored)
        experts_restored += int(st.experts_restored)
        hot_or_anchor_hits += int(st.hot_or_anchor_hits)
        sha256_passed += int(st.sha256_checks_passed)
        restore_s += float(st.restore_seconds_total)
        w4_draft_bytes += int(st.w4_draft_bytes)
        sidecar_bytes += int(st.compressed_sidecar_bytes)
        payload_slab_bytes += int(st.payload_slab_bytes)
        uncompressed_bytes += int(st.uncompressed_bf16_bytes)
        modes.add(st.mode)
        layouts.add(st.layout)
        residencies.add(st.draft_residency)
        backends.add(st.decode_backend)

    is_cuda = residencies == {"cuda"}
    effective_transfer = actual_cuda_h2d if is_cuda else sidecar_payload_bytes
    bytes_saved = uncompressed_restored - effective_transfer
    reduction_ratio = (bytes_saved / float(uncompressed_restored)) if uncompressed_restored > 0 else 0.0
    return {
        "enabled_modules": enabled_modules,
        "modes": sorted(modes),
        "layouts": sorted(layouts),
        "draft_residencies": sorted(residencies),
        "decode_backends": sorted(backends),
        "baseline_kind": "routed_cold_bf16_equivalent",
        "w4_draft_bytes": w4_draft_bytes,
        "compressed_sidecar_bytes": sidecar_bytes,
        "payload_slab_bytes": payload_slab_bytes,
        "uncompressed_bf16_bytes": uncompressed_bytes,
        "actual_cuda_h2d_bytes": actual_cuda_h2d,
        "sidecar_payload_bytes": sidecar_payload_bytes,
        "uncompressed_bf16_bytes_restored": uncompressed_restored,
        "baseline_bf16_h2d_bytes": uncompressed_restored,
        "suika_h2d_bytes": effective_transfer,
        "h2d_bytes_saved": bytes_saved,
        "h2d_reduction_ratio": round(reduction_ratio, 6),
        "experts_restored": experts_restored,
        "hot_or_anchor_hits": hot_or_anchor_hits,
        "sha256_checks_passed": sha256_passed,
        "restore_seconds_total": round(restore_s, 6),
    }


def get_moe_suika_record(model: Any) -> dict[str, Any] | None:
    """Return a deep copy of the recorded Phase-4 MoE-Suika configuration, probe, and guard provenance."""
    rec = getattr(model, "_ablator_moe_suika_record", None)
    if rec is None:
        return None
    out = copy.deepcopy(rec)
    out["stats"] = get_moe_suika_stats(model)
    return out


def _normalize_exec_device(raw_dev: Any) -> torch.device | None:
    """Normalize an offload hook / device_map target to a concrete ``torch.device`` (None for meta/disk)."""
    if raw_dev is None:
        return None
    if isinstance(raw_dev, int):
        return torch.device(f"cuda:{raw_dev}")
    if isinstance(raw_dev, str):
        s = raw_dev.strip().lower()
        if s in ("", "meta", "disk"):
            return None
        if s.isdigit():
            return torch.device(f"cuda:{int(s)}")
        d = torch.device(raw_dev)
    elif isinstance(raw_dev, torch.device):
        d = raw_dev
    else:
        return None
    if d.type == "meta":
        return None
    if d.type == "cuda" and d.index is None:
        return torch.device("cuda:0")
    return d


def _hook_exec_device(hook: Any) -> torch.device | None:
    """Resolve an execution device from an Accelerate hook or nested ``SequentialHook``."""
    if hook is None:
        return None
    d = _normalize_exec_device(getattr(hook, "execution_device", None))
    if d is not None:
        return d
    nested = getattr(hook, "hooks", None)
    if nested is not None:
        for sub_h in nested:
            d = _hook_exec_device(sub_h)
            if d is not None:
                return d
    return None


def _module_exec_device(mod: Any) -> torch.device | None:
    """Resolve the execution device of a decoder/attention module across hooks, pinned metadata, and parameters."""
    if mod is None:
        return None
    d = _hook_exec_device(getattr(mod, "_hf_hook", None))
    if d is not None:
        return d
    p_st = getattr(mod, "_ablator_pinned", None)
    if isinstance(p_st, dict):
        d = _normalize_exec_device(p_st.get("device"))
        if d is not None:
            return d
    if hasattr(mod, "modules"):
        for sub in mod.modules():
            d = _hook_exec_device(getattr(sub, "_hf_hook", None))
            if d is not None:
                return d
    if hasattr(mod, "parameters"):
        for p in mod.parameters():
            d = _normalize_exec_device(p.device)
            if d is not None:
                return d
    if hasattr(mod, "buffers"):
        for b in mod.buffers():
            d = _normalize_exec_device(b.device)
            if d is not None:
                return d
    return None


def _find_decoder_layers(model: Any) -> tuple[str, list[Any]] | None:
    """Locate the ordered text-decoder layer sequence across VLM-wrapped and CausalLM HuggingFace layouts."""
    from .edit.weights import text_decoder_layers

    prefix, layers = text_decoder_layers(model)
    if prefix is not None and layers:
        return prefix, layers
    for fallback_prefix, seq in (
        ("transformer.h", getattr(getattr(model, "transformer", None), "h", None)),
        ("gpt_neox.layers", getattr(getattr(model, "gpt_neox", None), "layers", None)),
    ):
        if isinstance(seq, (torch.nn.ModuleList, list, tuple)) and len(seq) > 0:
            return fallback_prefix, list(seq)
    return None


def _attribute_kv_cache_bytes_by_device(
    model: Any,
    total_kv_bytes: int,
    ordered_devs: list[torch.device],
    by_device: dict[torch.device, list[tuple[str, Any]]],
    *,
    max_seq_len: int,
) -> dict[torch.device, int]:
    """Attribute ``total_kv_bytes`` across multi-GPU devices using actual attention-layer placement & hybrid
    ``layer_types``/``sliding_window`` weights.

    Falls back to proportional expert-module counts when no text decoder layers are discovered, when total KV
    attention weight is zero, or when no placed attention layer matches any MoE execution device.
    """
    if total_kv_bytes <= 0:
        return dict.fromkeys(ordered_devs, 0)
    if len(ordered_devs) == 1:
        return {ordered_devs[0]: int(total_kv_bytes)}

    num_eligible = sum(len(v) for v in by_device.values())
    found = _find_decoder_layers(model)
    if found is not None:
        prefix, layers = found
        cfg = getattr(model, "config", None)
        cfg = getattr(cfg, "text_config", None) or cfg
        layer_types = getattr(cfg, "layer_types", None) if cfg is not None else None
        sliding_window = getattr(cfg, "sliding_window", None) if cfg is not None else None
        dmap = getattr(model, "hf_device_map", None)
        eff_seq = max(1, int(max_seq_len)) if max_seq_len > 0 else 1

        weight_by_dev: dict[torch.device, int] = {}
        total_w = 0
        unplaced_w = 0
        for idx, layer in enumerate(layers):
            if isinstance(layer_types, (list, tuple)) and idx < len(layer_types):
                ltype = str(layer_types[idx]).lower()
                if "full_attention" in ltype or ltype == "attention":
                    w = eff_seq
                elif "sliding" in ltype:
                    w = max(1, min(eff_seq, int(sliding_window))) if sliding_window else eff_seq
                else:
                    # conv / linear_attention / mamba layers do not grow a KV cache.
                    continue
            else:
                w = eff_seq

            attn_mod = (
                getattr(layer, "self_attn", None)
                or getattr(layer, "attn", None)
                or getattr(layer, "attention", None)
            )
            attn_dev = _module_exec_device(attn_mod) if attn_mod is not None else None
            if attn_dev is None:
                attn_dev = _module_exec_device(layer)
            if attn_dev is None and isinstance(dmap, dict):
                for key in (
                    f"{prefix}.{idx}.self_attn",
                    f"{prefix}.{idx}.attn",
                    f"{prefix}.{idx}.attention",
                    f"{prefix}.{idx}",
                ):
                    if key in dmap:
                        attn_dev = _normalize_exec_device(dmap[key])
                        if attn_dev is not None:
                            break
            total_w += w
            if attn_dev is not None:
                weight_by_dev[attn_dev] = weight_by_dev.get(attn_dev, 0) + w
            else:
                unplaced_w += w

        if total_w > 0 and any(d in weight_by_dev for d in ordered_devs):
            out: dict[torch.device, int] = {}
            for dev in ordered_devs:
                dev_w = float(weight_by_dev.get(dev, 0))
                if unplaced_w > 0 and num_eligible > 0:
                    dev_w += unplaced_w * (len(by_device[dev]) / float(num_eligible))
                out[dev] = math.ceil(total_kv_bytes * (dev_w / float(total_w))) if dev_w > 0.0 else 0
            return out

    return {
        dev: math.ceil(total_kv_bytes * len(by_device[dev]) / num_eligible)
        for dev in ordered_devs
    }


def _estimate_h0_for_model(eligible: list[tuple[str, Any]]) -> tuple[float, str]:
    """Derive ``cache_hit_rate_h0`` strictly from actual resident hot/anchor expert caches (0.0 when none active)."""
    total_experts = 0
    resident_experts = 0
    for _, mod in eligible:
        state = mod._ablator_pinned
        num_e = int(mod._parameters[state["names"][0]].shape[0])
        total_experts += num_e
        res_ids: set[int] = set()
        hot = getattr(mod, "_ablator_hot", None)
        if hot is not None and hot.n_hot > 0:
            res_ids.update(hot.hot_ids)
        anchor = getattr(mod, "_ablator_anchor", None)
        if anchor is not None and anchor.buffers:
            res_ids.add(int(anchor.anchor_expert_id))
        resident_experts += len(res_ids)

    if total_experts > 0 and resident_experts > 0:
        return min(0.95, resident_experts / float(total_experts)), "estimated_from_resident_cache"
    return 0.0, "no_resident_expert_cache"


def enable_moe_suika_offload(
    model: Any,
    *,
    phase: str | None = None,
    stage: str | None = None,
    editing_active: bool = False,
    mutable_weights: bool = False,
    weights_frozen: bool = True,
    layout: str = "marlin_g128",
    scale_dtype: str | None = None,
    mode: str = "auto",
    cache_hit_rate_h0: float | None = None,
    pcie_bandwidth_bps: float | None = None,
    r_io_threshold: float = 1.0,
    total_vram_bytes: int | None = None,
    available_vram_bytes: int | None = None,
    trunk_bytes: int | None = None,
    kv_cache_bytes: int | None = None,
    headroom_bytes: int | None = None,
    trunk_already_resident: bool | None = None,
    available_host_ram_bytes: int | None = None,
    host_headroom_bytes: int | None = None,
    batch_size: int = 1,
    max_seq_len: int = 16384,
    enforce_vram_budget: bool = True,
    enforce_host_ram_budget: bool = True,
    require_net_speedup: bool | None = None,
    verify_sha256: bool = True,
    verify_on_forward: bool = False,
    sidecar_dir: str | os.PathLike[str] | None = None,
    reuse_sidecars: bool = True,
    free_vram_fn: Any = None,
    host_ram_fn: Any = None,
    measure_pcie_bw_fn: Any = None,
    measure_decode_fn: Any = None,
    measure_verify_fn: Any = None,
    pin_alloc_bytes_fn: Any = None,
) -> dict[str, Any]:
    """Opt-in Phase-4-only MoE-Suika lossless BF16 compressed expert offload on pinned MoE modules (issue #1416).

    1. Enforces the strict frozen post-edit Phase-4 boundary (refuses Phase 3 / editing / mutable weights with
       ``MoESuikaPhaseBoundaryError``).
    2. Checks BOTH per-device GPU VRAM budget (excluding already-resident trunk/staging when querying free+cached
       CUDA VRAM, while accounting for MoE-Suika permutation cache and decode workspace) AND Host RAM budget
       (walking the process cgroup hierarchy + tracking actual single-slab sidecar allocations).
    3. When ``mode="auto"``, runs the startup probe on the real execution backend. With ``require_net_speedup=True``
       (default in ``mode="auto"``), automatically falls back to ``standard_bf16_offload`` when decode latency
       exceeds H2D transfer savings (``b_x/B + t_x >= b_BF16/B``).
    4. Uploads compact W4 drafts ``(Q, S)`` directly to each module's execution device (CUDA VRAM on GPU hosts)
       and packs each module's compressed residual payloads into ONE contiguous pinned host slab (eliminating
       duplicate copies and per-expert allocator power-of-two rounding).
    5. In production deployments, pass a persistent ``sidecar_dir`` generated offline so startup reuses verified
       ``(sidecar, w4draft)`` artifacts instead of re-encoding online.
    6. Builds transactionally: any mid-build error rolls back every partial device draft and perm cache cleanly.
    """
    from pathlib import Path

    from . import moe_suika

    # 1. Strict Phase-4-only boundary check (ALWAYS runs first, hard refusal on violations).
    boundary = moe_suika.require_phase4_boundary(
        phase=phase,
        stage=stage,
        editing_active=editing_active,
        mutable_weights=mutable_weights,
        weights_frozen=weights_frozen,
        model=model,
    )

    norm_layout = str(layout).strip().lower()
    if norm_layout not in moe_suika.SUPPORTED_LAYOUTS:
        raise ValueError(f"Unsupported layout {layout!r}; expected one of {moe_suika.SUPPORTED_LAYOUTS}")
    norm_mode = str(mode).strip().lower()
    if norm_mode not in ("auto", *moe_suika.SUPPORTED_FORMATS):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'auto' or one of {moe_suika.SUPPORTED_FORMATS}")
    eff_require_net_speedup = (norm_mode == "auto") if require_net_speedup is None else bool(require_net_speedup)

    disable_moe_suika_offload(model, clear_record=True)

    pinned = _iter_pinned_modules(model)
    eligible: list[tuple[str, Any]] = []
    skipped_modules: dict[str, str] = {}
    by_device: dict[torch.device, list[tuple[str, Any]]] = {}
    draft_bytes_by_dev: dict[torch.device, int] = {}
    perm_shapes_by_dev: dict[torch.device, set[tuple[int, ...]]] = {}
    max_expert_bytes_by_dev: dict[torch.device, int] = {}
    max_module_bf16_bytes_by_dev: dict[torch.device, int] = {}
    total_bf16_bytes = 0
    max_single_expert_bf16_bytes = 0

    for name, mod in pinned:
        state = mod._ablator_pinned
        dtypes = {mod._parameters[p].dtype for p in state["names"]}
        if dtypes != {torch.bfloat16}:
            skipped_modules[name] = f"non_bf16_dtype({sorted(str(d) for d in dtypes)})"
            continue
        eligible.append((name, mod))
        dev = state["device"]
        by_device.setdefault(dev, []).append((name, mod))
        dev_draft_b = draft_bytes_by_dev.get(dev, 0)
        dev_shapes = perm_shapes_by_dev.setdefault(dev, set())
        mod_bf16_bytes = 0
        for pname in state["names"]:
            p = mod._parameters[pname]
            num_e = int(p.shape[0])
            exp_shape = tuple(int(d) for d in p.shape[1:])
            per_e_numel = int(p[0].numel()) if num_e > 0 else 0
            per_e_bytes = per_e_numel * 2
            dev_shapes.add(exp_shape)
            max_single_expert_bf16_bytes = max(max_single_expert_bf16_bytes, per_e_bytes)
            max_expert_bytes_by_dev[dev] = max(max_expert_bytes_by_dev.get(dev, 0), per_e_bytes)
            total_bf16_bytes += num_e * per_e_bytes
            mod_bf16_bytes += num_e * per_e_bytes
            dev_draft_b += num_e * moe_suika.estimate_w4_draft_bytes(per_e_numel, layout=norm_layout)
        draft_bytes_by_dev[dev] = dev_draft_b
        max_module_bf16_bytes_by_dev[dev] = max(max_module_bf16_bytes_by_dev.get(dev, 0), mod_bf16_bytes)

    if not eligible:
        rec = {
            "rule": "moe_suika_phase4_offload_v1",
            "reference": "arXiv:2612.32217",
            "enabled": False,
            "phase_boundary": boundary,
            "layout": norm_layout,
            "selected_mode": "standard_bf16_offload",
            "fallback_mode": "standard_bf16_offload",
            "reason": "no_eligible_bf16_pinned_expert_modules",
            "modules": 0,
            "skipped_modules": skipped_modules,
            "vram_budget": None,
            "host_ram_budget": None,
            "probe": None,
            "experts_encoded": 0,
            "expert_tensors_encoded": 0,
            "experts_verified": 0,
            "sha256_all_match": None,
        }
        model._ablator_moe_suika_record = rec
        return rec

    # 2a. Per-device GPU VRAM budget guard (zero double-counting of resident trunk/staging + Suika workspace!).
    total_trunk_auto, resident_cuda_trunk_by_dev, offloaded_trunk_auto = _estimate_trunk_bytes_by_residency(
        model, pinned
    )
    eff_headroom = (
        moe_suika.DEFAULT_VRAM_HEADROOM_BYTES if headroom_bytes is None else int(headroom_bytes)
    )
    pools_map = getattr(model, "_ablator_staging_pools", None) or {}
    ordered_devs = sorted(by_device.keys(), key=str)
    per_device_vram: dict[str, dict[str, Any]] = {}
    failing_vram: dict[str, Any] | None = None
    first_dev = ordered_devs[0]
    live_free_query = total_vram_bytes is None and available_vram_bytes is None
    if kv_cache_bytes is None:
        total_kv_bytes = int(estimate_kv_cache_bytes(model, batch_size=batch_size, max_seq_len=max_seq_len))
    else:
        total_kv_bytes = moe_suika._validate_non_negative_int(kv_cache_bytes, "kv_cache_bytes")
    kv_by_device = _attribute_kv_cache_bytes_by_device(
        model, total_kv_bytes, ordered_devs, by_device, max_seq_len=max_seq_len
    )

    for dev_idx, dev in enumerate(ordered_devs):
        pool_d = pools_map.get(dev)
        dev_staging = int(pool_d.total_bytes) if pool_d is not None else 0
        # Attribute trunk accurately to its resident device (or device 0 for offloaded/explicit planning trunk).
        if trunk_bytes is not None:
            dev_trunk = int(trunk_bytes) if dev_idx == 0 else 0
            dev_trunk_resident = bool(trunk_already_resident) if trunk_already_resident is not None else False
        elif live_free_query and dev.type == "cuda":
            # Free+cached CUDA VRAM ALREADY reflects resident CUDA trunk & allocated staging buffers!
            dev_trunk = offloaded_trunk_auto if dev_idx == 0 else 0
            dev_trunk_resident = bool(trunk_already_resident) if trunk_already_resident is not None else False
        else:
            dev_trunk = resident_cuda_trunk_by_dev.get(dev, 0) + (offloaded_trunk_auto if dev_idx == 0 else 0)
            if dev_trunk == 0 and dev_idx == 0:
                dev_trunk = total_trunk_auto
            dev_trunk_resident = bool(trunk_already_resident) if trunk_already_resident is not None else False

        dev_staging_already = bool(live_free_query and dev.type == "cuda" and dev_staging > 0)
        # Account for MoE-Suika device workspace: shared int32 DevicePermutation cache + worst-case routed output
        # buffer + compact/parallel on-device decode temporaries (~32x single expert BF16 bytes, empirically ~30x
        # measured peak delta on CUDA with vectorized PyTorch int32 RNE decode).
        perm_cache_bytes = sum(
            (math.prod(sh) if sh else 1) * (4 if (math.prod(sh) if sh else 1) < (1 << 31) else 8) * 2
            for sh in perm_shapes_by_dev.get(dev, set())
        )
        decode_tmp_bytes = max_expert_bytes_by_dev.get(dev, 0) * 32
        routed_out_bytes = max_module_bf16_bytes_by_dev.get(dev, 0)
        dev_workspace = int(perm_cache_bytes + decode_tmp_bytes + routed_out_bytes)

        # Attribute KV-cache VRAM by attention-layer placement & hybrid layer_types (fallback: expert count) (#1416).
        dev_kv = kv_by_device[dev]
        vc = moe_suika.check_moe_suika_vram_budget(
            w4_draft_bytes=draft_bytes_by_dev[dev],
            total_vram_bytes=total_vram_bytes,
            available_vram_bytes=available_vram_bytes,
            trunk_bytes=dev_trunk,
            kv_cache_bytes=dev_kv,
            staging_bytes=dev_staging,
            suika_workspace_bytes=dev_workspace,
            headroom_bytes=eff_headroom,
            trunk_already_resident=dev_trunk_resident,
            staging_already_allocated=dev_staging_already,
            model=None,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            device=dev,
            free_vram_fn=free_vram_fn,
        )
        per_device_vram[str(dev)] = vc
        if not vc["fits"] and failing_vram is None:
            failing_vram = vc

    primary_vram = dict(failing_vram if failing_vram is not None else per_device_vram[str(first_dev)])
    primary_vram["per_device"] = per_device_vram
    if enforce_vram_budget and failing_vram is not None:
        rec = {
            "rule": "moe_suika_phase4_offload_v1",
            "reference": "arXiv:2612.32217",
            "enabled": False,
            "phase_boundary": boundary,
            "layout": norm_layout,
            "selected_mode": "standard_bf16_offload",
            "fallback_mode": "standard_bf16_offload",
            "reason": str(failing_vram["reason"]),
            "modules": 0,
            "skipped_modules": skipped_modules,
            "vram_budget": primary_vram,
            "host_ram_budget": None,
            "probe": None,
            "experts_encoded": 0,
            "expert_tensors_encoded": 0,
            "experts_verified": 0,
            "sha256_all_match": None,
        }
        model._ablator_moe_suika_record = rec
        return rec

    # 2b. Host RAM pre-check (single contiguous payload slab per module + CPU drafts + host perm cache + peak copy).
    total_draft_est = sum(draft_bytes_by_dev.values())
    cuda_draft_est = sum(b for d, b in draft_bytes_by_dev.items() if d.type == "cuda")
    cpu_draft_est = total_draft_est - cuda_draft_est
    has_cuda_targets = any(d.type == "cuda" for d in by_device)
    # Only probe CUDA host-register when at least one eligible module targets CUDA (never init CUDA context on CPU!).
    has_host_reg = has_cuda_targets and _cuda_host_register_available()

    # Host-side StoragePermutation LRU cache holds 3 int64 arrays (perm, inv, group_ids_storage = 24 B/elem) per shape.
    all_unique_shapes: set[tuple[int, ...]] = set()
    for shapes_d in perm_shapes_by_dev.values():
        all_unique_shapes.update(shapes_d)
    est_perm_host_bytes = sum((math.prod(sh) if sh else 1) * 24 for sh in all_unique_shapes)

    def _est_slab_alloc_bytes(logical_bytes: int, dev: torch.device) -> int:
        if logical_bytes <= 0:
            return 0
        if pin_alloc_bytes_fn is not None:
            return max(logical_bytes, int(pin_alloc_bytes_fn(logical_bytes)))
        if dev.type == "cuda" and torch.cuda.is_available() and not has_host_reg:
            return _next_power_of_two(logical_bytes)
        return logical_bytes

    # Conservative pre-check at 0.80x BF16 per module (actual slab + peak copy re-verified per module in step 4).
    est_sidecar_bytes = 0
    max_est_mod_chunks = 0
    for _, mod in eligible:
        m_dev = mod._ablator_pinned["device"]
        m_bf16 = sum(
            int(mod._parameters[p].shape[0]) * int(mod._parameters[p][0].numel()) * 2
            for p in mod._ablator_pinned["names"]
            if int(mod._parameters[p].shape[0]) > 0
        )
        m_est_logical = math.ceil(m_bf16 * 0.80) + 4096
        est_sidecar_bytes += _est_slab_alloc_bytes(m_est_logical, m_dev)
        max_est_mod_chunks = max(max_est_mod_chunks, m_est_logical)
    est_temp_build_bytes = max(max_single_expert_bf16_bytes * 4, max_est_mod_chunks)
    eff_host_headroom = (
        moe_suika.DEFAULT_HOST_RAM_HEADROOM_BYTES if host_headroom_bytes is None else int(host_headroom_bytes)
    )
    host_ram_check = moe_suika.check_moe_suika_host_ram_budget(
        host_sidecar_bytes=est_sidecar_bytes,
        host_draft_bytes=cpu_draft_est,
        host_perm_cache_bytes=est_perm_host_bytes,
        temp_build_bytes=est_temp_build_bytes,
        headroom_bytes=eff_host_headroom,
        available_host_ram_bytes=available_host_ram_bytes,
        host_ram_fn=host_ram_fn,
    )
    if enforce_host_ram_budget and not host_ram_check["fits"]:
        rec = {
            "rule": "moe_suika_phase4_offload_v1",
            "reference": "arXiv:2612.32217",
            "enabled": False,
            "phase_boundary": boundary,
            "layout": norm_layout,
            "selected_mode": "standard_bf16_offload",
            "fallback_mode": "standard_bf16_offload",
            "reason": str(host_ram_check["reason"]),
            "modules": 0,
            "skipped_modules": skipped_modules,
            "vram_budget": primary_vram,
            "host_ram_budget": host_ram_check,
            "probe": None,
            "experts_encoded": 0,
            "expert_tensors_encoded": 0,
            "experts_verified": 0,
            "sha256_all_match": None,
        }
        model._ablator_moe_suika_record = rec
        return rec

    # 3. Resolve cache_hit_rate_h0 (from actual resident hot/anchor caches, 0.0 if none) & run startup probe.
    if cache_hit_rate_h0 is not None:
        eff_h0 = float(cache_hit_rate_h0)
        h0_source = "explicit"
    else:
        eff_h0, h0_source = _estimate_h0_for_model(eligible)

    probe_dict: dict[str, Any] | None = None
    net_speedup_verified = False
    soft_dirty_ok = _soft_dirty_tracking_available()
    if norm_mode == "auto" or eff_require_net_speedup:
        first_mod = eligible[0][1]
        first_pname = first_mod._ablator_pinned["names"][0]
        sample_w = first_mod._parameters[first_pname].data[0]
        # Measure actual forward freshness check cost (pagemap soft-dirty scan or CRC32 fallback when soft-dirty is
        # unavailable/sticky) scaled by 1/(1-h0) since hot/anchor hits also undergo routed freshness checks (#1416).
        def _measure_freshness_overhead(w_probe: Any) -> float:
            if measure_verify_fn is not None:
                return float(measure_verify_fn(w_probe))
            miss_scale = 1.0 / max(1.0 - float(eff_h0), 1e-3)
            base_w = getattr(w_probe, "_elem", w_probe)
            is_pinned_w = bool(getattr(base_w, "is_pinned", lambda: False)())
            if soft_dirty_ok and is_pinned_w:
                _, psize = _get_pagemap_fd_and_pagesize()
                n_b = int(base_w.numel() * base_w.element_size())
                if n_b <= 0:
                    return 0.0
                ptr_w = int(base_w.data_ptr())
                p0_w = ptr_w // psize
                npages_w = ((ptr_w + n_b - 1) // psize) - p0_w + 1
                # Empirically verify this pinned buffer's PTEs actually clear on clear_refs (catches allocators like
                # pinned_use_cuda_host_register:True where kernel pte_is_pinned() keeps soft-dirty permanently set).
                clears_cleanly = False
                if _reset_soft_dirty_refs() is not None:
                    clears_cleanly = _pages_have_soft_dirty(p0_w, npages_w) is False
                if clears_cleanly:
                    tf0 = time.perf_counter()
                    for _ in range(3):
                        _pages_have_soft_dirty(p0_w, npages_w)
                    per_scan = max((time.perf_counter() - tf0) / 3.0, 0.0)
                    return per_scan * miss_scale
            # Soft-dirty unavailable, pageable buffer (VMA VM_SOFTDIRTY), or pinned allocator whose PTEs do not clear
            # on clear_refs -> clean forwards run CRC32 content checks!
            tf0 = time.perf_counter()
            for _ in range(3):
                _expert_u16_crc32(w_probe)
            per_crc = max((time.perf_counter() - tf0) / 3.0, 0.0)
            return per_crc * miss_scale

        probe_res = moe_suika.probe_suika_codec_mode(
            sample_weights=sample_w,
            layout=norm_layout,
            scale_dtype=scale_dtype,
            cache_hit_rate_h0=eff_h0,
            h0_source=h0_source,
            pcie_bandwidth_bps=pcie_bandwidth_bps,
            threshold=r_io_threshold,
            device=first_dev,
            measure_pcie_bw_fn=measure_pcie_bw_fn,
            measure_decode_fn=measure_decode_fn,
            include_forward_verify_overhead=bool(verify_on_forward),
            measure_verify_fn=measure_verify_fn,
            forward_freshness_overhead_fn=(None if verify_on_forward else _measure_freshness_overhead),
            forced_mode=(None if norm_mode == "auto" else norm_mode),
        )
        probe_dict = probe_res.to_dict()
        if eff_require_net_speedup:
            net_speedup_verified = True
            if not probe_res.net_gain_positive:
                moe_suika.clear_device_permutation_cache(first_dev)
                rec = {
                    "rule": "moe_suika_phase4_offload_v1",
                    "reference": "arXiv:2612.32217",
                    "enabled": False,
                    "phase_boundary": boundary,
                    "layout": norm_layout,
                    "selected_mode": "standard_bf16_offload",
                    "fallback_mode": "standard_bf16_offload",
                    "reason": str(probe_res.fallback_reason or "slower_than_standard_bf16_offload"),
                    "net_speedup_verified": True,
                    "cache_hit_rate_h0": round(float(eff_h0), 6),
                    "h0_source": h0_source,
                    "modules": 0,
                    "skipped_modules": skipped_modules,
                    "vram_budget": primary_vram,
                    "host_ram_budget": host_ram_check,
                    "probe": probe_dict,
                    "experts_encoded": 0,
                    "expert_tensors_encoded": 0,
                    "experts_verified": 0,
                    "sha256_all_match": None,
                }
                model._ablator_moe_suika_record = rec
                return rec
            selected_mode = (
                probe_res.recommended_runtime_mode
                if (norm_mode == "auto" and probe_res.recommended_runtime_mode in moe_suika.SUPPORTED_FORMATS)
                else probe_res.selected_mode
            )
        else:
            selected_mode = probe_res.selected_mode
    else:
        selected_mode = norm_mode

    # 4. Transactionally build per-expert device-resident W4 drafts & ONE contiguous pinned payload slab per module.
    sidecar_root = Path(sidecar_dir) if sidecar_dir is not None else None
    built_pairs: list[tuple[Any, _ModuleMoESuikaState]] = []
    index_entries: list[dict[str, Any]] = []
    saved_sidecars = 0
    reused_sidecars = 0
    built_sidecars = 0
    total_draft_bytes = 0
    total_compressed_bytes = 0
    total_slab_bytes = 0
    total_uncompressed_bytes = 0
    total_experts_encoded = 0
    total_experts_verified = 0
    model_wref = weakref.ref(model)

    def _rollback_host_ram_fallback(
        host_check_dict: dict[str, Any],
        cur_staged: dict[str, list[tuple[Any, Any, int]]],
        cur_chunks: list[bytes],
    ) -> dict[str, Any]:
        cur_staged.clear()
        cur_chunks.clear()
        for _, partial_state in built_pairs:
            partial_state.release()
        for d_clr in ordered_devs:
            moe_suika.clear_device_permutation_cache(d_clr)
        rec_fb = {
            "rule": "moe_suika_phase4_offload_v1",
            "reference": "arXiv:2612.32217",
            "enabled": False,
            "phase_boundary": boundary,
            "layout": norm_layout,
            "selected_mode": "standard_bf16_offload",
            "fallback_mode": "standard_bf16_offload",
            "reason": str(host_check_dict["reason"]),
            "net_speedup_verified": net_speedup_verified,
            "modules": 0,
            "skipped_modules": skipped_modules,
            "vram_budget": primary_vram,
            "host_ram_budget": host_check_dict,
            "probe": probe_dict,
            "experts_encoded": 0,
            "expert_tensors_encoded": 0,
            "experts_verified": 0,
            "sha256_all_match": None,
        }
        model._ablator_moe_suika_record = rec_fb
        return rec_fb

    cur_slab_owner: _HostRegisteredSlab | None = None
    try:
        for name, mod in eligible:
            state = mod._ablator_pinned
            dev = state["device"]
            want_pin_payload = dev.type == "cuda" and torch.cuda.is_available()

            dev_perms: dict[str, Any] = {}
            param_versions: dict[str, int] = {}
            param_ptrs: dict[str, int] = {}
            expert_crc32s: dict[str, list[int]] = {}
            staged_entries: dict[str, list[tuple[Any, Any, int]]] = {}
            mod_payload_chunks: list[bytes] = []
            mod_chunks_bytes = 0
            mod_verified = 0
            mod_reused = 0
            mod_built = 0
            safe_mod = name.replace("/", "_").replace("..", "_")

            for pname in state["names"]:
                param = mod._parameters[pname]
                param_versions[pname] = int(param._version)
                param_ptrs[pname] = int(param.data_ptr())
                num_e = int(param.shape[0])
                expert_shape = tuple(int(d) for d in param.shape[1:])
                dev_perm = moe_suika.get_device_permutation(expert_shape, norm_layout, dev)
                dev_perms[pname] = dev_perm

                per_e_staged: list[tuple[Any, Any, int]] = []
                crcs_for_param: list[int] = []
                for eid in range(num_e):
                    expert_w = param.data[eid]
                    crcs_for_param.append(_expert_u16_crc32(expert_w))
                    tname = f"{name}.{pname}[{eid}]"
                    orig_u16, _, _ = moe_suika.bf16_to_raw_u16(expert_w)
                    orig_sha = moe_suika.sha256_bf16_u16(orig_u16)

                    sc_path = (
                        sidecar_root / f"{safe_mod}__{pname}__e{eid:04d}__{norm_layout}__{selected_mode}.suika"
                        if sidecar_root is not None
                        else None
                    )
                    dr_path = (
                        sidecar_root / f"{safe_mod}__{pname}__e{eid:04d}__{norm_layout}.w4draft"
                        if sidecar_root is not None
                        else None
                    )

                    encoded = None
                    draft = None
                    reused = False
                    if (
                        reuse_sidecars
                        and sc_path is not None
                        and dr_path is not None
                        and sc_path.is_file()
                        and dr_path.is_file()
                    ):
                        try:
                            cand_enc = moe_suika.load_sidecar(sc_path, verify_payload_sha256=True)
                            cand_dr = moe_suika.load_w4_draft(dr_path)
                            if (
                                cand_enc.format == selected_mode
                                and cand_enc.layout == norm_layout
                                and cand_enc.shape == expert_shape
                                and cand_enc.permutation_name == dev_perm.name
                                and cand_dr.permutation_name in (None, dev_perm.name)
                                and cand_enc.raw_bf16_sha256 == orig_sha
                                and cand_enc.draft_sha256 == cand_dr.draft_sha256
                                and (scale_dtype is None or cand_dr.scale_dtype == str(scale_dtype).lower())
                            ):
                                encoded = cand_enc
                                draft = cand_dr
                                reused = True
                        except moe_suika.MoESuikaIntegrityError:
                            encoded = None
                            draft = None

                    if encoded is None or draft is None:
                        encoded, draft = moe_suika.encode_bf16_residual(
                            expert_w,
                            fmt=selected_mode,
                            layout=norm_layout,
                            scale_dtype=scale_dtype,
                            tensor_name=tname,
                        )

                    raw_pay = encoded.payload
                    cand_chunks_bytes = mod_chunks_bytes + len(raw_pay)
                    if enforce_host_ram_budget:
                        # Enforce host RAM / cgroup budget incrementally per expert BEFORE accumulating an entire
                        # incompressible module's payload chunks in memory (#1416).
                        est_so_far_alloc = _est_slab_alloc_bytes(cand_chunks_bytes, dev)
                        inc_host_check = moe_suika.check_moe_suika_host_ram_budget(
                            host_sidecar_bytes=total_slab_bytes + est_so_far_alloc,
                            host_draft_bytes=cpu_draft_est,
                            host_perm_cache_bytes=est_perm_host_bytes,
                            temp_build_bytes=max(max_single_expert_bf16_bytes * 4, cand_chunks_bytes),
                            headroom_bytes=eff_host_headroom,
                            available_host_ram_bytes=host_ram_check["budget_bytes"],
                        )
                        if not inc_host_check["fits"]:
                            del raw_pay, encoded, draft
                            per_e_staged.clear()
                            return _rollback_host_ram_fallback(inc_host_check, staged_entries, mod_payload_chunks)

                    if not reused:
                        mod_built += 1
                        built_sidecars += 1
                        if sc_path is not None and dr_path is not None:
                            moe_suika.save_sidecar(sc_path, encoded)
                            moe_suika.save_w4_draft(dr_path, draft)
                            saved_sidecars += 1
                    else:
                        mod_reused += 1
                        reused_sidecars += 1

                    dev_draft = moe_suika.upload_w4_draft_to_device(draft, dev)
                    meta_only = encoded.without_payload()
                    mod_payload_chunks.append(raw_pay)
                    mod_chunks_bytes = cand_chunks_bytes
                    per_e_staged.append((dev_draft, meta_only, len(raw_pay)))

                    if sc_path is not None and dr_path is not None:
                        index_entries.append(
                            {
                                "tensor_name": tname,
                                "sidecar": sc_path.name,
                                "draft": dr_path.name,
                                "layout": norm_layout,
                                "format": selected_mode,
                                "raw_bf16_sha256": meta_only.raw_bf16_sha256,
                                "draft_sha256": meta_only.draft_sha256,
                                "reused": reused,
                            }
                        )
                staged_entries[pname] = per_e_staged
                expert_crc32s[pname] = crcs_for_param

            # Allocate ONE contiguous host slab pinned via cudaHostRegister (exact size, zero power-of-two bloat).
            mod_slab_len = sum(len(c) for c in mod_payload_chunks)
            est_mod_alloc = _est_slab_alloc_bytes(mod_slab_len, dev)

            if enforce_host_ram_budget:
                # Re-check cumulative actual host slab bytes + simultaneous mod_payload_chunks copy peak against
                # the pre-allocation available host RAM snapshot (prevents OOM during slab allocation & copy).
                actual_host_check = moe_suika.check_moe_suika_host_ram_budget(
                    host_sidecar_bytes=total_slab_bytes + est_mod_alloc,
                    host_draft_bytes=cpu_draft_est,
                    host_perm_cache_bytes=est_perm_host_bytes,
                    temp_build_bytes=mod_slab_len,
                    headroom_bytes=eff_host_headroom,
                    available_host_ram_bytes=host_ram_check["budget_bytes"],
                )
                if not actual_host_check["fits"]:
                    return _rollback_host_ram_fallback(actual_host_check, staged_entries, mod_payload_chunks)

            max_fb_peak: int | None = None
            if enforce_host_ram_budget:
                rem_budget = (
                    int(host_ram_check["budget_bytes"])
                    - total_slab_bytes
                    - cpu_draft_est
                    - est_perm_host_bytes
                    - eff_host_headroom
                )
                max_fb_peak = max(0, rem_budget)

            slab_owner = _allocate_host_payload_slab(
                mod_payload_chunks,
                want_pin=want_pin_payload,
                try_host_register=has_host_reg,
                max_fallback_peak_bytes=max_fb_peak,
                pin_alloc_bytes_fn=pin_alloc_bytes_fn,
            )
            cur_slab_owner = slab_owner
            if slab_owner.register_failed:
                # Switch remaining modules to conservative power-of-two estimation immediately.
                has_host_reg = False
            if slab_owner.fallback_over_budget or (
                enforce_host_ram_budget and slab_owner.allocated_bytes > est_mod_alloc
            ):
                post_alloc_check = moe_suika.check_moe_suika_host_ram_budget(
                    host_sidecar_bytes=total_slab_bytes + slab_owner.allocated_bytes,
                    host_draft_bytes=cpu_draft_est,
                    host_perm_cache_bytes=est_perm_host_bytes,
                    temp_build_bytes=(mod_slab_len if slab_owner.fallback_over_budget else 0),
                    headroom_bytes=eff_host_headroom,
                    available_host_ram_bytes=host_ram_check["budget_bytes"],
                )
                if slab_owner.fallback_over_budget or not post_alloc_check["fits"]:
                    slab_owner.release()
                    cur_slab_owner = None
                    return _rollback_host_ram_fallback(post_alloc_check, staged_entries, mod_payload_chunks)

            payload_slab = slab_owner.tensor
            assert payload_slab is not None
            entries: dict[str, list[tuple[Any, Any, torch.Tensor]]] = {}
            slab_pos = 0
            for pname, per_e_staged in staged_entries.items():
                param = mod._parameters[pname]
                dev_perm = dev_perms[pname]
                per_e_list: list[tuple[Any, Any, torch.Tensor]] = []
                for eid, (dev_draft, meta_only, pay_len) in enumerate(per_e_staged):
                    pay_slice = payload_slab[slab_pos : slab_pos + pay_len]
                    slab_pos += pay_len
                    if verify_sha256:
                        restored_t, _ = moe_suika.restore_bf16_tensor_on_device(
                            meta_only,
                            dev_draft,
                            payload_host=pay_slice,
                            dev_perm=dev_perm,
                            verify_sha256=True,
                        )
                        restored_u16, _, _ = moe_suika.bf16_to_raw_u16(restored_t)
                        orig_u16_check, _, _ = moe_suika.bf16_to_raw_u16(param.data[eid])
                        if restored_u16.tobytes() != orig_u16_check.tobytes():
                            raise moe_suika.MoESuikaIntegrityError(
                                f"MoE-Suika on-device build verification failed 16-bit equality on {name}.{pname}[{eid}]"
                            )
                        mod_verified += 1
                    per_e_list.append((dev_draft, meta_only, pay_slice))
                entries[pname] = per_e_list
            staged_entries.clear()

            mod_state = _ModuleMoESuikaState(
                model_ref=model_wref,
                module_name=name,
                device=dev,
                layout=norm_layout,
                mode=selected_mode,
                verify_on_forward=verify_on_forward,
                entries=entries,
                slab_owner=slab_owner,
                dev_perms=dev_perms,
                param_versions=param_versions,
                param_ptrs=param_ptrs,
                expert_crc32s=expert_crc32s,
                reused_sidecars=mod_reused,
                built_sidecars=mod_built,
            )
            mod_state.experts_verified = mod_verified
            mod_state.sha256_all_match = (
                True if (verify_sha256 and mod_verified == mod_state.experts_encoded) else None
            )
            built_pairs.append((mod, mod_state))
            cur_slab_owner = None

            total_draft_bytes += mod_state.w4_draft_bytes
            total_compressed_bytes += mod_state.compressed_sidecar_bytes
            total_slab_bytes += mod_state.payload_slab_bytes
            total_uncompressed_bytes += mod_state.uncompressed_bf16_bytes
            total_experts_encoded += mod_state.experts_encoded
            total_experts_verified += mod_verified

        if sidecar_root is not None and index_entries:
            idx_path = sidecar_root / f"sidecar_index__{norm_layout}__{selected_mode}.json"
            moe_suika._atomic_write_bytes(
                idx_path,
                json.dumps(
                    {
                        "schema_version": 1,
                        "layout": norm_layout,
                        "format": selected_mode,
                        "entries": index_entries,
                    },
                    indent=2,
                    sort_keys=True,
                ).encode("utf-8"),
            )

        # Commit atomically once EVERY module built & verified cleanly, arming O(1) write-trap + MMU soft-dirty guards.
        for mod, mod_state in built_pairs:
            pool = getattr(mod, "_ablator_staging", None)
            if pool is not None:
                pool.clear_prefetch()
            mod_state.install_guarded_params(mod)
            mod._ablator_moe_suika = mod_state
        _arm_soft_dirty_tracking([st for _, st in built_pairs])
    except BaseException:
        if cur_slab_owner is not None:
            cur_slab_owner.release()
        for mod_p, partial_state in built_pairs:
            partial_state.release()
            if getattr(mod_p, "_ablator_moe_suika", None) is partial_state:
                mod_p._ablator_moe_suika = None
        for d_clr in ordered_devs:
            moe_suika.clear_device_permutation_cache(d_clr)
        raise

    total_numel = total_uncompressed_bytes // 2
    avg_bpw = (total_compressed_bytes * 8.0 / total_numel) if total_numel > 0 else 0.0
    h2d_red = (
        1.0 - (total_compressed_bytes / float(total_uncompressed_bytes))
        if total_uncompressed_bytes > 0
        else 0.0
    )
    residencies = sorted({st.draft_residency for _, st in built_pairs})
    backends = sorted({st.decode_backend for _, st in built_pairs})
    sha_status: bool | None = (
        True if (verify_sha256 and total_experts_verified == total_experts_encoded and total_experts_encoded > 0) else None
    )

    rec = {
        "rule": "moe_suika_phase4_offload_v1",
        "reference": "arXiv:2612.32217",
        "enabled": True,
        "invalidated": False,
        "phase_boundary": boundary,
        "layout": norm_layout,
        "selected_mode": selected_mode,
        "fallback_mode": None,
        "reason": "enabled_phase4_moe_suika",
        "net_speedup_verified": net_speedup_verified,
        "draft_residency": residencies[0] if len(residencies) == 1 else "mixed",
        "decode_backend": backends[0] if len(backends) == 1 else "mixed",
        "cache_hit_rate_h0": round(float(eff_h0), 6),
        "h0_source": h0_source,
        "modules": len(built_pairs),
        "skipped_modules": skipped_modules,
        "vram_budget": primary_vram,
        "host_ram_budget": host_ram_check,
        "probe": probe_dict,
        "w4_draft_bytes": int(total_draft_bytes),
        "compressed_sidecar_bytes": int(total_compressed_bytes),
        "payload_slab_bytes": int(total_slab_bytes),
        "uncompressed_bf16_bytes": int(total_uncompressed_bytes),
        "average_bpw": round(avg_bpw, 4),
        "h2d_reduction_ratio": round(h2d_red, 6),
        "experts_encoded": int(total_experts_encoded),
        "expert_tensors_encoded": int(total_experts_encoded),
        "experts_verified": int(total_experts_verified),
        "sha256_all_match": sha_status,
        "verify_on_forward": bool(verify_on_forward),
        "saved_sidecars": int(saved_sidecars),
        "reused_sidecars": int(reused_sidecars),
        "built_sidecars": int(built_sidecars),
        "sidecar_dir": (None if sidecar_root is None else str(sidecar_root)),
    }
    model._ablator_moe_suika_record = rec
    return rec
