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

import inspect
import math
import os
import sys
import types
from typing import Any

import torch

ENV = "ABULATOR_EXPERT_OFFLOAD"
STAGING_MB_ENV = "ABULATOR_EXPERT_OFFLOAD_STAGING_MB"
HOT_MB_ENV = "ABULATOR_EXPERT_OFFLOAD_HOT_MB"
PROMOTE_NON_EXPERTS_ENV = "ABULATOR_PROMOTE_OFFLOADED_NON_EXPERTS"
NON_EXPERT_RESERVE_MB_ENV = "ABULATOR_NON_EXPERT_RESERVE_MB"
MODES = ("hook", "pinned", "pageable")
NUM_STAGING_SLOTS = 2
STAGING_ALIGN_BYTES = 256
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

        def _onload_weights(self, module):
            self.tied_pointers_to_remove = set()
            execution_device = normalize_dev(self.execution_device)
            is_accel = (
                execution_device is not None
                and str(execution_device) not in ("cpu", "meta")
                and getattr(execution_device, "type", None) not in ("cpu", "meta")
            )

            for name, _ in named_module_tensors(
                module,
                include_buffers=self.offload_buffers,
                recurse=self.place_submodules,
                remove_non_persistent=True,
            ):
                value = self.weights_map[name]
                fp16_statistics = self._maybe_get_fp16_statistics(name, value)

                if name in self.tied_params_names and value.data_ptr() not in self.tied_params_map:
                    self.tied_params_map[value.data_ptr()] = {}

                if (
                    value is not None
                    and self.tied_params_map is not None
                    and value.data_ptr() in self.tied_params_map
                    and execution_device not in self.tied_params_map[value.data_ptr()]
                ):
                    self.tied_pointers_to_remove.add((value.data_ptr(), execution_device))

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

        def _offload_weights(self, module):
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
    for module in model.modules():
        hook = getattr(module, "_hf_hook", None)
        if hook is None:
            continue
        if isinstance(hook, fast_cls):
            already += 1
            continue
        if isinstance(hook, AlignDevicesHook) and getattr(hook, "offload", False):
            module._hf_hook = fast_cls.from_existing(hook)
            patched += 1
            continue
        if isinstance(hook, SequentialHook):
            new_hooks = []
            changed = False
            for sub in hook.hooks:
                if isinstance(sub, fast_cls):
                    already += 1
                    new_hooks.append(sub)
                elif isinstance(sub, AlignDevicesHook) and getattr(sub, "offload", False):
                    new_hooks.append(fast_cls.from_existing(sub))
                    patched += 1
                    changed = True
                else:
                    new_hooks.append(sub)
            if changed:
                hook.hooks = tuple(new_hooks)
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


def pin_offloaded_experts(
    model,
    *,
    pin: bool = True,
    max_staging_bytes: int | None = None,
    track_frequencies: bool | None = None,
    promote_non_experts: bool | None = None,
    non_expert_max_bytes: int | None = None,
    non_expert_reserve_bytes: int | None = None,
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

    budget_bytes = _resolve_max_staging_bytes(max_staging_bytes)
    per_slot_cap = (budget_bytes // NUM_STAGING_SLOTS) & ~(STAGING_ALIGN_BYTES - 1)
    # Disable per-forward frequency scatter_add_ when hot-expert pool is explicitly disabled (HOT_MB=0, issue #1190).
    effective_track_freq = (not is_hot_pool_disabled()) if track_frequencies is None else bool(track_frequencies)

    modules = _offloaded_experts(model)
    mode = "pinned" if pin else "pageable"
    pinned_bytes = 0
    max_expert_param_bytes = 0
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
            max_expert_param_bytes = max(max_expert_param_bytes, nbytes)
            module_aligned_bytes += _align_up(nbytes)
        remove_hook_from_module(module)
        for pname, param in held.items():
            module._parameters[pname] = param
        count = next(iter(held.values())).shape[0]
        module._ablator_orig_hook = hook
        module._ablator_pinned = {"device": device, "names": list(held)}
        module._ablator_full_aligned_bytes = int(module_aligned_bytes)
        module._ablator_module_name = name
        module._ablator_freq_counts = torch.zeros(count, dtype=torch.int64, device=device)
        module._ablator_freq_enabled = effective_track_freq
        module._ablator_hot = None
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

    promoted = (
        promote_offloaded_non_experts(
            model,
            max_bytes=non_expert_max_bytes,
            reserve_bytes=non_expert_reserve_bytes,
        )
        if _should_promote_non_experts(promote_non_experts)
        else {"promoted_modules": 0, "promoted_bytes": 0, "skipped_modules": 0, "budget_bytes": 0}
    )
    hook_patch = patch_offload_hooks(model)

    return {"mode": mode, "modules": len(modules), "pinned_bytes": int(pinned_bytes) if pin else 0,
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
            "named_by": (f"{ENV}={mode}: the offloaded fused experts are held in "
                         f"{'pinned' if pin else 'pageable'} CPU memory and only the experts the router picked are "
                         "copied to the GPU before each forward (issue #763, #1071, #1111, #1112, #1189)")}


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
        hot: _ModuleHotExperts | None = getattr(mod, "_ablator_hot", None)
        if hot is not None:
            pool = getattr(mod, "_ablator_staging", None)
            copy_stream = pool.copy_stream if pool is not None else None
            released_bytes += hot.release(copy_stream=copy_stream)
            mod._ablator_hot = None
            cleared += 1
    return {"modules": cleared, "released_bytes": int(released_bytes)}


def invalidate_hot_experts(model, module: Any = None) -> dict[str, int]:
    """Invalidate (drop) GPU-resident hot-expert buffers so subsequent forwards read CPU weights (issue #1112)."""
    return clear_hot_experts(model, module=module)


def sync_hot_experts(model, module: Any = None) -> dict[str, int]:
    """Refresh GPU-resident hot-expert slices in-place from authoritative CPU weights (issue #1112).

    Called automatically after weight edits (`edit/weights.py`) and `WeightUndo.restore()` so GPU-resident copies
    can never go stale.
    """
    synced_modules = 0
    synced_experts = 0
    synced_bytes = 0
    for _, mod in _select_target_modules(model, module):
        hot: _ModuleHotExperts | None = getattr(mod, "_ablator_hot", None)
        if hot is not None and hot.n_hot > 0:
            pool = getattr(mod, "_ablator_staging", None)
            copy_stream = pool.copy_stream if pool is not None else None
            synced_bytes += hot.sync_from(mod, copy_stream=copy_stream)
            synced_modules += 1
            synced_experts += hot.n_hot
    return {"modules": synced_modules, "hot_experts": synced_experts, "synced_bytes": int(synced_bytes)}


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


def unpin_offloaded_experts(model) -> dict[str, int]:
    """Restore patched expert forwards/offload hooks and release all staging buffers, hot-expert pools, frequency
    counters, and CUDA streams/events (issue #1111, #1112)."""
    from accelerate.hooks import add_hook_to_module

    released_bytes = clear_hot_experts(model)["released_bytes"]
    seen_pools: set[int] = set()
    unpinned_modules = 0

    for module in model.modules():
        pool = getattr(module, "_ablator_staging", None)
        if pool is not None:
            if id(pool) not in seen_pools:
                seen_pools.add(id(pool))
                released_bytes += pool.release()
            delattr(module, "_ablator_staging")
        for attr in ("_ablator_hot", "_ablator_freq_counts", "_ablator_freq_enabled",
                     "_ablator_module_name", "_ablator_full_aligned_bytes"):
            if hasattr(module, attr):
                delattr(module, attr)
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
    for attr in ("_ablator_hot_auto_populated", "_ablator_hot_pool_record"):
        if hasattr(model, attr):
            delattr(model, attr)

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


def _routed_forward(self, hidden_states, top_k_index, *args, **kwargs):
    """Copy the routed experts' rows into GPU buffers for this forward and run the module's own forward on them.

    - Uses GPU-resident hot-expert slices when populated via `populate_hot_experts` (issue #1112):
      - All-hot fast path (when not under autograd on grad-requiring inputs): binds resident GPU tensors directly
        with zero H2D/D2D copies and zero staging allocation.
      - Mixed hot+cold path: copies only cold experts via H2D from CPU and hot experts via D2D from the resident
        pool into a compact buffer in exact ascending expert-ID order.
    - Uses a pre-allocated per-device ping-pong staging pool when available, falling back to `torch.empty` if a
      slice exceeds the slot capacity or staging is disabled (issue #1111).
    - On CUDA devices, H2D copies are enqueued on a dedicated `copy_stream` immediately after routed indices are
      resolved so DMA overlaps with `compute_stream` input transfers and index remapping, synchronized via
      per-slot ready/done `torch.cuda.Event`s before compute reads and before a ping-pong slot is reused.
    - When nearly all experts are cold and routed (`n_cold * 4 >= count * 3`), copy the full tensor in one
      contiguous DMA transfer instead of issuing per-expert `copy_` calls (issue #1071).
    - Otherwise, allocate/slice a compact `(len(picked), ...)` buffer, copy contiguous index runs, and remap
      `top_k_index` to `0..len(picked)-1` so GPU buffer VRAM scales with the routed experts rather than all experts.
    """
    state = self._ablator_pinned
    device = state["device"]
    pool: _DeviceStagingPool | None = getattr(self, "_ablator_staging", None)
    hot_pool: _ModuleHotExperts | None = getattr(self, "_ablator_hot", None)
    top_k_index = top_k_index.to(device)
    if top_k_index.is_floating_point():
        raise TypeError(f"{type(self).__name__} was handed floating-point values where the router's expert indices "
                        "go, so the routed rows cannot be read (issue #763)")
    count = self._parameters[state["names"][0]].shape[0]

    # Lightweight zero-sync per-expert routing frequency accumulation (issue #1112).
    freq_counts = getattr(self, "_ablator_freq_counts", None)
    if freq_counts is not None and getattr(self, "_ablator_freq_enabled", True):
        flat_idx = top_k_index.reshape(-1)
        in_range_f = (flat_idx >= 0) & (flat_idx < count)
        freq_counts.scatter_add_(0, flat_idx.clamp(0, count - 1).to(torch.int64), in_range_f.to(torch.int64))

    picked_t = torch.unique(top_k_index)
    picked_t = picked_t[(picked_t >= 0) & (picked_t < count)]
    n_picked = int(picked_t.numel())

    # When autograd is active on grad-requiring inputs, ops may save weight buffers for backward; fall back to
    # dedicated per-forward allocations so subsequent ping-pong forwards or in-place hot-pool syncs cannot
    # overwrite saved weights.
    needs_autograd_lifetime = torch.is_grad_enabled() and (
        hidden_states.requires_grad
        or any(torch.is_tensor(a) and a.requires_grad for a in args)
        or any(torch.is_tensor(v) and v.requires_grad for v in kwargs.values())
    )

    hot_slot_map = hot_pool.hot_slot_map if (hot_pool is not None and hot_pool.n_hot > 0) else None
    if hot_slot_map is not None and n_picked > 0:
        picked_ids = picked_t.tolist()
        cold_dst_runs, hot_dst_runs = _split_hot_cold_runs(picked_ids, hot_slot_map)
        n_cold = sum(hi - lo for _, lo, hi in cold_dst_runs)
    else:
        picked_ids = None
        cold_dst_runs = []
        hot_dst_runs = []
        n_cold = n_picked

    # All-hot fast path: every picked expert is already resident on `device` and autograd does not need a private
    # weight snapshot -> bind resident tensors directly with zero copies and zero staging overhead.
    all_hot_direct = (
        hot_pool is not None
        and hot_pool.n_hot > 0
        and n_picked > 0
        and n_cold == 0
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
            return self._ablator_forward(dev_hidden, forward_index, *dev_args, **kwargs)
        finally:
            if had_num_experts:
                self.num_experts = saved_num_experts
            for pname, source in held.items():
                self._parameters[pname] = source

    # Strict bulk-copy condition (issue #1190): only copy the full expert tensor in one contiguous DMA when
    # no hot pool is active, >= 93.75% of experts (15/16) are cold & routed, and the full module fits inside
    # the staging slot (or 100% are routed when staging is disabled). Avoids transferring unselected experts
    # (+33% wasted PCIe at the old 75% threshold) and avoids overflowing staging into `torch.empty`.
    full_aligned_bytes = getattr(self, "_ablator_full_aligned_bytes", None)
    if full_aligned_bytes is None:
        full_aligned_bytes = sum(
            _align_up(self._parameters[p].numel() * self._parameters[p].element_size()) for p in state["names"]
        )
    if pool is not None and pool.slot_bytes > 0:
        fits_bulk_staging = full_aligned_bytes <= pool.slot_bytes
    else:
        fits_bulk_staging = n_cold >= count
    use_bulk = (
        hot_slot_map is None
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
    use_cuda_stream = device.type == "cuda" and pool is not None and pool.copy_stream is not None
    compute_stream = torch.cuda.current_stream(device) if use_cuda_stream else None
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
                if hot_slot_map is not None and hot_pool is not None:
                    # Cold experts: H2D from CPU pinned/pageable source.
                    for dst_start, lo, hi in cold_dst_runs:
                        width = hi - lo
                        buffer[dst_start:dst_start + width].copy_(source.data[lo:hi], non_blocking=True)
                    # Hot experts: D2D from GPU-resident pool (no PCIe H2D copy).
                    res = hot_pool.resident[pname]
                    for dst_start, lo, hi in hot_dst_runs:
                        width = hi - lo
                        buffer[dst_start:dst_start + width].copy_(res[lo:hi], non_blocking=True)
                else:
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
