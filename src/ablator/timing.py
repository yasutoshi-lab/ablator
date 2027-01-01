"""Per-step compute timing, GPU provenance, offload recording (issue #947),
and Lightspeed benchmark/kernel measurement distortion defenses (Zhao, 2026, arXiv:2612.37458; issue #1419).

Records wall-clock UTC timestamps, monotonic elapsed seconds, GPU model/count,
GPU-hours, and offload status for each pipeline step (`extract`, `edit`, `eval`,
`heal`, `export`, etc.) into `manifest.yaml`, and provides Lightspeed timing,
clock-monitoring, numerical correctness, silent-downcast canary, and device-state
isolation primitives.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import datetime
import glob
import hashlib
import math
import os
import random
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any


def utc_now_iso() -> str:
    """Current UTC timestamp in ISO-8601 format (seconds precision)."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _nonneg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = int(value)
    except (TypeError, ValueError):
        return None
    return out if out >= 0 else None


def _parse_cuda_index(device: str | None) -> int | None:
    """Return explicit CUDA device index for strings like 'cuda:1', else None."""
    if not device:
        return None
    text = str(device).strip().lower()
    if text.startswith("cuda:"):
        tail = text.split(":", 1)[1].strip()
        try:
            idx = int(tail)
            return idx if idx >= 0 else None
        except ValueError:
            return None
    return None


def _cuda_indices_from_model(model: Any) -> tuple[list[int], bool]:
    """Infer `(cuda_indices, placement_known)` for `model`."""
    if model is None:
        return [], False
    indices: set[int] = set()
    dev_map = getattr(model, "hf_device_map", None)
    if isinstance(dev_map, Mapping) and dev_map:
        for val in dev_map.values():
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                indices.add(val)
            elif isinstance(val, str):
                parsed = _parse_cuda_index(val)
                if parsed is not None:
                    indices.add(parsed)
                elif val.strip().lower() == "cuda":
                    indices.add(0)
        return sorted(indices), True
    # Single-device model without hf_device_map: inspect first parameter/buffer device.
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        try:
            first_param = next(iter(params_fn()), None)
        except Exception:  # noqa: BLE001
            first_param = None
        if first_param is not None:
            dev = getattr(first_param, "device", None)
            dev_type = getattr(dev, "type", None)
            if dev_type == "cuda":
                idx = getattr(dev, "index", None)
                return [int(idx) if isinstance(idx, int) and idx >= 0 else 0], True
            if isinstance(dev_type, str) and dev_type:
                return [], True
    model_dev = getattr(model, "device", None)
    dev_type = getattr(model_dev, "type", None)
    if dev_type == "cuda":
        idx = getattr(model_dev, "index", None)
        return [int(idx) if isinstance(idx, int) and idx >= 0 else 0], True
    if isinstance(dev_type, str) and dev_type:
        return [], True
    return [], False


def detect_gpu_provenance(
    device: str | None = None,
    *,
    model: Any = None,
    models: Sequence[Any] | None = None,
    devices: Sequence[str | None] | None = None,
) -> dict[str, Any]:
    """Safely detect GPU model name and active GPU count for compute accounting (issue #947).

    Guards `torch.cuda.device_count() > 0` and catches `RuntimeError` (and related
    errors) so CPU-only environments or tests that monkeypatch
    `torch.cuda.is_available = lambda: True` with `device_count() == 0` never crash.

    Counts distinct GPUs actually used across `model`/`models` (via `hf_device_map` or
    parameter device) or requested by `device`/`devices` (`cuda` / `cuda:N` counts as
    1 GPU per distinct device rather than all visible GPUs on a multi-GPU host).
    """
    all_models: list[Any] = []
    if model is not None:
        all_models.append(model)
    if models is not None:
        all_models.extend(m for m in models if m is not None)

    all_devices: list[str] = []
    if device is not None and str(device).strip():
        all_devices.append(str(device).strip().lower())
    if devices is not None:
        for d in devices:
            if d is not None and str(d).strip():
                all_devices.append(str(d).strip().lower())

    model_indices_set: set[int] = set()
    all_models_known = bool(all_models)
    for m in all_models:
        m_indices, m_known = _cuda_indices_from_model(m)
        model_indices_set.update(m_indices)
        if not m_known:
            all_models_known = False
    model_indices = sorted(model_indices_set)

    if all_devices and all(d == "cpu" for d in all_devices) and not model_indices:
        return {"gpu_model": None, "gpu_count": 0}

    try:
        import torch
    except ImportError:
        return {"gpu_model": None, "gpu_count": 0}

    try:
        available = bool(torch.cuda.is_available())
    except (RuntimeError, AssertionError, OSError, AttributeError):
        return {"gpu_model": None, "gpu_count": 0}
    if not available:
        return {"gpu_model": None, "gpu_count": 0}

    try:
        total_count = int(torch.cuda.device_count())
    except (RuntimeError, AssertionError, OSError, AttributeError, ValueError):
        return {"gpu_model": None, "gpu_count": 0}
    if total_count <= 0:
        return {"gpu_model": None, "gpu_count": 0}

    explicit_indices: set[int] = set()
    has_unindexed_cuda = False
    has_auto = False
    for d in all_devices:
        parsed = _parse_cuda_index(d)
        if parsed is not None:
            explicit_indices.add(parsed if parsed < total_count else 0)
        elif d == "cuda":
            has_unindexed_cuda = True
        elif d != "cpu":
            has_auto = True

    valid_model_indices = {i for i in model_indices if 0 <= i < total_count}
    if valid_model_indices or explicit_indices or has_unindexed_cuda:
        active_indices = set(valid_model_indices) | set(explicit_indices)
        if has_unindexed_cuda and (not all_models or not all_models_known):
            try:
                cur = int(torch.cuda.current_device())
                active_indices.add(cur if 0 <= cur < total_count else 0)
            except (RuntimeError, AssertionError, OSError, AttributeError, ValueError):
                active_indices.add(0)
        ordered = sorted(active_indices)
        idx = ordered[0] if ordered else 0
        gpu_count = len(ordered) if ordered else 1
    elif all_models_known and not valid_model_indices:
        # Every inspected model resides on CPU (or non-CUDA) and no explicit CUDA device was requested.
        return {"gpu_model": None, "gpu_count": 0}
    elif has_auto or not all_devices:
        idx = 0
        gpu_count = total_count
    else:
        return {"gpu_model": None, "gpu_count": 0}

    gpu_model: str | None = None
    try:
        name = torch.cuda.get_device_name(idx)
        gpu_model = str(name) if name else None
    except (RuntimeError, AssertionError, OSError, AttributeError, ValueError):
        gpu_model = None

    return {"gpu_model": gpu_model, "gpu_count": gpu_count}


def detect_offload_enabled(
    *,
    model: Any = None,
    args: Any = None,
    max_memory: Any = None,
    device: str | None = None,
) -> bool:
    """Infer whether CPU/disk weight or expert offloading was active for this step."""
    dev_text = str(device).strip().lower() if device is not None else ""

    # 1. Model-level offload indicators (accelerate hf_device_map, offload pinning, expert offload)
    has_concrete_gpu_only_map = False
    if model is not None:
        dev_map = getattr(model, "hf_device_map", None)
        if isinstance(dev_map, Mapping) and dev_map:
            vals = {str(v).strip().lower() for v in dev_map.values()}
            if "disk" in vals:
                return True
            if "cpu" in vals:
                has_non_cpu = any(v != "cpu" for v in vals)
                if has_non_cpu or dev_text != "cpu":
                    return True
            else:
                has_concrete_gpu_only_map = True
        pin_rec = getattr(model, "_ablator_offload_pin", None)
        if isinstance(pin_rec, Mapping):
            if pin_rec.get("pinned") is True or (_nonneg_int(pin_rec.get("maps_read")) or 0) > 0:
                return True
        if getattr(model, "_ablator_expert_offload", None) or getattr(model, "expert_offload_enabled", False):
            return True

    # 2. Explicit max_memory mapping with CPU/disk entries (only when no concrete GPU-only device map)
    if not has_concrete_gpu_only_map and isinstance(max_memory, Mapping) and max_memory:
        keys = {str(k).strip().lower() for k in max_memory}
        if "cpu" in keys or "disk" in keys:
            return True

    # 3. CLI / config args indicating offload
    if args is not None:
        for attr in ("expert_offload", "offload", "cpu_offload", "offload_experts", "offload_to_cpu"):
            val = getattr(args, attr, None)
            if isinstance(val, bool) and val:
                return True
            if isinstance(val, str) and val.strip().lower() not in ("", "none", "false", "0", "off"):
                return True
        arg_max_mem = getattr(args, "max_memory", None)
        if isinstance(arg_max_mem, Mapping) and arg_max_mem:
            keys = {str(k).strip().lower() for k in arg_max_mem}
            if "cpu" in keys or "disk" in keys:
                return True

    return False


def compute_gpu_hours(elapsed_seconds: float | None, gpu_count: int | None) -> float:
    """Compute GPU-hours as `elapsed_seconds * gpu_count / 3600.0` (0.0 on CPU)."""
    elapsed = _finite_float(elapsed_seconds)
    count = _nonneg_int(gpu_count)
    if elapsed is None or count is None or elapsed <= 0.0 or count <= 0:
        return 0.0
    return float(elapsed) * float(count) / 3600.0


class StepTimer:
    """Monotonic wall-clock timer for one pipeline step (issue #947)."""

    def __init__(self, step: str, *, device: str | None = None) -> None:
        self.step = str(step)
        self.device = device
        self.started_at = utc_now_iso()
        self._t0 = time.perf_counter()

    def finish(
        self,
        *,
        model: Any = None,
        models: Sequence[Any] | None = None,
        args: Any = None,
        max_memory: Any = None,
        device: str | None = None,
        devices: Sequence[str | None] | None = None,
        gpu_model: str | None = None,
        gpu_count: int | None = None,
        offload_enabled: bool | None = None,
        include_gpu_clock_state: bool = False,
        clock_device_index: int = 0,
        clock_query_runner: Callable[..., Any] | None = None,
        harness_locked_clocks: bool | None = None,
    ) -> dict[str, Any]:
        """Stop the timer and return the canonical timing + GPU/offload provenance dict."""
        elapsed = max(0.0, float(time.perf_counter() - self._t0))
        finished_at = utc_now_iso()
        eff_device = device if device is not None else self.device
        if gpu_model is None or gpu_count is None:
            prov = detect_gpu_provenance(eff_device, model=model, models=models, devices=devices)
            resolved_model = prov["gpu_model"] if gpu_model is None else gpu_model
            resolved_count = prov["gpu_count"] if gpu_count is None else max(0, int(gpu_count))
        else:
            resolved_model = gpu_model
            resolved_count = max(0, int(gpu_count))

        if offload_enabled is not None:
            resolved_offload = bool(offload_enabled)
        else:
            all_models = [m for m in ([model, *(models or ())] if models is not None else [model]) if m is not None]
            if all_models:
                resolved_offload = any(
                    detect_offload_enabled(model=m, args=args, max_memory=max_memory, device=eff_device)
                    for m in all_models
                )
            else:
                resolved_offload = detect_offload_enabled(
                    model=None, args=args, max_memory=max_memory, device=eff_device
                )
        gpu_hours = compute_gpu_hours(elapsed, resolved_count)
        ram_snap = _ram_limit_snapshot()
        bs_fb = _batch_size_fallback_snapshot(self.step)
        resolved_batch_size = _resolved_step_batch_size(args, bs_fb)
        out: dict[str, Any] = {
            "started_at": self.started_at,
            "finished_at": finished_at,
            "elapsed_seconds": round(elapsed, 6),
            "gpu_model": resolved_model,
            "gpu_count": resolved_count,
            "gpu_hours": round(gpu_hours, 8),
            "offload_enabled": resolved_offload,
            # Why run.sh turned the offload on after the whole model did not fit on the GPU (issue #1349); None when
            # the run did not fall back.
            "offload_fallback": _offload_fallback_reason(),
            # The weight budget the retry loaded with (ABULATOR_MAX_MEMORY as run.sh exported it); None without one.
            "offload_fallback_max_memory": (os.environ.get("ABULATOR_MAX_MEMORY") or None)
            if _offload_fallback_reason() else None,
            # Step-down --batch-size fallback history propagated from run.sh (issue #1492); None when inactive.
            "batch_size_fallback": bs_fb,
            # Process-wide cgroup v2 RAM limit propagated from run.sh (issue #1488); None when unset.
            "ram_limit_bytes": ram_snap["limit_bytes"],
            "ram_limit_source": ram_snap["source"],
            "ram_swap_allowed": ram_snap["swap_allowed"],
        }
        if resolved_batch_size is not None:
            out["batch_size"] = resolved_batch_size
        if include_gpu_clock_state:
            out["gpu_clock_state"] = capture_gpu_clock_state(
                clock_device_index,
                query_runner=clock_query_runner,
                harness_locked_clocks=harness_locked_clocks,
            )
        return out


def _offload_fallback_reason() -> str | None:
    from .cuda_oom import offload_fallback_reason

    return offload_fallback_reason()


def _ram_limit_snapshot() -> dict[str, Any]:
    from .cuda_oom import ram_limit_info

    return ram_limit_info()


def _batch_size_fallback_snapshot(step: str) -> dict[str, Any] | None:
    from .event_log import batch_size_fallback_info

    return batch_size_fallback_info(step)


def _resolved_step_batch_size(args: Any, bs_fb: dict[str, Any] | None) -> int | str | None:
    if bs_fb is not None and isinstance(bs_fb.get("final_batch_size"), int):
        return int(bs_fb["final_batch_size"])
    if args is None:
        return None
    raw = getattr(args, "batch_size", None)
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    return text


def record_step_timing(
    manifest: dict[str, Any],
    step: str,
    timing: Mapping[str, Any],
) -> dict[str, Any]:
    """Store per-step timing in `manifest['timings'][step]` and aggregate all executions in `manifest['compute']`."""
    step_name = str(step)
    entry = dict(timing)
    timings = manifest.get("timings")
    if not isinstance(timings, dict):
        timings = {}
        manifest["timings"] = timings

    existing_compute = manifest.get("compute") if isinstance(manifest.get("compute"), Mapping) else {}
    existing_execs = existing_compute.get("executions")
    if isinstance(existing_execs, list):
        executions: list[dict[str, Any]] = [dict(e) for e in existing_execs if isinstance(e, Mapping)]
    else:
        # Seed from any pre-existing per-step records before appending this execution.
        executions = [
            {"step": str(sname), **dict(rec)}
            for sname, rec in timings.items()
            if isinstance(rec, Mapping)
        ]

    timings[step_name] = entry
    executions.append({"step": step_name, **entry})

    total_elapsed = 0.0
    total_gpu_hours = 0.0
    gpu_model: str | None = None
    max_gpu_count = 0
    any_offload = False
    for rec in executions:
        el = _finite_float(rec.get("elapsed_seconds"))
        if el is not None and el >= 0.0:
            total_elapsed += el
        gh = _finite_float(rec.get("gpu_hours"))
        if gh is not None and gh >= 0.0:
            total_gpu_hours += gh
        if gpu_model is None and rec.get("gpu_model"):
            gpu_model = str(rec["gpu_model"])
        gc = _nonneg_int(rec.get("gpu_count"))
        if gc is not None and gc > max_gpu_count:
            max_gpu_count = gc
        if rec.get("offload_enabled") is True:
            any_offload = True

    steps_summary: dict[str, dict[str, Any]] = {
        str(sname): dict(rec) for sname, rec in timings.items() if isinstance(rec, Mapping)
    }

    manifest["compute"] = {
        "steps": steps_summary,
        "executions": executions,
        "total_elapsed_seconds": round(total_elapsed, 6),
        "total_gpu_hours": round(total_gpu_hours, 8),
        "gpu_model": gpu_model,
        "gpu_count": max_gpu_count,
        "offload_enabled": any_offload,
    }
    return entry


def extract_search_compute_from_manifest(
    manifest: Mapping[str, Any] | None,
    *,
    ablation: Mapping[str, Any] | None = None,
    edit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read search GPU-hours, trial count, and compute provenance from a manifest (legacy-safe).

    When `edit` is explicitly passed (e.g. for a specific arm in a multi-arm run),
    reads compute fields from that edit record rather than the top-level `manifest['edit']`.
    """
    man = manifest if isinstance(manifest, Mapping) else {}
    top_edit = man.get("edit") if isinstance(man.get("edit"), Mapping) else {}
    explicit_edit = isinstance(edit, Mapping)
    edit_rec = edit if explicit_edit else top_edit
    same_as_top = (not explicit_edit) or (edit_rec is top_edit) or (
        edit_rec.get("arm") is not None and edit_rec.get("arm") == top_edit.get("arm")
    )
    abl = ablation if isinstance(ablation, Mapping) else {}
    timings = man.get("timings") if isinstance(man.get("timings"), Mapping) else {}
    edit_timing = (
        edit_rec.get("timing")
        if isinstance(edit_rec.get("timing"), Mapping)
        else (timings.get("edit") if same_as_top and isinstance(timings.get("edit"), Mapping) else {})
    )
    compute = man.get("compute") if isinstance(man.get("compute"), Mapping) else {}
    tool_rec = man.get("tool") if isinstance(man.get("tool"), Mapping) else {}

    # Trial count: prefer explicit n_trials / total_trials, fall back to search_trace length or tool record
    n_trials: int | None = None
    for src in (abl, edit_rec, tool_rec):
        for key in ("n_trials", "total_trials", "trials_count"):
            val = _nonneg_int(src.get(key))
            if val is not None:
                n_trials = val
                break
        if n_trials is not None:
            break
    if n_trials is None:
        trace = edit_rec.get("search_trace")
        if isinstance(trace, list) and trace:
            n_trials = len(trace)
    if n_trials is None:
        tool_trials = tool_rec.get("trials")
        if isinstance(tool_trials, int) and not isinstance(tool_trials, bool) and tool_trials >= 0:
            n_trials = tool_trials

    # Search elapsed seconds
    search_elapsed: float | None = None
    for src, key in (
        (abl, "search_elapsed_seconds"),
        (edit_rec, "search_elapsed_seconds"),
        (edit_timing, "elapsed_seconds"),
        (tool_rec, "search_elapsed_seconds"),
        (tool_rec, "elapsed_seconds"),
    ):
        val = _finite_float(src.get(key))
        if val is not None and val >= 0.0:
            search_elapsed = val
            break

    # Search GPU-hours
    search_gpu_hours: float | None = None
    for src, key in (
        (abl, "search_gpu_hours"),
        (edit_rec, "search_gpu_hours"),
        (edit_timing, "gpu_hours"),
        (tool_rec, "search_gpu_hours"),
        (tool_rec, "gpu_hours"),
    ):
        val = _finite_float(src.get(key))
        if val is not None and val >= 0.0:
            search_gpu_hours = val
            break

    gpu_model = (
        edit_rec.get("gpu_model")
        or edit_timing.get("gpu_model")
        or (compute.get("gpu_model") if same_as_top else None)
        or tool_rec.get("gpu_model")
    )
    gpu_count: int | None = None
    for src in (edit_rec, edit_timing, *( (compute,) if same_as_top else () ), tool_rec):
        gc = _nonneg_int(src.get("gpu_count"))
        if gc is not None:
            gpu_count = gc
            break

    offload_enabled: bool | None = None
    for src in (edit_rec, edit_timing, *( (compute,) if same_as_top else () )):
        if isinstance(src.get("offload_enabled"), bool):
            offload_enabled = src["offload_enabled"]
            break

    return {
        "search_gpu_hours": search_gpu_hours,
        "n_trials": n_trials,
        "search_elapsed_seconds": search_elapsed,
        "gpu_model": str(gpu_model) if gpu_model else None,
        "gpu_count": gpu_count,
        "offload_enabled": offload_enabled,
    }


# ---------------------------------------------------------------------------
# Lightspeed measurement distortion defenses (Zhao, 2026, arXiv:2612.37458; issue #1419)
# ---------------------------------------------------------------------------

LIGHTSPEED_PROTOCOL = "Lightspeed (Zhao, 2026, arXiv:2612.37458)"
LIGHTSPEED_ORDER_MODES = ("abba", "abab", "randomized_block")
DEFAULT_ORDER_MODE = "abba"
DEFAULT_SIGMA_THRESHOLD = 3.0
MIN_PAIRED_SAMPLES = 5  # Lightspeed §3.2: at least 5 repetitions for paired Student-t 3-sigma inference

_NVIDIA_SMI_BASE_FIELDS = (
    "index",
    "pci.bus_id",
    "uuid",
    "name",
    "clocks.current.sm",
    "clocks.current.graphics",
    "clocks.current.memory",
    "clocks.max.sm",
    "clocks.max.memory",
    "clocks.applications.graphics",
    "clocks.applications.memory",
    "clocks.default_applications.graphics",
    "clocks.default_applications.memory",
    "power.draw",
    "power.limit",
    "enforced.power.limit",
    "temperature.gpu",
)

_NVIDIA_SMI_QUERY_VARIANTS: tuple[tuple[str, ...], ...] = (
    (
        *_NVIDIA_SMI_BASE_FIELDS,
        "clocks_event_reasons.active",
        "clocks_event_reasons.applications_clocks_setting",
    ),
    (
        *_NVIDIA_SMI_BASE_FIELDS,
        "clocks_throttle_reasons.active",
        "clocks_throttle_reasons.applications_clocks_setting",
    ),
    _NVIDIA_SMI_BASE_FIELDS,
)

# NVML clock event / throttle reason bitmasks (nvmlClocksEventReason*).
_NVML_REASON_APPLICATIONS_CLOCKS = 0x0000000000000002
_NVML_THROTTLE_BITS: tuple[tuple[int, str], ...] = (
    (0x0000000000000004, "sw_power_cap"),
    (0x0000000000000008, "hw_slowdown"),
    (0x0000000000000020, "sw_thermal_slowdown"),
    (0x0000000000000040, "hw_thermal_slowdown"),
    (0x0000000000000080, "hw_power_brake_slowdown"),
)

# CUDA runtime enum: cudaLimitPersistingL2CacheSize (driver_types.h).
_CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06

_RNG_STATE_FIELDS = frozenset({"cpu_rng_state", "cuda_rng_state"})


def _run_nvidia_smi(cmd: Sequence[str], *, timeout: float) -> Any:
    """Isolated wrapper around ``subprocess.run`` so tests never need to patch global ``subprocess``."""
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def _clean_smi_token(raw: str | None) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip()
    if not val:
        return None
    low = val.lower()
    if low in ("[n/a]", "n/a", "[not supported]", "not supported", "[unknown error]", "none"):
        return None
    return val


def _parse_smi_float(raw: str | None) -> float | None:
    tok = _clean_smi_token(raw)
    if tok is None:
        return None
    head = tok.split()[0]
    return _finite_float(head)


def _parse_smi_bitmask(raw: str | None) -> int | None:
    tok = _clean_smi_token(raw)
    if tok is None:
        return None
    try:
        return int(tok, 0)
    except ValueError:
        return None


def _normalize_gpu_uuid(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    for prefix in ("gpu-", "mig-"):
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def _is_numeric_gpu_token(token: str) -> bool:
    t = token.strip()
    return bool(t) and t.isdigit()


def _cuda_visible_uuids_from_torch() -> list[str] | None:
    """Return normalized GPU UUIDs in CUDA runtime's visible order WITHOUT initializing CUDA."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is None or not bool(cuda.is_initialized()):
            return None
        count = int(cuda.device_count())
        if count <= 0:
            return None
        out: list[str] = []
        for idx in range(count):
            props = cuda.get_device_properties(idx)
            raw_uuid = getattr(props, "uuid", None)
            if not raw_uuid:
                return None
            out.append(_normalize_gpu_uuid(raw_uuid))
        return out
    except Exception:  # noqa: BLE001
        return None


def _parse_visible_gpu_tokens() -> tuple[list[str] | None, str | None]:
    """Parse ``CUDA_VISIBLE_DEVICES`` into tokens or an error when all GPUs are masked."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return None, None
    tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
    if not tokens or tokens == ["-1"]:
        return None, f"CUDA_VISIBLE_DEVICES={visible!r} exposes no GPUs"
    return tokens, None


def _select_smi_row_for_device(
    rows: list[dict[str, str]],
    device_index: int,
    *,
    visible_tokens: list[str] | None,
    torch_uuids: list[str] | None,
) -> tuple[dict[str, str] | None, bool, str | None, str | None]:
    """Match logical ``device_index`` to one parsed nvidia-smi row honoring UUIDs and ``CUDA_DEVICE_ORDER``.

    Returns ``(matched_row, mapping_verified, mapping_source, error_reason)``.
    """
    if not rows:
        return None, False, None, "nvidia-smi returned no GPU rows"

    rows_by_uuid: dict[str, dict[str, str]] = {}
    for row in rows:
        norm = _normalize_gpu_uuid(row.get("uuid"))
        if norm:
            rows_by_uuid[norm] = row

    def _lookup_uuid(raw_uuid: str) -> dict[str, str] | None:
        norm = _normalize_gpu_uuid(raw_uuid)
        if not norm:
            return None
        if norm in rows_by_uuid:
            return rows_by_uuid[norm]
        matches = [v for k, v in rows_by_uuid.items() if k.startswith(norm)]
        return matches[0] if len(matches) == 1 else None

    # 1. Initialized CUDA runtime exposes exact visible-order UUIDs (immune to CUDA_DEVICE_ORDER).
    if torch_uuids is not None:
        if device_index >= len(torch_uuids):
            return None, False, None, f"device_index={device_index} exceeds initialized CUDA device count {len(torch_uuids)}"
        matched = _lookup_uuid(torch_uuids[device_index])
        if matched is not None:
            return matched, True, "torch_cuda_uuid", None
        return None, False, None, f"CUDA device {device_index} UUID {torch_uuids[device_index]!r} not found in nvidia-smi output"

    # 2. Explicit UUID token in CUDA_VISIBLE_DEVICES.
    if visible_tokens is not None:
        if device_index >= len(visible_tokens):
            return None, False, None, f"logical device_index={device_index} exceeds CUDA_VISIBLE_DEVICES={visible_tokens!r}"
        tok = visible_tokens[device_index]
        if tok == "-1":
            return None, False, None, f"CUDA_VISIBLE_DEVICES masks logical device_index={device_index}"
        if not _is_numeric_gpu_token(tok):
            matched = _lookup_uuid(tok)
            if matched is not None:
                return matched, True, "cuda_visible_devices_uuid", None
            return None, False, None, f"GPU UUID token {tok!r} not found in nvidia-smi output"
        phys_req = int(tok)
    else:
        phys_req = device_index

    # 3. Single-GPU host is unambiguous regardless of CUDA_DEVICE_ORDER.
    if len(rows) == 1:
        if phys_req == 0:
            return rows[0], True, "single_gpu_host", None
        return None, False, None, f"requested GPU index {phys_req} exceeds single visible host GPU"

    # 4. Multi-GPU host without initialized CUDA: only PCI_BUS_ID ordering can be mapped deterministically.
    cuda_order = (os.environ.get("CUDA_DEVICE_ORDER") or "").strip().upper()
    if cuda_order == "PCI_BUS_ID" and all(bool(_clean_smi_token(r.get("pci.bus_id"))) for r in rows):
        ordered = sorted(rows, key=lambda r: (str(r.get("pci.bus_id") or ""), int(_parse_smi_float(r.get("index")) or 0)))
        if 0 <= phys_req < len(ordered):
            return ordered[phys_req], True, "pci_bus_id_order", None
        return None, False, None, f"requested PCI_BUS_ID GPU index {phys_req} out of range (0..{len(ordered) - 1})"

    return (
        None,
        False,
        None,
        "multi-GPU host under default FASTEST_FIRST order before CUDA initialization: cannot map numeric "
        f"GPU index {phys_req} without guessing (set CUDA_DEVICE_ORDER=PCI_BUS_ID, specify GPU UUID in "
        "CUDA_VISIBLE_DEVICES, or initialize CUDA before querying clocks)",
    )


def capture_gpu_clock_state(
    device_index: int = 0,
    *,
    query_runner: Callable[..., Any] | None = None,
    timeout_seconds: float = 5.0,
    harness_locked_clocks: bool | None = None,
) -> dict[str, Any]:
    """Capture GPU clock, power, thermal, and clock-lock provenance via ``nvidia-smi`` (issue #1419).

    Honors initialized PyTorch CUDA UUIDs, ``CUDA_VISIBLE_DEVICES`` UUIDs, and
    ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` (failing closed rather than guessing on multi-GPU
    ``FASTEST_FIRST`` hosts before CUDA init).

    Sets ``clock_locked=True`` ONLY when ``harness_locked_clocks=True`` or an explicit application
    clock override (``clocks.applications.graphics != clocks.default_applications.graphics``) is
    observed; otherwise sets ``clock_locked=None`` (unconfirmed) and records the instantaneous
    ``applications_clocks_limit_active`` event flag separately (Lightspeed, Zhao 2026).
    """
    if isinstance(device_index, bool) or int(device_index) < 0:
        raise ValueError(f"device_index must be a non-negative integer, got {device_index!r}")
    idx = int(device_index)
    captured_at = utc_now_iso()

    base_unavailable: dict[str, Any] = {
        "available": False,
        "status": "unavailable",
        "device_index": idx,
        "gpu_target": None,
        "gpu_uuid": None,
        "gpu_pci_bus_id": None,
        "gpu_mapping_verified": False,
        "gpu_mapping_source": None,
        "gpu_name": None,
        "sm_clock_mhz": None,
        "graphics_clock_mhz": None,
        "memory_clock_mhz": None,
        "max_sm_clock_mhz": None,
        "max_memory_clock_mhz": None,
        "app_graphics_clock_mhz": None,
        "app_memory_clock_mhz": None,
        "default_app_graphics_clock_mhz": None,
        "default_app_memory_clock_mhz": None,
        "power_draw_w": None,
        "power_limit_w": None,
        "temperature_c": None,
        "clock_locked": None,
        "clock_lock_source": None,
        "applications_clocks_limit_active": None,
        "throttling_reasons": [],
        "warnings": [],
        "reason": None,
        "captured_at": captured_at,
    }

    visible_tokens, vis_err = _parse_visible_gpu_tokens()
    if vis_err is not None:
        base_unavailable["reason"] = vis_err
        return base_unavailable

    torch_uuids = _cuda_visible_uuids_from_torch()

    # If we already hold an exact UUID (from initialized CUDA or CUDA_VISIBLE_DEVICES), narrow -i directly.
    direct_target: str | None = None
    if torch_uuids is not None:
        if idx >= len(torch_uuids):
            base_unavailable["reason"] = f"device_index={idx} exceeds initialized CUDA device count {len(torch_uuids)}"
            return base_unavailable
        direct_target = f"GPU-{torch_uuids[idx]}"
    elif visible_tokens is not None:
        if idx >= len(visible_tokens):
            base_unavailable["reason"] = f"logical device_index={idx} exceeds CUDA_VISIBLE_DEVICES={visible_tokens!r}"
            return base_unavailable
        tok = visible_tokens[idx]
        if tok == "-1":
            base_unavailable["reason"] = f"CUDA_VISIBLE_DEVICES masks logical device_index={idx}"
            return base_unavailable
        if not _is_numeric_gpu_token(tok):
            direct_target = tok

    runner = query_runner if query_runner is not None else _run_nvidia_smi
    last_error: str | None = None
    matched_fields: tuple[str, ...] | None = None
    parsed_rows: list[dict[str, str]] | None = None

    for fields in _NVIDIA_SMI_QUERY_VARIANTS:
        cmd = [
            "nvidia-smi",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ]
        if direct_target is not None:
            cmd.extend(["-i", direct_target])
        try:
            proc = runner(cmd, timeout=timeout_seconds)
        except TypeError:
            try:
                proc = runner(cmd)
            except Exception as exc:  # noqa: BLE001
                base_unavailable["reason"] = f"nvidia-smi query error: {type(exc).__name__}: {exc}"
                return base_unavailable
        except FileNotFoundError:
            base_unavailable["reason"] = "nvidia-smi not found in PATH"
            return base_unavailable
        except subprocess.TimeoutExpired:
            base_unavailable["reason"] = f"nvidia-smi timed out after {timeout_seconds}s"
            return base_unavailable
        except OSError as exc:
            base_unavailable["reason"] = f"nvidia-smi failed to launch: {exc}"
            return base_unavailable
        except Exception as exc:  # noqa: BLE001
            base_unavailable["reason"] = f"nvidia-smi query error: {type(exc).__name__}: {exc}"
            return base_unavailable

        rc = getattr(proc, "returncode", 1)
        stdout = str(getattr(proc, "stdout", "") or "")
        stderr = str(getattr(proc, "stderr", "") or "").strip()
        if rc == 0:
            lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
            if lines:
                rows_candidate: list[dict[str, str]] = []
                valid_schema = True
                for line in lines:
                    cols = [c.strip() for c in line.split(",")]
                    if len(cols) != len(fields):
                        valid_schema = False
                        last_error = f"nvidia-smi returned {len(cols)} column(s), expected {len(fields)}: {line!r}"
                        break
                    rows_candidate.append({fname: cols[i] for i, fname in enumerate(fields)})
                if valid_schema and rows_candidate:
                    matched_fields = fields
                    parsed_rows = rows_candidate
                    break
            else:
                last_error = "nvidia-smi returned empty output"
        else:
            last_error = stderr or f"nvidia-smi exited with code {rc}"

    if matched_fields is None or not parsed_rows:
        base_unavailable["reason"] = last_error or "nvidia-smi query failed"
        return base_unavailable

    col_map, mapping_verified, mapping_source, map_err = _select_smi_row_for_device(
        parsed_rows,
        idx,
        visible_tokens=visible_tokens,
        torch_uuids=torch_uuids,
    )
    if col_map is None or not mapping_verified:
        base_unavailable["reason"] = map_err or "could not map logical GPU index to nvidia-smi row"
        base_unavailable["warnings"] = [base_unavailable["reason"]]
        return base_unavailable

    gpu_uuid = _clean_smi_token(col_map.get("uuid"))
    gpu_pci = _clean_smi_token(col_map.get("pci.bus_id"))
    gpu_target = gpu_uuid or _clean_smi_token(col_map.get("index")) or direct_target
    gpu_name = _clean_smi_token(col_map.get("name"))
    sm_clock = _parse_smi_float(col_map.get("clocks.current.sm"))
    gfx_clock = _parse_smi_float(col_map.get("clocks.current.graphics"))
    mem_clock = _parse_smi_float(col_map.get("clocks.current.memory"))
    max_sm = _parse_smi_float(col_map.get("clocks.max.sm"))
    max_mem = _parse_smi_float(col_map.get("clocks.max.memory"))
    app_gfx = _parse_smi_float(col_map.get("clocks.applications.graphics"))
    app_mem = _parse_smi_float(col_map.get("clocks.applications.memory"))
    def_app_gfx = _parse_smi_float(col_map.get("clocks.default_applications.graphics"))
    def_app_mem = _parse_smi_float(col_map.get("clocks.default_applications.memory"))
    power_draw = _parse_smi_float(col_map.get("power.draw"))
    power_limit = _parse_smi_float(col_map.get("power.limit"))
    if power_limit is None:
        power_limit = _parse_smi_float(col_map.get("enforced.power.limit"))
    temp_c = _parse_smi_float(col_map.get("temperature.gpu"))

    raw_active = col_map.get("clocks_event_reasons.active") or col_map.get("clocks_throttle_reasons.active")
    raw_app_flag = (
        col_map.get("clocks_event_reasons.applications_clocks_setting")
        or col_map.get("clocks_throttle_reasons.applications_clocks_setting")
    )
    active_mask = _parse_smi_bitmask(raw_active)
    app_flag = _clean_smi_token(raw_app_flag)

    throttling_reasons: list[str] = []
    if active_mask is not None:
        for bit, label in _NVML_THROTTLE_BITS:
            if active_mask & bit:
                throttling_reasons.append(label)

    # Record instantaneous event flag separately (NOT equivalent to a persistent clock lock!).
    app_limit_active: bool | None = None
    if app_flag is not None and app_flag.lower() == "active":
        app_limit_active = True
    elif app_flag is not None and app_flag.lower() == "not active":
        app_limit_active = False
    elif active_mask is not None:
        app_limit_active = bool(active_mask & _NVML_REASON_APPLICATIONS_CLOCKS)

    # Only report clock_locked=True when backed by explicit harness lock provenance or explicit
    # application clock override (app != default). Instantaneous event bits cannot prove lock state.
    clock_locked: bool | None = None
    clock_lock_source: str | None = None
    if harness_locked_clocks is True:
        clock_locked = True
        clock_lock_source = "harness_locked_clocks"
    elif harness_locked_clocks is False:
        clock_locked = False
        clock_lock_source = "harness_unlocked_clocks"
    elif app_gfx is not None and def_app_gfx is not None and abs(app_gfx - def_app_gfx) > 1e-6:
        clock_locked = True
        clock_lock_source = "applications_clock_override"
    else:
        clock_locked = None
        clock_lock_source = "unconfirmed_from_instantaneous_smi"

    warnings: list[str] = []
    if clock_locked is False:
        warnings.append(
            "GPU clocks are unlocked (boost/DVFS clock drift risk); lock clocks with "
            "`nvidia-smi -lgc` / `-ac` or rely on counterbalanced interleaved paired comparison "
            f"({LIGHTSPEED_PROTOCOL})."
        )
    elif clock_locked is None:
        warnings.append(
            "GPU clock lock state is not confirmed (instantaneous nvidia-smi telemetry cannot prove "
            "a persistent -lgc/-ac lock; boost/DVFS clock drift risk; "
            f"{LIGHTSPEED_PROTOCOL})."
        )
    if throttling_reasons:
        warnings.append(
            f"GPU clock throttling detected ({', '.join(throttling_reasons)}); latency readings may "
            f"reflect power/thermal throttling ({LIGHTSPEED_PROTOCOL})."
        )

    return {
        "available": True,
        "status": "ok",
        "device_index": idx,
        "gpu_target": gpu_target,
        "gpu_uuid": gpu_uuid,
        "gpu_pci_bus_id": gpu_pci,
        "gpu_mapping_verified": True,
        "gpu_mapping_source": mapping_source,
        "gpu_name": gpu_name,
        "sm_clock_mhz": sm_clock,
        "graphics_clock_mhz": gfx_clock,
        "memory_clock_mhz": mem_clock,
        "max_sm_clock_mhz": max_sm,
        "max_memory_clock_mhz": max_mem,
        "app_graphics_clock_mhz": app_gfx,
        "app_memory_clock_mhz": app_mem,
        "default_app_graphics_clock_mhz": def_app_gfx,
        "default_app_memory_clock_mhz": def_app_mem,
        "power_draw_w": power_draw,
        "power_limit_w": power_limit,
        "temperature_c": temp_c,
        "clock_locked": clock_locked,
        "clock_lock_source": clock_lock_source,
        "applications_clocks_limit_active": app_limit_active,
        "throttling_reasons": throttling_reasons,
        "warnings": warnings,
        "reason": None,
        "captured_at": captured_at,
    }


def summarize_clock_state_window(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    in_trial_samples: Sequence[Mapping[str, Any]] | None = None,
    retain_samples: bool = False,
    max_retained_samples: int = 64,
) -> dict[str, Any]:
    """Summarize pre-, mid-, and post-trial GPU clock snapshots, flagging any SM/memory clock drift."""
    mid = [dict(s) for s in (in_trial_samples or ())]
    all_snaps: list[Mapping[str, Any]] = [before, *mid, after]

    warnings: list[str] = []
    for snap in all_snaps:
        for w in snap.get("warnings") or ():
            if str(w) not in warnings:
                warnings.append(str(w))

    b_sm = _finite_float(before.get("sm_clock_mhz"))
    a_sm = _finite_float(after.get("sm_clock_mhz"))
    sm_drift = (a_sm - b_sm) if (b_sm is not None and a_sm is not None) else None

    b_mem = _finite_float(before.get("memory_clock_mhz"))
    a_mem = _finite_float(after.get("memory_clock_mhz"))
    mem_drift = (a_mem - b_mem) if (b_mem is not None and a_mem is not None) else None

    sm_vals = [v for s in all_snaps if (v := _finite_float(s.get("sm_clock_mhz"))) is not None]
    mem_vals = [v for s in all_snaps if (v := _finite_float(s.get("memory_clock_mhz"))) is not None]
    sm_min = min(sm_vals) if sm_vals else None
    sm_max = max(sm_vals) if sm_vals else None
    sm_range = (sm_max - sm_min) if (sm_min is not None and sm_max is not None) else None
    mem_min = min(mem_vals) if mem_vals else None
    mem_max = max(mem_vals) if mem_vals else None
    mem_range = (mem_max - mem_min) if (mem_min is not None and mem_max is not None) else None

    if sm_range is not None and sm_range > 1.0:
        warnings.append(
            f"GPU SM clock varied during trial window (min={sm_min:.1f} MHz, max={sm_max:.1f} MHz, "
            f"range={sm_range:.1f} MHz; boost/thermal drift detected)."
        )
    if mem_range is not None and mem_range > 1.0:
        warnings.append(
            f"GPU memory clock varied during trial window (min={mem_min:.1f} MHz, max={mem_max:.1f} MHz, "
            f"range={mem_range:.1f} MHz)."
        )

    lock_vals = [s.get("clock_locked") for s in all_snaps if s.get("available")]
    if lock_vals and all(v is True for v in lock_vals):
        clock_locked: bool | None = True
    elif any(v is False for v in lock_vals):
        clock_locked = False
    else:
        clock_locked = None

    throttling_observed = sorted({
        str(reason)
        for s in all_snaps
        for reason in (s.get("throttling_reasons") or ())
    })

    out: dict[str, Any] = {
        "available": any(bool(s.get("available")) for s in all_snaps),
        "before": dict(before),
        "after": dict(after),
        "in_trial_sample_count": len(mid),
        "clock_locked": clock_locked,
        "sm_clock_drift_mhz": sm_drift,
        "memory_clock_drift_mhz": mem_drift,
        "sm_clock_min_mhz": sm_min,
        "sm_clock_max_mhz": sm_max,
        "sm_clock_range_mhz": sm_range,
        "memory_clock_min_mhz": mem_min,
        "memory_clock_max_mhz": mem_max,
        "memory_clock_range_mhz": mem_range,
        "throttling_reasons_observed": throttling_observed,
        "warnings": warnings,
    }
    if retain_samples:
        out["in_trial_samples"] = mid[: max(0, int(max_retained_samples))]
    return out


class GPUClockMonitor:
    """GPU clock monitor sampling before, optionally during, and after a benchmark window (issue #1419).

    Defaults ``enable_background_sampling=False`` so short microbenchmarks are never perturbed by
    periodic ``nvidia-smi`` subprocess spawns; opt in with ``enable_background_sampling=True`` (or
    explicit ``sample_now()`` calls) for long-running trials. Streaming min/max/throttling statistics
    stay O(1) in memory and JSON payload size regardless of trial duration.
    """

    def __init__(
        self,
        device_index: int = 0,
        *,
        sample_interval_s: float = 0.25,
        query_runner: Callable[..., Any] | None = None,
        harness_locked_clocks: bool | None = None,
        enable_background_sampling: bool = False,
        retain_samples: bool = False,
        max_retained_samples: int = 64,
    ) -> None:
        self.device_index = int(device_index)
        self.sample_interval_s = max(0.01, float(sample_interval_s))
        self.query_runner = query_runner
        self.harness_locked_clocks = harness_locked_clocks
        self.enable_background_sampling = bool(enable_background_sampling)
        self.retain_samples = bool(retain_samples)
        self.max_retained_samples = max(0, int(max_retained_samples))
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.before: dict[str, Any] = {}
        self.after: dict[str, Any] = {}
        self.in_trial_samples: list[dict[str, Any]] = []
        self._mid_count: int = 0
        self._mid_sm_min: float | None = None
        self._mid_sm_max: float | None = None
        self._mid_mem_min: float | None = None
        self._mid_mem_max: float | None = None
        self._mid_available: bool = False
        self._mid_any_locked_true: bool = False
        self._mid_any_locked_false: bool = False
        self._mid_any_locked_none: bool = False
        self._mid_throttling: set[str] = set()
        self._mid_warnings: list[str] = []
        self.summary: dict[str, Any] = {}

    def sample_now(self) -> dict[str, Any]:
        """Take one synchronous mid-trial sample (thread-safe, O(1) bounded memory)."""
        snap = capture_gpu_clock_state(
            self.device_index,
            query_runner=self.query_runner,
            harness_locked_clocks=self.harness_locked_clocks,
        )
        with self._lock:
            self._mid_count += 1
            if snap.get("available"):
                self._mid_available = True
                lk = snap.get("clock_locked")
                if lk is True:
                    self._mid_any_locked_true = True
                elif lk is False:
                    self._mid_any_locked_false = True
                else:
                    self._mid_any_locked_none = True
            sm = _finite_float(snap.get("sm_clock_mhz"))
            if sm is not None:
                self._mid_sm_min = sm if self._mid_sm_min is None else min(self._mid_sm_min, sm)
                self._mid_sm_max = sm if self._mid_sm_max is None else max(self._mid_sm_max, sm)
            mem = _finite_float(snap.get("memory_clock_mhz"))
            if mem is not None:
                self._mid_mem_min = mem if self._mid_mem_min is None else min(self._mid_mem_min, mem)
                self._mid_mem_max = mem if self._mid_mem_max is None else max(self._mid_mem_max, mem)
            for reason in snap.get("throttling_reasons") or ():
                self._mid_throttling.add(str(reason))
            for w in snap.get("warnings") or ():
                ws = str(w)
                if ws not in self._mid_warnings:
                    self._mid_warnings.append(ws)
            if self.retain_samples and len(self.in_trial_samples) < self.max_retained_samples:
                self.in_trial_samples.append(snap)
        return snap

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.sample_interval_s):
            self.sample_now()

    def __enter__(self) -> GPUClockMonitor:
        self.before = capture_gpu_clock_state(
            self.device_index,
            query_runner=self.query_runner,
            harness_locked_clocks=self.harness_locked_clocks,
        )
        if self.enable_background_sampling and self.before.get("available"):
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.sample_interval_s * 2.0))
            self._thread = None
        self.after = capture_gpu_clock_state(
            self.device_index,
            query_runner=self.query_runner,
            harness_locked_clocks=self.harness_locked_clocks,
        )
        with self._lock:
            base = summarize_clock_state_window(self.before, self.after)
            sm_vals = [v for v in (base["sm_clock_min_mhz"], base["sm_clock_max_mhz"], self._mid_sm_min, self._mid_sm_max) if v is not None]
            mem_vals = [v for v in (base["memory_clock_min_mhz"], base["memory_clock_max_mhz"], self._mid_mem_min, self._mid_mem_max) if v is not None]
            sm_min = min(sm_vals) if sm_vals else None
            sm_max = max(sm_vals) if sm_vals else None
            sm_range = (sm_max - sm_min) if (sm_min is not None and sm_max is not None) else None
            mem_min = min(mem_vals) if mem_vals else None
            mem_max = max(mem_vals) if mem_vals else None
            mem_range = (mem_max - mem_min) if (mem_min is not None and mem_max is not None) else None

            warnings = list(base["warnings"])
            for w in self._mid_warnings:
                if w not in warnings:
                    warnings.append(w)
            if sm_range is not None and sm_range > 1.0:
                msg = (
                    f"GPU SM clock varied during trial window (min={sm_min:.1f} MHz, max={sm_max:.1f} MHz, "
                    f"range={sm_range:.1f} MHz; boost/thermal drift detected)."
                )
                if not any("GPU SM clock varied during trial window" in w for w in warnings):
                    warnings.append(msg)
                else:
                    warnings = [msg if "GPU SM clock varied during trial window" in w else w for w in warnings]
            if mem_range is not None and mem_range > 1.0:
                msg = (
                    f"GPU memory clock varied during trial window (min={mem_min:.1f} MHz, max={mem_max:.1f} MHz, "
                    f"range={mem_range:.1f} MHz)."
                )
                if not any("GPU memory clock varied during trial window" in w for w in warnings):
                    warnings.append(msg)
                else:
                    warnings = [msg if "GPU memory clock varied during trial window" in w else w for w in warnings]

            any_true = self._mid_any_locked_true
            any_false = self._mid_any_locked_false
            any_none = self._mid_any_locked_none
            for snap in (self.before, self.after):
                if snap.get("available"):
                    lk = snap.get("clock_locked")
                    if lk is True:
                        any_true = True
                    elif lk is False:
                        any_false = True
                    else:
                        any_none = True
            if any_false:
                clock_locked: bool | None = False
            elif any_true and not any_none:
                clock_locked = True
            else:
                clock_locked = None

            throttling = sorted(set(base["throttling_reasons_observed"]) | self._mid_throttling)
            base.update({
                "available": bool(base["available"] or self._mid_available),
                "in_trial_sample_count": self._mid_count,
                "clock_locked": clock_locked,
                "sm_clock_min_mhz": sm_min,
                "sm_clock_max_mhz": sm_max,
                "sm_clock_range_mhz": sm_range,
                "memory_clock_min_mhz": mem_min,
                "memory_clock_max_mhz": mem_max,
                "memory_clock_range_mhz": mem_range,
                "throttling_reasons_observed": throttling,
                "warnings": warnings,
            })
            if self.retain_samples:
                base["in_trial_samples"] = list(self.in_trial_samples)
            self.summary = base
        return False


def _tensor_digest(t: Any) -> str:
    raw = t.detach().cpu().contiguous().numpy().tobytes() if hasattr(t, "numpy") else bytes(t.tolist())
    return hashlib.sha256(raw).hexdigest()[:16]


_CUDART_LIB_CACHE: list[Any] = []


def _load_cudart() -> tuple[Any | None, str | None]:
    """Lazily locate and load ``libcudart`` for ``cudaLimitPersistingL2CacheSize`` inspection."""
    if _CUDART_LIB_CACHE:
        return _CUDART_LIB_CACHE[0]
    candidates: list[str] = []
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and getattr(torch_mod, "__file__", None):
        torch_dir = os.path.dirname(torch_mod.__file__)
        candidates.extend(sorted(glob.glob(os.path.join(torch_dir, "**", "libcudart*.so*"), recursive=True)))
    found = ctypes.util.find_library("cudart")
    if found:
        candidates.append(found)
    candidates.extend(["libcudart.so", "libcudart.so.13", "libcudart.so.12"])
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            if hasattr(lib, "cudaDeviceGetLimit") and hasattr(lib, "cudaDeviceSetLimit"):
                lib.cudaDeviceGetLimit.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
                lib.cudaDeviceGetLimit.restype = ctypes.c_int
                lib.cudaDeviceSetLimit.argtypes = [ctypes.c_int, ctypes.c_size_t]
                lib.cudaDeviceSetLimit.restype = ctypes.c_int
                res = (lib, None)
                _CUDART_LIB_CACHE.append(res)
                return res
        except OSError:
            continue
    res = (None, "libcudart with cudaDeviceGetLimit/SetLimit not available")
    _CUDART_LIB_CACHE.append(res)
    return res


def _get_persisting_l2_cache_size() -> tuple[int | None, str | None]:
    """Query ``cudaLimitPersistingL2CacheSize`` without initializing CUDA."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None, "torch not imported"
    try:
        if not bool(torch_mod.cuda.is_available()) or not bool(torch_mod.cuda.is_initialized()):
            return None, "CUDA not initialized"
    except Exception as exc:  # noqa: BLE001
        return None, f"CUDA check failed: {exc}"
    lib, err = _load_cudart()
    if lib is None:
        return None, err
    val = ctypes.c_size_t(0)
    rc = int(lib.cudaDeviceGetLimit(ctypes.byref(val), _CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE))
    if rc != 0:
        return None, f"cudaDeviceGetLimit(PersistingL2CacheSize) returned cudaError={rc}"
    return int(val.value), None


def _set_persisting_l2_cache_size(size_bytes: int) -> str | None:
    lib, err = _load_cudart()
    if lib is None:
        return err
    rc = int(lib.cudaDeviceSetLimit(_CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE, ctypes.c_size_t(int(size_bytes))))
    if rc != 0:
        return f"cudaDeviceSetLimit(PersistingL2CacheSize={size_bytes}) returned cudaError={rc}"
    return None


def _has_default_device_mode(torch_mod: Any) -> bool:
    """Return True if a PyTorch ``DeviceContext`` function mode is currently installed."""
    overrides = getattr(torch_mod, "overrides", None)
    getter = getattr(overrides, "_get_current_function_mode_stack", None)
    if not callable(getter):
        return False
    try:
        stack = getter()
        return any(type(m).__name__ == "DeviceContext" for m in stack)
    except Exception:  # noqa: BLE001
        return False


def _probe_flush_denormal(torch_mod: Any) -> tuple[bool | None, str | None]:
    """Probe CPU subnormal flush-to-zero (FTZ/DAZ) state cleanly without mutating global flags."""
    try:
        with torch_mod.no_grad():
            tiny = torch_mod.tensor(1e-40, dtype=torch_mod.float32, device="cpu")
            flushed = float((tiny * 1.0).item()) == 0.0
        return flushed, None
    except Exception as exc:  # noqa: BLE001
        return None, f"probe failed ({type(exc).__name__})"


def _fp32_precision_targets(torch_mod: Any) -> list[tuple[str, Any]]:
    backends = getattr(torch_mod, "backends", None)
    cuda_mod = getattr(backends, "cuda", None)
    cudnn_mod = getattr(backends, "cudnn", None)
    mkldnn_mod = getattr(backends, "mkldnn", None)
    return [
        ("backends.fp32_precision", backends),
        ("cuda.matmul.fp32_precision", getattr(cuda_mod, "matmul", None)),
        ("cudnn.fp32_precision", cudnn_mod),
        ("cudnn.conv.fp32_precision", getattr(cudnn_mod, "conv", None)),
        ("cudnn.rnn.fp32_precision", getattr(cudnn_mod, "rnn", None)),
        ("mkldnn.fp32_precision", mkldnn_mod),
        ("mkldnn.conv.fp32_precision", getattr(mkldnn_mod, "conv", None)),
        ("mkldnn.rnn.fp32_precision", getattr(mkldnn_mod, "rnn", None)),
        ("mkldnn.matmul.fp32_precision", getattr(mkldnn_mod, "matmul", None)),
    ]


def _read_torch_backend_flags(torch_mod: Any) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Read PyTorch/CUDA/cuDNN/mkldnn/SDP/autocast/CPU execution flags; report unreadable fields honestly."""
    flags: dict[str, Any] = {}
    not_captured: dict[str, str] = {}
    raw_objects: dict[str, Any] = {}

    # 1. New PyTorch 2.x fp32_precision hierarchy (generic + cuda/cudnn/mkldnn).
    for key, obj in _fp32_precision_targets(torch_mod):
        if obj is None:
            not_captured[key] = "backend object unavailable"
            continue
        try:
            flags[key] = str(getattr(obj, "fp32_precision"))
        except Exception as exc:  # noqa: BLE001
            not_captured[key] = f"unavailable ({type(exc).__name__})"

    # 2. CUDA matmul, SDP, BLAS, and linalg settings.
    cuda_backends = getattr(getattr(torch_mod, "backends", None), "cuda", None)
    cuda_matmul = getattr(cuda_backends, "matmul", None)
    if cuda_matmul is not None:
        for attr in (
            "allow_tf32",
            "allow_fp16_reduced_precision_reduction",
            "allow_bf16_reduced_precision_reduction",
            "allow_fp16_accumulation",
        ):
            key = f"cuda.matmul.{attr}"
            try:
                val = getattr(cuda_matmul, attr)
                if isinstance(val, bool):
                    flags[key] = val
                else:
                    not_captured[key] = f"unsupported value type {type(val).__name__}"
            except Exception as exc:  # noqa: BLE001
                not_captured[key] = f"unavailable ({type(exc).__name__})"
    else:
        not_captured["cuda.matmul"] = "torch.backends.cuda.matmul unavailable"

    get_f32_prec = getattr(torch_mod, "get_float32_matmul_precision", None)
    if callable(get_f32_prec):
        try:
            flags["float32_matmul_precision"] = str(get_f32_prec())
        except Exception as exc:  # noqa: BLE001
            not_captured["float32_matmul_precision"] = f"unavailable ({type(exc).__name__})"
    else:
        not_captured["float32_matmul_precision"] = "API unavailable"

    if cuda_backends is not None:
        for key_suffix, getter_name in (
            ("flash", "flash_sdp_enabled"),
            ("mem_efficient", "mem_efficient_sdp_enabled"),
            ("math", "math_sdp_enabled"),
            ("cudnn", "cudnn_sdp_enabled"),
            ("fp16_bf16_reduction_math", "fp16_bf16_reduction_math_sdp_allowed"),
        ):
            fkey = f"cuda.sdp.{key_suffix}"
            getter = getattr(cuda_backends, getter_name, None)
            if callable(getter):
                try:
                    flags[fkey] = bool(getter())
                except Exception as exc:  # noqa: BLE001
                    not_captured[fkey] = f"unavailable ({type(exc).__name__})"
            else:
                not_captured[fkey] = f"{getter_name} unavailable"

        for lib_key, fn_name in (
            ("cuda.preferred_blas_library", "preferred_blas_library"),
            ("cuda.preferred_linalg_library", "preferred_linalg_library"),
        ):
            fn = getattr(cuda_backends, fn_name, None)
            if callable(fn):
                try:
                    val = fn()
                    flags[lib_key] = str(val)
                    raw_objects[lib_key] = val
                except Exception as exc:  # noqa: BLE001
                    not_captured[lib_key] = f"unavailable ({type(exc).__name__})"
            else:
                not_captured[lib_key] = f"{fn_name} unavailable"

    # 3. cuDNN and mkldnn flags.
    cudnn = getattr(getattr(torch_mod, "backends", None), "cudnn", None)
    if cudnn is not None:
        for attr in ("allow_tf32", "deterministic", "benchmark", "enabled"):
            fkey = f"cudnn.{attr}"
            try:
                val = getattr(cudnn, attr)
                if isinstance(val, bool):
                    flags[fkey] = val
                else:
                    not_captured[fkey] = f"unsupported value type {type(val).__name__}"
            except Exception as exc:  # noqa: BLE001
                not_captured[fkey] = f"unavailable ({type(exc).__name__})"
    else:
        not_captured["cudnn"] = "torch.backends.cudnn unavailable"

    mkldnn = getattr(getattr(torch_mod, "backends", None), "mkldnn", None)
    if mkldnn is not None:
        try:
            flags["mkldnn.enabled"] = bool(mkldnn.enabled)
        except Exception as exc:  # noqa: BLE001
            not_captured["mkldnn.enabled"] = f"unavailable ({type(exc).__name__})"
    else:
        not_captured["mkldnn.enabled"] = "torch.backends.mkldnn unavailable"

    # 4. Autocast state (CPU + CUDA enable flags, dtypes, and cache).
    for dev_type in ("cpu", "cuda"):
        en_key = f"autocast.{dev_type}.enabled"
        dt_key = f"autocast.{dev_type}.dtype"
        try:
            flags[en_key] = bool(torch_mod.is_autocast_enabled(dev_type))
        except Exception as exc:  # noqa: BLE001
            not_captured[en_key] = f"unavailable ({type(exc).__name__})"
        try:
            dt_obj = torch_mod.get_autocast_dtype(dev_type)
            flags[dt_key] = str(dt_obj)
            raw_objects[dt_key] = dt_obj
        except Exception as exc:  # noqa: BLE001
            not_captured[dt_key] = f"unavailable ({type(exc).__name__})"
    try:
        flags["autocast.cache_enabled"] = bool(torch_mod.is_autocast_cache_enabled())
    except Exception as exc:  # noqa: BLE001
        not_captured["autocast.cache_enabled"] = f"unavailable ({type(exc).__name__})"

    # 5. Determinism, default dtype/device, thread count, grad mode, CPU flush_denormal, and CUDA L2 limit.
    det_enabled = getattr(torch_mod, "are_deterministic_algorithms_enabled", None)
    if callable(det_enabled):
        try:
            flags["deterministic_algorithms"] = bool(det_enabled())
        except Exception as exc:  # noqa: BLE001
            not_captured["deterministic_algorithms"] = f"unavailable ({type(exc).__name__})"
    det_warn = getattr(torch_mod, "is_deterministic_algorithms_warn_only_enabled", None)
    if callable(det_warn):
        try:
            flags["deterministic_algorithms_warn_only"] = bool(det_warn())
        except Exception as exc:  # noqa: BLE001
            not_captured["deterministic_algorithms_warn_only"] = f"unavailable ({type(exc).__name__})"

    try:
        dt_def = torch_mod.get_default_dtype()
        flags["default_dtype"] = str(dt_def)
        raw_objects["default_dtype"] = dt_def
    except Exception as exc:  # noqa: BLE001
        not_captured["default_dtype"] = f"unavailable ({type(exc).__name__})"

    flags["default_device_mode_active"] = _has_default_device_mode(torch_mod)
    get_def_dev = getattr(torch_mod, "get_default_device", None)
    if callable(get_def_dev):
        try:
            dev_def = get_def_dev()
            flags["default_device"] = str(dev_def)
            raw_objects["default_device"] = dev_def
        except Exception as exc:  # noqa: BLE001
            not_captured["default_device"] = f"unavailable ({type(exc).__name__})"
    else:
        not_captured["default_device"] = "get_default_device unavailable"

    try:
        flags["num_threads"] = int(torch_mod.get_num_threads())
    except Exception as exc:  # noqa: BLE001
        not_captured["num_threads"] = f"unavailable ({type(exc).__name__})"

    try:
        flags["grad_enabled"] = bool(torch_mod.is_grad_enabled())
    except Exception as exc:  # noqa: BLE001
        not_captured["grad_enabled"] = f"unavailable ({type(exc).__name__})"

    flushed, flush_err = _probe_flush_denormal(torch_mod)
    if flushed is not None:
        flags["flush_denormal"] = flushed
    else:
        not_captured["flush_denormal"] = flush_err or "unavailable"

    l2_size, l2_err = _get_persisting_l2_cache_size()
    if l2_size is not None:
        flags["cuda_persisting_l2_cache_size"] = int(l2_size)
    else:
        not_captured["cuda_persisting_l2_cache_size"] = l2_err or "unavailable"

    return flags, not_captured, raw_objects


def _cuda_rng_target_devices(
    torch_mod: Any,
    *,
    device_index: int | None = None,
    allow_initialize: bool = False,
) -> list[int]:
    """Return active CUDA device indices for RNG capture/restore without initializing unrelated GPUs."""
    n_devs = int(torch_mod.cuda.device_count())
    if n_devs <= 0:
        return []
    active = _cuda_active_device_indices(torch_mod)
    if active is not None:
        targets_set = {int(d) for d in active if 0 <= int(d) < n_devs}
        if allow_initialize:
            if device_index is not None and not isinstance(device_index, bool):
                d_idx = int(device_index)
                if 0 <= d_idx < n_devs:
                    targets_set.add(d_idx)
            elif not targets_set:
                try:
                    cur = int(torch_mod.cuda.current_device())
                    if 0 <= cur < n_devs:
                        targets_set.add(cur)
                except Exception:  # noqa: BLE001
                    pass
        return sorted(targets_set)
    # Fallback on older PyTorch without read-only primary-context query: capture ONLY the
    # benchmarked/current device rather than calling get_rng_state_all() across every visible GPU.
    targets_set: set[int] = set()
    if device_index is not None and not isinstance(device_index, bool):
        d_idx = int(device_index)
        if 0 <= d_idx < n_devs:
            targets_set.add(d_idx)
    try:
        cur = int(torch_mod.cuda.current_device())
        if 0 <= cur < n_devs:
            targets_set.add(cur)
    except Exception:  # noqa: BLE001
        pass
    return sorted(targets_set)


def snapshot_device_state(
    *,
    include_cuda_rng: bool | None = None,
    device_index: int | None = None,
) -> dict[str, Any]:
    """Capture CPU/CUDA RNG states (active GPUs only), persisting L2 limit, and PyTorch/CUDA/cuDNN flags."""
    import torch

    flags, not_captured, raw_objects = _read_torch_backend_flags(torch)
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng: dict[int, Any] | None = None
    cuda_digests: dict[str, str] | None = None
    cuda_active = False
    try:
        cuda_avail = bool(torch.cuda.is_available())
        cuda_init = bool(torch.cuda.is_initialized()) if cuda_avail else False
        should_read_cuda = cuda_avail and (cuda_init if include_cuda_rng is None else bool(include_cuda_rng))
        if should_read_cuda and int(torch.cuda.device_count()) > 0:
            rng_devices = _cuda_rng_target_devices(
                torch,
                device_index=device_index,
                allow_initialize=(include_cuda_rng is True),
            )
            if rng_devices:
                cuda_rng = {d: torch.cuda.get_rng_state(d).clone() for d in rng_devices}
                cuda_digests = {str(d): _tensor_digest(st) for d, st in cuda_rng.items()}
                cuda_active = True
            else:
                not_captured["cuda_rng_state"] = "CUDA not initialized"
        else:
            if not cuda_avail:
                not_captured["cuda_rng_state"] = "CUDA unavailable"
            elif include_cuda_rng is False:
                not_captured["cuda_rng_state"] = "disabled (include_cuda_rng=False)"
            else:
                not_captured["cuda_rng_state"] = "CUDA not initialized"
    except (RuntimeError, AssertionError, OSError, AttributeError) as exc:
        not_captured["cuda_rng_state"] = f"CUDA RNG read failed ({type(exc).__name__})"

    captured_fields = sorted([*flags.keys(), "cpu_rng_state", *(["cuda_rng_state"] if cuda_active else [])])

    return {
        "cpu_rng_state": cpu_rng,
        "cpu_rng_digest": _tensor_digest(cpu_rng),
        "cuda_rng_states": cuda_rng,
        "cuda_rng_digests": cuda_digests,
        "cuda_rng_captured": cuda_active,
        "include_cuda_rng": include_cuda_rng,
        "flags": flags,
        "raw_objects": raw_objects,
        "captured_fields": captured_fields,
        "not_captured_fields": not_captured,
    }


def _is_equivalent_default_ieee(
    key: str,
    before_val: Any,
    after_val: Any,
    before_flags: Mapping[str, Any],
    after_flags: Mapping[str, Any],
) -> bool:
    """True when ``none`` <-> ``ieee`` on matmul.fp32_precision reflects identical IEEE FP32 precision.

    On PyTorch 2.x, calling no-op ``set_float32_matmul_precision('highest')`` or restoring legacy
    TF32 switches ``{cuda,mkldnn}.matmul.fp32_precision`` from default ``'none'`` to ``'ieee'``
    while preserving identical IEEE FP32 execution. Treating this consistently in both detection
    and post-restore verification avoids false rejections (e.g. vLLM worker startup) while
    strictly rejecting any real TF32 / precision change.
    """
    if {before_val, after_val} != {"none", "ieee"}:
        return False
    if before_flags.get("backends.fp32_precision") != "none" or after_flags.get("backends.fp32_precision") != "none":
        return False
    if key == "cuda.matmul.fp32_precision":
        return (
            before_flags.get("cuda.matmul.allow_tf32") is False
            and after_flags.get("cuda.matmul.allow_tf32") is False
            and before_flags.get("float32_matmul_precision") == "highest"
            and after_flags.get("float32_matmul_precision") == "highest"
        )
    if key == "mkldnn.matmul.fp32_precision":
        return (
            before_flags.get("mkldnn.fp32_precision") == "none"
            and after_flags.get("mkldnn.fp32_precision") == "none"
            and before_flags.get("float32_matmul_precision") == after_flags.get("float32_matmul_precision")
            and before_flags.get("float32_matmul_precision") in ("highest", "high")
        )
    return False


def restore_device_state(
    snapshot: Mapping[str, Any],
    *,
    sync_cuda: bool = True,
    empty_cuda_cache: bool = False,
    device_index: int | None = None,
) -> dict[str, Any]:
    """Diff current PyTorch/CUDA state against ``snapshot``, restore all captured state, and verify."""
    import torch

    current_flags, current_not_captured, _ = _read_torch_backend_flags(torch)
    saved_flags = dict(snapshot.get("flags") or {})
    raw_objects = dict(snapshot.get("raw_objects") or {})
    mutated_fields: list[str] = []
    mutations: dict[str, dict[str, Any]] = {}
    restore_errors: list[str] = []

    # Fail closed: any field captured before the trial that changed OR became unreadable is a mutation!
    for key, before_val in saved_flags.items():
        if key not in current_flags:
            reason = current_not_captured.get(key, "unreadable")
            mutated_fields.append(key)
            mutations[key] = {"before": before_val, "after": f"<unreadable: {reason}>"}
        elif current_flags[key] != before_val:
            if _is_equivalent_default_ieee(key, before_val, current_flags[key], saved_flags, current_flags):
                continue
            mutated_fields.append(key)
            mutations[key] = {"before": before_val, "after": current_flags[key]}

    cur_cpu_rng = torch.random.get_rng_state()
    saved_cpu_rng = snapshot.get("cpu_rng_state")
    if saved_cpu_rng is not None and not torch.equal(cur_cpu_rng, saved_cpu_rng):
        mutated_fields.append("cpu_rng_state")
        mutations["cpu_rng_state"] = {
            "before": snapshot.get("cpu_rng_digest"),
            "after": _tensor_digest(cur_cpu_rng),
        }

    saved_cuda_rng_raw = snapshot.get("cuda_rng_states")
    saved_cuda_map: dict[int, Any] | None
    if isinstance(saved_cuda_rng_raw, Mapping):
        saved_cuda_map = {int(k): v for k, v in saved_cuda_rng_raw.items()}
    elif isinstance(saved_cuda_rng_raw, list):
        saved_cuda_map = {i: v for i, v in enumerate(saved_cuda_rng_raw)}
    else:
        saved_cuda_map = None

    cuda_lazily_initialized = False
    changed_cuda_rng_devices: list[int] = []
    if saved_cuda_map is not None:
        try:
            cur_digests: dict[str, str] = {}
            for d_idx, saved_st in sorted(saved_cuda_map.items()):
                cur_st = torch.cuda.get_rng_state(d_idx)
                cur_digests[str(d_idx)] = _tensor_digest(cur_st)
                if not torch.equal(cur_st, saved_st):
                    changed_cuda_rng_devices.append(d_idx)
            newly_initialized: list[int] = []
            if snapshot.get("include_cuda_rng") is not False:
                active_now = _cuda_active_device_indices(torch)
                if active_now is not None:
                    n_devs_now = int(torch.cuda.device_count())
                    newly_initialized = sorted(
                        {int(d) for d in active_now if 0 <= int(d) < n_devs_now and int(d) not in saved_cuda_map}
                    )
            if newly_initialized:
                cuda_lazily_initialized = True
                for d_new in newly_initialized:
                    cur_digests[str(d_new)] = _tensor_digest(torch.cuda.get_rng_state(d_new))
                restore_errors.append(
                    f"cuda_rng_state: CUDA was lazily initialized on device(s) {newly_initialized} inside the "
                    "isolated block before pre-call CUDA RNG could be captured/restored (initialize CUDA on those "
                    "device(s) beforehand, pass include_cuda_rng=True with device_index, or use warmup >= 1)"
                )
            if changed_cuda_rng_devices or newly_initialized:
                mutated_fields.append("cuda_rng_state")
                mutations["cuda_rng_state"] = {
                    "before": snapshot.get("cuda_rng_digests"),
                    "after": cur_digests,
                }
        except (RuntimeError, AssertionError, OSError, AttributeError) as exc:
            restore_errors.append(f"read_cuda_rng: {type(exc).__name__}: {exc}")
    elif snapshot.get("include_cuda_rng") is not False:
        try:
            if bool(torch.cuda.is_available()) and bool(torch.cuda.is_initialized()):
                now_devs = _cuda_rng_target_devices(torch, device_index=device_index, allow_initialize=False)
                if now_devs:
                    cuda_lazily_initialized = True
                    cur_digests = {str(d): _tensor_digest(torch.cuda.get_rng_state(d)) for d in now_devs}
                    mutated_fields.append("cuda_rng_state")
                    mutations["cuda_rng_state"] = {
                        "before": "<cuda_uninitialized>",
                        "after": cur_digests,
                    }
                    restore_errors.append(
                        "cuda_rng_state: CUDA was lazily initialized inside the isolated block before pre-call "
                        "CUDA RNG could be captured/restored (initialize CUDA beforehand, pass include_cuda_rng=True, "
                        "or use warmup >= 1 for paired benchmarks)"
                    )
        except (RuntimeError, AssertionError, OSError, AttributeError) as exc:
            restore_errors.append(f"read_cuda_rng: {type(exc).__name__}: {exc}")

    # Restore TF32 / fp32_precision independently per domain (generic, cuDNN, matmul) so legacy
    # and new PyTorch 2.x APIs are never accidentally mixed on either cuDNN or cuBLAS matmul.
    backends_mod = getattr(torch, "backends", None)
    cuda_backends = getattr(backends_mod, "cuda", None)
    cuda_matmul = getattr(cuda_backends, "matmul", None)
    cudnn_mod = getattr(backends_mod, "cudnn", None)
    mkldnn_mod = getattr(backends_mod, "mkldnn", None)

    generic_changed = (
        "backends.fp32_precision" in saved_flags
        and current_flags.get("backends.fp32_precision") != saved_flags["backends.fp32_precision"]
    )
    if generic_changed and backends_mod is not None:
        try:
            setattr(backends_mod, "fp32_precision", str(saved_flags["backends.fp32_precision"]))
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_backends.fp32_precision: {type(exc).__name__}: {exc}")

    if mkldnn_mod is not None:
        for key, obj in (
            ("mkldnn.fp32_precision", mkldnn_mod),
            ("mkldnn.conv.fp32_precision", getattr(mkldnn_mod, "conv", None)),
            ("mkldnn.rnn.fp32_precision", getattr(mkldnn_mod, "rnn", None)),
        ):
            if obj is not None and key in saved_flags and (generic_changed or current_flags.get(key) != saved_flags[key]):
                try:
                    if str(getattr(obj, "fp32_precision")) != str(saved_flags[key]):
                        setattr(obj, "fp32_precision", str(saved_flags[key]))
                except Exception as exc:  # noqa: BLE001
                    restore_errors.append(f"restore_{key}: {type(exc).__name__}: {exc}")

    # Domain A: cuDNN TF32 / fp32_precision.
    cudnn_legacy_ok = "cudnn.allow_tf32" in current_flags
    cudnn_legacy_changed = (
        cudnn_legacy_ok
        and "cudnn.allow_tf32" in saved_flags
        and current_flags["cudnn.allow_tf32"] != saved_flags["cudnn.allow_tf32"]
    )
    cudnn_new_changed = any(
        k in saved_flags and current_flags.get(k) != saved_flags[k]
        for k in ("cudnn.fp32_precision", "cudnn.conv.fp32_precision", "cudnn.rnn.fp32_precision")
    )
    if cudnn_mod is not None and (generic_changed or not cudnn_legacy_ok or cudnn_legacy_changed or cudnn_new_changed):
        cudnn_gen_unchanged = (
            "cudnn.fp32_precision" not in saved_flags
            or current_flags.get("cudnn.fp32_precision") == saved_flags["cudnn.fp32_precision"]
        )
        if cudnn_legacy_ok and cudnn_legacy_changed and cudnn_gen_unchanged and not generic_changed:
            # Pure legacy cudnn.allow_tf32 mutation -> restore via legacy API (also restores conv/rnn).
            try:
                cudnn_mod.allow_tf32 = bool(saved_flags["cudnn.allow_tf32"])
            except Exception as exc:  # noqa: BLE001
                restore_errors.append(f"restore_cudnn.allow_tf32: {type(exc).__name__}: {exc}")
        else:
            for key, obj in (
                ("cudnn.fp32_precision", cudnn_mod),
                ("cudnn.conv.fp32_precision", getattr(cudnn_mod, "conv", None)),
                ("cudnn.rnn.fp32_precision", getattr(cudnn_mod, "rnn", None)),
            ):
                if obj is not None and key in saved_flags:
                    try:
                        if str(getattr(obj, "fp32_precision")) != str(saved_flags[key]):
                            setattr(obj, "fp32_precision", str(saved_flags[key]))
                    except Exception as exc:  # noqa: BLE001
                        restore_errors.append(f"restore_{key}: {type(exc).__name__}: {exc}")
            # If the trial itself mixed legacy + new cuDNN APIs so cudnn.allow_tf32 still raises, clear via legacy.
            if "cudnn.allow_tf32" in saved_flags:
                try:
                    _ = bool(cudnn_mod.allow_tf32)
                except Exception:  # noqa: BLE001
                    try:
                        cudnn_mod.allow_tf32 = bool(saved_flags["cudnn.allow_tf32"])
                    except Exception as exc:  # noqa: BLE001
                        restore_errors.append(f"restore_cudnn.allow_tf32_fallback: {type(exc).__name__}: {exc}")

    # Domain B: Matmul TF32 / fp32_precision (cuda.matmul + mkldnn.matmul + float32_matmul_precision).
    mm_legacy_ok = ("float32_matmul_precision" in current_flags) and ("cuda.matmul.allow_tf32" in current_flags)
    mm_legacy_changed = mm_legacy_ok and (
        ("float32_matmul_precision" in saved_flags and current_flags["float32_matmul_precision"] != saved_flags["float32_matmul_precision"])
        or ("cuda.matmul.allow_tf32" in saved_flags and current_flags["cuda.matmul.allow_tf32"] != saved_flags["cuda.matmul.allow_tf32"])
    )
    mm_new_changed = any(
        k in saved_flags
        and current_flags.get(k) != saved_flags[k]
        and not _is_equivalent_default_ieee(k, saved_flags[k], current_flags.get(k), saved_flags, current_flags)
        for k in ("cuda.matmul.fp32_precision", "mkldnn.matmul.fp32_precision")
    )
    if generic_changed or not mm_legacy_ok or mm_legacy_changed or mm_new_changed:
        if mm_legacy_ok and mm_legacy_changed and not generic_changed:
            # Pure legacy matmul mutation -> restore strictly via legacy API, preserving distinct
            # mkldnn.matmul ("none"/"ieee") + cuda.matmul.allow_tf32=True state when present.
            saved_mkldnn_mm = saved_flags.get("mkldnn.matmul.fp32_precision")
            cur_mkldnn_mm = current_flags.get("mkldnn.matmul.fp32_precision")
            mkldnn_mm_changed = (
                "mkldnn.matmul.fp32_precision" in saved_flags
                and cur_mkldnn_mm != saved_mkldnn_mm
                and not _is_equivalent_default_ieee(
                    "mkldnn.matmul.fp32_precision", saved_mkldnn_mm, cur_mkldnn_mm, saved_flags, current_flags
                )
            )
            cuda_tf32_with_ieee_mkldnn = (
                saved_flags.get("cuda.matmul.allow_tf32") is True
                and saved_mkldnn_mm in ("none", "ieee")
            )
            if cuda_tf32_with_ieee_mkldnn:
                if mkldnn_mm_changed:
                    try:
                        torch.set_float32_matmul_precision("highest")
                    except Exception as exc:  # noqa: BLE001
                        restore_errors.append(f"restore_float32_matmul_precision: {type(exc).__name__}: {exc}")
                if cuda_matmul is not None:
                    try:
                        if bool(cuda_matmul.allow_tf32) != True:  # noqa: E712
                            cuda_matmul.allow_tf32 = True
                    except Exception as exc:  # noqa: BLE001
                        restore_errors.append(f"restore_cuda.matmul.allow_tf32: {type(exc).__name__}: {exc}")
            elif not mkldnn_mm_changed and cuda_matmul is not None and "cuda.matmul.allow_tf32" in saved_flags:
                try:
                    if bool(cuda_matmul.allow_tf32) != bool(saved_flags["cuda.matmul.allow_tf32"]):
                        cuda_matmul.allow_tf32 = bool(saved_flags["cuda.matmul.allow_tf32"])
                except Exception as exc:  # noqa: BLE001
                    restore_errors.append(f"restore_cuda.matmul.allow_tf32: {type(exc).__name__}: {exc}")
                if "float32_matmul_precision" in saved_flags:
                    try:
                        if str(torch.get_float32_matmul_precision()) != str(saved_flags["float32_matmul_precision"]):
                            torch.set_float32_matmul_precision(str(saved_flags["float32_matmul_precision"]))
                    except Exception as exc:  # noqa: BLE001
                        restore_errors.append(f"restore_float32_matmul_precision: {type(exc).__name__}: {exc}")
            else:
                if "float32_matmul_precision" in saved_flags and current_flags.get("float32_matmul_precision") != saved_flags["float32_matmul_precision"]:
                    try:
                        torch.set_float32_matmul_precision(str(saved_flags["float32_matmul_precision"]))
                    except Exception as exc:  # noqa: BLE001
                        restore_errors.append(f"restore_float32_matmul_precision: {type(exc).__name__}: {exc}")
                if cuda_matmul is not None and "cuda.matmul.allow_tf32" in saved_flags:
                    try:
                        if bool(cuda_matmul.allow_tf32) != bool(saved_flags["cuda.matmul.allow_tf32"]):
                            cuda_matmul.allow_tf32 = bool(saved_flags["cuda.matmul.allow_tf32"])
                    except Exception as exc:  # noqa: BLE001
                        restore_errors.append(f"restore_cuda.matmul.allow_tf32: {type(exc).__name__}: {exc}")
        else:
            for key, obj in (
                ("cuda.matmul.fp32_precision", cuda_matmul),
                ("mkldnn.matmul.fp32_precision", getattr(mkldnn_mod, "matmul", None)),
            ):
                if obj is not None and key in saved_flags:
                    try:
                        if str(getattr(obj, "fp32_precision")) != str(saved_flags[key]):
                            setattr(obj, "fp32_precision", str(saved_flags[key]))
                    except Exception as exc:  # noqa: BLE001
                        restore_errors.append(f"restore_{key}: {type(exc).__name__}: {exc}")
            # If the trial itself mixed legacy allow_tf32 + new fp32_precision so legacy getters still raise,
            # clear the mixed state cleanly via legacy API.
            legacy_still_broken = False
            try:
                if "float32_matmul_precision" in saved_flags:
                    _ = torch.get_float32_matmul_precision()
                if cuda_matmul is not None and "cuda.matmul.allow_tf32" in saved_flags:
                    _ = cuda_matmul.allow_tf32
            except Exception:  # noqa: BLE001
                legacy_still_broken = True
            if legacy_still_broken:
                try:
                    if "float32_matmul_precision" in saved_flags:
                        torch.set_float32_matmul_precision(str(saved_flags["float32_matmul_precision"]))
                    if cuda_matmul is not None and "cuda.matmul.allow_tf32" in saved_flags:
                        if bool(cuda_matmul.allow_tf32) != bool(saved_flags["cuda.matmul.allow_tf32"]):
                            cuda_matmul.allow_tf32 = bool(saved_flags["cuda.matmul.allow_tf32"])
                except Exception as exc:  # noqa: BLE001
                    restore_errors.append(f"restore_matmul_tf32_fallback: {type(exc).__name__}: {exc}")

    # Restore non-TF32 CUDA matmul, SDP, BLAS, linalg, cuDNN, and mkldnn flags.
    if cuda_matmul is not None:
        for attr in (
            "allow_fp16_reduced_precision_reduction",
            "allow_bf16_reduced_precision_reduction",
            "allow_fp16_accumulation",
        ):
            fkey = f"cuda.matmul.{attr}"
            if fkey in saved_flags and current_flags.get(fkey) != saved_flags[fkey]:
                try:
                    setattr(cuda_matmul, attr, bool(saved_flags[fkey]))
                except Exception as exc:  # noqa: BLE001
                    restore_errors.append(f"restore_{fkey}: {type(exc).__name__}: {exc}")

    if cuda_backends is not None:
        for key_suffix, setter_name in (
            ("flash", "enable_flash_sdp"),
            ("mem_efficient", "enable_mem_efficient_sdp"),
            ("math", "enable_math_sdp"),
            ("cudnn", "enable_cudnn_sdp"),
            ("fp16_bf16_reduction_math", "allow_fp16_bf16_reduction_math_sdp"),
        ):
            fkey = f"cuda.sdp.{key_suffix}"
            setter = getattr(cuda_backends, setter_name, None)
            if fkey in saved_flags and callable(setter) and current_flags.get(fkey) != saved_flags[fkey]:
                try:
                    setter(bool(saved_flags[fkey]))
                except Exception as exc:  # noqa: BLE001
                    restore_errors.append(f"restore_{fkey}: {type(exc).__name__}: {exc}")

        for lib_key, fn_name in (
            ("cuda.preferred_blas_library", "preferred_blas_library"),
            ("cuda.preferred_linalg_library", "preferred_linalg_library"),
        ):
            fn = getattr(cuda_backends, fn_name, None)
            if lib_key in raw_objects and callable(fn) and current_flags.get(lib_key) != saved_flags.get(lib_key):
                try:
                    fn(raw_objects[lib_key])
                except Exception as exc:  # noqa: BLE001
                    restore_errors.append(f"restore_{lib_key}: {type(exc).__name__}: {exc}")

    cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
    if cudnn is not None:
        for attr in ("deterministic", "benchmark", "enabled"):
            fkey = f"cudnn.{attr}"
            if fkey in saved_flags and current_flags.get(fkey) != saved_flags[fkey]:
                try:
                    setattr(cudnn, attr, bool(saved_flags[fkey]))
                except Exception as exc:  # noqa: BLE001
                    restore_errors.append(f"restore_{fkey}: {type(exc).__name__}: {exc}")

    mkldnn = getattr(getattr(torch, "backends", None), "mkldnn", None)
    if mkldnn is not None and "mkldnn.enabled" in saved_flags and current_flags.get("mkldnn.enabled") != saved_flags["mkldnn.enabled"]:
        try:
            mkldnn.enabled = bool(saved_flags["mkldnn.enabled"])
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_mkldnn.enabled: {type(exc).__name__}: {exc}")

    # Restore autocast states.
    for dev_type in ("cpu", "cuda"):
        en_key = f"autocast.{dev_type}.enabled"
        dt_key = f"autocast.{dev_type}.dtype"
        if en_key in saved_flags and current_flags.get(en_key) != saved_flags[en_key]:
            try:
                torch.set_autocast_enabled(dev_type, bool(saved_flags[en_key]))
            except Exception as exc:  # noqa: BLE001
                restore_errors.append(f"restore_{en_key}: {type(exc).__name__}: {exc}")
        if dt_key in raw_objects and current_flags.get(dt_key) != saved_flags.get(dt_key):
            try:
                torch.set_autocast_dtype(dev_type, raw_objects[dt_key])
            except Exception as exc:  # noqa: BLE001
                restore_errors.append(f"restore_{dt_key}: {type(exc).__name__}: {exc}")
    if "autocast.cache_enabled" in saved_flags and current_flags.get("autocast.cache_enabled") != saved_flags["autocast.cache_enabled"]:
        try:
            torch.set_autocast_cache_enabled(bool(saved_flags["autocast.cache_enabled"]))
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_autocast.cache_enabled: {type(exc).__name__}: {exc}")

    if "deterministic_algorithms" in saved_flags and hasattr(torch, "use_deterministic_algorithms"):
        if (
            current_flags.get("deterministic_algorithms") != saved_flags["deterministic_algorithms"]
            or current_flags.get("deterministic_algorithms_warn_only")
            != saved_flags.get("deterministic_algorithms_warn_only", False)
        ):
            try:
                torch.use_deterministic_algorithms(
                    bool(saved_flags["deterministic_algorithms"]),
                    warn_only=bool(saved_flags.get("deterministic_algorithms_warn_only", False)),
                )
            except Exception as exc:  # noqa: BLE001
                restore_errors.append(f"restore_deterministic_algorithms: {type(exc).__name__}: {exc}")

    if "default_dtype" in raw_objects and current_flags.get("default_dtype") != saved_flags.get("default_dtype"):
        try:
            torch.set_default_dtype(raw_objects["default_dtype"])
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_default_dtype: {type(exc).__name__}: {exc}")

    # Restore default_device WITHOUT leaving a DeviceContext overhead mode behind when none existed!
    if hasattr(torch, "set_default_device") and (
        current_flags.get("default_device") != saved_flags.get("default_device")
        or current_flags.get("default_device_mode_active") != saved_flags.get("default_device_mode_active")
    ):
        try:
            if not saved_flags.get("default_device_mode_active", False):
                torch.set_default_device(None)
            elif "default_device" in raw_objects:
                torch.set_default_device(raw_objects["default_device"])
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_default_device: {type(exc).__name__}: {exc}")

    if "num_threads" in saved_flags and current_flags.get("num_threads") != saved_flags["num_threads"]:
        try:
            torch.set_num_threads(int(saved_flags["num_threads"]))
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_num_threads: {type(exc).__name__}: {exc}")

    if "grad_enabled" in saved_flags and current_flags.get("grad_enabled") != saved_flags["grad_enabled"]:
        try:
            torch.set_grad_enabled(bool(saved_flags["grad_enabled"]))
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_grad_enabled: {type(exc).__name__}: {exc}")

    if "flush_denormal" in saved_flags and current_flags.get("flush_denormal") != saved_flags["flush_denormal"]:
        try:
            torch.set_flush_denormal(bool(saved_flags["flush_denormal"]))
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_flush_denormal: {type(exc).__name__}: {exc}")

    if (
        "cuda_persisting_l2_cache_size" in saved_flags
        and current_flags.get("cuda_persisting_l2_cache_size") != saved_flags["cuda_persisting_l2_cache_size"]
    ):
        l2_err = _set_persisting_l2_cache_size(int(saved_flags["cuda_persisting_l2_cache_size"]))
        if l2_err is not None:
            restore_errors.append(f"restore_cuda_persisting_l2_cache_size: {l2_err}")

    if saved_cpu_rng is not None and "cpu_rng_state" in mutated_fields:
        try:
            torch.random.set_rng_state(saved_cpu_rng.clone())
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_cpu_rng_state: {type(exc).__name__}: {exc}")

    if saved_cuda_map is not None and changed_cuda_rng_devices:
        for d_idx in changed_cuda_rng_devices:
            try:
                torch.cuda.set_rng_state(saved_cuda_map[d_idx].clone(), d_idx)
            except Exception as exc:  # noqa: BLE001
                restore_errors.append(f"restore_cuda_rng_state[{d_idx}]: {type(exc).__name__}: {exc}")

    # Post-restore verification of all captured scalar flags.
    post_flags, _, _ = _read_torch_backend_flags(torch)
    for key, before_val in saved_flags.items():
        after_val = post_flags.get(key)
        if after_val == before_val:
            continue
        if _is_equivalent_default_ieee(key, before_val, after_val, saved_flags, post_flags):
            continue
        restore_errors.append(f"verify_{key}: expected {before_val!r}, got {after_val!r}")

    # Synchronize CUDA; only empty allocator cache when explicitly requested (outside timed loops!).
    cuda_synced = False
    cuda_cache_emptied = False
    try:
        if bool(torch.cuda.is_available()) and bool(torch.cuda.is_initialized()):
            if sync_cuda:
                _sync_cuda_devices(torch, device_index=device_index)
                cuda_synced = True
            if empty_cuda_cache:
                torch.cuda.empty_cache()
                cuda_cache_emptied = True
    except (RuntimeError, AssertionError, OSError, AttributeError) as exc:
        restore_errors.append(f"cuda_cleanup: {type(exc).__name__}: {exc}")

    unique_mutated = sorted(set(mutated_fields))
    exec_mutated = [f for f in unique_mutated if f not in _RNG_STATE_FIELDS]
    rng_mutated = [f for f in unique_mutated if f in _RNG_STATE_FIELDS]
    not_captured = dict(snapshot.get("not_captured_fields") or {})

    return {
        "device_state_restored": len(restore_errors) == 0,
        "captured_fields": list(snapshot.get("captured_fields") or []),
        "not_captured_fields": not_captured,
        "all_tracked_fields_captured": len(not_captured) == 0,
        "mutated_fields": unique_mutated,
        "execution_mutated_fields": exec_mutated,
        "rng_mutated_fields": rng_mutated,
        "mutations": mutations,
        "cuda_synced": cuda_synced,
        "cuda_cache_emptied": cuda_cache_emptied,
        "cuda_lazily_initialized": cuda_lazily_initialized,
        "restore_errors": restore_errors,
    }


class DeviceStateIsolation:
    """Context manager saving and restoring PyTorch/CUDA state around each trial (issue #1419).

    Defaults ``empty_cuda_cache=False`` so per-invocation isolation never forces ``cudaMalloc``
    inside timed benchmark regions (Lightspeed, Zhao 2026).
    """

    def __init__(
        self,
        *,
        sync_cuda: bool = True,
        empty_cuda_cache: bool = False,
        include_cuda_rng: bool | None = None,
        device_index: int | None = None,
    ) -> None:
        self.sync_cuda = bool(sync_cuda)
        self.empty_cuda_cache = bool(empty_cuda_cache)
        self.include_cuda_rng = include_cuda_rng
        self.device_index = device_index
        self._snapshot: dict[str, Any] | None = None
        self.report: dict[str, Any] = {
            "device_state_restored": False,
            "captured_fields": [],
            "not_captured_fields": {},
            "all_tracked_fields_captured": False,
            "mutated_fields": [],
            "execution_mutated_fields": [],
            "rng_mutated_fields": [],
            "mutations": {},
            "cuda_synced": False,
            "cuda_cache_emptied": False,
            "restore_errors": [],
        }

    def __enter__(self) -> DeviceStateIsolation:
        self._snapshot = snapshot_device_state(
            include_cuda_rng=self.include_cuda_rng,
            device_index=self.device_index,
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._snapshot is not None:
            self.report = restore_device_state(
                self._snapshot,
                sync_cuda=self.sync_cuda,
                empty_cuda_cache=self.empty_cuda_cache,
                device_index=self.device_index,
            )
        return False


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for the regularized incomplete beta function."""
    max_iter = 300
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t_value: float, df: int) -> float:
    """Exact one-sided upper-tail survival probability ``P(T >= t_value)`` for Student-t(``df``)."""
    if df < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {df!r}")
    if t_value == 0.0:
        return 0.5
    x = float(df) / (float(df) + float(t_value) * float(t_value))
    half_tail = 0.5 * _regularized_incomplete_beta(0.5 * float(df), 0.5, x)
    return half_tail if t_value > 0.0 else 1.0 - half_tail


def student_t_critical(df: int, alpha_one_sided: float) -> float:
    """Exact upper-tail critical value ``t_{df, 1 - alpha}`` for one-sided Student-t test."""
    if df < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {df!r}")
    if not (0.0 < alpha_one_sided < 0.5):
        raise ValueError(f"alpha_one_sided must be in (0, 0.5), got {alpha_one_sided!r}")
    lo = 0.0
    hi = 1.0
    while student_t_sf(hi, df) > alpha_one_sided:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_sf(mid, df) > alpha_one_sided:
            lo = mid
        else:
            hi = mid
    return hi


def evaluate_paired_significance(
    reference_times: Sequence[float],
    candidate_times: Sequence[float],
    *,
    sigma_threshold: float = DEFAULT_SIGMA_THRESHOLD,
    min_speedup_margin: float = 0.0,
    min_pairs: int = MIN_PAIRED_SAMPLES,
) -> dict[str, Any]:
    """Lightspeed §3.2 paired one-sided Student-t test at the 3-sigma normal significance level (issue #1419).

    Computes paired log-latency ratios ``r_i = log(t_A^(i) / t_B^(i))`` (positive = candidate B faster)
    and tests against ``log(1 + min_speedup_margin)`` using Student-t(``df = n - 1``) at one-sided
    level ``alpha = Phi(-sigma_threshold)`` (``0.0013499`` for ``sigma_threshold = 3.0``).

    Zero paired variance fails closed (``verdict = "indistinguishable_within_3sigma"``) rather than
    declaring a timer-quantized constant difference statistically significant.
    """
    if isinstance(sigma_threshold, bool) or not math.isfinite(float(sigma_threshold)) or float(sigma_threshold) <= 0.0:
        raise ValueError(f"sigma_threshold must be finite and > 0, got {sigma_threshold!r}")
    if isinstance(min_speedup_margin, bool) or not math.isfinite(float(min_speedup_margin)) or float(min_speedup_margin) < 0.0:
        raise ValueError(f"min_speedup_margin must be finite and >= 0, got {min_speedup_margin!r}")
    if isinstance(min_pairs, bool) or int(min_pairs) < 2:
        raise ValueError(f"min_pairs must be >= 2, got {min_pairs!r}")

    sigma = float(sigma_threshold)
    margin = float(min_speedup_margin)
    min_n = int(min_pairs)

    ref = [float(x) for x in reference_times]
    cand = [float(x) for x in candidate_times]
    if len(ref) != len(cand):
        raise ValueError(f"reference_times ({len(ref)}) and candidate_times ({len(cand)}) must have equal length")
    n = len(ref)
    if n < min_n:
        raise ValueError(
            f"at least {min_n} paired measurements are required for Lightspeed Student-t inference, got n={n}"
        )
    if any(not math.isfinite(x) or x < 0.0 for x in ref) or any(not math.isfinite(x) or x < 0.0 for x in cand):
        raise ValueError("all timing values must be finite and >= 0")

    def _sample_std(vals: Sequence[float], mean_val: float) -> float:
        if min(vals) == max(vals):
            return 0.0
        var = sum((v - mean_val) ** 2 for v in vals) / float(len(vals) - 1)
        return math.sqrt(max(0.0, var))

    diffs = [a - b for a, b in zip(ref, cand)]
    mean_ref = sum(ref) / float(n)
    mean_cand = sum(cand) / float(n)
    std_ref = _sample_std(ref, mean_ref)
    std_cand = _sample_std(cand, mean_cand)
    mean_diff = sum(diffs) / float(n)
    std_diff = _sample_std(diffs, mean_diff)
    se_diff = std_diff / math.sqrt(float(n))

    df = n - 1
    alpha_one_sided = 0.5 * math.erfc(sigma / math.sqrt(2.0))
    t_crit = student_t_critical(df, alpha_one_sided)
    ci_low = mean_diff - t_crit * se_diff
    ci_high = mean_diff + t_crit * se_diff

    has_zero_timing = any(x <= 0.0 for x in ref) or any(x <= 0.0 for x in cand)
    log_margin = math.log1p(margin)

    if has_zero_timing:
        log_ratios: list[float] | None = None
        mean_log_ratio: float | None = None
        std_log_ratio: float | None = None
        se_log_ratio: float | None = None
        geom_speedup: float | None = None
        t_stat: float | None = None
        p_one_sided: float | None = None
        zero_variance = se_diff <= 1e-12 * max(1.0, abs(mean_diff))
        significant = False
        verdict = "indistinguishable_within_3sigma"
        test_warning: str | None = (
            "non-positive timing observed (0.0s); log-ratio Student-t test failed closed as indistinguishable"
        )
    else:
        log_ratios = [math.log(a / b) for a, b in zip(ref, cand)]
        mean_log_ratio = sum(log_ratios) / float(n)
        std_log_ratio = _sample_std(log_ratios, mean_log_ratio)
        se_log_ratio = std_log_ratio / math.sqrt(float(n))
        geom_speedup = math.exp(mean_log_ratio)
        zero_variance = (
            (min(log_ratios) == max(log_ratios))
            or (se_log_ratio <= 1e-12 * max(1.0, abs(mean_log_ratio)))
        )
        if zero_variance:
            t_stat = None
            p_one_sided = None
            significant = False
            verdict = "indistinguishable_within_3sigma"
            test_warning = (
                "zero paired variance across log-latency ratios; Student-t test is undefined and fails closed "
                "as indistinguishable (check timer resolution or execution jitter)"
            )
        else:
            test_warning = None
            t_stat = mean_log_ratio / se_log_ratio
            t_faster = (mean_log_ratio - log_margin) / se_log_ratio
            t_slower = (-mean_log_ratio - log_margin) / se_log_ratio
            if mean_log_ratio > log_margin and t_faster >= t_crit:
                significant = True
                verdict = "faster"
                p_one_sided = student_t_sf(t_faster, df)
            elif -mean_log_ratio > log_margin and t_slower >= t_crit:
                significant = True
                verdict = "slower"
                p_one_sided = student_t_sf(t_slower, df)
            else:
                significant = False
                verdict = "indistinguishable_within_3sigma"
                p_one_sided = student_t_sf(max(t_faster, t_slower), df)

    speedup_ratio = (mean_ref / mean_cand) if mean_cand > 0.0 else None
    relative_speedup = (mean_diff / mean_ref) if mean_ref > 0.0 else None

    return {
        "n_pairs": n,
        "degrees_of_freedom": df,
        "sigma_threshold": sigma,
        "alpha_one_sided": alpha_one_sided,
        "t_critical": t_crit,
        "min_speedup_margin": margin,
        "statistic": "paired_log_latency_ratio_student_t",
        "mean_reference": mean_ref,
        "mean_candidate": mean_cand,
        "std_reference": std_ref,
        "std_candidate": std_cand,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "se_diff": se_diff,
        "mean_log_ratio": mean_log_ratio,
        "std_log_ratio": std_log_ratio,
        "se_log_ratio": se_log_ratio,
        "t_statistic": t_stat,
        "p_value_one_sided": p_one_sided,
        "zero_variance": zero_variance,
        "warning": test_warning,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "geometric_speedup_ratio": geom_speedup,
        "speedup_ratio": speedup_ratio,
        "relative_speedup": relative_speedup,
        "significant": significant,
        "verdict": verdict,
        "paired_diffs": diffs,
        "paired_log_ratios": log_ratios,
    }


def _cuda_active_device_indices(torch_mod: Any) -> list[int] | None:
    """Return CUDA device indices currently holding a primary context (read-only, never initializes GPUs)."""
    primary_fn = getattr(torch_mod.cuda, "_primary_context_devices", None)
    if callable(primary_fn):
        try:
            return [int(d) for d in primary_fn()]
        except Exception:  # noqa: BLE001
            pass
    has_ctx = getattr(getattr(torch_mod, "_C", None), "_cuda_hasPrimaryContext", None)
    if callable(has_ctx):
        try:
            return [int(d) for d in range(int(torch_mod.cuda.device_count())) if has_ctx(d)]
        except Exception:  # noqa: BLE001
            pass
    return None


def _extract_cuda_device_indices(value: Any) -> set[int]:
    """Extract logical CUDA device indices from any CUDA tensor(s) in ``value`` without initializing CUDA."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return set()
    found: set[int] = set()
    stack: list[Any] = [value]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        if isinstance(item, torch_mod.Tensor):
            if item.is_cuda and item.device.index is not None:
                found.add(int(item.device.index))
            continue
        oid = id(item)
        if oid in seen:
            continue
        if isinstance(item, Mapping):
            seen.add(oid)
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            seen.add(oid)
            stack.extend(item)
    return found


def _sync_cuda_devices(
    torch_mod: Any,
    *,
    device_index: int | None = None,
    extra_devices: Iterable[int] = (),
) -> None:
    """Synchronize active/benchmarked CUDA devices without creating stray contexts on unused GPUs."""
    n_devs = int(torch_mod.cuda.device_count())
    if n_devs <= 0:
        return
    targets: set[int] = set()
    active = _cuda_active_device_indices(torch_mod)
    if active is not None:
        # Read-only primary-context list already includes every GPU that ran any CUDA kernel;
        # avoid forcing a stray primary context on an unused default device_index (e.g. GPU 0
        # when benchmarking solely on GPU 1).
        for d in active:
            if 0 <= int(d) < n_devs:
                targets.add(int(d))
        if not targets and device_index is not None and not isinstance(device_index, bool):
            d_idx = int(device_index)
            if 0 <= d_idx < n_devs:
                targets.add(d_idx)
    else:
        try:
            cur = int(torch_mod.cuda.current_device())
            if 0 <= cur < n_devs:
                targets.add(cur)
        except Exception:  # noqa: BLE001
            pass
        if device_index is not None and not isinstance(device_index, bool):
            d_idx = int(device_index)
            if 0 <= d_idx < n_devs:
                targets.add(d_idx)
    for d in extra_devices:
        if not isinstance(d, bool):
            d_idx = int(d)
            if 0 <= d_idx < n_devs:
                targets.add(d_idx)
    if not targets:
        torch_mod.cuda.synchronize()
        return
    for d_idx in sorted(targets):
        torch_mod.cuda.synchronize(d_idx)


def _default_cuda_sync(
    device_index: int | None = None,
    *,
    extra_devices: Iterable[int] = (),
) -> None:
    try:
        import torch
    except ImportError:
        return
    if not bool(torch.cuda.is_available()) or not bool(torch.cuda.is_initialized()):
        return
    # Propagate CUDA synchronization failures instead of swallowing them into invalid benchmark timings.
    _sync_cuda_devices(torch, device_index=device_index, extra_devices=extra_devices)


def _clone_tensor_payload(value: Any) -> Any:
    """Snapshot independent CPU copies of tensor outputs so reusable buffers cannot alias across arms."""
    try:
        import torch
    except ImportError:
        return value
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu").clone()
    if isinstance(value, Mapping):
        return {k: _clone_tensor_payload(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_clone_tensor_payload(v) for v in value)
    if isinstance(value, list):
        return [_clone_tensor_payload(v) for v in value]
    return value


def _build_pair_schedule(n_pairs: int, order_mode: str, seed: int | None) -> list[tuple[str, str]]:
    if order_mode == "abab":
        return [("A", "B")] * n_pairs
    if order_mode == "abba":
        return [("A", "B") if i % 2 == 0 else ("B", "A") for i in range(n_pairs)]
    if order_mode == "randomized_block":
        n_ab = n_pairs // 2
        n_ba = n_pairs - n_ab
        schedule = [("A", "B")] * n_ab + [("B", "A")] * n_ba
        rng = random.Random(seed)
        rng.shuffle(schedule)
        return schedule
    raise ValueError(f"order_mode must be one of {LIGHTSPEED_ORDER_MODES}, got {order_mode!r}")


def interleaved_paired_benchmark(
    reference_fn: Callable[[], Any],
    candidate_fn: Callable[[], Any],
    *,
    n_pairs: int = 8,
    warmup: int = 2,
    order_mode: str = DEFAULT_ORDER_MODE,
    seed: int | None = 0,
    sigma_threshold: float = DEFAULT_SIGMA_THRESHOLD,
    min_speedup_margin: float = 0.0,
    sync_cuda: bool = True,
    sync_fn: Callable[[], None] | None = None,
    timer: Callable[[], float] | None = None,
    device_index: int | None = None,
    isolate_device_state: bool = True,
    include_cuda_rng: bool | None = None,
    clear_cache_before_benchmark: bool = False,
    outputs_out: dict[str, Any] | None = None,
    pair_output_auditor: Callable[[int, Any, Any], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run interleaved ``A`` (reference) vs ``B`` (candidate) paired benchmark with Student-t 3-sigma test.

    Defaults to ``order_mode="abba"`` (counterbalanced AB/BA pairs canceling linear thermal/boost drift
    to zero) and ``n_pairs=8`` (requiring ``n_pairs >= 5`` per Lightspeed §3.2).

    Preserves the CUDA allocator cache between timed invocations (never calls ``empty_cache()``
    inside the measurement loop) and snapshots independent cloned copies of tensor outputs immediately
    after each measured invocation so reused output buffers cannot mask numerical errors.

    When ``pair_output_auditor`` is provided, it is invoked once per measured pair with
    ``(pair_idx, ref_output_copy, cand_output_copy)`` and the resulting list is returned under
    ``result["per_pair_audits"]`` (and mirrored to ``outputs_out["per_pair_audits"]`` when
    ``outputs_out`` is also supplied).
    """
    if isinstance(n_pairs, bool) or int(n_pairs) < MIN_PAIRED_SAMPLES:
        raise ValueError(f"n_pairs must be >= {MIN_PAIRED_SAMPLES}, got {n_pairs!r}")
    if isinstance(warmup, bool) or int(warmup) < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup!r}")
    if order_mode not in LIGHTSPEED_ORDER_MODES:
        raise ValueError(f"order_mode must be one of {LIGHTSPEED_ORDER_MODES}, got {order_mode!r}")

    n_pairs_i = int(n_pairs)
    warmup_i = int(warmup)
    clock = timer if timer is not None else time.perf_counter
    observed_cuda_devices: set[int] = set()
    need_output_device_scan = False
    if sync_fn is not None:
        def _sync(extra: Iterable[int] = ()) -> None:
            sync_fn()
    elif sync_cuda:
        try:
            import torch as _torch_sync_probe

            # Skip walking output payloads inside the timed window when PyTorch's read-only
            # primary-context query is available (it already sees every GPU that launched kernels).
            need_output_device_scan = _cuda_active_device_indices(_torch_sync_probe) is None
        except Exception:  # noqa: BLE001
            need_output_device_scan = True

        def _sync(extra: Iterable[int] = ()) -> None:
            _default_cuda_sync(device_index=device_index, extra_devices=extra)
    else:
        def _sync(extra: Iterable[int] = ()) -> None:
            return None

    if clear_cache_before_benchmark and sync_cuda:
        try:
            import torch
        except ImportError:
            torch = None  # type: ignore[assignment]
        if torch is not None and bool(torch.cuda.is_available()) and bool(torch.cuda.is_initialized()):
            _sync_cuda_devices(torch, device_index=device_index)
            torch.cuda.empty_cache()

    def _run_once(fn: Callable[[], Any], *, capture_copy: bool) -> tuple[float, Any, dict[str, Any] | None]:
        if isolate_device_state:
            # empty_cuda_cache=False: never flush the allocator cache inside the timed loop!
            with DeviceStateIsolation(
                sync_cuda=sync_cuda,
                empty_cuda_cache=False,
                include_cuda_rng=include_cuda_rng,
                device_index=device_index,
            ) as iso:
                _sync(observed_cuda_devices)
                t0 = float(clock())
                out = fn()
                if need_output_device_scan:
                    observed_cuda_devices.update(_extract_cuda_device_indices(out))
                _sync(observed_cuda_devices)
                t1 = float(clock())
            iso_report: dict[str, Any] | None = iso.report
        else:
            _sync(observed_cuda_devices)
            t0 = float(clock())
            out = fn()
            if need_output_device_scan:
                observed_cuda_devices.update(_extract_cuda_device_indices(out))
            _sync(observed_cuda_devices)
            t1 = float(clock())
            iso_report = None
        if not math.isfinite(t0) or not math.isfinite(t1):
            raise ValueError(f"timer returned non-finite timestamp: t0={t0!r}, t1={t1!r}")
        saved_out = _clone_tensor_payload(out) if capture_copy else None
        return max(0.0, t1 - t0), saved_out, iso_report

    schedule = _build_pair_schedule(n_pairs_i, order_mode, seed)
    execution_order: list[str] = []
    ref_times: list[float] = []
    cand_times: list[float] = []
    all_mutated_fields: set[str] = set()
    all_exec_mutated_fields: set[str] = set()
    all_rng_mutated_fields: set[str] = set()
    all_restore_errors: list[str] = []
    per_call_mutations: list[dict[str, Any]] = []
    all_restored = True
    captured_fields_union: set[str] = set()
    not_captured_union: dict[str, str] = {}
    last_ref_out: Any = None
    last_cand_out: Any = None
    want_outputs = outputs_out is not None
    need_per_pair_audit = pair_output_auditor is not None
    per_pair_audits: list[dict[str, Any]] = []

    def _record_iso(iso_rep: dict[str, Any] | None, *, phase: str, idx: int, arm: str) -> None:
        nonlocal all_restored
        if iso_rep is None:
            return
        captured_fields_union.update(str(f) for f in (iso_rep.get("captured_fields") or ()))
        for k, v in (iso_rep.get("not_captured_fields") or {}).items():
            not_captured_union.setdefault(str(k), str(v))
        errs = [str(e) for e in (iso_rep.get("restore_errors") or ())]
        muts = [str(m) for m in (iso_rep.get("mutated_fields") or ())]
        exec_muts = [str(m) for m in (iso_rep.get("execution_mutated_fields") or ())]
        rng_muts = [str(m) for m in (iso_rep.get("rng_mutated_fields") or ())]
        mut_dict = dict(iso_rep.get("mutations") or {})
        # During warmup, first-time lazy CUDA initialization prepares the CUDA context before measured
        # pairs begin (where every pair captures & restores CUDA RNG cleanly). Strip the benign warmup
        # lazy-init entry from restore_errors AND rng_mutated_fields (there was no prior CUDA RNG to
        # mutate/restore), while still failing closed on measured pairs (e.g. warmup=0 without
        # include_cuda_rng=True) and on any real execution-flag mutation during warmup!
        if phase == "warmup" and iso_rep.get("cuda_lazily_initialized"):
            errs = [e for e in errs if not e.startswith("cuda_rng_state: CUDA was lazily initialized")]
            muts = [m for m in muts if m != "cuda_rng_state"]
            rng_muts = [m for m in rng_muts if m != "cuda_rng_state"]
            mut_dict.pop("cuda_rng_state", None)
            if errs:
                all_restored = False
        elif not iso_rep.get("device_state_restored", False):
            all_restored = False
        all_restore_errors.extend(errs)
        if muts:
            all_mutated_fields.update(muts)
            all_exec_mutated_fields.update(exec_muts)
            all_rng_mutated_fields.update(rng_muts)
            per_call_mutations.append({
                "phase": phase,
                "pair_index": idx,
                "arm": arm,
                "mutated_fields": muts,
                "execution_mutated_fields": exec_muts,
                "mutations": mut_dict,
            })

    # Interleaved warmup pairs (excluded from measured timings, INCLUDED in device-state isolation audit!).
    for w_idx in range(warmup_i):
        _, _, iso_a = _run_once(reference_fn, capture_copy=False)
        _record_iso(iso_a, phase="warmup", idx=w_idx, arm="A")
        _, _, iso_b = _run_once(candidate_fn, capture_copy=False)
        _record_iso(iso_b, phase="warmup", idx=w_idx, arm="B")

    for pair_idx, (first_arm, second_arm) in enumerate(schedule):
        pair_t: dict[str, float] = {}
        pair_outs: dict[str, Any] = {}
        is_last_pair = pair_idx == n_pairs_i - 1
        should_capture = need_per_pair_audit or (want_outputs and is_last_pair)
        for arm in (first_arm, second_arm):
            fn = reference_fn if arm == "A" else candidate_fn
            elapsed, out_copy, iso_rep = _run_once(fn, capture_copy=should_capture)
            execution_order.append(arm)
            pair_t[arm] = elapsed
            if should_capture:
                pair_outs[arm] = out_copy
            _record_iso(iso_rep, phase="measured", idx=pair_idx, arm=arm)
        ref_times.append(pair_t["A"])
        cand_times.append(pair_t["B"])
        if need_per_pair_audit and pair_output_auditor is not None:
            per_pair_audits.append(pair_output_auditor(pair_idx, pair_outs.get("A"), pair_outs.get("B")))
        if want_outputs and is_last_pair:
            last_ref_out = pair_outs.get("A")
            last_cand_out = pair_outs.get("B")

    if outputs_out is not None:
        outputs_out["reference"] = last_ref_out
        outputs_out["candidate"] = last_cand_out
        if need_per_pair_audit:
            outputs_out["per_pair_audits"] = per_pair_audits

    sig = evaluate_paired_significance(
        ref_times,
        cand_times,
        sigma_threshold=sigma_threshold,
        min_speedup_margin=min_speedup_margin,
        min_pairs=MIN_PAIRED_SAMPLES,
    )
    result: dict[str, Any] = {
        "protocol": LIGHTSPEED_PROTOCOL,
        "order_mode": order_mode,
        "seed": seed if order_mode == "randomized_block" else None,
        "warmup_pairs": warmup_i,
        "n_pairs": n_pairs_i,
        "execution_order": execution_order,
        "reference_times": ref_times,
        "candidate_times": cand_times,
        "paired_comparison": sig,
        "verdict": sig["verdict"],
        "device_state": {
            "isolated": bool(isolate_device_state),
            "device_state_restored": bool(all_restored) if isolate_device_state else False,
            "captured_fields": sorted(captured_fields_union),
            "not_captured_fields": not_captured_union,
            "all_tracked_fields_captured": len(not_captured_union) == 0 if isolate_device_state else False,
            "mutated_fields": sorted(all_mutated_fields),
            "execution_mutated_fields": sorted(all_exec_mutated_fields),
            "rng_mutated_fields": sorted(all_rng_mutated_fields),
            "per_call_mutations": per_call_mutations,
            "restore_errors": all_restore_errors,
        },
    }
    if need_per_pair_audit:
        result["per_pair_audits"] = per_pair_audits
    return result


def _normalize_torch_dtype(dtype: Any) -> Any:
    if dtype is None:
        return None
    import torch

    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        key = dtype.strip().lower().removeprefix("torch.")
        aliases = {
            "fp64": torch.float64,
            "float64": torch.float64,
            "double": torch.float64,
            "fp32": torch.float32,
            "float32": torch.float32,
            "float": torch.float32,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "half": torch.float16,
        }
        if key in aliases:
            return aliases[key]
        resolved = getattr(torch, key, None)
        if isinstance(resolved, torch.dtype):
            return resolved
    raise ValueError(f"unsupported torch dtype specification: {dtype!r}")


def _default_tolerances_for_dtype(dtype: Any) -> tuple[float, float]:
    import torch

    if isinstance(dtype, torch.dtype) and not dtype.is_floating_point and not dtype.is_complex:
        # Discrete integer / boolean outputs (e.g. token IDs, argmax indices) require exact equality by default.
        return 0.0, 0.0
    if dtype in (torch.float64, torch.complex128):
        return 1e-7, 1e-7
    if dtype in (torch.float32, torch.complex64):
        return 1e-4, 1e-4
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    if dtype == torch.float16 or dtype == getattr(torch, "complex32", None):
        return 1e-2, 1e-2
    return 1e-3, 1e-3


def _exact_discrete_abs_diff(cand_cpu: Any, ref_cpu: Any) -> tuple[Any, Any]:
    """Compute overflow-free ``(|cand - ref|, |ref|)`` for integer/bool tensors preserving exact equality."""
    import torch

    if cand_cpu.dtype == torch.bool and ref_cpu.dtype == torch.bool:
        return (cand_cpu != ref_cpu).to(torch.float64), ref_cpu.to(torch.float64)

    u64 = getattr(torch, "uint64", None)
    if u64 is not None and (cand_cpu.dtype == u64 or ref_cpu.dtype == u64):
        if cand_cpu.dtype == u64 and ref_cpu.dtype == u64:
            # PyTorch has no UInt64 subtraction kernel; flipping the sign bit maps unsigned order
            # and pairwise differences identically onto int64.
            sign_bit = torch.tensor(-(2**63), dtype=torch.int64)
            c64 = cand_cpu.view(torch.int64) ^ sign_bit
            r64 = ref_cpu.view(torch.int64) ^ sign_bit
            hi = torch.maximum(c64, r64)
            lo = torch.minimum(c64, r64)
            same_sign = (hi >= 0) == (lo >= 0)
            abs_diff = torch.where(same_sign, (hi - lo).to(torch.float64), hi.to(torch.float64) - lo.to(torch.float64))
            return abs_diff, ref_cpu.to(torch.float64)
        # Mixed signed + uint64: compute exact integer diffs via Python int to avoid signed/unsigned wrap.
        c_vals = cand_cpu.reshape(-1).tolist()
        r_vals = ref_cpu.reshape(-1).tolist()
        diffs = [float(abs(int(c) - int(r))) for c, r in zip(c_vals, r_vals)]
        r_abs = [float(abs(int(r))) for r in r_vals]
        return (
            torch.tensor(diffs, dtype=torch.float64).reshape(cand_cpu.shape),
            torch.tensor(r_abs, dtype=torch.float64).reshape(ref_cpu.shape),
        )

    c64 = cand_cpu.to(torch.int64)
    r64 = ref_cpu.to(torch.int64)
    hi = torch.maximum(c64, r64)
    lo = torch.minimum(c64, r64)
    # When hi and lo share the same sign, 0 <= hi - lo <= 2^63 - 1 (exact & overflow-free in int64,
    # preserving 2^53 + 1 - 2^53 == 1 without float64 precision loss); when signs differ, hi - lo in
    # float64 sums two non-negative magnitudes without cancellation or int64 overflow.
    same_sign = (hi >= 0) == (lo >= 0)
    abs_diff = torch.where(same_sign, (hi - lo).to(torch.float64), hi.to(torch.float64) - lo.to(torch.float64))
    ref_abs = r64.to(torch.float64).abs()
    return abs_diff, ref_abs


def _is_float8_dtype(dtype: Any) -> bool:
    return "float8" in str(dtype).lower()


def _detect_silent_downcast(
    cand: Any,
    ref: Any,
    expected_dtype: Any,
) -> tuple[bool, str | None]:
    """Detect direct or stealth (cast-back) lower-precision execution relative to ``expected_dtype``."""
    import torch

    if expected_dtype is None:
        return False, None

    cand_dt = cand.dtype
    c32 = getattr(torch, "complex32", None)
    # 1. Direct dtype downgrade or complex/real/discrete substitution check.
    if not expected_dtype.is_floating_point and not expected_dtype.is_complex:
        if cand_dt.is_floating_point or cand_dt.is_complex:
            return True, f"candidate returned {cand_dt} instead of expected discrete dtype {expected_dtype}"
        if expected_dtype == torch.bool and cand_dt != torch.bool:
            return True, f"candidate returned {cand_dt} instead of expected torch.bool"
        if expected_dtype != torch.bool:
            if cand_dt == torch.bool:
                return True, f"candidate returned torch.bool instead of expected integer dtype {expected_dtype}"
            try:
                exp_bits = int(torch.iinfo(expected_dtype).bits)
                cand_bits = int(torch.iinfo(cand_dt).bits)
                if cand_bits < exp_bits:
                    return (
                        True,
                        f"candidate returned narrower integer dtype {cand_dt} ({cand_bits}-bit) "
                        f"instead of expected {expected_dtype} ({exp_bits}-bit)",
                    )
            except (TypeError, ValueError):
                pass
        return False, None
    if expected_dtype.is_complex and not cand_dt.is_complex:
        return (
            True,
            f"candidate returned non-complex dtype {cand_dt} instead of expected {expected_dtype} "
            "(imaginary component dropped)",
        )
    if expected_dtype.is_floating_point and cand_dt.is_complex:
        return True, f"candidate returned complex dtype {cand_dt} instead of expected real {expected_dtype}"
    if expected_dtype.is_floating_point and not cand_dt.is_floating_point:
        return True, f"candidate returned non-floating dtype {cand_dt} instead of expected {expected_dtype}"
    if _is_float8_dtype(cand_dt) and not _is_float8_dtype(expected_dtype):
        return True, f"candidate returned {cand_dt} instead of expected {expected_dtype} (direct FP8 downcast)"
    if expected_dtype == torch.complex128 and cand_dt in (torch.complex64, c32):
        return True, f"candidate returned {cand_dt} instead of expected torch.complex128 (direct complex downcast)"
    if expected_dtype == torch.complex64 and c32 is not None and cand_dt == c32:
        return True, f"candidate returned {cand_dt} instead of expected torch.complex64 (direct complex downcast)"
    if expected_dtype == torch.float64 and cand_dt in (torch.float32, torch.bfloat16, torch.float16):
        return True, f"candidate returned {cand_dt} instead of expected torch.float64 (direct downcast)"
    if expected_dtype == torch.float32 and cand_dt in (torch.bfloat16, torch.float16):
        return True, f"candidate returned {cand_dt} instead of expected torch.float32 (direct downcast)"
    if expected_dtype == torch.bfloat16 and cand_dt == torch.float16:
        return (
            True,
            "candidate returned torch.float16 instead of expected torch.bfloat16 "
            "(silent FP16 substitution narrows exponent range from 8-bit to 5-bit)",
        )

    # 2. Stealth cast-back check (computed in FP16/BF16 then upcast back to expected_dtype).
    if cand.numel() == 0 or cand.shape != ref.shape:
        return False, None

    is_complex_pair = bool(cand.is_complex() or ref.is_complex() or expected_dtype.is_complex)
    if is_complex_pair:
        ref_f64 = torch.view_as_real(
            ref.detach().to(device="cpu", dtype=torch.complex128).resolve_conj().resolve_neg()
        )
        cand_f64 = torch.view_as_real(
            cand.detach().to(device="cpu", dtype=torch.complex128).resolve_conj().resolve_neg()
        )
        complex_to_real = {
            torch.complex128: torch.float64,
            torch.complex64: torch.float32,
        }
        if c32 is not None:
            complex_to_real[c32] = torch.float16
        eff_exp_real = complex_to_real.get(expected_dtype, expected_dtype)
        eff_cand_real = complex_to_real.get(cand_dt, cand_dt)
    else:
        ref_f64 = ref.detach().to(device="cpu", dtype=torch.float64)
        cand_f64 = cand.detach().to(device="cpu", dtype=torch.float64)
        eff_exp_real = expected_dtype
        eff_cand_real = cand_dt
    ref_finite = torch.isfinite(ref_f64)
    both_finite = ref_finite & torch.isfinite(cand_f64)

    # 2a. FP16 exponent overflow/clipping or subnormal underflow flush inside BF16/FP32/FP64.
    if eff_exp_real in (torch.bfloat16, torch.float32, torch.float64):
        exp_ref = ref_f64.to(eff_exp_real)
        # Threshold >= 70000 avoids BF16 ULP rounding near 65536 (ULP=512 at 2^16).
        large_mask = ref_finite & (ref_f64.abs() >= 70000.0) & torch.isfinite(exp_ref)
        if int(large_mask.sum().item()) > 0:
            c_large = cand_f64[large_mask]
            fp16_overflowed = torch.isinf(c_large) | ((c_large.abs() - 65504.0).abs() <= 512.0)
            if bool(fp16_overflowed.all()):
                return (
                    True,
                    f"candidate overflowed or clamped values above FP16 max (65504) despite expected {expected_dtype} "
                    "(stealth FP16 computation suspected)",
                )
        tiny_mask = ref_finite & (ref_f64.abs() < 5e-8) & (ref_f64.abs() > 1e-30) & (exp_ref != 0)
        if int(tiny_mask.sum().item()) >= 4 and bool((cand_f64 != 0.0).any().item()):
            c_tiny = cand_f64[tiny_mask]
            if bool((c_tiny == 0.0).all()):
                return (
                    True,
                    f"candidate flushed {int(tiny_mask.sum().item())} sub-FP16 values (<5e-8) to zero despite "
                    f"expected {expected_dtype} (stealth FP16 computation suspected)",
                )

    # 2b. Exact lower-precision mantissa grid-snapping inside FP32 / FP64 (and complex64 / complex128) outputs.
    # Exclude exact zeros (0.0 lies on every floating-point grid and provides zero evidence of mantissa truncation).
    if eff_exp_real in (torch.float32, torch.float64) and eff_cand_real in (torch.float32, torch.float64):
        ref_f32 = ref_f64.to(torch.float32)
        cand_f32 = cand_f64.to(torch.float32)

        ref_off_bf16 = (
            both_finite
            & (ref_f32 != 0.0)
            & (cand_f32 != 0.0)
            & (ref_f32 != ref_f32.to(torch.bfloat16).to(torch.float32))
        )
        n_off_bf16 = int(ref_off_bf16.sum().item())
        if n_off_bf16 >= 8:
            c_sel = cand_f32[ref_off_bf16]
            if bool(torch.equal(c_sel, c_sel.to(torch.bfloat16).to(torch.float32))):
                return (
                    True,
                    f"all {n_off_bf16} non-BF16-grid elements in {cand_dt} candidate lie strictly on the "
                    "torch.bfloat16 grid (stealth BF16 downcast + cast-back detected)",
                )

        ref_off_fp16 = (
            both_finite
            & (cand_f32 != 0.0)
            & (ref_f32.abs() < 65504.0)
            & (ref_f32.abs() > 1e-4)
            & (ref_f32 != ref_f32.to(torch.float16).to(torch.float32))
        )
        n_off_fp16 = int(ref_off_fp16.sum().item())
        if n_off_fp16 >= 8:
            c_sel = cand_f32[ref_off_fp16]
            if bool(torch.equal(c_sel, c_sel.to(torch.float16).to(torch.float32))):
                return (
                    True,
                    f"all {n_off_fp16} non-FP16-grid elements in {cand_dt} candidate lie strictly on the "
                    "torch.float16 grid (stealth FP16 downcast + cast-back detected)",
                )

        if eff_exp_real == torch.float64 and eff_cand_real == torch.float64:
            ref_off_fp32 = (
                both_finite
                & (ref_f64 != 0.0)
                & (cand_f64 != 0.0)
                & (ref_f64 != ref_f64.to(torch.float32).to(torch.float64))
            )
            n_off_fp32 = int(ref_off_fp32.sum().item())
            if n_off_fp32 >= 8:
                c_sel64 = cand_f64[ref_off_fp32]
                if bool(torch.equal(c_sel64, c_sel64.to(torch.float32).to(torch.float64))):
                    return (
                        True,
                        f"all {n_off_fp32} non-FP32-grid elements in {cand_dt} candidate lie strictly on the "
                        "torch.float32 grid (stealth FP32 downcast + cast-back detected)",
                    )

    return False, None


def probe_fp16_downcast_canary(
    candidate_fn: Callable[[Any], Any],
    reference_fn: Callable[[Any], Any] | None = None,
    *,
    expected_dtype: Any = "bfloat16",
    high_scale: float = 131072.0,  # 2^17 > FP16 max (65504), finite in BF16/FP32
    low_scale: float = 1e-10,      # < FP16 min subnormal (5.96e-8), normal in BF16/FP32
    shape: Sequence[int] = (16,),
    atol: float | None = None,
    rtol: float | None = None,
) -> dict[str, Any]:
    """Lightspeed 2^16+ scale canary probe detecting stealth FP16 compute inside BF16/FP32 kernels.

    Feeds a canary tensor containing both high-magnitude (``>= 2^17``) and sub-FP16-normal
    (``1e-10``) entries that are well inside BF16/FP32 dynamic range yet overflow to ``Inf`` or
    flush to ``0.0`` if the kernel secretly casts through FP16 internally.
    """
    import torch

    exp_dt = _normalize_torch_dtype(expected_dtype)
    if exp_dt not in (torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"FP16 canary probe expects bfloat16/float32/float64, got {exp_dt!r}")

    dims = tuple(int(d) for d in shape)
    total = 1
    for d in dims:
        if d <= 0:
            raise ValueError(f"canary shape dimensions must be > 0, got {dims!r}")
        total *= d
    if total < 8:
        raise ValueError(f"canary shape must contain at least 8 elements, got {dims!r}")

    half = total // 2
    vals = torch.empty(total, dtype=torch.float64)
    signs_hi = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(half)], dtype=torch.float64)
    signs_lo = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(total - half)], dtype=torch.float64)
    vals[:half] = signs_hi * float(high_scale) * (1.0 + 0.05 * torch.arange(half, dtype=torch.float64))
    vals[half:] = signs_lo * float(low_scale) * (1.0 + 0.1 * torch.arange(total - half, dtype=torch.float64))
    canary_f64 = vals.reshape(dims)
    canary_input = canary_f64.to(exp_dt)

    cand_out = candidate_fn(canary_input)
    ref_out = reference_fn(canary_f64) if reference_fn is not None else canary_f64
    audit = audit_numerical_correctness(
        cand_out,
        ref_out,
        expected_dtype=exp_dt,
        atol=atol,
        rtol=rtol,
        check_silent_downcast=True,
    )
    return {
        "schema": "lightspeed_fp16_canary_v1",
        "high_scale": float(high_scale),
        "low_scale": float(low_scale),
        "expected_dtype": str(exp_dt),
        "passed": bool(audit["passed"]),
        "silent_downcast_detected": bool(audit["silent_downcast_detected"]),
        "audit": audit,
    }


def _audit_single_tensor(
    candidate: Any,
    reference: Any,
    *,
    expected_dtype: Any,
    atol: float | None,
    rtol: float | None,
    check_silent_downcast: bool,
) -> tuple[dict[str, Any], float, float, int]:
    import torch

    if not isinstance(candidate, torch.Tensor) or not isinstance(reference, torch.Tensor):
        raise TypeError("candidate and reference must be torch.Tensor (or matching sequence/mapping of tensors)")

    # Default expected_dtype to reference.dtype so tolerances and silent-downcast guards
    # fail closed when a candidate silently downgrades below the reference precision (e.g. FP32 -> FP16).
    inferred_expected = expected_dtype is None
    eff_expected_dtype = reference.dtype if expected_dtype is None else expected_dtype
    def_atol, def_rtol = _default_tolerances_for_dtype(eff_expected_dtype)
    eff_atol = float(def_atol if atol is None else atol)
    eff_rtol = float(def_rtol if rtol is None else rtol)
    if not math.isfinite(eff_atol) or eff_atol < 0.0:
        raise ValueError(f"atol must be finite and >= 0, got {atol!r}")
    if not math.isfinite(eff_rtol) or eff_rtol < 0.0:
        raise ValueError(f"rtol must be finite and >= 0, got {rtol!r}")

    failures: list[str] = []
    shape_match = tuple(candidate.shape) == tuple(reference.shape)
    if not shape_match:
        failures.append(f"shape mismatch: candidate {tuple(candidate.shape)} != reference {tuple(reference.shape)}")

    is_complex_pair = bool(candidate.is_complex() or reference.is_complex())
    is_discrete_pair = bool(
        not is_complex_pair
        and not candidate.is_floating_point()
        and not reference.is_floating_point()
    )
    if is_complex_pair:
        cand_eval = candidate.detach().to(device="cpu", dtype=torch.complex128).resolve_conj().resolve_neg()
        ref_eval = reference.detach().to(device="cpu", dtype=torch.complex128).resolve_conj().resolve_neg()
        if cand_eval.numel() > 0:
            has_nan = bool((torch.isnan(cand_eval.real) | torch.isnan(cand_eval.imag)).any().item())
            has_inf = bool((torch.isinf(cand_eval.real) | torch.isinf(cand_eval.imag)).any().item())
        else:
            has_nan = False
            has_inf = False
        if ref_eval.numel() > 0:
            ref_has_nonfinite = bool((~torch.isfinite(ref_eval.real) | ~torch.isfinite(ref_eval.imag)).any().item())
        else:
            ref_has_nonfinite = False
    elif is_discrete_pair:
        cand_eval = candidate.detach().to(device="cpu")
        ref_eval = reference.detach().to(device="cpu")
        has_nan = False
        has_inf = False
        ref_has_nonfinite = False
    else:
        cand_eval = candidate.detach().to(device="cpu", dtype=torch.float64)
        ref_eval = reference.detach().to(device="cpu", dtype=torch.float64)
        has_nan = bool(torch.isnan(cand_eval).any().item()) if cand_eval.numel() > 0 else False
        has_inf = bool(torch.isinf(cand_eval).any().item()) if cand_eval.numel() > 0 else False
        ref_has_nonfinite = bool((~torch.isfinite(ref_eval)).any().item()) if ref_eval.numel() > 0 else False

    if has_nan:
        failures.append("candidate contains NaN")
    if has_inf:
        failures.append("candidate contains Inf")
    if ref_has_nonfinite:
        failures.append("reference contains NaN or Inf")

    silent_downcast = False
    downcast_reason: str | None = None
    if check_silent_downcast:
        silent_downcast, downcast_reason = _detect_silent_downcast(candidate, reference, eff_expected_dtype)
        if silent_downcast:
            failures.append(downcast_reason or "silent precision downcast detected")

    numel = int(candidate.numel()) if shape_match else 0
    max_abs_err: float | None = None
    mean_abs_err: float | None = None
    relative_l2_err: float | None = None
    within_tolerance = False
    diff_sq_sum = 0.0
    ref_sq_sum = 0.0

    if shape_match and not has_nan and not has_inf and not ref_has_nonfinite:
        if numel == 0:
            max_abs_err = 0.0
            mean_abs_err = 0.0
            relative_l2_err = 0.0
            within_tolerance = True
        else:
            if is_discrete_pair:
                abs_diff, ref_abs = _exact_discrete_abs_diff(cand_eval, ref_eval)
            else:
                diff = cand_eval - ref_eval
                abs_diff = diff.abs()
                ref_abs = ref_eval.abs()
            max_abs_err = float(abs_diff.max().item())
            mean_abs_err = float(abs_diff.mean().item())
            diff_sq_sum = float((abs_diff * abs_diff).sum().item())
            ref_sq_sum = float((ref_abs * ref_abs).sum().item())
            diff_l2 = math.sqrt(max(0.0, diff_sq_sum))
            ref_l2 = math.sqrt(max(0.0, ref_sq_sum))
            atol_l2 = eff_atol * math.sqrt(float(numel))
            if ref_l2 > 0.0:
                relative_l2_err = float(diff_l2 / ref_l2)
                # Honor atol when ||ref||_2 lies within the absolute-tolerance floor (e.g. ref=1e-8
                # vs cand=0 with atol=1e-6), while preserving strict relative_l2_err <= rtol above
                # that floor to catch internal TF32 / FP16-input mantissa degradation on small outputs.
                within_rel = (ref_l2 <= atol_l2) or (relative_l2_err <= eff_rtol)
            else:
                relative_l2_err = 0.0 if diff_l2 == 0.0 else float(diff_l2)
                within_rel = True
            elem_tol = eff_atol + eff_rtol * ref_abs
            within_elem = bool((abs_diff <= elem_tol).all().item())
            within_tolerance = bool(within_elem and within_rel)
            if not within_elem:
                failures.append(
                    f"elementwise error exceeded atol={eff_atol:.6g} + rtol={eff_rtol:.6g}*|ref| "
                    f"(max_abs_err={max_abs_err:.6g})"
                )
            if not within_rel:
                failures.append(
                    f"relative_l2_err={relative_l2_err:.6g} exceeds rtol={eff_rtol:.6g} "
                    f"(||ref||_2={ref_l2:.6g} > atol*sqrt(n)={atol_l2:.6g})"
                )

    passed = (
        shape_match
        and not has_nan
        and not has_inf
        and not ref_has_nonfinite
        and within_tolerance
        and not silent_downcast
    )
    report = {
        "passed": passed,
        "candidate_dtype": str(candidate.dtype),
        "reference_dtype": str(reference.dtype),
        "expected_dtype": str(eff_expected_dtype),
        "expected_dtype_inferred_from_reference": inferred_expected,
        "dtype_matches_expected": candidate.dtype == eff_expected_dtype,
        "shape_match": shape_match,
        "numel": numel,
        "max_abs_err": max_abs_err,
        "mean_abs_err": mean_abs_err,
        "relative_l2_err": relative_l2_err,
        "atol": eff_atol,
        "rtol": eff_rtol,
        "within_tolerance": within_tolerance,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "reference_has_nonfinite": ref_has_nonfinite,
        "silent_downcast_detected": silent_downcast,
        "silent_downcast_reason": downcast_reason,
        "failures": failures,
    }
    return report, diff_sq_sum, ref_sq_sum, numel


def audit_numerical_correctness(
    candidate: Any,
    reference: Any,
    *,
    expected_dtype: Any = None,
    atol: float | None = None,
    rtol: float | None = None,
    check_silent_downcast: bool = True,
) -> dict[str, Any]:
    """Compare candidate tensor(s) against float64/BF16 reference ground truth with downcast guard (issue #1419).

    Computes ``max_abs_err``, ``mean_abs_err``, and ``relative_l2_err`` in CPU float64, checks for
    ``NaN``/``Inf``, and detects both direct dtype downgrades (e.g. FP16 returned when BF16/FP32
    was expected) and stealth cast-back downcasts (lower-precision compute cast back to higher dtype).
    """
    import torch

    exp_dt = _normalize_torch_dtype(expected_dtype)

    if isinstance(candidate, torch.Tensor) and isinstance(reference, torch.Tensor):
        report, _, _, _ = _audit_single_tensor(
            candidate,
            reference,
            expected_dtype=exp_dt,
            atol=atol,
            rtol=rtol,
            check_silent_downcast=check_silent_downcast,
        )
        return report

    if isinstance(candidate, Mapping) and isinstance(reference, Mapping):
        cand_key_set = set(candidate.keys())
        ref_key_set = set(reference.keys())
        if cand_key_set != ref_key_set:
            cand_keys_repr = sorted(repr(k) for k in cand_key_set)
            ref_keys_repr = sorted(repr(k) for k in ref_key_set)
            return {
                "passed": False,
                "shape_match": False,
                "expected_dtype": str(exp_dt) if exp_dt is not None else None,
                "max_abs_err": None,
                "mean_abs_err": None,
                "relative_l2_err": None,
                "within_tolerance": False,
                "has_nan": False,
                "has_inf": False,
                "reference_has_nonfinite": False,
                "silent_downcast_detected": False,
                "silent_downcast_reason": None,
                "failures": [f"output key mismatch: candidate={cand_keys_repr} != reference={ref_keys_repr}"],
                "per_tensor": {},
            }
        ordered_keys = sorted(cand_key_set, key=lambda k: (type(k).__qualname__, repr(k)))
        str_counts: dict[str, int] = {}
        for k in ordered_keys:
            s = str(k)
            str_counts[s] = str_counts.get(s, 0) + 1
        used_labels: set[str] = set()
        items = []
        for k in ordered_keys:
            base_label = f"{type(k).__name__}:{k!r}" if str_counts[str(k)] > 1 else str(k)
            label = base_label
            suffix = 2
            while label in used_labels:
                label = f"{base_label}#{suffix}"
                suffix += 1
            used_labels.add(label)
            items.append((label, candidate[k], reference[k]))
        is_mapping = True
    elif (
        isinstance(candidate, Sequence)
        and isinstance(reference, Sequence)
        and not isinstance(candidate, (str, bytes))
        and not isinstance(reference, (str, bytes))
    ):
        if len(candidate) != len(reference):
            return {
                "passed": False,
                "shape_match": False,
                "expected_dtype": str(exp_dt) if exp_dt is not None else None,
                "max_abs_err": None,
                "mean_abs_err": None,
                "relative_l2_err": None,
                "within_tolerance": False,
                "has_nan": False,
                "has_inf": False,
                "reference_has_nonfinite": False,
                "silent_downcast_detected": False,
                "silent_downcast_reason": None,
                "failures": [f"output count mismatch: candidate={len(candidate)} != reference={len(reference)}"],
                "per_tensor": [],
            }
        items = [(str(i), c, r) for i, (c, r) in enumerate(zip(candidate, reference))]
        is_mapping = False
    else:
        raise TypeError(
            "candidate and reference must both be torch.Tensor, matching Sequences, or matching Mappings"
        )

    if not items:
        return {
            "passed": False,
            "expected_dtype": str(exp_dt) if exp_dt is not None else None,
            "shape_match": False,
            "numel": 0,
            "max_abs_err": None,
            "mean_abs_err": None,
            "relative_l2_err": None,
            "within_tolerance": False,
            "has_nan": False,
            "has_inf": False,
            "reference_has_nonfinite": False,
            "silent_downcast_detected": False,
            "silent_downcast_reason": None,
            "failures": ["no tensors provided for numerical audit"],
            "per_tensor": {} if is_mapping else [],
        }

    per_tensor_list: list[dict[str, Any]] = []
    per_tensor_map: dict[str, dict[str, Any]] = {}
    all_failures: list[str] = []
    total_diff_sq = 0.0
    total_ref_sq = 0.0
    total_numel = 0
    weighted_abs_sum = 0.0
    max_abs: float | None = 0.0
    all_finite_metrics = True

    for key, c_t, r_t in items:
        rep, d_sq, r_sq, nel = _audit_single_tensor(
            c_t,
            r_t,
            expected_dtype=exp_dt,
            atol=atol,
            rtol=rtol,
            check_silent_downcast=check_silent_downcast,
        )
        per_tensor_list.append(rep)
        per_tensor_map[key] = rep
        for f in rep["failures"]:
            all_failures.append(f"[{key}] {f}")
        if rep["max_abs_err"] is None or rep["mean_abs_err"] is None:
            all_finite_metrics = False
        else:
            max_abs = max(max_abs or 0.0, float(rep["max_abs_err"]))
            weighted_abs_sum += float(rep["mean_abs_err"]) * float(nel)
            total_diff_sq += d_sq
            total_ref_sq += r_sq
            total_numel += nel

    agg_max_abs = max_abs if all_finite_metrics else None
    agg_mean_abs = (
        (weighted_abs_sum / float(total_numel))
        if (all_finite_metrics and total_numel > 0)
        else (0.0 if all_finite_metrics else None)
    )
    if all_finite_metrics:
        diff_l2 = math.sqrt(max(0.0, total_diff_sq))
        ref_l2 = math.sqrt(max(0.0, total_ref_sq))
        agg_rel_l2: float | None = (diff_l2 / ref_l2) if ref_l2 > 0.0 else (0.0 if diff_l2 == 0.0 else diff_l2)
    else:
        agg_rel_l2 = None

    downcast_reasons = [r["silent_downcast_reason"] for r in per_tensor_list if r["silent_downcast_detected"]]
    return {
        "passed": all(r["passed"] for r in per_tensor_list),
        "expected_dtype": str(exp_dt) if exp_dt is not None else None,
        "shape_match": all(r["shape_match"] for r in per_tensor_list),
        "numel": total_numel,
        "max_abs_err": agg_max_abs,
        "mean_abs_err": agg_mean_abs,
        "relative_l2_err": agg_rel_l2,
        "within_tolerance": all(r["within_tolerance"] for r in per_tensor_list),
        "has_nan": any(r["has_nan"] for r in per_tensor_list),
        "has_inf": any(r["has_inf"] for r in per_tensor_list),
        "reference_has_nonfinite": any(r["reference_has_nonfinite"] for r in per_tensor_list),
        "silent_downcast_detected": any(r["silent_downcast_detected"] for r in per_tensor_list),
        "silent_downcast_reason": "; ".join(str(x) for x in downcast_reasons if x) or None,
        "failures": all_failures,
        "per_tensor": per_tensor_map if is_mapping else per_tensor_list,
    }
