"""Per-step compute timing, GPU provenance, and offload recording (issue #947).

Records wall-clock UTC timestamps, monotonic elapsed seconds, GPU model/count,
GPU-hours, and offload status for each pipeline step (`extract`, `edit`, `eval`,
`heal`, `export`, etc.) into `manifest.yaml`.
"""

from __future__ import annotations

import datetime
import hashlib
import math
import os
import random
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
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
        }
        if include_gpu_clock_state:
            out["gpu_clock_state"] = capture_gpu_clock_state(
                clock_device_index,
                query_runner=clock_query_runner,
            )
        return out


def _offload_fallback_reason() -> str | None:
    from .cuda_oom import offload_fallback_reason

    return offload_fallback_reason()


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
LIGHTSPEED_ORDER_MODES = ("abab", "abba", "randomized_block")
DEFAULT_SIGMA_THRESHOLD = 3.0

_NVIDIA_SMI_BASE_FIELDS = (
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
    # Strip trailing units if a caller/mock included them despite `nounits`.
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


def _resolve_physical_gpu_target(device_index: int) -> tuple[str | None, str | None]:
    """Map logical ``device_index`` through ``CUDA_VISIBLE_DEVICES`` to an ``nvidia-smi -i`` target."""
    if isinstance(device_index, bool) or int(device_index) < 0:
        raise ValueError(f"device_index must be a non-negative integer, got {device_index!r}")
    idx = int(device_index)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return str(idx), None
    tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
    if not tokens or tokens == ["-1"]:
        return None, f"CUDA_VISIBLE_DEVICES={visible!r} exposes no GPUs"
    if idx >= len(tokens):
        return None, f"logical device_index={idx} exceeds CUDA_VISIBLE_DEVICES={visible!r}"
    if tokens[idx] == "-1":
        return None, f"CUDA_VISIBLE_DEVICES={visible!r} masks logical device_index={idx}"
    return tokens[idx], None


def capture_gpu_clock_state(
    device_index: int = 0,
    *,
    query_runner: Callable[..., Any] | None = None,
    timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    """Capture GPU clock, power, thermal, and clock-lock provenance via ``nvidia-smi`` (issue #1419).

    Gracefully returns ``available=False`` on CPU-only hosts or when ``nvidia-smi`` is absent.
    Emits a structured warning whenever GPU clocks are unlocked or unverified (boost/DVFS drift
    risk) or thermal/power throttling is active (Lightspeed, Zhao 2026, arXiv:2612.37458).
    """
    captured_at = utc_now_iso()
    gpu_target, target_err = _resolve_physical_gpu_target(device_index)
    idx = int(device_index)
    base_unavailable: dict[str, Any] = {
        "available": False,
        "status": "unavailable",
        "device_index": idx,
        "gpu_target": gpu_target,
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
        "throttling_reasons": [],
        "warnings": [],
        "reason": None,
        "captured_at": captured_at,
    }
    if target_err is not None or gpu_target is None:
        base_unavailable["reason"] = target_err or "no GPU target resolved"
        return base_unavailable

    runner = query_runner if query_runner is not None else subprocess.run
    last_error: str | None = None
    matched_fields: tuple[str, ...] | None = None
    matched_line: str | None = None

    for fields in _NVIDIA_SMI_QUERY_VARIANTS:
        cmd = [
            "nvidia-smi",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
            "-i",
            gpu_target,
        ]
        try:
            proc = runner(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_seconds,
            )
        except FileNotFoundError:
            base_unavailable["reason"] = "nvidia-smi not found in PATH"
            return base_unavailable
        except subprocess.TimeoutExpired:
            base_unavailable["reason"] = f"nvidia-smi timed out after {timeout_seconds}s"
            return base_unavailable
        except OSError as exc:
            base_unavailable["reason"] = f"nvidia-smi failed to launch: {exc}"
            return base_unavailable
        except Exception as exc:  # noqa: BLE001 - custom runner or environment probe failure
            base_unavailable["reason"] = f"nvidia-smi query error: {type(exc).__name__}: {exc}"
            return base_unavailable

        rc = getattr(proc, "returncode", 1)
        stdout = str(getattr(proc, "stdout", "") or "")
        stderr = str(getattr(proc, "stderr", "") or "").strip()
        if rc == 0:
            lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
            if lines:
                cols = [c.strip() for c in lines[0].split(",")]
                if len(cols) == len(fields):
                    matched_fields = fields
                    matched_line = lines[0]
                    break
                last_error = (
                    f"nvidia-smi returned {len(cols)} column(s), expected {len(fields)}: {lines[0]!r}"
                )
            else:
                last_error = "nvidia-smi returned empty output"
        else:
            last_error = stderr or f"nvidia-smi exited with code {rc}"

    if matched_fields is None or matched_line is None:
        base_unavailable["reason"] = last_error or "nvidia-smi query failed"
        return base_unavailable

    raw_cols = [c.strip() for c in matched_line.split(",")]
    col_map: dict[str, str] = {
        field_name: raw_cols[i] if i < len(raw_cols) else ""
        for i, field_name in enumerate(matched_fields)
    }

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

    clock_locked: bool | None = None
    clock_lock_source: str | None = None
    if app_flag is not None and app_flag.lower() == "active":
        clock_locked = True
        clock_lock_source = "applications_clocks_setting=Active"
    elif active_mask is not None and (active_mask & _NVML_REASON_APPLICATIONS_CLOCKS):
        clock_locked = True
        clock_lock_source = "clocks_event_reasons.active(0x2)"
    elif app_flag is not None and app_flag.lower() == "not active":
        clock_locked = False
        clock_lock_source = "applications_clocks_setting=Not Active"
    elif app_gfx is not None and def_app_gfx is not None:
        if abs(app_gfx - def_app_gfx) > 1e-6:
            clock_locked = True
            clock_lock_source = "applications.graphics!=default_applications.graphics"
        else:
            clock_locked = False
            clock_lock_source = "applications.graphics==default_applications.graphics"
    elif active_mask is not None:
        clock_locked = False
        clock_lock_source = "clocks_event_reasons.active(bit_0x2_unset)"

    warnings: list[str] = []
    if clock_locked is False:
        warnings.append(
            "GPU clocks are unlocked (boost/DVFS clock drift risk); lock clocks with "
            "`nvidia-smi -lgc` / `-ac` or rely on interleaved paired comparison "
            f"({LIGHTSPEED_PROTOCOL})."
        )
    elif clock_locked is None:
        warnings.append(
            "GPU clock lock state could not be confirmed from nvidia-smi (boost/DVFS clock drift "
            f"risk; {LIGHTSPEED_PROTOCOL})."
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
        "throttling_reasons": throttling_reasons,
        "warnings": warnings,
        "reason": None,
        "captured_at": captured_at,
    }


def summarize_clock_state_window(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> dict[str, Any]:
    """Summarize pre- and post-trial GPU clock snapshots, flagging any SM/memory clock drift."""
    warnings: list[str] = []
    for snap in (before, after):
        for w in snap.get("warnings") or ():
            if w not in warnings:
                warnings.append(str(w))

    b_sm = _finite_float(before.get("sm_clock_mhz"))
    a_sm = _finite_float(after.get("sm_clock_mhz"))
    sm_drift = (a_sm - b_sm) if (b_sm is not None and a_sm is not None) else None

    b_mem = _finite_float(before.get("memory_clock_mhz"))
    a_mem = _finite_float(after.get("memory_clock_mhz"))
    mem_drift = (a_mem - b_mem) if (b_mem is not None and a_mem is not None) else None

    if sm_drift is not None and abs(sm_drift) > 1.0:
        warnings.append(
            f"GPU SM clock shifted during trial ({b_sm:.1f} MHz -> {a_sm:.1f} MHz, "
            f"delta={sm_drift:+.1f} MHz; boost/thermal drift risk)."
        )
    if mem_drift is not None and abs(mem_drift) > 1.0:
        warnings.append(
            f"GPU memory clock shifted during trial ({b_mem:.1f} MHz -> {a_mem:.1f} MHz, "
            f"delta={mem_drift:+.1f} MHz)."
        )

    b_locked = before.get("clock_locked")
    a_locked = after.get("clock_locked")
    if b_locked is True and a_locked is True:
        clock_locked: bool | None = True
    elif b_locked is False or a_locked is False:
        clock_locked = False
    else:
        clock_locked = None

    return {
        "available": bool(before.get("available") or after.get("available")),
        "before": dict(before),
        "after": dict(after),
        "clock_locked": clock_locked,
        "sm_clock_drift_mhz": sm_drift,
        "memory_clock_drift_mhz": mem_drift,
        "warnings": warnings,
    }


def _tensor_digest(t: Any) -> str:
    raw = t.detach().cpu().contiguous().numpy().tobytes() if hasattr(t, "numpy") else bytes(t.tolist())
    return hashlib.sha256(raw).hexdigest()[:16]


def _read_torch_backend_flags(torch_mod: Any) -> dict[str, Any]:
    flags: dict[str, Any] = {}
    cuda_matmul = getattr(getattr(torch_mod, "backends", None), "cuda", None)
    cuda_matmul = getattr(cuda_matmul, "matmul", None)
    if cuda_matmul is not None:
        for attr in (
            "allow_tf32",
            "allow_fp16_reduced_precision_reduction",
            "allow_bf16_reduced_precision_reduction",
        ):
            try:
                val = getattr(cuda_matmul, attr)
                if isinstance(val, bool):
                    flags[f"cuda.matmul.{attr}"] = val
            except Exception:  # noqa: BLE001
                pass

    get_f32_prec = getattr(torch_mod, "get_float32_matmul_precision", None)
    if callable(get_f32_prec):
        try:
            flags["float32_matmul_precision"] = str(get_f32_prec())
        except Exception:  # noqa: BLE001
            pass

    cudnn = getattr(getattr(torch_mod, "backends", None), "cudnn", None)
    if cudnn is not None:
        for attr in ("allow_tf32", "deterministic", "benchmark", "enabled"):
            try:
                val = getattr(cudnn, attr)
                if isinstance(val, bool):
                    flags[f"cudnn.{attr}"] = val
            except Exception:  # noqa: BLE001
                pass

    det_enabled = getattr(torch_mod, "are_deterministic_algorithms_enabled", None)
    if callable(det_enabled):
        try:
            flags["deterministic_algorithms"] = bool(det_enabled())
        except Exception:  # noqa: BLE001
            pass
    det_warn = getattr(torch_mod, "is_deterministic_algorithms_warn_only_enabled", None)
    if callable(det_warn):
        try:
            flags["deterministic_algorithms_warn_only"] = bool(det_warn())
        except Exception:  # noqa: BLE001
            pass

    get_default_dtype = getattr(torch_mod, "get_default_dtype", None)
    if callable(get_default_dtype):
        try:
            flags["default_dtype"] = str(get_default_dtype())
        except Exception:  # noqa: BLE001
            pass

    return flags


def snapshot_device_state(
    *,
    include_cuda_rng: bool | None = None,
) -> dict[str, Any]:
    """Capture CPU/CUDA RNG states and PyTorch/CUDA/cuDNN numeric backend flags (issue #1419)."""
    import torch

    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng: list[Any] | None = None
    cuda_digests: list[str] | None = None
    cuda_active = False
    try:
        cuda_avail = bool(torch.cuda.is_available())
        cuda_init = bool(torch.cuda.is_initialized()) if cuda_avail else False
        should_read_cuda = cuda_avail and (cuda_init if include_cuda_rng is None else bool(include_cuda_rng))
        if should_read_cuda and int(torch.cuda.device_count()) > 0:
            cuda_rng = [st.clone() for st in torch.cuda.get_rng_state_all()]
            cuda_digests = [_tensor_digest(st) for st in cuda_rng]
            cuda_active = True
    except (RuntimeError, AssertionError, OSError, AttributeError):
        cuda_rng = None
        cuda_digests = None
        cuda_active = False

    return {
        "cpu_rng_state": cpu_rng,
        "cpu_rng_digest": _tensor_digest(cpu_rng),
        "cuda_rng_states": cuda_rng,
        "cuda_rng_digests": cuda_digests,
        "cuda_rng_captured": cuda_active,
        "flags": _read_torch_backend_flags(torch),
        "default_dtype_obj": torch.get_default_dtype(),
    }


def restore_device_state(
    snapshot: Mapping[str, Any],
    *,
    sync_cuda: bool = True,
    empty_cuda_cache: bool = True,
) -> dict[str, Any]:
    """Diff current PyTorch/CUDA device state against ``snapshot``, restore it, and report mutations."""
    import torch

    current_flags = _read_torch_backend_flags(torch)
    saved_flags = dict(snapshot.get("flags") or {})
    mutated_fields: list[str] = []
    mutations: dict[str, dict[str, Any]] = {}
    restore_errors: list[str] = []

    for key, before_val in saved_flags.items():
        after_val = current_flags.get(key)
        if after_val != before_val:
            mutated_fields.append(key)
            mutations[key] = {"before": before_val, "after": after_val}

    cur_cpu_rng = torch.random.get_rng_state()
    saved_cpu_rng = snapshot.get("cpu_rng_state")
    if saved_cpu_rng is not None and not torch.equal(cur_cpu_rng, saved_cpu_rng):
        mutated_fields.append("cpu_rng_state")
        mutations["cpu_rng_state"] = {
            "before": snapshot.get("cpu_rng_digest"),
            "after": _tensor_digest(cur_cpu_rng),
        }

    saved_cuda_rng = snapshot.get("cuda_rng_states")
    if saved_cuda_rng is not None:
        try:
            cur_cuda_rng = torch.cuda.get_rng_state_all()
            changed = len(cur_cuda_rng) != len(saved_cuda_rng) or any(
                not torch.equal(a, b) for a, b in zip(cur_cuda_rng, saved_cuda_rng)
            )
            if changed:
                mutated_fields.append("cuda_rng_state")
                mutations["cuda_rng_state"] = {
                    "before": snapshot.get("cuda_rng_digests"),
                    "after": [_tensor_digest(st) for st in cur_cuda_rng],
                }
        except (RuntimeError, AssertionError, OSError, AttributeError) as exc:
            restore_errors.append(f"read_cuda_rng: {type(exc).__name__}: {exc}")

    # Restore backend flags cleanly (handle allow_tf32 / float32_matmul_precision coupling).
    cuda_matmul = getattr(getattr(torch, "backends", None), "cuda", None)
    cuda_matmul = getattr(cuda_matmul, "matmul", None)
    if cuda_matmul is not None:
        for attr in (
            "allow_tf32",
            "allow_fp16_reduced_precision_reduction",
            "allow_bf16_reduced_precision_reduction",
        ):
            fkey = f"cuda.matmul.{attr}"
            if fkey in saved_flags:
                try:
                    setattr(cuda_matmul, attr, bool(saved_flags[fkey]))
                except Exception as exc:  # noqa: BLE001
                    restore_errors.append(f"restore_{fkey}: {type(exc).__name__}: {exc}")

    if "float32_matmul_precision" in saved_flags and hasattr(torch, "set_float32_matmul_precision"):
        try:
            if str(torch.get_float32_matmul_precision()) != str(saved_flags["float32_matmul_precision"]):
                torch.set_float32_matmul_precision(str(saved_flags["float32_matmul_precision"]))
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_float32_matmul_precision: {type(exc).__name__}: {exc}")

    cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
    if cudnn is not None:
        for attr in ("allow_tf32", "deterministic", "benchmark", "enabled"):
            fkey = f"cudnn.{attr}"
            if fkey in saved_flags:
                try:
                    setattr(cudnn, attr, bool(saved_flags[fkey]))
                except Exception as exc:  # noqa: BLE001
                    restore_errors.append(f"restore_{fkey}: {type(exc).__name__}: {exc}")

    if "deterministic_algorithms" in saved_flags and hasattr(torch, "use_deterministic_algorithms"):
        try:
            torch.use_deterministic_algorithms(
                bool(saved_flags["deterministic_algorithms"]),
                warn_only=bool(saved_flags.get("deterministic_algorithms_warn_only", False)),
            )
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_deterministic_algorithms: {type(exc).__name__}: {exc}")

    default_dtype_obj = snapshot.get("default_dtype_obj")
    if default_dtype_obj is not None:
        try:
            torch.set_default_dtype(default_dtype_obj)
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_default_dtype: {type(exc).__name__}: {exc}")

    # Restore CPU and CUDA RNG states.
    if saved_cpu_rng is not None:
        try:
            torch.random.set_rng_state(saved_cpu_rng.clone())
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_cpu_rng_state: {type(exc).__name__}: {exc}")

    if saved_cuda_rng is not None:
        try:
            torch.cuda.set_rng_state_all([st.clone() for st in saved_cuda_rng])
        except Exception as exc:  # noqa: BLE001
            restore_errors.append(f"restore_cuda_rng_state: {type(exc).__name__}: {exc}")

    # Synchronize CUDA and release cached allocator blocks if CUDA is active.
    cuda_synced = False
    cuda_cache_emptied = False
    try:
        if bool(torch.cuda.is_available()) and bool(torch.cuda.is_initialized()):
            if sync_cuda:
                torch.cuda.synchronize()
                cuda_synced = True
            if empty_cuda_cache:
                torch.cuda.empty_cache()
                cuda_cache_emptied = True
    except (RuntimeError, AssertionError, OSError, AttributeError) as exc:
        restore_errors.append(f"cuda_cleanup: {type(exc).__name__}: {exc}")

    return {
        "device_state_restored": len(restore_errors) == 0,
        "mutated_fields": sorted(set(mutated_fields)),
        "mutations": mutations,
        "cuda_synced": cuda_synced,
        "cuda_cache_emptied": cuda_cache_emptied,
        "restore_errors": restore_errors,
    }


class DeviceStateIsolation:
    """Context manager saving and restoring PyTorch/CUDA state around each trial (issue #1419)."""

    def __init__(
        self,
        *,
        sync_cuda: bool = True,
        empty_cuda_cache: bool = True,
        include_cuda_rng: bool | None = None,
    ) -> None:
        self.sync_cuda = bool(sync_cuda)
        self.empty_cuda_cache = bool(empty_cuda_cache)
        self.include_cuda_rng = include_cuda_rng
        self._snapshot: dict[str, Any] | None = None
        self.report: dict[str, Any] = {
            "device_state_restored": False,
            "mutated_fields": [],
            "mutations": {},
            "cuda_synced": False,
            "cuda_cache_emptied": False,
            "restore_errors": [],
        }

    def __enter__(self) -> DeviceStateIsolation:
        self._snapshot = snapshot_device_state(include_cuda_rng=self.include_cuda_rng)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._snapshot is not None:
            self.report = restore_device_state(
                self._snapshot,
                sync_cuda=self.sync_cuda,
                empty_cuda_cache=self.empty_cuda_cache,
            )
        return False


def evaluate_paired_significance(
    reference_times: Sequence[float],
    candidate_times: Sequence[float],
    *,
    sigma_threshold: float = DEFAULT_SIGMA_THRESHOLD,
) -> dict[str, Any]:
    """Paired 3-sigma significance test on ``d_i = t_A^(i) - t_B^(i)`` (Lightspeed, issue #1419).

    Positive ``mean_diff`` means candidate ``B`` is faster than reference ``A`` (lower latency).
    """
    if isinstance(sigma_threshold, bool) or not math.isfinite(float(sigma_threshold)) or float(sigma_threshold) <= 0.0:
        raise ValueError(f"sigma_threshold must be finite and > 0, got {sigma_threshold!r}")
    sigma = float(sigma_threshold)

    ref = [float(x) for x in reference_times]
    cand = [float(x) for x in candidate_times]
    if len(ref) != len(cand):
        raise ValueError(f"reference_times ({len(ref)}) and candidate_times ({len(cand)}) must have equal length")
    n = len(ref)
    if n < 2:
        raise ValueError(f"at least 2 paired measurements are required for variance/SE estimation, got n={n}")
    if any(not math.isfinite(x) or x < 0.0 for x in ref) or any(not math.isfinite(x) or x < 0.0 for x in cand):
        raise ValueError("all timing values must be finite and >= 0")

    diffs = [a - b for a, b in zip(ref, cand)]
    mean_ref = sum(ref) / float(n)
    mean_cand = sum(cand) / float(n)
    mean_diff = sum(diffs) / float(n)

    def _sample_std(vals: Sequence[float], mean_val: float) -> float:
        var = sum((v - mean_val) ** 2 for v in vals) / float(len(vals) - 1)
        return math.sqrt(max(0.0, var))

    std_ref = _sample_std(ref, mean_ref)
    std_cand = _sample_std(cand, mean_cand)
    std_diff = _sample_std(diffs, mean_diff)
    se_diff = std_diff / math.sqrt(float(n))

    ci_low = mean_diff - sigma * se_diff
    ci_high = mean_diff + sigma * se_diff

    zero_variance = se_diff == 0.0
    if not zero_variance:
        z_score: float | None = mean_diff / se_diff
        significant = abs(mean_diff) >= sigma * se_diff
    else:
        if mean_diff == 0.0:
            z_score = 0.0
            significant = False
        else:
            z_score = None
            significant = True

    if significant and mean_diff > 0.0:
        verdict = "faster"
    elif significant and mean_diff < 0.0:
        verdict = "slower"
    else:
        verdict = "indistinguishable_within_3sigma"

    speedup_ratio = (mean_ref / mean_cand) if mean_cand > 0.0 else None
    relative_speedup = (mean_diff / mean_ref) if mean_ref > 0.0 else None

    return {
        "n_pairs": n,
        "sigma_threshold": sigma,
        "mean_reference": mean_ref,
        "mean_candidate": mean_cand,
        "std_reference": std_ref,
        "std_candidate": std_cand,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "se_diff": se_diff,
        "z_score": z_score,
        "zero_variance": zero_variance,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "speedup_ratio": speedup_ratio,
        "relative_speedup": relative_speedup,
        "significant": significant,
        "verdict": verdict,
        "paired_diffs": diffs,
    }


def _default_cuda_sync() -> None:
    try:
        import torch

        if bool(torch.cuda.is_available()) and bool(torch.cuda.is_initialized()):
            torch.cuda.synchronize()
    except (ImportError, RuntimeError, AssertionError, OSError, AttributeError):
        pass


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
    n_pairs: int = 10,
    warmup: int = 2,
    order_mode: str = "abab",
    seed: int | None = 0,
    sigma_threshold: float = DEFAULT_SIGMA_THRESHOLD,
    sync_cuda: bool = True,
    sync_fn: Callable[[], None] | None = None,
    timer: Callable[[], float] | None = None,
    isolate_device_state: bool = True,
    include_cuda_rng: bool | None = None,
    outputs_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run interleaved ``A`` (reference) vs ``B`` (candidate) paired benchmark with 3-sigma test (issue #1419).

    Args:
        reference_fn: Zero-argument reference callable (arm ``A``).
        candidate_fn: Zero-argument candidate callable (arm ``B``).
        n_pairs: Number of measured ``(A, B)`` pairs (must be ``>= 2``).
        warmup: Number of interleaved warmup ``(A, B)`` pairs executed before timing.
        order_mode: ``"abab"``, ``"abba"`` (counterbalanced), or ``"randomized_block"``
            (balanced random ``AB``/``BA`` per pair).
        seed: Deterministic RNG seed used when ``order_mode == "randomized_block"``.
        sigma_threshold: Significance threshold in standard errors (default ``3.0``).
        sync_cuda: Synchronize CUDA before and after each timed invocation when active.
        sync_fn: Optional explicit synchronization callback overriding default CUDA sync.
        timer: Optional monotonic timer callable overriding ``time.perf_counter``.
        isolate_device_state: Save and restore PyTorch/CUDA state around every invocation.
        include_cuda_rng: Passed to ``DeviceStateIsolation``.
        outputs_out: Optional mutable dict populated with ``{"reference": ..., "candidate": ...}``
            from the final measured pair so callers can audit numerical outputs while keeping the
            returned benchmark record 100% JSON-serializable.

    Returns:
        JSON-serializable benchmark dict containing ``execution_order``, per-pair timings,
        ``paired_comparison`` (3-sigma statistics and verdict), and ``device_state`` telemetry.
    """
    if isinstance(n_pairs, bool) or int(n_pairs) < 2:
        raise ValueError(f"n_pairs must be >= 2, got {n_pairs!r}")
    if isinstance(warmup, bool) or int(warmup) < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup!r}")
    if order_mode not in LIGHTSPEED_ORDER_MODES:
        raise ValueError(f"order_mode must be one of {LIGHTSPEED_ORDER_MODES}, got {order_mode!r}")

    n_pairs_i = int(n_pairs)
    warmup_i = int(warmup)
    clock = timer if timer is not None else time.perf_counter
    if sync_fn is not None:
        sync = sync_fn
    elif sync_cuda:
        sync = _default_cuda_sync
    else:
        sync = lambda: None  # noqa: E731

    def _run_once(fn: Callable[[], Any]) -> tuple[float, Any, dict[str, Any] | None]:
        if isolate_device_state:
            with DeviceStateIsolation(sync_cuda=sync_cuda, include_cuda_rng=include_cuda_rng) as iso:
                sync()
                t0 = float(clock())
                out = fn()
                sync()
                t1 = float(clock())
            iso_report: dict[str, Any] | None = iso.report
        else:
            sync()
            t0 = float(clock())
            out = fn()
            sync()
            t1 = float(clock())
            iso_report = None
        if not math.isfinite(t0) or not math.isfinite(t1):
            raise ValueError(f"timer returned non-finite timestamp: t0={t0!r}, t1={t1!r}")
        return max(0.0, t1 - t0), out, iso_report

    # Interleaved warmup pairs (never included in measured timings).
    for _ in range(warmup_i):
        _run_once(reference_fn)
        _run_once(candidate_fn)

    schedule = _build_pair_schedule(n_pairs_i, order_mode, seed)
    execution_order: list[str] = []
    ref_times: list[float] = []
    cand_times: list[float] = []
    all_mutated_fields: set[str] = set()
    all_restore_errors: list[str] = []
    per_call_mutations: list[dict[str, Any]] = []
    all_restored = True
    last_ref_out: Any = None
    last_cand_out: Any = None

    for pair_idx, (first_arm, second_arm) in enumerate(schedule):
        pair_t: dict[str, float] = {}
        for arm in (first_arm, second_arm):
            fn = reference_fn if arm == "A" else candidate_fn
            elapsed, out, iso_rep = _run_once(fn)
            execution_order.append(arm)
            pair_t[arm] = elapsed
            if arm == "A":
                last_ref_out = out
            else:
                last_cand_out = out
            if iso_rep is not None:
                if not iso_rep.get("device_state_restored", False):
                    all_restored = False
                errs = iso_rep.get("restore_errors") or []
                all_restore_errors.extend(str(e) for e in errs)
                muts = iso_rep.get("mutated_fields") or []
                if muts:
                    all_mutated_fields.update(str(m) for m in muts)
                    per_call_mutations.append({
                        "pair_index": pair_idx,
                        "arm": arm,
                        "mutated_fields": list(muts),
                        "mutations": dict(iso_rep.get("mutations") or {}),
                    })
        ref_times.append(pair_t["A"])
        cand_times.append(pair_t["B"])

    if outputs_out is not None:
        outputs_out["reference"] = last_ref_out
        outputs_out["candidate"] = last_cand_out

    sig = evaluate_paired_significance(ref_times, cand_times, sigma_threshold=sigma_threshold)
    return {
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
            "mutated_fields": sorted(all_mutated_fields),
            "per_call_mutations": per_call_mutations,
            "restore_errors": all_restore_errors,
        },
    }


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

    if dtype == torch.float64:
        return 1e-7, 1e-7
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    if dtype == torch.float16:
        return 1e-2, 1e-2
    return 1e-3, 1e-3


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
    # 1. Direct dtype downgrade or non-floating substitution check.
    if expected_dtype.is_floating_point and not cand_dt.is_floating_point:
        return True, f"candidate returned non-floating dtype {cand_dt} instead of expected {expected_dtype}"
    if _is_float8_dtype(cand_dt) and not _is_float8_dtype(expected_dtype):
        return True, f"candidate returned {cand_dt} instead of expected {expected_dtype} (direct FP8 downcast)"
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

    ref_f64 = ref.detach().to(device="cpu", dtype=torch.float64)
    cand_f64 = cand.detach().to(device="cpu", dtype=torch.float64)
    ref_finite = torch.isfinite(ref_f64)
    both_finite = ref_finite & torch.isfinite(cand_f64)

    # 2a. FP16 exponent overflow/clipping or subnormal underflow flush inside BF16/FP32/FP64.
    if expected_dtype in (torch.bfloat16, torch.float32, torch.float64):
        exp_ref = ref_f64.to(expected_dtype)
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
        if int(tiny_mask.sum().item()) >= 4:
            c_tiny = cand_f64[tiny_mask]
            if bool((c_tiny == 0.0).all()):
                return (
                    True,
                    f"candidate flushed {int(tiny_mask.sum().item())} sub-FP16 values (<5e-8) to zero despite "
                    f"expected {expected_dtype} (stealth FP16 computation suspected)",
                )

    # 2b. Exact lower-precision mantissa grid-snapping inside FP32 / FP64 outputs.
    if expected_dtype in (torch.float32, torch.float64) and cand_dt in (torch.float32, torch.float64):
        ref_f32 = ref_f64.to(torch.float32)
        cand_f32 = cand_f64.to(torch.float32)

        ref_off_bf16 = both_finite & (ref_f32 != 0.0) & (ref_f32 != ref_f32.to(torch.bfloat16).to(torch.float32))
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

        if expected_dtype == torch.float64 and cand_dt == torch.float64:
            ref_off_fp32 = both_finite & (ref_f64 != 0.0) & (ref_f64 != ref_f64.to(torch.float32).to(torch.float64))
            n_off_fp32 = int(ref_off_fp32.sum().item())
            if n_off_fp32 >= 8:
                c_sel64 = cand_f64[ref_off_fp32]
                if bool(torch.equal(c_sel64, c_sel64.to(torch.float32).to(torch.float64))):
                    return (
                        True,
                        f"all {n_off_fp32} non-FP32-grid elements in torch.float64 candidate lie strictly on the "
                        "torch.float32 grid (stealth FP32 downcast + cast-back detected)",
                    )

    return False, None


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

    eff_dtype = expected_dtype if expected_dtype is not None else candidate.dtype
    def_atol, def_rtol = _default_tolerances_for_dtype(eff_dtype)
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

    cand_f64 = candidate.detach().to(device="cpu", dtype=torch.float64)
    ref_f64 = reference.detach().to(device="cpu", dtype=torch.float64)
    has_nan = bool(torch.isnan(cand_f64).any().item()) if cand_f64.numel() > 0 else False
    has_inf = bool(torch.isinf(cand_f64).any().item()) if cand_f64.numel() > 0 else False
    ref_has_nonfinite = bool((~torch.isfinite(ref_f64)).any().item()) if ref_f64.numel() > 0 else False

    if has_nan:
        failures.append("candidate contains NaN")
    if has_inf:
        failures.append("candidate contains Inf")
    if ref_has_nonfinite:
        failures.append("reference contains NaN or Inf")

    silent_downcast = False
    downcast_reason: str | None = None
    if check_silent_downcast:
        silent_downcast, downcast_reason = _detect_silent_downcast(candidate, reference, expected_dtype)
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
            diff = cand_f64 - ref_f64
            abs_diff = diff.abs()
            max_abs_err = float(abs_diff.max().item())
            mean_abs_err = float(abs_diff.mean().item())
            diff_sq_sum = float((diff * diff).sum().item())
            ref_sq_sum = float((ref_f64 * ref_f64).sum().item())
            diff_l2 = math.sqrt(max(0.0, diff_sq_sum))
            ref_l2 = math.sqrt(max(0.0, ref_sq_sum))
            if ref_l2 > 0.0:
                relative_l2_err = float(diff_l2 / ref_l2)
                within_rel = relative_l2_err <= eff_rtol
            else:
                relative_l2_err = 0.0 if diff_l2 == 0.0 else float(diff_l2)
                within_rel = True
            elem_tol = eff_atol + eff_rtol * ref_f64.abs()
            within_elem = bool((abs_diff <= elem_tol).all().item())
            within_tolerance = bool(within_elem and within_rel)
            if not within_elem:
                failures.append(
                    f"elementwise error exceeded atol={eff_atol:.6g} + rtol={eff_rtol:.6g}*|ref| "
                    f"(max_abs_err={max_abs_err:.6g})"
                )
            if not within_rel:
                failures.append(f"relative_l2_err={relative_l2_err:.6g} exceeds rtol={eff_rtol:.6g}")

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
        "expected_dtype": str(expected_dtype) if expected_dtype is not None else None,
        "dtype_matches_expected": (candidate.dtype == expected_dtype) if expected_dtype is not None else None,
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
        cand_keys = sorted(str(k) for k in candidate.keys())
        ref_keys = sorted(str(k) for k in reference.keys())
        if cand_keys != ref_keys:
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
                "failures": [f"output key mismatch: candidate={cand_keys} != reference={ref_keys}"],
                "per_tensor": {},
            }
        items = [(k, candidate[k], reference[k]) for k in cand_keys]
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
    agg_mean_abs = (weighted_abs_sum / float(total_numel)) if (all_finite_metrics and total_numel > 0) else (0.0 if all_finite_metrics else None)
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
