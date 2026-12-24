"""Per-step compute timing, GPU provenance, and offload recording (issue #947).

Records wall-clock UTC timestamps, monotonic elapsed seconds, GPU model/count,
GPU-hours, and offload status for each pipeline step (`extract`, `edit`, `eval`,
`heal`, `export`, etc.) into `manifest.yaml`.
"""

from __future__ import annotations

import datetime
import math
import os
import time
from collections.abc import Mapping, Sequence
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
        return {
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
