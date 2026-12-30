"""Auto-dequantization dispatch, post-load BF16 verification, and single-GPU residency guard (issue #1445).

Provides a shared, fail-closed framework for loading supported pre-quantized checkpoints (starting with
MXFP4, extensible to NVFP4 in #1444) into pure BF16 weights on load while preserving issue #965's refusal
for all unsupported quantization formats (FP8, AWQ, GPTQ, BNB, mixed schemes, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

# Formats supported by ablator's load-time auto-dequantize -> BF16 dispatch.
AUTO_DEQUANT_FORMATS: frozenset[str] = frozenset({"mxfp4"})
# MXFP4 serialized companion tensor suffixes (`transformers.quantizers.quantizer_mxfp4`).
MXFP4_TENSOR_SUFFIXES: tuple[str, ...] = ("_blocks", "_scales")


@dataclass(frozen=True)
class AutoDequantPlan:
    """Validated plan for auto-dequantizing a supported pre-quantized checkpoint into BF16 on load."""

    format: str
    quant_method: str
    quant_algo: str | None = None
    config_path: str = "quantization_config"
    config_paths: tuple[str, ...] = ("quantization_config",)
    modules_to_not_convert: tuple[str, ...] | None = None
    method: str = "transformers_mxfp4_dequantize"
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def build_from_pretrained_kwargs(self) -> dict[str, Any]:
        """Return kwargs to pass to `AutoModel*.from_pretrained(...)` so transformers dequantizes on load."""
        if self.format == "mxfp4":
            try:
                from transformers import Mxfp4Config
            except ImportError as exc:
                raise RuntimeError(
                    "MXFP4 auto-dequantization requires transformers with `Mxfp4Config` support "
                    f"(issue #1445): {exc}"
                ) from exc
            cfg_kwargs: dict[str, Any] = {"dequantize": True}
            if self.modules_to_not_convert is not None:
                cfg_kwargs["modules_to_not_convert"] = list(self.modules_to_not_convert)
            return {"quantization_config": Mxfp4Config(**cfg_kwargs)}
        raise ValueError(f"unsupported auto-dequantization format: {self.format!r}")

    def to_provenance_record(
        self,
        *,
        target_dtype: torch.dtype,
        verification: dict[str, Any] | None = None,
        residual_transfer: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a YAML-safe provenance record describing the load-time auto-dequantization."""
        rec: dict[str, Any] = {
            "dequantized_on_load": True,
            "source_format": self.format,
            "source_quant_method": self.quant_method,
            "config_path": self.config_path,
            "method": self.method,
            "target_dtype": str(target_dtype).removeprefix("torch."),
        }
        if self.quant_algo is not None:
            rec["source_quant_algo"] = self.quant_algo
        if self.modules_to_not_convert is not None:
            rec["modules_to_not_convert"] = list(self.modules_to_not_convert)
        if verification is not None:
            rec["verified"] = dict(verification)
        if residual_transfer is not None:
            rec["residual_device_transfer"] = dict(residual_transfer)
        for key, value in self.extra_meta.items():
            rec.setdefault(key, value)
        return rec


def _config_as_dict(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, dict):
        return config
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        try:
            d = to_dict()
            if isinstance(d, dict):
                return d
        except Exception:  # noqa: BLE001
            pass
    return {}


def iter_quantization_blocks(config: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Collect every non-empty `quantization_config` entry at top-level and inside nested config dicts."""
    cfg = _config_as_dict(config) if not prefix else (config if isinstance(config, dict) else {})
    if not isinstance(cfg, dict):
        return []
    found: list[tuple[str, Any]] = []
    qcfg = cfg.get("quantization_config")
    if qcfg not in (None, False, "", {}, []):
        found.append((f"{prefix}quantization_config", qcfg))
    for key, val in cfg.items():
        if key == "quantization_config":
            continue
        if isinstance(val, dict):
            found.extend(iter_quantization_blocks(val, prefix=f"{prefix}{key}."))
    return found


def _norm_quant_method(qcfg: Any) -> str:
    if not isinstance(qcfg, dict):
        return ""
    raw = qcfg.get("quant_method")
    if raw is None:
        return ""
    val = getattr(raw, "value", raw)
    return str(val).strip().lower()


def detect_auto_dequant_plan(config: Any) -> AutoDequantPlan | None:
    """Return an `AutoDequantPlan` when every `quantization_config` block in `config` is auto-dequantizable.

    Returns `None` for unquantized configs, unsupported quantization methods (FP8, AWQ, GPTQ, BNB, etc.),
    and hybrid configs that mix a supported format with an unsupported one (fail-closed, issue #965).
    """
    blocks = iter_quantization_blocks(config)
    if not blocks:
        return None
    methods = [_norm_quant_method(qcfg) for _, qcfg in blocks]
    if all(m == "mxfp4" for m in methods):
        modules_not_convert: list[str] = []
        has_modules_list = False
        for _, qcfg in blocks:
            if isinstance(qcfg, dict) and isinstance(qcfg.get("modules_to_not_convert"), (list, tuple)):
                has_modules_list = True
                for item in qcfg["modules_to_not_convert"]:
                    s = str(item)
                    if s not in modules_not_convert:
                        modules_not_convert.append(s)
        return AutoDequantPlan(
            format="mxfp4",
            quant_method="mxfp4",
            config_path=blocks[0][0],
            config_paths=tuple(path for path, _ in blocks),
            modules_to_not_convert=tuple(modules_not_convert) if has_modules_list else None,
            method="transformers_mxfp4_dequantize",
        )
    return None


def is_expected_auto_dequant_tensor(name: str, dtype: str, plan: AutoDequantPlan) -> bool:
    """Whether `(name, dtype)` is an expected quantized tensor belonging to `plan` rather than another scheme."""
    spelled = dtype.lower().replace("torch.", "")
    if plan.format == "mxfp4":
        return name.endswith(MXFP4_TENSOR_SUFFIXES) and spelled in ("u8", "uint8", "i8", "int8")
    return False


def validate_auto_dequant_checkpoint_files(
    source: str,
    plan: AutoDequantPlan,
    revision: str | None = None,
) -> str | None:
    """Verify a checkpoint matching `plan` holds no unexpected non-`plan` quantization tensors (issue #1445).

    Returns a refusal reason string if an incompatible quantized tensor (e.g. FP8 weight/scale, GPTQ/AWQ
    qweight/qzeros, or unexpected integer projection weight) is present; otherwise returns `None`.
    """
    from .provenance import QUANTIZED_TENSOR_SUFFIXES, checkpoint_dir
    from .shard_export import quantized_dtype, shard_map, stored_dtypes

    where = checkpoint_dir(source, revision)
    if where is None:
        return None
    try:
        mapping, _, pickle_shards = shard_map(where)
    except Exception:  # noqa: BLE001
        return None

    for name in sorted(mapping):
        if name.endswith(QUANTIZED_TENSOR_SUFFIXES):
            return f"the checkpoint holds {name}, a quantization tensor incompatible with {plan.format}"

    for shard in sorted(set(mapping.values())):
        if shard.endswith(".bin"):
            continue
        try:
            dtypes = stored_dtypes(where, shard)
        except Exception:  # noqa: BLE001
            continue
        for name, dtype in dtypes.items():
            if quantized_dtype(name, dtype) and not is_expected_auto_dequant_tensor(name, dtype, plan):
                return f"{name} is stored as {dtype} (incompatible with {plan.format} auto-dequantize)"

    pickled = sorted(set(pickle_shards) | {shard for shard in mapping.values() if shard.endswith(".bin")})
    for shard in pickled:
        try:
            state = torch.load(where / shard, map_location="cpu", mmap=True, weights_only=True)
        except Exception:  # noqa: BLE001
            try:
                state = torch.load(where / shard, map_location="meta", weights_only=True)
            except Exception:  # noqa: BLE001
                continue
        for name, tensor in state.items():
            if name.endswith(QUANTIZED_TENSOR_SUFFIXES):
                return f"the checkpoint holds {name}, a quantization tensor incompatible with {plan.format}"
            if isinstance(tensor, torch.Tensor):
                dt = str(tensor.dtype)
                if quantized_dtype(name, dt) and not is_expected_auto_dequant_tensor(name, dt, plan):
                    return f"{name} is stored as {dt} (incompatible with {plan.format} auto-dequantize)"
    return None


def _is_quantized_tensor_dtype(dtype: torch.dtype) -> bool:
    spelled = str(dtype).lower().removeprefix("torch.")
    if spelled.startswith(("float8", "f8")):
        return True
    return not dtype.is_floating_point


def _strip_nested_mxfp4_config(config: Any, plan: AutoDequantPlan) -> list[str]:
    """Remove stale nested `quantization_config` matching `plan` after transformers removed top-level metadata."""
    removed: list[str] = []
    if config is None:
        return removed
    nested_paths = [p for p in (plan.config_paths or (plan.config_path,)) if p != "quantization_config"]
    if not nested_paths:
        return removed

    def _clear_node(node: Any, path_parts: list[str], full_path: str) -> None:
        if not path_parts:
            return
        head = path_parts[0]
        if len(path_parts) == 1:
            if head != "quantization_config":
                return
            qval = node.get(head) if isinstance(node, dict) else getattr(node, head, None)
            qdict = _config_as_dict(qval) if not isinstance(qval, dict) else qval
            if _norm_quant_method(qdict) == plan.quant_method:
                if isinstance(node, dict):
                    node.pop(head, None)
                    removed.append(full_path)
                elif hasattr(node, head):
                    try:
                        delattr(node, head)
                    except AttributeError:
                        setattr(node, head, None)
                    removed.append(full_path)
            return
        child = node.get(head) if isinstance(node, dict) else getattr(node, head, None)
        if child is not None:
            _clear_node(child, path_parts[1:], full_path)

    for full_path in nested_paths:
        parts = full_path.split(".")
        if len(parts) >= 2 and parts[-1] == "quantization_config":
            _clear_node(config, parts, full_path)
    return removed


def verify_dequantized_bf16_model(
    model: Any,
    *,
    expected_dtype: torch.dtype = torch.bfloat16,
    plan: AutoDequantPlan | None = None,
) -> dict[str, Any]:
    """Verify an auto-dequantized model is completely unquantized and all parameters have `expected_dtype`.

    Enforces all four invariants required by issue #1445:
    1. `hf_quantizer is None` and `quantization_method is None`
    2. `is_quantized` is False
    3. Every parameter (including offloaded accelerate `weights_map` tensors) has `expected_dtype` (BF16) and no
       residual quantized parameter/buffer (`*_blocks`, `*_scales`, `QUANTIZED_TENSOR_SUFFIXES`, float8) remains
    4. `model.config` contains no remaining `quantization_config`
    """
    from .provenance import QUANTIZED_TENSOR_SUFFIXES, quantization_named_by

    issues: list[str] = []

    if getattr(model, "hf_quantizer", None) is not None:
        issues.append(f"model.hf_quantizer is still attached ({type(model.hf_quantizer).__name__})")
    if bool(getattr(model, "is_quantized", False)):
        issues.append("model.is_quantized is still True")
    if getattr(model, "quantization_method", None) is not None:
        issues.append(f"model.quantization_method is still set ({model.quantization_method!r})")

    param_count = 0
    bad_params: list[str] = []
    for name, param in model.named_parameters():
        param_count += 1
        if name.endswith(MXFP4_TENSOR_SUFFIXES) or name.endswith(QUANTIZED_TENSOR_SUFFIXES):
            bad_params.append(f"{name} (residual quantized tensor, dtype={param.dtype})")
        elif _is_quantized_tensor_dtype(param.dtype) or param.dtype != expected_dtype:
            bad_params.append(f"{name} (dtype={param.dtype}, expected {expected_dtype})")

    # Also verify offloaded CPU/disk tensors stored in accelerate AlignDevicesHook weights_map.
    for mod_name, mod in model.named_modules():
        hook = getattr(mod, "_hf_hook", None)
        wmap = getattr(hook, "weights_map", None)
        if wmap is None:
            continue
        keys = wmap.keys() if hasattr(wmap, "keys") else ()
        for local_name in keys:
            full_name = f"{mod_name}.{local_name}" if mod_name else str(local_name)
            try:
                val = wmap[local_name]
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(val, torch.Tensor):
                continue
            is_param = local_name in getattr(mod, "_parameters", {})
            if full_name.endswith(MXFP4_TENSOR_SUFFIXES) or full_name.endswith(QUANTIZED_TENSOR_SUFFIXES):
                bad_params.append(f"{full_name} (offloaded residual quantized tensor, dtype={val.dtype})")
            elif is_param and (_is_quantized_tensor_dtype(val.dtype) or val.dtype != expected_dtype):
                bad_params.append(f"{full_name} (offloaded dtype={val.dtype}, expected {expected_dtype})")

    bad_buffers: list[str] = []
    for name, buf in model.named_buffers():
        if name.endswith(MXFP4_TENSOR_SUFFIXES) or name.endswith(QUANTIZED_TENSOR_SUFFIXES):
            bad_buffers.append(f"{name} (residual quantized buffer, dtype={buf.dtype})")
        elif str(buf.dtype).lower().removeprefix("torch.").startswith(("float8", "f8")):
            bad_buffers.append(f"{name} (float8 buffer, dtype={buf.dtype})")

    if bad_params:
        sample = ", ".join(bad_params[:5])
        extra = f" (+{len(bad_params) - 5} more)" if len(bad_params) > 5 else ""
        issues.append(f"{len(bad_params)} non-{expected_dtype} or quantized parameter(s): {sample}{extra}")
    if bad_buffers:
        sample = ", ".join(bad_buffers[:5])
        extra = f" (+{len(bad_buffers) - 5} more)" if len(bad_buffers) > 5 else ""
        issues.append(f"{len(bad_buffers)} residual quantized buffer(s): {sample}{extra}")
    if param_count == 0:
        issues.append("loaded model has 0 parameters")

    # Only clear stale nested quantization_config blocks if all runtime/weight checks above passed cleanly.
    if not issues and plan is not None:
        _strip_nested_mxfp4_config(getattr(model, "config", None), plan)

    remaining_q = quantization_named_by(getattr(model, "config", None))
    if remaining_q is not None:
        issues.append(f"model.config still declares quantization ({remaining_q})")

    if issues:
        fmt = plan.format if plan is not None else "quantized"
        raise RuntimeError(
            f"auto-dequantization ({fmt} -> {expected_dtype}) post-load verification failed: "
            + "; ".join(issues)
            + " (issue #1445)"
        )

    return {
        "parameter_count": param_count,
        "expected_dtype": str(expected_dtype).removeprefix("torch."),
        "non_expected_dtype_count": 0,
        "is_quantized": False,
        "hf_quantizer_present": False,
        "config_quantization_removed": True,
    }


def _normalize_single_cuda_target(spec: Any) -> torch.device | None:
    """Resolve `spec` to a single `torch.device('cuda', idx)` when it names one CUDA device, else None."""
    if isinstance(spec, bool) or spec is None:
        return None
    if isinstance(spec, int):
        return torch.device("cuda", spec) if spec >= 0 else None
    if isinstance(spec, torch.device):
        if spec.type != "cuda":
            return None
        idx = spec.index if spec.index is not None else (
            torch.cuda.current_device() if torch.cuda.is_available() else 0
        )
        return torch.device("cuda", idx)
    if isinstance(spec, str):
        text = spec.strip().lower()
        if text == "cuda":
            idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
            return torch.device("cuda", idx)
        if text.startswith("cuda:"):
            suffix = text.split(":", 1)[1]
            if suffix.isdigit():
                return torch.device("cuda", int(suffix))
        return None
    if isinstance(spec, dict):
        if not spec:
            return None
        targets: set[torch.device] = set()
        for val in spec.values():
            dev = _normalize_single_cuda_target(val)
            if dev is None:
                return None
            targets.add(dev)
        return next(iter(targets)) if len(targets) == 1 else None
    return None


def _has_offload_hooks_or_meta(model: Any) -> bool:
    for mod in model.modules():
        hook = getattr(mod, "_hf_hook", None)
        if hook is not None and bool(getattr(hook, "offload", False)):
            return True
    for param in model.parameters():
        if param.device.type == "meta":
            return True
    return False


def _intentionally_cpu_pinned_names(model: Any) -> set[str]:
    """Parameter/module prefixes intentionally placed on CPU (e.g. Gemma 4 `_no_placement_params`)."""
    ple_plan = getattr(model, "_ablator_no_placement_params", None)
    if not isinstance(ple_plan, dict):
        return set()
    pinned: set[str] = set()
    for key in ("params", "param_names", "cpu_params", "modules"):
        val = ple_plan.get(key)
        if isinstance(val, (list, tuple, set)):
            for item in val:
                if isinstance(item, str) and item:
                    pinned.add(item)
    return pinned


def _is_pinned_cpu_name(name: str, pinned: set[str]) -> bool:
    if not pinned:
        return False
    return any(name == p or name.startswith(p + ".") or p.startswith(name + ".") for p in pinned)


def resolve_single_gpu_target(
    model: Any,
    *,
    requested_device: Any,
) -> torch.device | None:
    """Return the single CUDA target device for a non-offloaded single-GPU load, or None if CPU/multi-GPU/offloaded."""
    if _has_offload_hooks_or_meta(model):
        return None
    hf_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_map, dict) and hf_map:
        map_target = _normalize_single_cuda_target(hf_map)
        if map_target is None:
            # hf_device_map contains cpu, disk, or multiple GPUs -> not a single-GPU resident load.
            return None
        req_target = _normalize_single_cuda_target(requested_device)
        if req_target is not None and req_target != map_target:
            return req_target
        return map_target
    return _normalize_single_cuda_target(requested_device)


def ensure_single_gpu_resident(
    model: Any,
    *,
    requested_device: Any,
    max_memory: Any = None,
    gpu_only: bool = False,
    dequant_plan: AutoDequantPlan | None = None,
    empty_cache_fn: Callable[[], None] | None = None,
) -> dict[str, Any] | None:
    """Transfer stray non-GPU parameters/buffers left behind by transformers' MXFP4 dequantizer (issue #1445).

    On real hardware (`openai/gpt-oss-20b` with `Mxfp4Config(dequantize=True)` on `cuda:0` / `{"": 0}`),
    transformers non-deterministically leaves `model.layers.23.mlp.experts.gate_up_proj` on CPU ~4/6 times,
    crashing on the first forward pass with a device mismatch. For non-offloaded single-GPU loads, this guard
    detects any stray parameters/buffers outside `target_device`, moves them via `model.to(target_device)`,
    verifies zero stray tensors remain, and calls `torch.cuda.empty_cache()`.
    """
    _ = (max_memory, gpu_only)
    target = resolve_single_gpu_target(model, requested_device=requested_device)
    if target is None:
        return None

    pinned = _intentionally_cpu_pinned_names(model)

    def _find_stray() -> tuple[list[str], list[str]]:
        stray_p = [
            name
            for name, p in model.named_parameters()
            if p.device.type != "meta" and p.device != target and not _is_pinned_cpu_name(name, pinned)
        ]
        stray_b = [
            name
            for name, b in model.named_buffers()
            if b.device.type != "meta" and b.device != target and not _is_pinned_cpu_name(name, pinned)
        ]
        return stray_p, stray_b

    stray_params, stray_buffers = _find_stray()
    cache_fn = empty_cache_fn if empty_cache_fn is not None else (
        torch.cuda.empty_cache if torch.cuda.is_available() else None
    )

    if stray_params or stray_buffers:
        if pinned:
            # Move only non-pinned parameters/buffers so intentionally CPU-pinned PLE tensors stay on CPU.
            for mod_name, mod in model.named_modules():
                for pname, param in list(mod._parameters.items()):
                    if param is None or param.device.type == "meta" or param.device == target:
                        continue
                    full_p = f"{mod_name}.{pname}" if mod_name else pname
                    if not _is_pinned_cpu_name(full_p, pinned):
                        mod._parameters[pname] = torch.nn.Parameter(
                            param.data.to(target), requires_grad=param.requires_grad
                        )
                for bname, buf in list(mod._buffers.items()):
                    if buf is None or buf.device.type == "meta" or buf.device == target:
                        continue
                    full_b = f"{mod_name}.{bname}" if mod_name else bname
                    if not _is_pinned_cpu_name(full_b, pinned):
                        mod._buffers[bname] = buf.to(target)
        else:
            model.to(target)
        if cache_fn is not None:
            cache_fn()
        rem_params, rem_buffers = _find_stray()
        if rem_params or rem_buffers:
            raise RuntimeError(
                f"residual non-{target} tensors remained after model.to({target}) transfer "
                f"(params={rem_params[:5]}, buffers={rem_buffers[:5]}) (issue #1445)"
            )
        print(
            f"auto-dequantize residency guard: moved {len(stray_params)} stray parameter(s) and "
            f"{len(stray_buffers)} stray buffer(s) onto {target} (issue #1445)"
        )
        return {
            "checked": True,
            "moved": True,
            "target_device": str(target),
            "stray_parameters": stray_params,
            "stray_buffers": stray_buffers,
        }

    if dequant_plan is not None and cache_fn is not None:
        cache_fn()
    return {
        "checked": True,
        "moved": False,
        "target_device": str(target),
        "stray_parameters": [],
        "stray_buffers": [],
    }
