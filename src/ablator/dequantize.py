"""Auto-dequantization dispatch, post-load BF16 verification, and single-GPU residency guard (issue #1445).

Provides a shared, fail-closed framework for loading supported pre-quantized checkpoints (starting with
MXFP4 `gpt_oss`, extensible to NVFP4 in #1444) into pure BF16 weights on load while preserving issue #965's
refusal for all unsupported quantization formats (FP8, AWQ, GPTQ, BNB, mixed schemes, non-gpt_oss MXFP4, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain
import json
from pathlib import Path
import re
from typing import Any, Callable

import torch

# Formats supported by ablator's load-time auto-dequantize -> BF16 dispatch.
AUTO_DEQUANT_FORMATS: frozenset[str] = frozenset({"mxfp4"})
# Model types whose MXFP4 layout is supported by `transformers.quantizers.quantizer_mxfp4` (`Mxfp4GptOssExperts`).
MXFP4_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({"gpt_oss"})
# Strict regex matching ONLY the MXFP4 expert tensor names that transformers' `Mxfp4Dequantize` converts.
_MXFP4_EXPERT_TENSOR_RE = re.compile(r"(?:^|\.)mlp\.experts\.(gate_up_proj|down_proj)_(blocks|scales)$")
# Residual suffixes that must never appear in a verified dequantized BF16 model or saved artifact.
MXFP4_TENSOR_SUFFIXES: tuple[str, ...] = ("_blocks", "_scales")
# Bound recorded stray tensor name lists to keep manifest/event records concise.
MAX_RECORDED_STRAY_NAMES = 20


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
            # Note: transformers' `Mxfp4Config.get_loading_attributes` only merges `dequantize` onto the
            # checkpoint's config; `modules_to_not_convert` is read from the checkpoint config itself.
            return {"quantization_config": Mxfp4Config(dequantize=True)}
        raise ValueError(f"unsupported auto-dequantization format: {self.format!r}")

    def to_provenance_record(
        self,
        *,
        target_dtype: torch.dtype,
        verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a deterministic, YAML-safe provenance record describing the load-time auto-dequantization.

        Non-deterministic runtime device-transfer telemetry is intentionally recorded separately under
        `auto_dequant_device_transfer` (excluded from strict `reproduce` diffs).
        """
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


def _extract_model_types(config: Any) -> set[str]:
    cfg = _config_as_dict(config)
    types: set[str] = set()
    mt = cfg.get("model_type")
    if isinstance(mt, str) and mt.strip():
        types.add(mt.strip().lower())
    for key in ("text_config", "llm_config"):
        sub = cfg.get(key)
        if isinstance(sub, dict):
            sub_mt = sub.get("model_type")
            if isinstance(sub_mt, str) and sub_mt.strip():
                types.add(sub_mt.strip().lower())
    return types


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
    hybrid configs that mix a supported format with an unsupported one, or MXFP4 configs on architectures
    outside `MXFP4_SUPPORTED_MODEL_TYPES` (fail-closed, issue #965, #1445).
    """
    blocks = iter_quantization_blocks(config)
    if not blocks:
        return None
    methods = [_norm_quant_method(qcfg) for _, qcfg in blocks]
    if all(m == "mxfp4" for m in methods):
        model_types = _extract_model_types(config)
        if not (model_types & MXFP4_SUPPORTED_MODEL_TYPES):
            return None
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
    """Whether `(name, dtype)` is an expected quantized tensor converted by `plan`'s dequantizer."""
    spelled = dtype.lower().replace("torch.", "")
    if plan.format == "mxfp4":
        return _MXFP4_EXPERT_TENSOR_RE.search(name) is not None and spelled in ("u8", "uint8")
    return False


def _check_mxfp4_tensor_pairs(tensor_names: set[str]) -> str | None:
    """Verify every MXFP4 `_blocks` tensor has a matching `_scales` companion (and vice versa), and no
    non-expert tensor carries `_blocks` or `_scales`."""
    blocks: set[str] = set()
    scales: set[str] = set()
    for name in sorted(tensor_names):
        if not name.endswith(MXFP4_TENSOR_SUFFIXES):
            continue
        m = _MXFP4_EXPERT_TENSOR_RE.search(name)
        if m is None:
            return (
                f"the checkpoint holds {name}, which is not a supported gpt_oss MXFP4 expert tensor "
                "(only *.mlp.experts.(gate_up_proj|down_proj)_(blocks|scales) are dequantized by transformers)"
            )
        stem = name[: -len("_blocks")] if name.endswith("_blocks") else name[: -len("_scales")]
        if name.endswith("_blocks"):
            blocks.add(stem)
        else:
            scales.add(stem)
    unpaired_blocks = sorted(blocks - scales)
    if unpaired_blocks:
        return f"the checkpoint holds {unpaired_blocks[0]}_blocks without its matching _scales tensor"
    unpaired_scales = sorted(scales - blocks)
    if unpaired_scales:
        return f"the checkpoint holds {unpaired_scales[0]}_scales without its matching _blocks tensor"
    return None


def validate_auto_dequant_checkpoint_files(
    source: str,
    plan: AutoDequantPlan,
    revision: str | None = None,
) -> str | None:
    """Verify a checkpoint matching `plan` holds only supported paired quantized tensors (issue #1445).

    Returns a refusal reason string if an incompatible quantized tensor (e.g. FP8 weight/scale, GPTQ/AWQ
    qweight/qzeros, unsupported `*_blocks`/`*_scales` outside `mlp.experts.{gate_up_proj,down_proj}`, unpaired
    blocks/scales, or unexpected integer projection weight) is present; otherwise returns `None`.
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

    all_names: set[str] = set(mapping.keys())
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
        all_names.update(dtypes.keys())
        for name, dtype in dtypes.items():
            if name.endswith(MXFP4_TENSOR_SUFFIXES) and not is_expected_auto_dequant_tensor(name, dtype, plan):
                return f"{name} ({dtype}) is not a supported {plan.format} expert tensor"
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
            all_names.add(name)
            if name.endswith(QUANTIZED_TENSOR_SUFFIXES):
                return f"the checkpoint holds {name}, a quantization tensor incompatible with {plan.format}"
            if isinstance(tensor, torch.Tensor):
                dt = str(tensor.dtype)
                if name.endswith(MXFP4_TENSOR_SUFFIXES) and not is_expected_auto_dequant_tensor(name, dt, plan):
                    return f"{name} ({dt}) is not a supported {plan.format} expert tensor"
                if quantized_dtype(name, dt) and not is_expected_auto_dequant_tensor(name, dt, plan):
                    return f"{name} is stored as {dt} (incompatible with {plan.format} auto-dequantize)"

    if plan.format == "mxfp4" and all_names:
        pair_err = _check_mxfp4_tensor_pairs(all_names)
        if pair_err is not None:
            return pair_err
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


def _parse_torch_dtype(raw: Any) -> torch.dtype | None:
    if isinstance(raw, torch.dtype):
        return raw
    if isinstance(raw, str):
        norm = raw.strip().removeprefix("torch.")
        dt = getattr(torch, norm, None)
        if isinstance(dt, torch.dtype):
            return dt
    return None


def _iter_offloaded_weights_map_dtypes(model: Any):
    """Yield deduplicated `(full_name, dtype)` entries from accelerate `AlignDevicesHook.weights_map`.

    Handles accelerate's `PrefixedDataset` (whose keys already carry `prefix` while `__getitem__` prepends
    `prefix` again) AND avoids materializing disk-offloaded weights from `OffloadedWeightsLoader` into RAM
    by inspecting `state_dict` / `index[key]['dtype']` metadata directly when available.
    """
    seen: set[str] = set()
    for mod_name, mod in model.named_modules():
        hook = getattr(mod, "_hf_hook", None)
        wmap = getattr(hook, "weights_map", None)
        if wmap is None:
            continue
        dataset = getattr(wmap, "dataset", None)
        prefix = getattr(wmap, "prefix", None)
        if dataset is not None and isinstance(prefix, str) and hasattr(dataset, "keys"):
            sd = getattr(dataset, "state_dict", None)
            idx = getattr(dataset, "index", None)
            for full_key in dataset.keys():
                key_str = str(full_key)
                if not key_str.startswith(prefix) or key_str in seen:
                    continue
                dt: torch.dtype | None = None
                if isinstance(sd, dict) and full_key in sd and isinstance(sd[full_key], torch.Tensor):
                    dt = sd[full_key].dtype
                elif isinstance(idx, dict) and full_key in idx and isinstance(idx[full_key], dict):
                    dt = _parse_torch_dtype(idx[full_key].get("dtype"))
                if dt is None:
                    try:
                        val = dataset[full_key]
                    except Exception:  # noqa: BLE001
                        continue
                    if isinstance(val, torch.Tensor):
                        dt = val.dtype
                if dt is not None:
                    seen.add(key_str)
                    yield key_str, dt
            continue
        if hasattr(wmap, "keys"):
            for local_name in wmap.keys():
                local_str = str(local_name)
                full_name = (
                    f"{mod_name}.{local_str}"
                    if (mod_name and not local_str.startswith(mod_name + "."))
                    else local_str
                )
                if full_name in seen:
                    continue
                try:
                    val = wmap[local_name]
                except Exception:  # noqa: BLE001
                    continue
                if isinstance(val, torch.Tensor):
                    seen.add(full_name)
                    yield full_name, val.dtype


def verify_loading_info_for_dequant(
    loading_info: dict[str, Any] | None,
    *,
    source: str,
    plan: AutoDequantPlan,
) -> None:
    """Ensure `from_pretrained(..., output_loading_info=True)` left no missing/mismatched weights or
    unconverted quantized keys (prevents randomly initialized missing weights passing verification; issue #1445)."""
    if not isinstance(loading_info, dict):
        return
    from .provenance import QUANTIZED_TENSOR_SUFFIXES, refuse_quantized

    missing = sorted(str(k) for k in (loading_info.get("missing_keys") or ()))
    if missing:
        sample = ", ".join(missing[:5])
        extra = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
        refuse_quantized(
            source,
            f"{plan.format} auto-dequantize left {len(missing)} missing/uninitialized weight(s): {sample}{extra}",
        )
    unexpected_quant = sorted(
        str(k)
        for k in (loading_info.get("unexpected_keys") or ())
        if str(k).endswith(MXFP4_TENSOR_SUFFIXES) or str(k).endswith(QUANTIZED_TENSOR_SUFFIXES)
    )
    if unexpected_quant:
        sample = ", ".join(unexpected_quant[:5])
        extra = f" (+{len(unexpected_quant) - 5} more)" if len(unexpected_quant) > 5 else ""
        refuse_quantized(
            source,
            f"{plan.format} auto-dequantize left {len(unexpected_quant)} unconverted quantized tensor(s): "
            f"{sample}{extra}",
        )
    mismatched = list(loading_info.get("mismatched_keys") or ())
    if mismatched:
        refuse_quantized(
            source,
            f"{plan.format} auto-dequantize encountered {len(mismatched)} mismatched key(s): {mismatched[:3]}",
        )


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
    3. Every parameter (including offloaded accelerate `weights_map` / `PrefixedDataset` tensors) has
       `expected_dtype` (BF16) and no residual quantized parameter/buffer (`*_blocks`, `*_scales`,
       `QUANTIZED_TENSOR_SUFFIXES`, float8) remains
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
    all_param_names: set[str] = set()
    for name, param in model.named_parameters(remove_duplicate=False):
        all_param_names.add(name)
    for name, param in model.named_parameters():
        param_count += 1
        if name.endswith(MXFP4_TENSOR_SUFFIXES) or name.endswith(QUANTIZED_TENSOR_SUFFIXES):
            bad_params.append(f"{name} (residual quantized tensor, dtype={param.dtype})")
        elif _is_quantized_tensor_dtype(param.dtype) or param.dtype != expected_dtype:
            bad_params.append(f"{name} (dtype={param.dtype}, expected {expected_dtype})")

    # Also verify offloaded CPU/disk tensors stored in accelerate AlignDevicesHook weights_map / PrefixedDataset.
    offloaded_checked = 0
    for full_name, off_dtype in _iter_offloaded_weights_map_dtypes(model):
        offloaded_checked += 1
        is_param = full_name in all_param_names
        if full_name.endswith(MXFP4_TENSOR_SUFFIXES) or full_name.endswith(QUANTIZED_TENSOR_SUFFIXES):
            bad_params.append(f"{full_name} (offloaded residual quantized tensor, dtype={off_dtype})")
        elif is_param and (_is_quantized_tensor_dtype(off_dtype) or off_dtype != expected_dtype):
            bad_params.append(f"{full_name} (offloaded dtype={off_dtype}, expected {expected_dtype})")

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
        "offloaded_tensors_checked": offloaded_checked,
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
    """Return the single CUDA target device for a non-offloaded single-GPU load, or None if CPU/multi-GPU/offloaded.

    Handles both explicit single-GPU targets (`cuda:0`, `{"": 0}`) AND inferred maps (`auto`, `balanced`,
    `ABULATOR_OFFLOAD_FALLBACK` budgets) where transformers skips `accelerate.dispatch_model` on single-device
    loads and attaches no `hf_device_map`: in that case, infers the single CUDA device directly from actual
    resident parameter/buffer placement (issue #1445).
    """
    if _has_offload_hooks_or_meta(model):
        return None
    hf_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_map, dict) and hf_map:
        return _normalize_single_cuda_target(hf_map)
    req_target = _normalize_single_cuda_target(requested_device)
    if req_target is not None:
        return req_target
    if isinstance(requested_device, str) and requested_device.strip().lower() == "cpu":
        return None
    if isinstance(requested_device, torch.device) and requested_device.type == "cpu":
        return None
    if isinstance(requested_device, dict):
        # Explicit multi-device / CPU dict that was not a single CUDA target -> do not override.
        return None
    pinned = _intentionally_cpu_pinned_names(model)
    cuda_devs = {
        t.device
        for name, t in chain(model.named_parameters(), model.named_buffers())
        if t.device.type == "cuda" and not _is_pinned_cpu_name(name, pinned)
    }
    return next(iter(cuda_devs)) if len(cuda_devs) == 1 else None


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

    On real hardware (`openai/gpt-oss-20b` with `Mxfp4Config(dequantize=True)` on `cuda:0`, `{"": 0}`, or
    single-GPU `auto`), transformers non-deterministically falls back to CPU on internal dequantization OOM and
    leaves `model.layers.23.mlp.experts.gate_up_proj` on CPU ~4/6 times, crashing on the first forward pass with
    a device mismatch. For non-offloaded single-GPU loads, this guard detects any stray parameters/buffers
    outside `target_device`, moves them onto `target_device`, verifies zero stray tensors remain, and calls
    `torch.cuda.empty_cache()`.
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
            # Move in place (`param.data = param.data.to(target)`) so weight tying (e.g. lm_head <-> embed_tokens)
            # is preserved while intentionally CPU-pinned PLE parameters stay on CPU.
            moved_param_ids: set[int] = set()
            for mod_name, mod in model.named_modules():
                for pname, param in list(mod._parameters.items()):
                    if param is None or param.device.type == "meta" or param.device == target:
                        continue
                    full_p = f"{mod_name}.{pname}" if mod_name else pname
                    if not _is_pinned_cpu_name(full_p, pinned) and id(param) not in moved_param_ids:
                        param.data = param.data.to(target)
                        moved_param_ids.add(id(param))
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
            "stray_parameter_count": len(stray_params),
            "stray_parameters": stray_params[:MAX_RECORDED_STRAY_NAMES],
            "stray_buffer_count": len(stray_buffers),
            "stray_buffers": stray_buffers[:MAX_RECORDED_STRAY_NAMES],
        }

    if dequant_plan is not None and cache_fn is not None:
        cache_fn()
    return {
        "checked": True,
        "moved": False,
        "target_device": str(target),
        "stray_parameter_count": 0,
        "stray_parameters": [],
        "stray_buffer_count": 0,
        "stray_buffers": [],
    }


def prepare_quantization_for_load(
    source: str,
    config: Any,
    *,
    revision: str | None = None,
) -> tuple[AutoDequantPlan | None, dict[str, Any]]:
    """Shared pre-load quantization dispatch for `load_model_and_tokenizer` and `default_thinking_probe_generator`.

    Returns `(plan, extra_from_pretrained_kwargs)`. Refuses unsupported/mixed quantized checkpoints fail-closed
    before any weights load (issues #965, #1445).
    """
    from .provenance import quantization_named_by, quantized_files, refuse_quantized

    plan = detect_auto_dequant_plan(config)
    if plan is not None:
        bad_files = validate_auto_dequant_checkpoint_files(source, plan, revision=revision)
        if bad_files:
            refuse_quantized(source, bad_files)
        extra = dict(plan.build_from_pretrained_kwargs())
        extra["output_loading_info"] = True
        return plan, extra
    named_by = quantization_named_by(config) or quantized_files(source, revision)
    if named_by:
        refuse_quantized(source, named_by)
    return None, {}


def unpack_from_pretrained_result(
    result: Any,
    *,
    expect_loading_info: bool,
) -> tuple[Any, dict[str, Any] | None]:
    """Unpack `(model, loading_info)` when `output_loading_info=True` was requested."""
    if expect_loading_info and isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return result[0], result[1]
    return result, None


def finalize_loaded_model_quantization(
    model: Any,
    *,
    source: str,
    revision: str | None,
    resolved_revision: str | None,
    expected_dtype: torch.dtype,
    requested_device: Any,
    max_memory: Any,
    gpu_only: bool,
    plan: AutoDequantPlan | None,
    loading_info: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Shared post-load quantization verification and residency guard for all BF16 model loaders (#965, #1445).

    Returns `(dequant_record, transfer_record)` and attaches them onto `model._ablator_dequantization` and
    `model._ablator_dequantization_transfer`.
    """
    from .provenance import quantization_named_by, quantized_files, refuse_quantized

    if plan is not None:
        if not Path(source).is_dir():
            bad_files_post = validate_auto_dequant_checkpoint_files(
                source, plan, revision=resolved_revision or revision
            )
            if bad_files_post:
                refuse_quantized(source, bad_files_post)
        verify_loading_info_for_dequant(loading_info, source=source, plan=plan)
        verification = verify_dequantized_bf16_model(model, expected_dtype=expected_dtype, plan=plan)
        residual_transfer = ensure_single_gpu_resident(
            model,
            requested_device=requested_device,
            max_memory=max_memory,
            gpu_only=gpu_only,
            dequant_plan=plan,
        )
        dequant_record = plan.to_provenance_record(
            target_dtype=expected_dtype,
            verification=verification,
        )
        try:
            model._ablator_dequantization = dequant_record
            if residual_transfer is not None:
                model._ablator_dequantization_transfer = residual_transfer
        except AttributeError:
            pass
        print(
            f"auto-dequantize: {plan.format} -> {str(expected_dtype).removeprefix('torch.')} "
            f"({verification['parameter_count']} params verified, unquantized; issue #1445)"
        )
        return dequant_record, residual_transfer

    named_by = (
        quantization_named_by(getattr(model, "config", None))
        or ("the loaded model's quantization_method" if getattr(model, "quantization_method", None) else None)
        or (None if Path(source).is_dir() else quantized_files(source, resolved_revision or revision))
    )
    if named_by:
        refuse_quantized(source, named_by)
    return None, None


def _read_config_json_path(cfg_path: Path | None) -> dict[str, Any] | None:
    if cfg_path is None or not cfg_path.is_file():
        return None
    try:
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _same_model_source(a: Any, b: Any) -> bool:
    sa, sb = str(a or "").strip(), str(b or "").strip()
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    pa, pb = Path(sa), Path(sb)
    if pa.exists() and pb.exists():
        try:
            return pa.resolve() == pb.resolve()
        except OSError:
            return False
    return False


def refuse_if_external_quantized_checkpoint(
    model: str | Path,
    revision: str | None = None,
    *,
    context: str,
    provenance: dict[str, Any] | None = None,
) -> None:
    """Refuse passing a raw quantized checkpoint (including MXFP4) directly to an external engine (vLLM / lm-eval).

    External engines load the raw checkpoint without ablator's `Mxfp4Config(dequantize=True)` path (vLLM stays
    MXFP4; lm-eval's HF backend varies by host `kernels`/`triton`), which would silently compare a quantized base
    against a pure-BF16 edited artifact (issues #965, #1445).

    Inspects (1) recorded `provenance["auto_dequantized"]` when `provenance` describes `model`, (2) local directory
    or cached Hub snapshot (`checkpoint_dir`), (3) individually cached `config.json` (`local_files_only=True`), and
    (4) remote `config.json` via `hf_hub_download` when online (including when a cached Hub snapshot exists without
    `config.json`), honoring `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` and fetching only the tiny JSON config.
    """
    from .artifacts import _hf_offline_enabled, _looks_like_hub_repo_id
    from .provenance import checkpoint_dir, quantization_named_by, quantized_files

    model_str = str(model)
    if isinstance(provenance, dict):
        prov_src = provenance.get("source")
        prov_matches = (not prov_src) or _same_model_source(prov_src, model_str)
        auto_dq = provenance.get("auto_dequantized") if prov_matches else None
        if isinstance(auto_dq, dict) and auto_dq.get("dequantized_on_load"):
            src_fmt = str(auto_dq.get("source_format") or auto_dq.get("source_quant_method") or "quantized").upper()
            raise ValueError(
                f"{context} refuses to load raw {src_fmt} checkpoint {model_str!r} (recorded in provenance as "
                f"auto-dequantized to BF16 on load; issue #1445): external engines do not enforce ablator's "
                f"load-time {src_fmt} -> BF16 dequantization and would evaluate quantized weights against the "
                "pure BF16 edited artifact. Materialize an unquantized BF16 copy of the base first (or evaluate "
                "the saved BF16 edited artifact)."
            )

    where = checkpoint_dir(model_str, revision)
    cfg_data: dict[str, Any] | None = None
    if where is not None:
        cfg_data = _read_config_json_path(where / "config.json")
    if cfg_data is None and _looks_like_hub_repo_id(model_str):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            hf_hub_download = None
        if hf_hub_download is not None:
            for local_only in ((True,) if _hf_offline_enabled() else (True, False)):
                try:
                    downloaded = hf_hub_download(
                        model_str,
                        filename="config.json",
                        revision=revision,
                        local_files_only=local_only,
                    )
                    cfg_data = _read_config_json_path(Path(downloaded))
                    if cfg_data is not None:
                        break
                except Exception:  # noqa: BLE001 - uncached offline / synthetic repo IDs
                    continue

    q_named = quantization_named_by(cfg_data) if cfg_data is not None else None
    if q_named is None and where is not None:
        q_named = quantized_files(model_str, revision)
    if q_named is None:
        return
    plan = detect_auto_dequant_plan(cfg_data) if cfg_data is not None else None
    if plan is not None:
        raise ValueError(
            f"{context} refuses to load raw {plan.format.upper()} checkpoint {model_str!r} ({q_named}): "
            f"external engines do not enforce ablator's load-time {plan.format.upper()} -> BF16 dequantization "
            "and would evaluate quantized weights against the pure BF16 edited artifact (issue #1445). "
            "Materialize an unquantized BF16 copy of the base first (or evaluate the saved BF16 edited artifact)."
        )
    raise ValueError(
        f"{context} refuses quantized checkpoint {model_str!r} ({q_named}): "
        "ablator evaluates unquantized BF16 weights only (issue #965)"
    )
