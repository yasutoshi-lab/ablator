"""Auto-dequantization dispatch, streaming NVFP4 -> BF16 dequantizer, post-load BF16 verification, and
single-GPU residency guard (issues #1444, #1445).

Provides a shared, fail-closed framework for loading supported pre-quantized checkpoints (MXFP4 `gpt_oss` in
#1445; NVFP4 NVIDIA ModelOpt & `compressed-tensors` `nvfp4-pack-quantized` in #1444) into pure BF16 weights on
load while preserving issue #965's refusal for all unsupported quantization formats (FP8, AWQ, GPTQ, BNB, mixed
schemes, non-gpt_oss MXFP4, non-NVFP4 `hf_quant_config.json`, etc.).
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import copy
from dataclasses import dataclass, field
import inspect
from itertools import chain
import json
import os
from pathlib import Path
import re
from typing import Any, Callable

import torch

# Formats supported by ablator's load-time auto-dequantize -> BF16 dispatch.
AUTO_DEQUANT_FORMATS: frozenset[str] = frozenset({"mxfp4", "nvfp4"})
# Model types whose MXFP4 layout is supported by `transformers.quantizers.quantizer_mxfp4` (`Mxfp4GptOssExperts`).
MXFP4_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({"gpt_oss"})
# Strict regex matching ONLY the MXFP4 expert tensor names that transformers' `Mxfp4Dequantize` converts.
_MXFP4_EXPERT_TENSOR_RE = re.compile(r"(?:^|\.)mlp\.experts\.(gate_up_proj|down_proj)_(blocks|scales)$")
# Residual suffixes that must never appear in a verified dequantized BF16 model or saved artifact.
MXFP4_TENSOR_SUFFIXES: tuple[str, ...] = ("_blocks", "_scales")
# NVIDIA Model Optimizer companion metadata file distributed alongside (or instead of) `config.json` quantization_config.
HF_QUANT_CONFIG_FILENAME = "hf_quant_config.json"
# Fixed micro-block group size for NVFP4 (1 FP8 E4M3 scale factor per 16 E2M1 elements).
NVFP4_GROUP_SIZE = 16
# NVFP4 quantized/auxiliary tensor suffixes that must never survive into a dequantized BF16 model or saved artifact.
NVFP4_TENSOR_SUFFIXES: tuple[str, ...] = (
    ".weight_scale",
    ".weight_scale_2",
    ".weight_packed",
    ".weight_global_scale",
    ".input_scale",
    ".input_global_scale",
    ".k_scale",
    ".v_scale",
    ".output_scale",
    ".weight_shape",
)
# Auxiliary NVFP4 calibration/metadata tensors dropped during BF16 dequantization (per scheme).
_NVFP4_MODELOPT_AUX_SUFFIXES: tuple[str, ...] = (".input_scale", ".k_scale", ".v_scale", ".output_scale")
_NVFP4_CT_AUX_SUFFIXES: tuple[str, ...] = (
    ".input_global_scale",
    ".input_scale",
    ".k_scale",
    ".v_scale",
    ".output_scale",
    ".weight_shape",
)
# Quantization tensors incompatible with plain NVFP4 dequantization (e.g. FP8, GPTQ/AWQ, AWQ pre-scale, SVDQuant LoRA).
_NVFP4_INCOMPATIBLE_SUFFIXES: tuple[str, ...] = (
    "weight_scale_inv",
    "qweight",
    "qzeros",
    ".scales",
    "pre_quant_scale",
    "weight_lora_a",
    "weight_lora_b",
    "_blocks",
    "_scales",
)
# OCP FP4 E2M1 4-bit code -> float32 magnitude lookup table (indices 0..15; bit 3 is sign).
_NVFP4_E2M1_TABLE: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_NVFP4_BYTE_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
# Bound peak temporary float32 working memory during per-tensor NVFP4 dequantization (~32 MiB per chunk).
_NVFP4_CHUNK_ELEMENTS = 8 * 1024 * 1024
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
    group_size: int | None = None
    scheme: str | None = None
    requires_custom_loader: bool = False
    hf_quant_config_present: bool = False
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
        if self.format == "nvfp4":
            return {}
        raise ValueError(f"unsupported auto-dequantization format: {self.format!r}")

    def to_provenance_record(
        self,
        *,
        target_dtype: torch.dtype,
        verification: dict[str, Any] | None = None,
        extra_meta: dict[str, Any] | None = None,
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
        if self.group_size is not None:
            rec["group_size"] = int(self.group_size)
        if self.scheme is not None:
            rec["source_scheme"] = self.scheme
        if self.hf_quant_config_present:
            rec["hf_quant_config_present"] = True
        if self.modules_to_not_convert is not None:
            rec["modules_to_not_convert"] = list(self.modules_to_not_convert)
        if verification is not None:
            rec["verified"] = dict(verification)
        for key, value in self.extra_meta.items():
            rec.setdefault(key, value)
        if isinstance(extra_meta, dict):
            for key, value in extra_meta.items():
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


def _read_hf_quant_config_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{path} must be a JSON object")
    return parsed


def load_hf_quant_config(
    source: str | Path | None,
    revision: str | None = None,
    *,
    allow_hub_fetch: bool = False,
) -> dict[str, Any] | None:
    """Read `hf_quant_config.json` from a local checkpoint directory, cached Hub snapshot, or Hub repo (#1444).

    Never contacts the network for local directories or when `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` is enabled.
    """
    if source is None:
        return None
    source_str = str(source).strip()
    if not source_str:
        return None
    source_path = Path(source_str)
    if source_path.is_dir():
        return _read_hf_quant_config_file(source_path / HF_QUANT_CONFIG_FILENAME)

    from .artifacts import _hf_offline_enabled, _looks_like_hub_repo_id
    from .provenance import checkpoint_dir

    where = checkpoint_dir(source_str, revision)
    if where is not None:
        found = _read_hf_quant_config_file(where / HF_QUANT_CONFIG_FILENAME)
        if found is not None:
            return found

    if not _looks_like_hub_repo_id(source_str):
        return None
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    modes = (True,) if (not allow_hub_fetch or _hf_offline_enabled()) else (True, False)
    for local_only in modes:
        try:
            downloaded = hf_hub_download(
                source_str,
                filename=HF_QUANT_CONFIG_FILENAME,
                revision=revision,
                local_files_only=local_only,
            )
        except Exception:  # noqa: BLE001 - absent on non-ModelOpt repos or offline cache miss
            continue
        if downloaded:
            found = _read_hf_quant_config_file(Path(downloaded))
            if found is not None:
                return found
    return None


def quantization_named_by_hf_quant_config(hf_qcfg: Any) -> str | None:
    """Return a refusal description when `hf_quant_config.json` declares quantization, else None (#965, #1444)."""
    if hf_qcfg in (None, False, "", {}, []):
        return None
    if not isinstance(hf_qcfg, dict):
        return f"{HF_QUANT_CONFIG_FILENAME} (unrecognized quantization metadata)"
    producer = hf_qcfg.get("producer")
    prod_name = str(producer.get("name", "")).strip() if isinstance(producer, dict) else ""
    method = _norm_quant_method(hf_qcfg) or prod_name.lower()
    inner = hf_qcfg.get("quantization")
    if not isinstance(inner, dict):
        inner = hf_qcfg.get("quant_config")
    algo = ""
    if isinstance(inner, dict) and inner.get("quant_algo") is not None:
        algo = str(inner.get("quant_algo")).strip()
    elif hf_qcfg.get("quant_algo") is not None:
        algo = str(hf_qcfg.get("quant_algo")).strip()
    if method and algo:
        return f"{HF_QUANT_CONFIG_FILENAME} ({method}: {algo})"
    if algo:
        return f"{HF_QUANT_CONFIG_FILENAME} ({algo})"
    if method:
        return f"{HF_QUANT_CONFIG_FILENAME} ({method})"
    return f"{HF_QUANT_CONFIG_FILENAME} (quantization metadata present)"


def _extract_excluded_modules(obj: dict[str, Any], *extra_dicts: Any) -> tuple[tuple[str, ...] | None, bool]:
    names: list[str] = []
    present = False
    for d in (obj, *extra_dicts):
        if not isinstance(d, dict):
            continue
        for key in ("exclude_modules", "ignore", "modules_to_not_convert"):
            val = d.get(key)
            if isinstance(val, (list, tuple)):
                present = True
                for item in val:
                    s = str(item)
                    if s not in names:
                        names.append(s)
    return (tuple(names) if present else None), present


def _parse_group_size_16(raw: Any) -> int | None:
    if raw is None:
        return NVFP4_GROUP_SIZE
    if isinstance(raw, bool):
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val == NVFP4_GROUP_SIZE else None


def _parse_nvfp4_modelopt_dict(
    qcfg: dict[str, Any],
    *,
    from_hf_quant_config: bool = False,
) -> dict[str, Any] | None:
    """Parse a ModelOpt NVFP4 quantization dict (from `config.json` or `hf_quant_config.json`), or return None."""
    if not isinstance(qcfg, dict):
        return None
    if qcfg.get("sparsity_config") or qcfg.get("transform_config"):
        return None

    producer = qcfg.get("producer")
    prod_name = str(producer.get("name", "")).strip().lower() if isinstance(producer, dict) else ""
    method = _norm_quant_method(qcfg)
    if method not in ("modelopt", "modelopt_fp4") and not (not method and prod_name == "modelopt"):
        return None

    inner = qcfg.get("quantization") if isinstance(qcfg.get("quantization"), dict) else None
    if inner is None and isinstance(qcfg.get("quant_config"), dict):
        inner = qcfg.get("quant_config")
    if from_hf_quant_config and inner is None and "quant_algo" not in qcfg:
        return None

    raw_algo = qcfg.get("quant_algo")
    if raw_algo is None and isinstance(inner, dict):
        raw_algo = inner.get("quant_algo")
    algo = str(raw_algo or "").strip()
    if algo.upper() != "NVFP4":
        return None

    # Validate explicit group_size at top-level, nested quantization/quant_config, and config_groups.
    if _parse_group_size_16(qcfg.get("group_size")) is None:
        return None
    if isinstance(inner, dict) and _parse_group_size_16(inner.get("group_size")) is None:
        return None
    if isinstance(inner, dict) and (inner.get("sparsity_config") or inner.get("transform_config")):
        return None
    # Reject ModelOpt AWQ/SVDQuant/mixed overrides that require extra folding/LoRA branches.
    for container in (qcfg, inner):
        if isinstance(container, dict):
            for forbidden_key in ("awq_lite", "svdquant", "lowrank", "quantized_layers"):
                if container.get(forbidden_key):
                    return None

    config_groups = qcfg.get("config_groups")
    if config_groups is not None:
        if not isinstance(config_groups, dict) or not config_groups:
            return None
        for grp in config_groups.values():
            if not isinstance(grp, dict):
                return None
            weights = grp.get("weights")
            if not isinstance(weights, dict):
                return None
            if str(weights.get("type", "")).strip().lower() != "float":
                return None
            if weights.get("num_bits") != 4:
                return None
            if _parse_group_size_16(weights.get("group_size")) is None:
                return None
            if weights.get("symmetric") is False or weights.get("actorder"):
                return None

    excluded, _ = _extract_excluded_modules(qcfg, inner)
    extra_meta: dict[str, Any] = {}
    if isinstance(producer, dict) and producer.get("name"):
        prod_rec = {"name": str(producer["name"])}
        if producer.get("version") is not None:
            prod_rec["version"] = str(producer["version"])
        extra_meta["producer"] = prod_rec
    kv_algo = (inner.get("kv_cache_quant_algo") if isinstance(inner, dict) else None) or qcfg.get(
        "kv_cache_quant_algo"
    )
    if kv_algo is not None:
        extra_meta["source_kv_cache_quant_algo"] = str(kv_algo)

    return {
        "scheme": "modelopt",
        "quant_method": method or "modelopt",
        "quant_algo": "NVFP4",
        "group_size": NVFP4_GROUP_SIZE,
        "modules_to_not_convert": excluded,
        "extra_meta": extra_meta,
    }


def _parse_nvfp4_compressed_tensors_dict(qcfg: dict[str, Any]) -> dict[str, Any] | None:
    """Parse a `compressed-tensors` `nvfp4-pack-quantized` quantization config block, or return None."""
    if not isinstance(qcfg, dict):
        return None
    if _norm_quant_method(qcfg) != "compressed-tensors":
        return None
    if qcfg.get("sparsity_config") or qcfg.get("transform_config"):
        return None
    status = qcfg.get("quantization_status")
    if status is not None and str(status).strip().lower() != "compressed":
        return None
    top_fmt = str(qcfg.get("format") or "").strip().lower()
    if top_fmt and top_fmt != "nvfp4-pack-quantized":
        return None

    config_groups = qcfg.get("config_groups")
    if not isinstance(config_groups, dict) or not config_groups:
        return None
    for grp in config_groups.values():
        if not isinstance(grp, dict):
            return None
        grp_fmt = str(grp.get("format") or top_fmt).strip().lower()
        if grp_fmt != "nvfp4-pack-quantized":
            return None
        weights = grp.get("weights")
        if not isinstance(weights, dict):
            return None
        if str(weights.get("type", "")).strip().lower() != "float":
            return None
        if weights.get("num_bits") != 4:
            return None
        if _parse_group_size_16(weights.get("group_size")) is None:
            return None
        if weights.get("symmetric") is False:
            return None
        if weights.get("actorder") not in (None, False):
            return None
        if weights.get("dynamic") not in (None, False):
            return None
        strategy = str(weights.get("strategy") or "tensor_group").strip().lower()
        if strategy not in ("tensor_group", "group"):
            return None

    excluded, _ = _extract_excluded_modules(qcfg)
    extra_meta: dict[str, Any] = {}
    if qcfg.get("version") is not None:
        extra_meta["compressed_tensors_version"] = str(qcfg["version"])
    return {
        "scheme": "compressed_tensors",
        "quant_method": "compressed-tensors",
        "quant_algo": "nvfp4-pack-quantized",
        "group_size": NVFP4_GROUP_SIZE,
        "modules_to_not_convert": excluded,
        "extra_meta": extra_meta,
    }


def detect_auto_dequant_plan(
    config: Any,
    *,
    hf_quant_config: Any = None,
    source: str | Path | None = None,
    revision: str | None = None,
    allow_hub_fetch: bool = False,
) -> AutoDequantPlan | None:
    """Return an `AutoDequantPlan` when every quantization declaration is auto-dequantizable (issues #1444, #1445).

    Supports:
    - MXFP4 (`gpt_oss` only, via transformers `Mxfp4Config(dequantize=True)`),
    - NVFP4 via NVIDIA Model Optimizer (`config.json` `quantization_config` and/or `hf_quant_config.json`),
    - NVFP4 via `compressed-tensors` (`nvfp4-pack-quantized`).

    Returns `None` for unquantized configs, unsupported quantization methods (FP8, AWQ, GPTQ, BNB, mixed schemes,
    non-NVFP4 `hf_quant_config.json`, contradictory `config.json` vs `hf_quant_config.json`, non-`gpt_oss` MXFP4,
    etc.) so issue #965's fail-closed refusal stays intact.
    """
    if hf_quant_config is None and source is not None:
        hf_quant_config = load_hf_quant_config(source, revision=revision, allow_hub_fetch=allow_hub_fetch)

    blocks = iter_quantization_blocks(config)
    hf_q_named = quantization_named_by_hf_quant_config(hf_quant_config)
    if not blocks and hf_q_named is None:
        return None

    # Case 1: MXFP4 (`gpt_oss` only, with no conflicting `hf_quant_config.json`).
    if blocks and hf_q_named is None:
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

    # Case 2: NVFP4 (ModelOpt `config.json` / `hf_quant_config.json`, or `compressed-tensors` `nvfp4-pack-quantized`).
    parsed_blocks: list[tuple[str, dict[str, Any]]] = []
    for path, qcfg in blocks:
        if not isinstance(qcfg, dict):
            return None
        parsed = _parse_nvfp4_modelopt_dict(qcfg) or _parse_nvfp4_compressed_tensors_dict(qcfg)
        if parsed is None:
            return None
        parsed_blocks.append((path, parsed))

    parsed_hf: dict[str, Any] | None = None
    if hf_q_named is not None:
        if not isinstance(hf_quant_config, dict):
            return None
        parsed_hf = _parse_nvfp4_modelopt_dict(hf_quant_config, from_hf_quant_config=True)
        if parsed_hf is None:
            return None

    all_parsed = [p for _, p in parsed_blocks] + ([parsed_hf] if parsed_hf is not None else [])
    if not all_parsed:
        return None
    schemes = {p["scheme"] for p in all_parsed}
    if len(schemes) != 1:
        return None
    scheme = next(iter(schemes))
    first = all_parsed[0]

    merged_excluded: list[str] = []
    has_excluded = False
    merged_extra: dict[str, Any] = {}
    for p in all_parsed:
        if p.get("modules_to_not_convert") is not None:
            has_excluded = True
            for item in p["modules_to_not_convert"]:
                if item not in merged_excluded:
                    merged_excluded.append(item)
        for k, v in (p.get("extra_meta") or {}).items():
            merged_extra.setdefault(k, v)

    cfg_paths = tuple(path for path, _ in parsed_blocks) + (
        (HF_QUANT_CONFIG_FILENAME,) if parsed_hf is not None else ()
    )
    return AutoDequantPlan(
        format="nvfp4",
        quant_method=first["quant_method"],
        quant_algo=first["quant_algo"],
        config_path=cfg_paths[0],
        config_paths=cfg_paths,
        modules_to_not_convert=tuple(merged_excluded) if has_excluded else None,
        method="ablator_nvfp4_pytorch_streaming",
        group_size=NVFP4_GROUP_SIZE,
        scheme=scheme,
        requires_custom_loader=True,
        hf_quant_config_present=(parsed_hf is not None),
        extra_meta=merged_extra,
    )


def _norm_dtype_str(dtype: Any) -> str:
    return str(dtype).strip().lower().removeprefix("torch.")


def _is_u8_dtype(dtype: Any) -> bool:
    return _norm_dtype_str(dtype) in ("u8", "uint8")


def _is_fp8_e4m3_dtype(dtype: Any) -> bool:
    return _norm_dtype_str(dtype) in ("f8_e4m3", "f8_e4m3fn", "float8_e4m3fn")


def _is_float_scale_dtype(dtype: Any) -> bool:
    return _norm_dtype_str(dtype) in ("f32", "float32", "bf16", "bfloat16", "f16", "float16", "f64", "float64")


def _is_integer_dtype_str(dtype: Any) -> bool:
    sp = _norm_dtype_str(dtype)
    return sp.startswith(("i", "u")) and not sp.startswith("bool")


def _nvfp4_byte_lut(device: torch.device) -> torch.Tensor:
    """Return cached `[256, 2]` float32 LUT unpacking each `uint8` byte into `(low_nibble, high_nibble)` E2M1 values."""
    cached = _NVFP4_BYTE_LUT_CACHE.get(device)
    if cached is not None:
        return cached
    e2m1 = torch.tensor(_NVFP4_E2M1_TABLE, dtype=torch.float32, device=device)
    byte_vals = torch.arange(256, dtype=torch.int64, device=device)
    lo = e2m1[byte_vals & 0x0F]
    hi = e2m1[(byte_vals >> 4) & 0x0F]
    lut = torch.stack((lo, hi), dim=-1).contiguous()
    _NVFP4_BYTE_LUT_CACHE[device] = lut
    return lut


def dequantize_nvfp4_tensor(
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    group_size: int = NVFP4_GROUP_SIZE,
    global_scale_is_reciprocal: bool = False,
    target_dtype: torch.dtype = torch.bfloat16,
    chunk_elements: int = _NVFP4_CHUNK_ELEMENTS,
) -> torch.Tensor:
    """Dequantize a single NVFP4 packed weight tensor into `target_dtype` (BF16) in pure PyTorch (issue #1444).

    Supports both NVIDIA ModelOpt (`weight_scale_2` decode multiplier: `unpacked * weight_scale * weight_scale_2`)
    and `compressed-tensors` `nvfp4-pack-quantized` (`weight_global_scale` encode scale:
    `unpacked * weight_scale / weight_global_scale`). Works on CPU and any GPU (Ampere, Ada, Hopper, Blackwell)
    using bounded row chunks to keep temporary FP32 working memory low.
    """
    if isinstance(group_size, bool) or int(group_size) != NVFP4_GROUP_SIZE:
        raise ValueError(f"NVFP4 requires group_size={NVFP4_GROUP_SIZE}, got {group_size!r} (issue #1444)")
    if packed_weight.dtype != torch.uint8:
        raise ValueError(
            f"NVFP4 packed weight must have dtype torch.uint8, got {packed_weight.dtype} (issue #1444)"
        )
    if packed_weight.ndim < 2:
        raise ValueError(
            f"NVFP4 packed weight must be at least 2D, got shape {tuple(packed_weight.shape)} (issue #1444)"
        )
    if weight_scale.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"NVFP4 weight_scale must have dtype torch.float8_e4m3fn, got {weight_scale.dtype} (issue #1444)"
        )
    if weight_scale.ndim != packed_weight.ndim:
        raise ValueError(
            f"NVFP4 weight_scale rank {weight_scale.ndim} does not match packed weight rank "
            f"{packed_weight.ndim} (issue #1444)"
        )
    if tuple(weight_scale.shape[:-1]) != tuple(packed_weight.shape[:-1]):
        raise ValueError(
            f"NVFP4 weight_scale leading shape {tuple(weight_scale.shape[:-1])} does not match packed weight "
            f"leading shape {tuple(packed_weight.shape[:-1])} (issue #1444)"
        )
    packed_cols = int(packed_weight.shape[-1])
    full_cols = packed_cols * 2
    num_blocks = int(weight_scale.shape[-1])
    if num_blocks * group_size != full_cols:
        raise ValueError(
            f"NVFP4 packed width {packed_cols} (unpacked {full_cols}) is incompatible with weight_scale width "
            f"{num_blocks} for group_size={group_size} (issue #1444)"
        )
    if not global_scale.is_floating_point():
        raise ValueError(
            f"NVFP4 global scale must be floating-point, got {global_scale.dtype} (issue #1444)"
        )

    dev = packed_weight.device
    weight_scale = weight_scale.to(device=dev)
    gs_f32 = global_scale.to(device=dev, dtype=torch.float32)
    if not bool(torch.isfinite(gs_f32).all().item()):
        raise ValueError("NVFP4 global scale contains non-finite values (NaN/Inf) (issue #1444)")
    if not bool((gs_f32 > 0).all().item()):
        raise ValueError("NVFP4 global scale must be strictly positive (> 0) (issue #1444)")
    if global_scale_is_reciprocal:
        decode_gs = 1.0 / gs_f32
    else:
        decode_gs = gs_f32

    leading_shape = tuple(int(d) for d in packed_weight.shape[:-1])
    total_rows = 1
    for d in leading_shape:
        total_rows *= d

    if decode_gs.numel() == 1:
        scalar_gs: torch.Tensor | None = decode_gs.reshape(())
        per_row_gs: torch.Tensor | None = None
    elif packed_weight.ndim >= 3 and tuple(decode_gs.shape) == tuple(packed_weight.shape[:-2]):
        scalar_gs = None
        rows_per_group = int(packed_weight.shape[-2])
        per_row_gs = decode_gs.reshape(-1, 1).expand(-1, rows_per_group).reshape(total_rows, 1)
    else:
        raise ValueError(
            f"NVFP4 global scale shape {tuple(global_scale.shape)} is incompatible with packed weight shape "
            f"{tuple(packed_weight.shape)} (issue #1444)"
        )

    packed_2d = packed_weight.reshape(total_rows, packed_cols)
    scale_2d = weight_scale.reshape(total_rows, num_blocks)
    out_2d = torch.empty((total_rows, full_cols), dtype=target_dtype, device=dev)
    if total_rows == 0 or full_cols == 0:
        return out_2d.reshape(*leading_shape, full_cols)

    lut = _nvfp4_byte_lut(dev)
    rows_per_chunk = max(1, int(chunk_elements) // max(full_cols, 1))
    for start in range(0, total_rows, rows_per_chunk):
        end = min(start + rows_per_chunk, total_rows)
        chunk_rows = end - start
        p_chunk = packed_2d[start:end]
        s_chunk = scale_2d[start:end].to(torch.float32)
        if not bool(torch.isfinite(s_chunk).all().item()):
            raise ValueError("NVFP4 weight_scale contains non-finite values (NaN/Inf) (issue #1444)")
        if bool((s_chunk < 0).any().item()):
            raise ValueError("NVFP4 weight_scale must be non-negative (>= 0) (issue #1444)")
        eff_scale = s_chunk * (scalar_gs if scalar_gs is not None else per_row_gs[start:end])  # type: ignore[index]
        # Unpack uint8 -> (chunk_rows, packed_cols, 2) -> (chunk_rows, num_blocks, 16)
        unpacked = lut[p_chunk.to(torch.int64)].reshape(chunk_rows, num_blocks, group_size)
        deq = (unpacked * eff_scale.unsqueeze(-1)).reshape(chunk_rows, full_cols)
        if not bool(torch.isfinite(deq).all().item()):
            raise ValueError("NVFP4 dequantization produced non-finite values (NaN/Inf) (issue #1444)")
        out_2d[start:end] = deq.to(target_dtype)
    return out_2d.reshape(*leading_shape, full_cols)


@dataclass(frozen=True)
class _NVFP4TensorSpec:
    prefix: str
    target_key: str
    weight_key: str
    weight_shard: str
    scale_key: str
    scale_shard: str
    global_scale_key: str
    global_scale_shard: str
    shape_key: str | None
    shape_shard: str | None
    unpacked_shape: tuple[int, ...]
    global_scale_is_reciprocal: bool


@dataclass(frozen=True)
class _NVFP4CheckpointInspection:
    triplets: tuple[_NVFP4TensorSpec, ...]
    passthrough: dict[str, str]
    dropped_aux: tuple[str, ...]
    all_shards: tuple[str, ...]
    is_pickle: bool


def _read_checkpoint_tensor_meta(where: Path) -> tuple[dict[str, tuple[str, str, tuple[int, ...]]], bool] | None:
    """Read `{name: (shard, dtype_str, shape)}` across all shards in `where` without materializing weights."""
    from safetensors import safe_open

    from .shard_export import shard_map

    try:
        mapping, _, pickle_shards = shard_map(where)
    except Exception:  # noqa: BLE001
        return None
    if not mapping and not pickle_shards:
        return None

    meta: dict[str, tuple[str, str, tuple[int, ...]]] = {}
    has_pickle = False
    for shard in sorted(set(mapping.values())):
        if shard.endswith(".bin"):
            continue
        with safe_open(where / shard, framework="pt") as sf:
            for name in sorted(sf.keys()):
                sl = sf.get_slice(name)
                meta[name] = (shard, str(sl.get_dtype()), tuple(int(d) for d in sl.get_shape()))

    pickled = sorted(set(pickle_shards) | {shard for shard in mapping.values() if shard.endswith(".bin")})
    for shard in pickled:
        has_pickle = True
        try:
            state = torch.load(where / shard, map_location="cpu", mmap=True, weights_only=True)
        except Exception:  # noqa: BLE001
            try:
                state = torch.load(where / shard, map_location="meta", weights_only=True)
            except Exception:  # noqa: BLE001 - legacy UntypedStorage (e.g. float8_e4m3fn) fails on meta
                state = torch.load(where / shard, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            return None
        for name, tensor in state.items():
            if isinstance(tensor, torch.Tensor):
                meta[str(name)] = (shard, str(tensor.dtype), tuple(int(d) for d in tensor.shape))
    return meta, has_pickle


def _inspect_nvfp4_checkpoint(
    where: Path,
    plan: AutoDequantPlan,
) -> tuple[_NVFP4CheckpointInspection | None, str | None]:
    """Validate an NVFP4 checkpoint's tensor headers and partition keys into triplets, passthrough, and aux drops."""
    from .shard_export import quantized_dtype

    meta_res = _read_checkpoint_tensor_meta(where)
    if meta_res is None:
        return None, None
    meta, has_pickle = meta_res
    group_size = int(plan.group_size or NVFP4_GROUP_SIZE)
    if group_size != NVFP4_GROUP_SIZE:
        return None, f"unsupported NVFP4 group_size={group_size} (only {NVFP4_GROUP_SIZE} is supported)"

    scheme = plan.scheme or ("compressed_tensors" if plan.quant_method == "compressed-tensors" else "modelopt")
    if scheme not in ("modelopt", "compressed_tensors"):
        return None, f"unsupported NVFP4 scheme {scheme!r}"

    for name in sorted(meta):
        if name.endswith(_NVFP4_INCOMPATIBLE_SUFFIXES):
            return None, f"the checkpoint holds {name}, a quantization tensor incompatible with nvfp4"

    quant_prefixes: set[str] = set()
    if scheme == "modelopt":
        for name, (_, dt, _) in sorted(meta.items()):
            if name.endswith((".weight_packed", ".weight_global_scale", ".input_global_scale")):
                return None, f"the checkpoint holds {name}, which does not match modelopt NVFP4 layout"
            if name.endswith(".weight_scale"):
                quant_prefixes.add(name[: -len(".weight_scale")])
            elif name.endswith(".weight_scale_2"):
                quant_prefixes.add(name[: -len(".weight_scale_2")])
            elif name.endswith(".weight") and _is_u8_dtype(dt):
                quant_prefixes.add(name[: -len(".weight")])
    else:
        for name in sorted(meta):
            if name.endswith(".weight_scale_2"):
                return None, f"the checkpoint holds {name}, which does not match compressed-tensors NVFP4 layout"
            if name.endswith(".weight_packed"):
                quant_prefixes.add(name[: -len(".weight_packed")])
            elif name.endswith(".weight_scale"):
                quant_prefixes.add(name[: -len(".weight_scale")])
            elif name.endswith(".weight_global_scale"):
                quant_prefixes.add(name[: -len(".weight_global_scale")])

    triplets: list[_NVFP4TensorSpec] = []
    consumed: set[str] = set()
    dropped_aux: set[str] = set()

    for prefix in sorted(quant_prefixes):
        w_key = f"{prefix}.weight" if scheme == "modelopt" else f"{prefix}.weight_packed"
        s_key = f"{prefix}.weight_scale"
        g_key = f"{prefix}.weight_scale_2" if scheme == "modelopt" else f"{prefix}.weight_global_scale"
        if w_key not in meta:
            return None, f"NVFP4 layer {prefix!r} is missing {w_key}"
        if s_key not in meta:
            return None, f"NVFP4 layer {prefix!r} is missing {s_key}"
        if g_key not in meta:
            return None, f"NVFP4 layer {prefix!r} is missing {g_key}"
        if scheme == "compressed_tensors" and f"{prefix}.weight" in meta:
            return None, f"NVFP4 layer {prefix!r} holds both {w_key} and {prefix}.weight"

        w_shard, w_dt, w_shape = meta[w_key]
        s_shard, s_dt, s_shape = meta[s_key]
        g_shard, g_dt, g_shape = meta[g_key]

        if not _is_u8_dtype(w_dt):
            return None, f"{w_key} is stored as {w_dt}, expected uint8 packed NVFP4"
        if len(w_shape) < 2:
            return None, f"{w_key} has unsupported NVFP4 shape {w_shape}"
        if not _is_fp8_e4m3_dtype(s_dt):
            return None, f"{s_key} is stored as {s_dt}, expected F8_E4M3 block scale"
        if len(s_shape) != len(w_shape) or s_shape[:-1] != w_shape[:-1]:
            return None, f"{s_key} shape {s_shape} does not match {w_key} shape {w_shape}"
        full_cols = w_shape[-1] * 2
        if s_shape[-1] * group_size != full_cols:
            return None, (
                f"{w_key} width {w_shape[-1]} (unpacked {full_cols}) is incompatible with "
                f"{s_key} width {s_shape[-1]} for group_size={group_size}"
            )
        if not _is_float_scale_dtype(g_dt):
            return None, f"{g_key} is stored as {g_dt}, expected floating-point global scale"
        g_numel = 1
        for d in g_shape:
            g_numel *= d
        valid_g_shape = (g_numel == 1) or (len(w_shape) >= 3 and g_shape == w_shape[:-2])
        if not valid_g_shape:
            return None, f"{g_key} has unsupported global scale shape {g_shape} for {w_key} {w_shape}"

        shape_key: str | None = None
        shape_shard: str | None = None
        if scheme == "compressed_tensors" and f"{prefix}.weight_shape" in meta:
            shape_key = f"{prefix}.weight_shape"
            shape_shard, sh_dt, _ = meta[shape_key]
            if not _is_integer_dtype_str(sh_dt):
                return None, f"{shape_key} has non-integer dtype {sh_dt}"
            consumed.add(shape_key)
            dropped_aux.add(shape_key)

        consumed.update((w_key, s_key, g_key))
        dropped_aux.update((s_key, g_key))
        triplets.append(
            _NVFP4TensorSpec(
                prefix=prefix,
                target_key=f"{prefix}.weight",
                weight_key=w_key,
                weight_shard=w_shard,
                scale_key=s_key,
                scale_shard=s_shard,
                global_scale_key=g_key,
                global_scale_shard=g_shard,
                shape_key=shape_key,
                shape_shard=shape_shard,
                unpacked_shape=(*w_shape[:-1], full_cols),
                global_scale_is_reciprocal=(scheme == "compressed_tensors"),
            )
        )

    aux_suffixes = _NVFP4_MODELOPT_AUX_SUFFIXES if scheme == "modelopt" else _NVFP4_CT_AUX_SUFFIXES
    passthrough: dict[str, str] = {}
    for name, (shard, dt, _) in sorted(meta.items()):
        if name in consumed:
            continue
        if name.endswith(aux_suffixes):
            if name.endswith(".weight_shape"):
                return None, f"orphaned {name} without matching NVFP4 weight_packed tensor"
            if not _is_float_scale_dtype(dt):
                return None, f"auxiliary NVFP4 scale tensor {name} has unexpected dtype {dt}"
            dropped_aux.add(name)
            continue
        if name.endswith(NVFP4_TENSOR_SUFFIXES):
            return None, f"the checkpoint holds unexpected NVFP4 tensor {name} ({dt})"
        if quantized_dtype(name, dt):
            return None, f"{name} is stored as {dt} (incompatible with nvfp4 auto-dequantize)"
        passthrough[name] = shard

    all_shards = tuple(sorted({shard for shard, _, _ in meta.values()}))
    return (
        _NVFP4CheckpointInspection(
            triplets=tuple(triplets),
            passthrough=passthrough,
            dropped_aux=tuple(sorted(dropped_aux)),
            all_shards=all_shards,
            is_pickle=has_pickle,
        ),
        None,
    )


def _strip_all_quantization_configs(config: Any) -> Any:
    """Return a deep copy of `config` with top-level and nested `quantization_config` removed (issue #1444)."""
    clean = copy.deepcopy(config)
    visited: set[int] = set()

    def _walk(node: Any) -> None:
        if node is None or id(node) in visited:
            return
        visited.add(id(node))
        if isinstance(node, dict):
            node.pop("quantization_config", None)
            for v in list(node.values()):
                if isinstance(v, dict) or hasattr(v, "to_dict"):
                    _walk(v)
            return
        if hasattr(node, "quantization_config"):
            try:
                delattr(node, "quantization_config")
            except AttributeError:
                try:
                    setattr(node, "quantization_config", None)
                except AttributeError:
                    pass
        sub_names = set(getattr(node, "sub_configs", None) or ()) | {"text_config", "vision_config", "llm_config"}
        for attr in sub_names:
            child = getattr(node, attr, None)
            if child is not None and (isinstance(child, dict) or hasattr(child, "to_dict")):
                _walk(child)

    _walk(clean)
    return clean


class _LazyNVFP4Tensor:
    """Lazy slice-compatible descriptor that dequantizes one NVFP4 weight tensor on demand during `from_pretrained`."""

    def __init__(
        self,
        *,
        spec: _NVFP4TensorSpec,
        weight_getter: Callable[[], torch.Tensor],
        scale_getter: Callable[[], torch.Tensor],
        global_scale_getter: Callable[[], torch.Tensor],
        shape_getter: Callable[[], torch.Tensor] | None,
        group_size: int,
        target_dtype: torch.dtype,
    ) -> None:
        self._spec = spec
        self._weight_getter = weight_getter
        self._scale_getter = scale_getter
        self._global_scale_getter = global_scale_getter
        self._shape_getter = shape_getter
        self._group_size = group_size
        self._target_dtype = target_dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._spec.unpacked_shape

    @property
    def dtype(self) -> torch.dtype:
        return self._target_dtype

    def get_shape(self) -> list[int]:
        return list(self._spec.unpacked_shape)

    def get_dtype(self) -> str:
        return str(self._target_dtype).removeprefix("torch.")

    def __getitem__(self, idx: Any) -> torch.Tensor:
        packed = self._weight_getter()
        scale = self._scale_getter()
        gscale = self._global_scale_getter()
        if self._shape_getter is not None:
            ws = self._shape_getter()
            recorded_shape = tuple(int(x) for x in ws.reshape(-1).tolist())
            if recorded_shape != self._spec.unpacked_shape:
                raise ValueError(
                    f"NVFP4 {self._spec.shape_key} records shape {recorded_shape}, expected "
                    f"{self._spec.unpacked_shape} (issue #1444)"
                )
        out = dequantize_nvfp4_tensor(
            packed,
            scale,
            gscale,
            group_size=self._group_size,
            global_scale_is_reciprocal=self._spec.global_scale_is_reciprocal,
            target_dtype=self._target_dtype,
        )
        return out if idx is Ellipsis else out[idx]


@contextmanager
def _deactivate_transformers_async_load():
    """Force sequential tensor materialization in transformers so peak RAM stays bounded to one weight at a time."""
    prev = os.environ.get("HF_DEACTIVATE_ASYNC_LOAD")
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("HF_DEACTIVATE_ASYNC_LOAD", None)
        else:
            os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = prev


_NVFP4_SNAPSHOT_ALLOW_PATTERNS: tuple[str, ...] = (
    "*.safetensors",
    "model.safetensors.index.json",
    "*.json",
    "*.jinja",
    "chat_templates/*",
    "tokenizer-compat/*",
    "*.model",
    "*.txt",
    "*.tiktoken",
    "*.py",
)
_NVFP4_SNAPSHOT_IGNORE_PATTERNS: tuple[str, ...] = (
    "original/*",
    "original/**",
    "consolidated*.safetensors",
    "*.gguf",
    "*.onnx",
    "*.ot",
    "*.h5",
    "*.msgpack",
    "flax_model*",
    "tf_model*",
    "rust_model*",
)


def _has_complete_local_shards(where: Path) -> bool:
    """True when `where` holds a readable shard map and every referenced shard file exists on disk."""
    from .shard_export import shard_map

    try:
        mapping, _, pickle_shards = shard_map(where)
    except Exception:  # noqa: BLE001
        return False
    shards = set(mapping.values()) | set(pickle_shards)
    return bool(shards) and all((where / s).is_file() for s in shards)


def _resolve_nvfp4_snapshot_dir(source: str, revision: str | None = None) -> tuple[Path, str | None]:
    """Ensure every weight shard of `source` is locally available and return `(snapshot_dir, resolved_commit)`."""
    from .artifacts import _hf_offline_enabled
    from .provenance import checkpoint_dir

    p = Path(source)
    if p.is_dir():
        return p, None

    cached = checkpoint_dir(source, revision)
    if cached is not None and _has_complete_local_shards(cached):
        commit = cached.name if cached.parent.name == "snapshots" else revision
        return cached, commit

    from huggingface_hub import snapshot_download

    offline = _hf_offline_enabled()
    resolved = Path(
        snapshot_download(
            source,
            revision=revision,
            allow_patterns=list(_NVFP4_SNAPSHOT_ALLOW_PATTERNS),
            ignore_patterns=list(_NVFP4_SNAPSHOT_IGNORE_PATTERNS),
            local_files_only=offline,
        )
    )
    if not _has_complete_local_shards(resolved):
        # Fallback for repositories that ship PyTorch `.bin` weights instead of safetensors.
        resolved = Path(
            snapshot_download(
                source,
                revision=revision,
                allow_patterns=[*_NVFP4_SNAPSHOT_ALLOW_PATTERNS, "*.bin", "pytorch_model.bin.index.json"],
                ignore_patterns=list(_NVFP4_SNAPSHOT_IGNORE_PATTERNS),
                local_files_only=offline,
            )
        )
    commit = resolved.name if resolved.parent.name == "snapshots" else revision
    return resolved, commit


def _resolve_concrete_model_class_and_config(
    auto_cls: Any,
    clean_config: Any,
    *,
    source: str,
    snapshot_dir: Path,
    revision: str | None,
    resolved_commit: str | None,
    trust_remote_code: bool,
) -> tuple[Any, Any]:
    """Mirror `transformers.models.auto.auto_factory._BaseAutoModelClass.from_pretrained` class resolution."""
    from transformers.dynamic_module_utils import (
        get_class_from_dynamic_module,
        resolve_trust_remote_code,
    )
    from transformers.models.auto import auto_factory
    from transformers.models.auto.auto_factory import _get_model_class

    from .artifacts import _hf_offline_enabled

    has_remote_code = hasattr(clean_config, "auto_map") and auto_cls.__name__ in (clean_config.auto_map or {})
    mapping = getattr(auto_cls, "_model_mapping", None)
    has_local_code = mapping is not None and type(clean_config) in mapping
    explicit_local_code = has_local_code and not _get_model_class(
        clean_config, mapping
    ).__module__.startswith("transformers.")
    upstream_repo = None
    class_ref = ""
    if has_remote_code:
        class_ref = str(clean_config.auto_map[auto_cls.__name__])
        if "--" in class_ref:
            upstream_repo = class_ref.split("--", 1)[0]
    rtc_kwargs: dict[str, Any] = {}
    try:
        if "upstream_repo" in inspect.signature(resolve_trust_remote_code).parameters:
            rtc_kwargs["upstream_repo"] = upstream_repo
    except (TypeError, ValueError):
        pass
    is_local_source = Path(source).is_dir()
    trc = resolve_trust_remote_code(
        trust_remote_code,
        str(snapshot_dir) if is_local_source else source,
        has_local_code,
        has_remote_code,
        **rtc_kwargs,
    )
    if has_remote_code and trc and not explicit_local_code:
        offline = _hf_offline_enabled()
        mod_rel = class_ref.split("--", 1)[-1].rsplit(".", 1)[0].replace(".", "/") + ".py"
        if is_local_source or (offline and upstream_repo is None and (snapshot_dir / mod_rel).is_file()):
            model_class = get_class_from_dynamic_module(class_ref, str(snapshot_dir), trust_remote_code=True)
        else:
            # Resolve custom modeling `.py` from the pinned Hub revision so snapshots with cached weights but
            # uncached Python files still fetch remote code cleanly (Codex R3 P2).
            model_class = get_class_from_dynamic_module(
                class_ref,
                source,
                revision=resolved_commit or revision,
                local_files_only=offline,
                trust_remote_code=True,
            )
        if not has_local_code:
            auto_cls.register(clean_config.__class__, model_class, exist_ok=True)
        model_class.register_for_auto_class(auto_class=auto_cls)
        add_gen_mixin = getattr(auto_factory, "add_generation_mixin_to_remote_model", None)
        if callable(add_gen_mixin):
            model_class = add_gen_mixin(model_class)
        return model_class, clean_config
    if has_local_code:
        model_class = _get_model_class(clean_config, mapping)
        sub_configs = getattr(clean_config, "sub_configs", None) or {}
        text_config_class = sub_configs.get("text_config", None)
        if text_config_class is not None and getattr(model_class, "config_class", None) == text_config_class:
            clean_config = _strip_all_quantization_configs(clean_config.get_text_config())
        return model_class, clean_config
    raise ValueError(
        f"Unrecognized configuration class {clean_config.__class__.__name__} for {auto_cls.__name__} "
        "during NVFP4 auto-dequantization (issue #1444)"
    )


def _load_torch_bin_state_dict(path: Path) -> dict[str, Any]:
    """Load a PyTorch `.bin` shard with `mmap=True`, falling back to non-mmap for legacy serialization (Codex R4 P2)."""
    try:
        loaded = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception:  # noqa: BLE001 - legacy non-zipfile PyTorch checkpoints cannot be memory-mapped
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError(f"PyTorch shard {path} did not contain a state_dict mapping")
    return loaded


def _transformers_supports_lazy_state_dict() -> bool:
    """True on transformers 5.x where `core_model_loading._materialize_copy` accepts slice-like lazy tensors."""
    try:
        from transformers import core_model_loading

        return callable(getattr(core_model_loading, "_materialize_copy", None))
    except ImportError:
        return False


def load_nvfp4_model_to_bf16(
    auto_cls: Any,
    source: str,
    config: Any,
    plan: AutoDequantPlan,
    *,
    revision: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device_map: Any = None,
    max_memory: dict[Any, Any] | None = None,
    offload_folder: str | None = None,
    trust_remote_code: bool = False,
) -> tuple[Any, dict[str, Any] | None, dict[str, Any]]:
    """Stream-load an NVFP4 checkpoint into an unquantized BF16 model via pure-PyTorch per-tensor dequantization.

    Supports single GPU, multi-GPU, CPU offload (`device_map="auto"` + `max_memory`), disk offload
    (`offload_folder`), PLE `_no_placement_params`, and CPU-only loads (`ablator export`) without requiring
    Blackwell hardware or materializing a full temporary BF16 copy on disk (issue #1444).
    """
    from safetensors import safe_open
    from transformers import GenerationConfig

    from .provenance import refuse_quantized

    snapshot_dir, resolved_commit = _resolve_nvfp4_snapshot_dir(source, revision=revision)
    inspection, err = _inspect_nvfp4_checkpoint(snapshot_dir, plan)
    if err is not None:
        refuse_quantized(source, err)
    if inspection is None:
        refuse_quantized(source, f"no readable weight shards found under {snapshot_dir} for NVFP4 dequantization")
    assert inspection is not None

    clean_config = _strip_all_quantization_configs(config)
    model_class, model_config = _resolve_concrete_model_class_and_config(
        auto_cls,
        clean_config,
        source=source,
        snapshot_dir=snapshot_dir,
        revision=revision,
        resolved_commit=resolved_commit,
        trust_remote_code=trust_remote_code,
    )

    from .artifacts import _hf_offline_enabled

    gen_cfg = None
    if (snapshot_dir / "generation_config.json").is_file():
        try:
            gen_cfg = GenerationConfig.from_pretrained(str(snapshot_dir))
        except Exception:  # noqa: BLE001 - optional side file
            gen_cfg = None
    elif not Path(source).is_dir():
        # Partially cached Hub snapshots may hold all weight shards without `generation_config.json`; resolve it
        # from the pinned Hub revision so EOS/generation defaults match a normal `from_pretrained` load.
        try:
            gen_cfg = GenerationConfig.from_pretrained(
                source,
                revision=resolved_commit or revision,
                local_files_only=_hf_offline_enabled(),
            )
        except Exception:  # noqa: BLE001 - repo without generation_config.json or offline miss
            gen_cfg = None

    use_lazy = _transformers_supports_lazy_state_dict()
    with ExitStack() as stack:
        sf_handles: dict[str, Any] = {}
        bin_cache: dict[str, dict[str, torch.Tensor]] = {}
        for shard in inspection.all_shards:
            if shard.endswith(".bin"):
                continue
            sf_handles[shard] = stack.enter_context(safe_open(snapshot_dir / shard, framework="pt", device="cpu"))

        def _make_getter(shard: str, key: str) -> Callable[[], torch.Tensor]:
            if shard in sf_handles:
                sl = sf_handles[shard].get_slice(key)
                return lambda _sl=sl: _sl[...]

            def _read_bin(_shard: str = shard, _key: str = key) -> torch.Tensor:
                sd = bin_cache.get(_shard)
                if sd is None:
                    sd = _load_torch_bin_state_dict(snapshot_dir / _shard)
                    bin_cache[_shard] = sd
                return sd[_key]

            return _read_bin

        lazy_state_dict: dict[str, Any] = {}
        group_size = int(plan.group_size or NVFP4_GROUP_SIZE)
        for spec in inspection.triplets:
            lazy_tensor = _LazyNVFP4Tensor(
                spec=spec,
                weight_getter=_make_getter(spec.weight_shard, spec.weight_key),
                scale_getter=_make_getter(spec.scale_shard, spec.scale_key),
                global_scale_getter=_make_getter(spec.global_scale_shard, spec.global_scale_key),
                shape_getter=(
                    _make_getter(spec.shape_shard, spec.shape_key)
                    if (spec.shape_key is not None and spec.shape_shard is not None)
                    else None
                ),
                group_size=group_size,
                target_dtype=dtype,
            )
            lazy_state_dict[spec.target_key] = lazy_tensor if use_lazy else lazy_tensor[...]
        for key, shard in inspection.passthrough.items():
            if shard in sf_handles:
                lazy_state_dict[key] = (
                    sf_handles[shard].get_slice(key) if use_lazy else sf_handles[shard].get_tensor(key)
                )
            else:
                getter = _make_getter(shard, key)
                if not use_lazy:
                    lazy_state_dict[key] = getter()
                else:
                    # Wrap pickled tensor lazily so `.bin` shards are loaded on demand.
                    class _LazyBinSlice:
                        def __init__(self, fn: Callable[[], torch.Tensor]) -> None:
                            self._fn = fn

                        def __getitem__(self, idx: Any) -> torch.Tensor:
                            t = self._fn()
                            return t if idx is Ellipsis else t[idx]

                    lazy_state_dict[key] = _LazyBinSlice(getter)

        dtype_kw = "dtype"
        try:
            fp_params = inspect.signature(model_class.from_pretrained).parameters
            if "dtype" not in fp_params and "torch_dtype" in fp_params:
                dtype_kw = "torch_dtype"
        except (TypeError, ValueError):
            pass
        fp_kwargs: dict[str, Any] = {
            "config": model_config,
            "state_dict": lazy_state_dict,
            dtype_kw: dtype,
            "output_loading_info": True,
        }
        if device_map is not None:
            fp_kwargs["device_map"] = device_map
        if max_memory and not isinstance(device_map, dict):
            fp_kwargs["max_memory"] = max_memory
        if offload_folder:
            fp_kwargs["offload_folder"] = offload_folder
        if gen_cfg is not None:
            fp_kwargs["generation_config"] = gen_cfg

        with _deactivate_transformers_async_load():
            raw = model_class.from_pretrained(None, **fp_kwargs)

    model, loading_info = unpack_from_pretrained_result(raw, expect_loading_info=True)
    # Restore source identity metadata that `from_pretrained(None, ...)` clears.
    try:
        model.config._name_or_path = str(source)
        if resolved_commit:
            model.config._commit_hash = resolved_commit
    except AttributeError:
        pass
    load_stats = {
        "dequantized_layers": len(inspection.triplets),
        "dropped_aux_tensors": len(inspection.dropped_aux),
        "kept_unquantized_tensors": len(inspection.passthrough),
    }
    return model, loading_info, load_stats


def load_dequantized_nvfp4_mtp_tensors(
    src_dir: Path,
    *,
    dst_keys: set[str],
    dequant_meta: dict[str, Any],
    target_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Read ignored `mtp.*` tensors from an NVFP4 source checkpoint, dequantizing quantized layers to BF16 and
    dropping NVFP4 auxiliary scale tensors so saved artifacts stay pure BF16 (Codex R3 P1, issue #1444)."""
    from safetensors import safe_open

    src_cfg = _read_config_json_path(src_dir / "config.json")
    src_hfq = _read_hf_quant_config_file(src_dir / HF_QUANT_CONFIG_FILENAME)
    plan = detect_auto_dequant_plan(src_cfg, hf_quant_config=src_hfq)
    if plan is None or plan.format != "nvfp4":
        scheme = str(dequant_meta.get("source_scheme") or (
            "compressed_tensors" if dequant_meta.get("source_quant_method") == "compressed-tensors" else "modelopt"
        ))
        plan = AutoDequantPlan(
            format="nvfp4",
            quant_method=str(dequant_meta.get("source_quant_method") or "modelopt"),
            quant_algo=dequant_meta.get("source_quant_algo"),
            group_size=int(dequant_meta.get("group_size") or NVFP4_GROUP_SIZE),
            scheme=scheme,
            requires_custom_loader=True,
        )

    inspection, err = _inspect_nvfp4_checkpoint(src_dir, plan)
    if err is not None or inspection is None:
        raise RuntimeError(
            f"failed to inspect NVFP4 ignored mtp.* tensors in {str(src_dir)!r}: {err or 'unreadable shards'} "
            "(issue #1444)"
        )

    mtp_triplets = [
        spec for spec in inspection.triplets
        if spec.target_key.startswith("mtp.") and spec.target_key not in dst_keys
    ]
    mtp_passthrough = {
        k: shard for k, shard in inspection.passthrough.items()
        if k.startswith("mtp.") and k not in dst_keys
    }
    if not mtp_triplets and not mtp_passthrough:
        return {}

    needed_shards: set[str] = set(mtp_passthrough.values())
    for spec in mtp_triplets:
        needed_shards.update((spec.weight_shard, spec.scale_shard, spec.global_scale_shard))
        if spec.shape_shard is not None:
            needed_shards.add(spec.shape_shard)

    mtp_tensors: dict[str, torch.Tensor] = {}
    group_size = int(plan.group_size or NVFP4_GROUP_SIZE)
    with ExitStack() as stack:
        sf_handles: dict[str, Any] = {}
        bin_cache: dict[str, dict[str, torch.Tensor]] = {}
        for shard in sorted(needed_shards):
            if shard.endswith(".bin"):
                bin_cache[shard] = _load_torch_bin_state_dict(src_dir / shard)
            else:
                sf_handles[shard] = stack.enter_context(safe_open(src_dir / shard, framework="pt", device="cpu"))

        def _get(shard: str, key: str) -> torch.Tensor:
            return sf_handles[shard].get_tensor(key) if shard in sf_handles else bin_cache[shard][key]

        for spec in mtp_triplets:
            if spec.shape_key is not None and spec.shape_shard is not None:
                ws = _get(spec.shape_shard, spec.shape_key)
                rec_shape = tuple(int(x) for x in ws.reshape(-1).tolist())
                if rec_shape != spec.unpacked_shape:
                    raise RuntimeError(
                        f"NVFP4 {spec.shape_key} records shape {rec_shape}, expected {spec.unpacked_shape} "
                        "(issue #1444)"
                    )
            mtp_tensors[spec.target_key] = dequantize_nvfp4_tensor(
                _get(spec.weight_shard, spec.weight_key),
                _get(spec.scale_shard, spec.scale_key),
                _get(spec.global_scale_shard, spec.global_scale_key),
                group_size=group_size,
                global_scale_is_reciprocal=spec.global_scale_is_reciprocal,
                target_dtype=target_dtype,
            ).contiguous()
        for key, shard in sorted(mtp_passthrough.items()):
            mtp_tensors[key] = _get(shard, key).contiguous()
    return mtp_tensors


def is_expected_auto_dequant_tensor(name: str, dtype: str, plan: AutoDequantPlan) -> bool:
    """Whether `(name, dtype)` is an expected quantized tensor converted by `plan`'s dequantizer."""
    spelled = dtype.lower().replace("torch.", "")
    if plan.format == "mxfp4":
        return _MXFP4_EXPERT_TENSOR_RE.search(name) is not None and spelled in ("u8", "uint8")
    if plan.format == "nvfp4":
        if name.endswith(".weight_scale"):
            return _is_fp8_e4m3_dtype(spelled)
        if plan.scheme == "compressed_tensors" and name.endswith(".weight_packed"):
            return _is_u8_dtype(spelled)
        if plan.scheme != "compressed_tensors" and name.endswith(".weight"):
            return _is_u8_dtype(spelled)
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
    """Verify a checkpoint matching `plan` holds only supported paired quantized tensors (issues #1444, #1445).

    Returns a refusal reason string if an incompatible quantized tensor (e.g. FP8 weight/scale, GPTQ/AWQ
    qweight/qzeros, unsupported `*_blocks`/`*_scales` outside `mlp.experts.{gate_up_proj,down_proj}`, unpaired
    blocks/scales or NVFP4 scale triplets, or unexpected integer projection weight) is present. Returns `None`
    when all inspected files are valid, or when a non-local Hub snapshot has incomplete shards locally (in which
    case full shard validation runs inside `load_nvfp4_model_to_bf16` or post-load after shards are fetched).
    """
    from .provenance import QUANTIZED_TENSOR_SUFFIXES, checkpoint_dir
    from .shard_export import quantized_dtype, shard_map, stored_dtypes

    where = checkpoint_dir(source, revision)
    if where is None:
        return None
    if plan.format == "nvfp4":
        if not Path(source).is_dir() and not _has_complete_local_shards(where):
            # Partially cached Hub snapshot: defer full shard inspection until `load_nvfp4_model_to_bf16`
            # downloads all missing shards via `_resolve_nvfp4_snapshot_dir` and validates the complete set.
            return None
        _, err = _inspect_nvfp4_checkpoint(where, plan)
        return err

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


def _compile_dtype_plan(
    dtype_plan: dict[str, torch.dtype],
) -> tuple[re.Pattern[str] | None, dict[str, torch.dtype]]:
    """Compile transformers `_get_dtype_plan` patterns using transformers' exact substring/glob search semantics.

    In transformers 5.x, `_get_dtype_plan` returns module-name substrings/globs such as `"gate.weight"` or
    `"e_score_correction_bias"` (from `_keep_in_fp32_modules_strict`) matched via `build_glob_alternation`
    (`re.search(pat.replace("*", ".*"), param_name)`).
    """
    if not dtype_plan:
        return None, {}
    try:
        from transformers.core_model_loading import build_glob_alternation

        alt, _, group_to_pat = build_glob_alternation(list(dtype_plan.keys()))
        return alt, {g: dtype_plan[pat] for g, pat in group_to_pat.items()}
    except Exception:  # noqa: BLE001 - fallback when core_model_loading is unavailable
        branches: list[str] = []
        group_to_dt: dict[str, torch.dtype] = {}
        for idx, (pat, dt) in enumerate(dtype_plan.items()):
            gname = f"g{idx}"
            body = pat.replace("*", r".*")
            try:
                re.compile(body)
            except re.error:
                body = re.escape(pat).replace(r"\*", r".*")
            branches.append(f"(?P<{gname}>{body})")
            group_to_dt[gname] = dt
        return re.compile("|".join(branches)), group_to_dt


def _expected_param_dtype_for_model(
    param_name: str,
    default_dtype: torch.dtype,
    compiled_plan: tuple[re.Pattern[str] | None, dict[str, torch.dtype]],
) -> torch.dtype:
    """Resolve expected parameter dtype, honoring explicit strict FP32 patterns declared by `model._get_dtype_plan`."""
    alt, group_to_dt = compiled_plan
    if alt is not None:
        m = alt.search(param_name)
        if m is not None and m.lastgroup in group_to_dt:
            return group_to_dt[m.lastgroup]
    return default_dtype


def _has_residual_quant_suffix(name: str, quant_suffixes: tuple[str, ...]) -> bool:
    return (
        name.endswith(MXFP4_TENSOR_SUFFIXES)
        or name.endswith(NVFP4_TENSOR_SUFFIXES)
        or name.endswith(quant_suffixes)
    )


def verify_loading_info_for_dequant(
    loading_info: dict[str, Any] | None,
    *,
    source: str,
    plan: AutoDequantPlan,
) -> None:
    """Ensure `from_pretrained(..., output_loading_info=True)` left no missing/mismatched weights or
    unconverted quantized keys (prevents randomly initialized missing weights passing verification; #1444, #1445)."""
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
        if _has_residual_quant_suffix(str(k), QUANTIZED_TENSOR_SUFFIXES)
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

    Enforces all four invariants required by issues #1444 and #1445:
    1. `hf_quantizer is None` and `quantization_method is None`
    2. `is_quantized` is False
    3. Every parameter (including offloaded accelerate `weights_map` / `PrefixedDataset` tensors) has
       `expected_dtype` (BF16, or an explicit non-quantized floating dtype declared by `model._get_dtype_plan`
       such as `_keep_in_fp32_modules_strict`) and no residual quantized parameter/buffer (`*_blocks`, `*_scales`,
       `NVFP4_TENSOR_SUFFIXES`, `QUANTIZED_TENSOR_SUFFIXES`, float8) remains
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

    dtype_plan: dict[str, torch.dtype] = {}
    get_plan = getattr(model, "_get_dtype_plan", None)
    if callable(get_plan):
        try:
            raw_plan = get_plan(expected_dtype)
            if isinstance(raw_plan, dict):
                dtype_plan = {
                    str(pat): dt
                    for pat, dt in raw_plan.items()
                    if isinstance(dt, torch.dtype) and dt.is_floating_point and not _is_quantized_tensor_dtype(dt)
                }
        except Exception:  # noqa: BLE001
            dtype_plan = {}

    compiled_dtype_plan = _compile_dtype_plan(dtype_plan)

    param_count = 0
    bad_params: list[str] = []
    all_param_names: set[str] = set()
    for name, param in model.named_parameters(remove_duplicate=False):
        all_param_names.add(name)
    for name, param in model.named_parameters():
        param_count += 1
        target_dt = _expected_param_dtype_for_model(name, expected_dtype, compiled_dtype_plan)
        if _has_residual_quant_suffix(name, QUANTIZED_TENSOR_SUFFIXES):
            bad_params.append(f"{name} (residual quantized tensor, dtype={param.dtype})")
        elif _is_quantized_tensor_dtype(param.dtype) or param.dtype != target_dt:
            bad_params.append(f"{name} (dtype={param.dtype}, expected {target_dt})")

    # Also verify offloaded CPU/disk tensors stored in accelerate AlignDevicesHook weights_map / PrefixedDataset.
    offloaded_checked = 0
    for full_name, off_dtype in _iter_offloaded_weights_map_dtypes(model):
        offloaded_checked += 1
        is_param = full_name in all_param_names
        target_dt = _expected_param_dtype_for_model(full_name, expected_dtype, compiled_dtype_plan)
        if _has_residual_quant_suffix(full_name, QUANTIZED_TENSOR_SUFFIXES):
            bad_params.append(f"{full_name} (offloaded residual quantized tensor, dtype={off_dtype})")
        elif is_param and (_is_quantized_tensor_dtype(off_dtype) or off_dtype != target_dt):
            bad_params.append(f"{full_name} (offloaded dtype={off_dtype}, expected {target_dt})")

    bad_buffers: list[str] = []
    for name, buf in model.named_buffers():
        if _has_residual_quant_suffix(name, QUANTIZED_TENSOR_SUFFIXES):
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
            + " (issues #1444, #1445)"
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
    before any weights load (issues #965, #1444, #1445).
    """
    from .provenance import quantization_named_by, quantized_files, refuse_quantized

    hf_qcfg = load_hf_quant_config(source, revision=revision, allow_hub_fetch=True)
    plan = detect_auto_dequant_plan(config, hf_quant_config=hf_qcfg)
    if plan is not None:
        bad_files = validate_auto_dequant_checkpoint_files(source, plan, revision=revision)
        if bad_files:
            refuse_quantized(source, bad_files)
        extra = dict(plan.build_from_pretrained_kwargs())
        if not plan.requires_custom_loader:
            extra["output_loading_info"] = True
        return plan, extra
    named_by = (
        quantization_named_by(config)
        or quantization_named_by_hf_quant_config(hf_qcfg)
        or quantized_files(source, revision)
    )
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
    extra_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Shared post-load quantization verification and residency guard for all BF16 model loaders (#965, #1444, #1445).

    Returns `(dequant_record, transfer_record)` and attaches them onto `model._ablator_dequantization` and
    `model._ablator_dequantization_transfer`.
    """
    from .provenance import quantization_named_by, quantized_files, refuse_quantized

    if plan is not None:
        if not Path(source).is_dir() and not plan.requires_custom_loader:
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
            extra_meta=extra_meta,
        )
        try:
            model._ablator_dequantization = dequant_record
            if residual_transfer is not None:
                model._ablator_dequantization_transfer = residual_transfer
        except AttributeError:
            pass
        issue_tag = "#1444" if plan.format == "nvfp4" else "#1445"
        print(
            f"auto-dequantize: {plan.format} -> {str(expected_dtype).removeprefix('torch.')} "
            f"({verification['parameter_count']} params verified, unquantized; issue {issue_tag})"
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
    """Refuse passing a raw quantized checkpoint (including MXFP4/NVFP4) directly to an external engine (vLLM / lm-eval).

    External engines load the raw checkpoint without ablator's load-time BF16 auto-dequantization path (vLLM stays
    quantized; lm-eval's HF backend varies by host `kernels`/`triton`), which would silently compare a quantized
    base against a pure-BF16 edited artifact (issues #965, #1444, #1445).

    Inspects (1) recorded `provenance["auto_dequantized"]` when `provenance` describes `model`, (2) local directory
    or cached Hub snapshot (`checkpoint_dir`) for both `config.json` and `hf_quant_config.json`, (3) individually
    cached `config.json` / `hf_quant_config.json` (`local_files_only=True`), and (4) remote `config.json` /
    `hf_quant_config.json` via `hf_hub_download` when online (never for local directories), honoring
    `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE`.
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
                f"auto-dequantized to BF16 on load; issues #1444, #1445): external engines do not enforce ablator's "
                f"load-time {src_fmt} -> BF16 dequantization and would evaluate quantized weights against the "
                "pure BF16 edited artifact. Materialize an unquantized BF16 copy of the base first (or evaluate "
                "the saved BF16 edited artifact)."
            )

    is_local_dir = Path(model_str).is_dir()
    where = checkpoint_dir(model_str, revision)
    cfg_data: dict[str, Any] | None = None
    hf_qcfg: dict[str, Any] | None = None
    if where is not None:
        cfg_data = _read_config_json_path(where / "config.json")
        hf_qcfg = _read_hf_quant_config_file(where / HF_QUANT_CONFIG_FILENAME)

    if not is_local_dir and _looks_like_hub_repo_id(model_str):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            hf_hub_download = None
        if hf_hub_download is not None:
            modes = (True,) if _hf_offline_enabled() else (True, False)
            if cfg_data is None:
                for local_only in modes:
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
            if hf_qcfg is None and quantization_named_by(cfg_data) is None:
                for local_only in modes:
                    try:
                        downloaded = hf_hub_download(
                            model_str,
                            filename=HF_QUANT_CONFIG_FILENAME,
                            revision=revision,
                            local_files_only=local_only,
                        )
                        hf_qcfg = _read_hf_quant_config_file(Path(downloaded))
                        if hf_qcfg is not None:
                            break
                    except Exception:  # noqa: BLE001 - absent on non-ModelOpt repos / offline
                        continue

    q_named = (
        (quantization_named_by(cfg_data) if cfg_data is not None else None)
        or quantization_named_by_hf_quant_config(hf_qcfg)
    )
    if q_named is None and where is not None:
        q_named = quantized_files(model_str, revision)
    if q_named is None:
        return
    plan = detect_auto_dequant_plan(cfg_data, hf_quant_config=hf_qcfg)
    if plan is not None:
        raise ValueError(
            f"{context} refuses to load raw {plan.format.upper()} checkpoint {model_str!r} ({q_named}): "
            f"external engines do not enforce ablator's load-time {plan.format.upper()} -> BF16 dequantization "
            "and would evaluate quantized weights against the pure BF16 edited artifact (issues #1444, #1445). "
            "Materialize an unquantized BF16 copy of the base first (or evaluate the saved BF16 edited artifact)."
        )
    raise ValueError(
        f"{context} refuses quantized checkpoint {model_str!r} ({q_named}): "
        "ablator evaluates unquantized BF16 weights only (issue #965)"
    )
