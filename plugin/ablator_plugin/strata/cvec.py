"""Strata inference-time control vector (`cvec`) GGUF writer, family guard, and request helpers (issue #1116).

Strata's engine loads a `controlvector` GGUF via `--control-vector-scaled <path>:<scale>` and `--cvec-mode project`
and accepts a per-request `cvec: 0 | 1` field so base (`cvec=0`) and projected (`cvec=1`) generations can be compared
on one resident server without rewriting the model GGUF.
"""
from __future__ import annotations

import hashlib
import math
import operator
import os
import re
import struct
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types (subset needed for controlvector GGUF files).
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor type for IEEE-754 float32.
GGML_TYPE_F32 = 0

# Strata's cvec projection path is wired for Flash-Next / Qwen / Coder architectures.
SUPPORTED_CVEC_ARCH_TOKENS = ("qwen", "coder", "flash_next", "flashnext")
# Multi-stream residual (mHC / Gated Residual / Hyper-Connections) architectures where unguarded cvec
# residual projection risks perturbing implicit stream constants m_i and bias-free gate/write networks
# (arXiv:2612.18878, issue #1405). Boundary-aware pattern matches `qwen3.8` / `qwen3_8_*` / `qwen4*` /
# `mhc` / `hyper_connection` / `gated_residual` while NOT matching single-stream dense `Qwen3-8B` (`qwen3_8b`).
_MULTI_STREAM_ARCH_RE = re.compile(
    r"(?:^|_)(?:mhc|hyper_connection(?:s)?|gated_residual|qwen4(?:[a-z0-9_]*)|qwen3_8(?:$|_)|qwen38(?:$|_|moe))"
)
VALID_CVEC_MODES = ("project", "add")


def is_multi_stream_cvec_arch(arch: str, *, num_streams: int | None = None) -> bool:
    """Whether `arch` or `num_streams` denotes a multi-stream residual (mHC / Gated Residual) architecture
    requiring ballast constant & gate/write nullspace protection before `cvec` projection (issue #1405).
    """
    if num_streams is not None and not isinstance(num_streams, bool) and int(num_streams) > 1:
        return True
    normalized = str(arch or "").strip().lower().replace("/", "_").replace("-", "_").replace(".", "_")
    if not normalized:
        return False
    return bool(_MULTI_STREAM_ARCH_RE.search(normalized))


def _fast_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(map(operator.mul, a, b)))


def check_cvec_ballast_safety(
    directions: Mapping[int, Sequence[float]] | None,
    *,
    arch: str,
    num_streams: int | None = None,
    ballast_diagnostics: Mapping[str, Any] | None = None,
    ballast_protected: bool = False,
    layer_index_offset: int = 0,
    max_alignment_warn: float = 1e-3,
    warn: bool = True,
    _warn_stacklevel: int = 2,
) -> dict[str, Any]:
    """Audit Strata `cvec` directions against mHC ballast stream constants and downstream gate/write row spaces
    (arXiv:2612.18878, issue #1405).

    Layer indexing convention (`layer_index_offset`, default 0):
      Strata stores `direction.<l>` (`l >= 1`) at 0-based decoder layer `l` and applies it immediately after
      layer `l`'s FFN write (leaving layer 0 unhooked), matching 0-based `extract.mhc` diagnostics directly
      (`hf_layer = l - layer_index_offset`, so `offset=0` aligns `direction.l` with layer `l`).

    Returns a dict with:
      - `verified`: `True` only when every requested direction had both stream constants and applicable
        downstream gate/write matrices audited against `ballast_diagnostics`.
      - `safe`: `True` (all audited directions clean, or single-stream/self-declared protected without
        diagnostics), `False` (violation or incomplete diagnostics coverage), or `None` (unverified because
        directions were unavailable locally).
    """
    if isinstance(layer_index_offset, bool) or not isinstance(layer_index_offset, int):
        raise ValueError(f"layer_index_offset must be an int, got {layer_index_offset!r} (issue #1405)")
    multi_stream = is_multi_stream_cvec_arch(arch, num_streams=num_streams)
    issues: list[str] = []
    by_layer: dict[int, dict[str, Any]] = {}
    verified = False

    if not directions:
        if ballast_diagnostics is not None:
            issues.append(
                "ballast_diagnostics were provided, but control-vector directions could not be read locally; "
                "ballast orthogonality is unverified (issue #1405)."
            )
        if multi_stream and not ballast_protected:
            issues.append(
                f"multi-stream architecture {arch!r} detected without verified mHC ballast protection: "
                "arXiv:2612.18878 reports severe degradation when unguarded residual projection perturbs stream "
                "constants m_i or bias-free gate/write networks (W_d, W_w). Project directions with "
                "`ablator.extract.mhc.project_mhc_protected_direction` before exporting cvec GGUF (issue #1405)."
            )
        if issues and warn:
            warnings.warn(" | ".join(issues), RuntimeWarning, stacklevel=_warn_stacklevel)
        return {
            "multi_stream_arch": multi_stream,
            "arch": str(arch),
            "ballast_protected": bool(ballast_protected),
            "layer_index_offset": int(layer_index_offset),
            "verified": False,
            "safe": (None if (ballast_diagnostics is not None or (multi_stream and not ballast_protected)) else True),
            "warnings": issues,
            "by_layer": by_layer,
        }

    if multi_stream and not ballast_protected and ballast_diagnostics is None:
        issues.append(
            f"multi-stream architecture {arch!r} detected without mHC ballast protection: arXiv:2612.18878 reports "
            "severe degradation when unguarded residual projection perturbs stream constants m_i or bias-free "
            "gate/write networks (W_d, W_w). Project directions with "
            "`ablator.extract.mhc.project_mhc_protected_direction` before exporting cvec GGUF (issue #1405)."
        )

    if ballast_diagnostics is not None:
        # Prefer post-block output constants and downstream gate/write rows matching block output cvec hooks.
        summary = ballast_diagnostics.get("manifest_summary") or {}
        if summary.get("output_constants_observed_only") is True:
            consts_by_layer = ballast_diagnostics.get("output_constants_by_layer") or {}
        else:
            consts_by_layer = (
                ballast_diagnostics.get("output_constants_by_layer")
                or ballast_diagnostics.get("constants_by_layer")
                or {}
            )
        # Fail closed: Strata cvec acts post-block (writer side) and must audit against downstream gate/write
        # matrices, never silently falling back to same-layer `gate_write_matrices_by_layer` (issue #1511).
        gw_by_layer = ballast_diagnostics.get("downstream_gate_write_by_layer") or {}
        early_layers = set(int(l) for l in (ballast_diagnostics.get("early_protected_layers") or ()))
        neg_layers = set(int(l) for l in (ballast_diagnostics.get("negligible_write_layers") or ()))
        summary_by_layer = summary.get("by_layer") or {}

        all_covered = True
        for layer in sorted(directions):
            hf_layer = int(layer) - int(layer_index_offset)
            vec = _coerce_vector(int(layer), directions[layer], normalize=True)
            dim = len(vec)
            max_const_cos = 0.0
            raw_consts = consts_by_layer.get(hf_layer, consts_by_layer.get(str(hf_layer)))
            has_consts = False
            if raw_consts is not None:
                rows_c = raw_consts.tolist() if hasattr(raw_consts, "tolist") else list(raw_consts)
                if rows_c and isinstance(rows_c[0], (int, float)):
                    rows_c = [rows_c]
                for crow in rows_c:
                    if len(crow) != dim:
                        continue
                    has_consts = True
                    cnorm = math.sqrt(_fast_dot(crow, crow))
                    if cnorm > 1e-12:
                        dot = abs(_fast_dot(vec, crow)) / cnorm
                        if dot > max_const_cos:
                            max_const_cos = dot

            max_gw_cos = 0.0
            raw_gw = gw_by_layer.get(hf_layer, gw_by_layer.get(str(hf_layer))) or ()
            has_gw = False
            for mat in raw_gw:
                tensor = getattr(mat, "weight", mat)
                mat_list = tensor.tolist() if hasattr(tensor, "tolist") else list(tensor)
                if mat_list and isinstance(mat_list[0], (int, float)):
                    mat_list = [mat_list]
                for row in mat_list:
                    rlen = len(row)
                    if rlen == dim:
                        slices = [row]
                    elif rlen > dim and rlen % dim == 0:
                        slices = [row[s * dim: (s + 1) * dim] for s in range(rlen // dim)]
                    else:
                        continue
                    has_gw = True
                    for sl in slices:
                        snorm = math.sqrt(_fast_dot(sl, sl))
                        if snorm > 1e-12:
                            dot = abs(_fast_dot(vec, sl)) / snorm
                            if dot > max_gw_cos:
                                max_gw_cos = dot

            # Distinguish the 3 downstream gate/write coverage regimes explicitly (PR #1425, issue #1511):
            #   1) Final decoder block with NO final mixer: no downstream gate/write expected (exempt).
            #   2) Final decoder block WITH a final mixer: require final-mixer coverage (`has_final_mixer_gate_write
            #      is True`) independently of intra-block MLP gates, without requiring `has_next_block_gate_write`.
            #   3) Non-final (or sparse/unmarked) layer: require non-empty downstream matrices and
            #      `has_next_block_gate_write is not False`.
            layer_summary = summary_by_layer.get(str(hf_layer))
            if layer_summary is None:
                layer_summary = summary_by_layer.get(hf_layer)
            is_final_layer = isinstance(layer_summary, Mapping) and layer_summary.get("is_final_layer") is True
            layer_has_final_mixer = is_final_layer and (
                layer_summary.get("has_final_mixer") is True
                or (
                    layer_summary.get("has_final_mixer") is None
                    and (summary.get("has_final_mixer") is True or bool(summary.get("final_mixer_path")))
                )
            )
            is_final_no_mixer = is_final_layer and not layer_has_final_mixer
            is_final_with_mixer = is_final_layer and layer_has_final_mixer
            if is_final_no_mixer:
                gw_covered = True
            elif is_final_with_mixer:
                has_fm_mats = True
                if "final_mixer_gate_write_matrices" in ballast_diagnostics:
                    raw_fm = ballast_diagnostics.get("final_mixer_gate_write_matrices")
                    if raw_fm is None:
                        has_fm_mats = False
                    elif hasattr(raw_fm, "numel"):
                        has_fm_mats = int(raw_fm.numel()) > 0
                    elif isinstance(raw_fm, (list, tuple)):
                        has_fm_mats = len(raw_fm) > 0
                    else:
                        has_fm_mats = bool(raw_fm)
                gw_covered = (
                    has_gw
                    and (layer_summary.get("has_final_mixer_gate_write") is True)
                    and has_fm_mats
                    and (
                        "has_final_mixer_gate_write" not in summary
                        or summary.get("has_final_mixer_gate_write") is True
                    )
                )
            else:
                missing_next_block_gw = (
                    isinstance(layer_summary, Mapping)
                    and layer_summary.get("has_next_block_gate_write") is False
                )
                gw_covered = has_gw and not missing_next_block_gw
            covered = has_consts and gw_covered
            layer_warn = []
            if not has_consts:
                all_covered = False
                layer_warn.append(
                    f"missing stream constant diagnostics for hf_layer={hf_layer} (unverified)"
                )
            if not gw_covered:
                all_covered = False
                if is_final_with_mixer:
                    layer_warn.append(
                        f"missing downstream gate/write diagnostics (final mixer) for hf_layer={hf_layer} (unverified)"
                    )
                else:
                    layer_warn.append(
                        f"missing downstream gate/write diagnostics for hf_layer={hf_layer} (unverified)"
                    )
            if max_const_cos > float(max_alignment_warn):
                layer_warn.append(f"constant alignment {max_const_cos:.4g} > {max_alignment_warn}")
            if max_gw_cos > float(max_alignment_warn):
                layer_warn.append(f"gate/write row alignment {max_gw_cos:.4g} > {max_alignment_warn}")
            if hf_layer in early_layers:
                layer_warn.append(f"targets early ballast-generating layer (hf_layer={hf_layer})")
            if hf_layer in neg_layers:
                layer_warn.append(f"targets negligible-write layer (hf_layer={hf_layer}, e_{{l,i}} < 1e-3)")
            if layer_warn:
                issues.append(f"direction.{layer}: " + "; ".join(layer_warn) + " (issue #1405)")
            by_layer[int(layer)] = {
                "hf_layer": hf_layer,
                "covered": covered,
                "max_constant_cosine": round(max_const_cos, 6),
                "max_gate_write_cosine": round(max_gw_cos, 6),
                "early_protected_layer": hf_layer in early_layers,
                "negligible_write_layer": hf_layer in neg_layers,
                "warnings": layer_warn,
            }
        verified = all_covered

    if issues and warn:
        warnings.warn(" | ".join(issues), RuntimeWarning, stacklevel=_warn_stacklevel)

    safe_val: bool | None
    if issues:
        safe_val = False
    elif ballast_diagnostics is not None:
        safe_val = True if verified else False
    elif multi_stream and not ballast_protected:
        safe_val = None
    else:
        safe_val = True

    return {
        "multi_stream_arch": multi_stream,
        "arch": str(arch),
        "ballast_protected": bool(ballast_protected),
        "layer_index_offset": int(layer_index_offset),
        "verified": verified,
        "safe": safe_val,
        "warnings": issues,
        "by_layer": by_layer,
    }


def is_supported_cvec_family(arch: str) -> bool:
    """Whether `arch` belongs to a model family whose Strata engine path supports `cvec`."""
    normalized = str(arch).strip().lower().replace("-", "_")
    if not normalized:
        return False
    return any(token in normalized for token in SUPPORTED_CVEC_ARCH_TOKENS)


def check_cvec_family(arch: str, *, allow_unsupported: bool = False, warn: bool = True) -> None:
    """Guard Strata `cvec` wiring to supported Flash-Next / Qwen / Coder model families (issue #1116).

    Raises ValueError for unsupported architectures unless `allow_unsupported=True`, in which case a
    RuntimeWarning is emitted (when `warn=True`) and execution proceeds.
    """
    if not isinstance(arch, str) or not arch.strip():
        raise ValueError(f"arch must be a non-empty string, got {arch!r} (issue #1116)")
    if is_supported_cvec_family(arch):
        return
    msg = (f"Strata cvec is only wired for Flash-Next / qwen / coder model families, not {arch!r}; "
           "pass allow_unsupported_cvec_family=True (or --allow-unsupported-cvec-family) to override (issue #1116)")
    if allow_unsupported:
        if warn:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return
    raise ValueError(msg)


def _align_up(offset: int, alignment: int) -> int:
    return ((offset + alignment - 1) // alignment) * alignment


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _coerce_vector(layer: int, values: Sequence[float], *, normalize: bool) -> list[float]:
    raw = values.tolist() if hasattr(values, "tolist") else list(values)
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"direction.{layer} must be a non-empty 1D sequence of finite floats (issue #1116)")
    vec: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"direction.{layer} contains non-numeric entry {item!r} (issue #1116)")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"direction.{layer} contains non-finite value {item!r} (issue #1116)")
        vec.append(val)
    if normalize:
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0 or not math.isfinite(norm):
            raise ValueError(f"direction.{layer} has zero norm and cannot be normalized to a unit vector (issue #1116)")
        vec = [x / norm for x in vec]
    return vec


def write_control_vector_gguf(
    path: Path | str,
    directions: Mapping[int, Sequence[float]],
    *,
    model_hint: str = "qwen35moe",
    normalize: bool = True,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
    ballast_diagnostics: Mapping[str, Any] | None = None,
    ballast_protected: bool = False,
    layer_index_offset: int = 0,
    num_streams: int | None = None,
    warn_ballast: bool = True,
) -> Path:
    """Write a minimal GGUF v3 `controlvector` file with 32-byte aligned F32 `direction.<l>` tensors (issue #1116).

    Metadata written:
      - `general.architecture` = `"controlvector"`
      - `controlvector.model_hint` = `model_hint`
      - `general.alignment` = `alignment` (default 32)
      - `controlvector.ballast_protected` = `True` (only when `ballast_protected=True`, issue #1405)
    """
    if not isinstance(directions, Mapping) or not directions:
        raise ValueError("directions must be a non-empty mapping of layer index to 1D float vector (issue #1116)")
    if not isinstance(model_hint, str) or not model_hint.strip():
        raise ValueError(f"model_hint must be a non-empty string, got {model_hint!r} (issue #1116)")
    if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment <= 0 or (alignment & (alignment - 1)):
        raise ValueError(f"alignment must be a positive power of two, got {alignment!r} (issue #1116)")

    normalized_dirs: list[tuple[int, list[float]]] = []
    expected_dim: int | None = None
    for layer in sorted(directions):
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 1:
            raise ValueError("layer index must be a positive int (>= 1; Strata controlvector hooks start at "
                             f"direction.1 and ignore direction.0), got {layer!r} (issue #1116)")
        vec = _coerce_vector(layer, directions[layer], normalize=normalize)
        if expected_dim is None:
            expected_dim = len(vec)
        elif len(vec) != expected_dim:
            raise ValueError(f"direction.{layer} has length {len(vec)}, expected {expected_dim} (issue #1116)")
        normalized_dirs.append((layer, vec))

    safety = check_cvec_ballast_safety(
        {layer: vec for layer, vec in normalized_dirs},
        arch=model_hint.strip(),
        num_streams=num_streams,
        ballast_diagnostics=ballast_diagnostics,
        ballast_protected=ballast_protected,
        layer_index_offset=layer_index_offset,
        warn=warn_ballast,
        _warn_stacklevel=3,
    )
    if ballast_protected and ballast_diagnostics is not None and safety["safe"] is not True:
        raise ValueError(
            "refusing to stamp controlvector.ballast_protected=True because directions failed ballast safety audit: "
            + "; ".join(safety["warnings"])
        )

    metadata = [
        ("general.architecture", GGUF_TYPE_STRING, "controlvector"),
        ("controlvector.model_hint", GGUF_TYPE_STRING, model_hint.strip()),
        ("general.alignment", GGUF_TYPE_UINT32, alignment),
    ]
    if ballast_protected:
        metadata.append(("controlvector.ballast_protected", GGUF_TYPE_BOOL, True))

    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", GGUF_VERSION, len(normalized_dirs), len(metadata))

    for key, vtype, val in metadata:
        buf += _pack_gguf_str(key)
        buf += struct.pack("<I", vtype)
        if vtype == GGUF_TYPE_STRING:
            buf += _pack_gguf_str(str(val))
        elif vtype == GGUF_TYPE_UINT32:
            buf += struct.pack("<I", int(val))
        elif vtype == GGUF_TYPE_BOOL:
            buf += struct.pack("<?", bool(val))

    # Compute aligned tensor offsets relative to the start of the tensor data section.
    offsets: list[int] = []
    rel_offset = 0
    for layer, vec in normalized_dirs:
        rel_offset = _align_up(rel_offset, alignment)
        offsets.append(rel_offset)
        buf += _pack_gguf_str(f"direction.{layer}")
        buf += struct.pack("<IQIQ", 1, len(vec), GGML_TYPE_F32, rel_offset)
        rel_offset += len(vec) * 4

    # Pad header + tensor infos to `alignment` boundary before tensor data section.
    header_pad = _align_up(len(buf), alignment) - len(buf)
    if header_pad:
        buf += b"\x00" * header_pad

    data_start = len(buf)
    for idx, (_layer, vec) in enumerate(normalized_dirs):
        target = data_start + offsets[idx]
        if len(buf) < target:
            buf += b"\x00" * (target - len(buf))
        buf += struct.pack(f"<{len(vec)}f", *vec)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".partial", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(buf)
        os.replace(tmp_name, out_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return out_path


def _read_exact(data: bytes, pos: int, count: int) -> tuple[bytes, int]:
    end = pos + count
    if end > len(data):
        raise ValueError(f"truncated GGUF file at byte {pos} (need {count} bytes)")
    return data[pos:end], end


def _read_gguf_str(data: bytes, pos: int) -> tuple[str, int]:
    raw_len, pos = _read_exact(data, pos, 8)
    (length,) = struct.unpack("<Q", raw_len)
    raw_str, pos = _read_exact(data, pos, length)
    return raw_str.decode("utf-8"), pos


_SCALAR_FORMATS = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}


def read_control_vector_gguf(path: Path | str) -> tuple[dict[str, Any], dict[int, list[float]]]:
    """Parse a `controlvector` GGUF v3 file back into `(metadata, directions_by_layer)` (issue #1116)."""
    data = Path(path).read_bytes()
    magic, pos = _read_exact(data, 0, 4)
    if magic != GGUF_MAGIC:
        raise ValueError(f"not a GGUF file: expected {GGUF_MAGIC!r}, got {magic!r}")
    hdr, pos = _read_exact(data, pos, 20)
    version, tensor_count, kv_count = struct.unpack("<IQQ", hdr)
    if version != GGUF_VERSION:
        raise ValueError(f"unsupported GGUF version {version}; expected {GGUF_VERSION}")

    metadata: dict[str, Any] = {}
    for _ in range(kv_count):
        key, pos = _read_gguf_str(data, pos)
        raw_t, pos = _read_exact(data, pos, 4)
        (vtype,) = struct.unpack("<I", raw_t)
        if vtype == GGUF_TYPE_STRING:
            val, pos = _read_gguf_str(data, pos)
        elif vtype in _SCALAR_FORMATS:
            fmt, size = _SCALAR_FORMATS[vtype]
            raw_v, pos = _read_exact(data, pos, size)
            (val,) = struct.unpack(fmt, raw_v)
        else:
            raise ValueError(f"unsupported GGUF metadata type {vtype} for key {key!r}")
        metadata[key] = val

    alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
    if alignment <= 0 or (alignment & (alignment - 1)):
        raise ValueError(f"invalid GGUF general.alignment {alignment!r}")

    tensor_infos: list[tuple[str, int, int, int]] = []
    for _ in range(tensor_count):
        name, pos = _read_gguf_str(data, pos)
        raw_nd, pos = _read_exact(data, pos, 4)
        (n_dims,) = struct.unpack("<I", raw_nd)
        if n_dims != 1:
            raise ValueError(f"expected 1D tensor for {name!r}, got {n_dims}D")
        raw_meta, pos = _read_exact(data, pos, 20)
        dim, ggml_type, rel_offset = struct.unpack("<QIQ", raw_meta)
        if ggml_type != GGML_TYPE_F32:
            raise ValueError(f"expected F32 tensor for {name!r}, got ggml_type={ggml_type}")
        if rel_offset % alignment != 0:
            raise ValueError(f"tensor {name!r} offset {rel_offset} is not {alignment}-byte aligned")
        tensor_infos.append((name, dim, ggml_type, rel_offset))

    data_start = _align_up(pos, alignment)
    if data_start > len(data):
        raise ValueError("truncated GGUF file before tensor data section")

    directions: dict[int, list[float]] = {}
    for name, dim, _ggml_type, rel_offset in tensor_infos:
        if not name.startswith("direction.") or not name[len("direction."):].isdigit():
            raise ValueError(f"unexpected controlvector tensor name {name!r}")
        layer = int(name[len("direction."):])
        if layer < 1:
            raise ValueError(f"unexpected controlvector layer {layer} in {name!r}; Strata hooks start at direction.1")
        start = data_start + rel_offset
        raw_vec, _ = _read_exact(data, start, dim * 4)
        directions[layer] = list(struct.unpack(f"<{dim}f", raw_vec))
    return metadata, directions


def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file in chunks (issue #1280)."""
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_GGUF_MAX_ARRAY_DEPTH = 16


def _skip_gguf_value(
    f,
    vtype: int,
    *,
    _file_size: int | None = None,
    _depth: int = 0,
    _discard: bool = False,
) -> Any:
    if _file_size is None and getattr(f, "seekable", lambda: False)():
        cur = f.tell()
        f.seek(0, os.SEEK_END)
        _file_size = f.tell()
        f.seek(cur)

    if vtype == GGUF_TYPE_STRING:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError("truncated GGUF string length")
        (n,) = struct.unpack("<Q", raw_len)
        if _file_size is not None and n > _file_size - f.tell():
            raise ValueError("truncated GGUF string payload")
        if _discard and _file_size is not None:
            f.seek(n, os.SEEK_CUR)
            return None
        raw = f.read(n)
        if len(raw) < n:
            raise ValueError("truncated GGUF string payload")
        return None if _discard else raw.decode("utf-8", errors="replace")

    if vtype == GGUF_TYPE_ARRAY:
        if _depth >= _GGUF_MAX_ARRAY_DEPTH:
            raise ValueError("GGUF array nesting depth exceeded")
        hdr = f.read(12)
        if len(hdr) < 12:
            raise ValueError("truncated GGUF array header")
        elem_type, count = struct.unpack("<IQ", hdr)
        if elem_type in _SCALAR_FORMATS:
            _, size = _SCALAR_FORMATS[elem_type]
            total = count * size
            if _file_size is not None:
                if total > _file_size - f.tell():
                    raise ValueError("truncated GGUF array payload")
                f.seek(total, os.SEEK_CUR)
            else:
                for _ in range(count):
                    raw = f.read(size)
                    if len(raw) < size:
                        raise ValueError("truncated GGUF array payload")
            return None
        if elem_type == GGUF_TYPE_STRING:
            if _file_size is not None and count * 8 > _file_size - f.tell():
                raise ValueError("truncated GGUF array payload")
            for _ in range(count):
                _skip_gguf_value(
                    f, GGUF_TYPE_STRING, _file_size=_file_size, _depth=_depth + 1, _discard=True
                )
            return None
        if elem_type == GGUF_TYPE_ARRAY:
            if _file_size is not None and count * 12 > _file_size - f.tell():
                raise ValueError("truncated GGUF array payload")
            for _ in range(count):
                _skip_gguf_value(
                    f, GGUF_TYPE_ARRAY, _file_size=_file_size, _depth=_depth + 1, _discard=True
                )
            return None
        raise ValueError(f"unsupported GGUF array element type {elem_type}")

    if vtype in _SCALAR_FORMATS:
        fmt, size = _SCALAR_FORMATS[vtype]
        if _file_size is not None and size > _file_size - f.tell():
            raise ValueError("truncated GGUF scalar")
        if _discard and _file_size is not None:
            f.seek(size, os.SEEK_CUR)
            return None
        raw = f.read(size)
        if len(raw) < size:
            raise ValueError("truncated GGUF scalar")
        return struct.unpack(fmt, raw)[0]

    raise ValueError(f"unsupported GGUF metadata type {vtype}")


def read_gguf_architecture(path: Path | str) -> str | None:
    """Read `general.architecture` from a GGUF v2/v3 header, or return None if not a valid GGUF header
    (issue #1280)."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        file_size = p.stat().st_size
        with open(p, "rb") as f:
            hdr = f.read(24)
            if len(hdr) < 24 or hdr[:4] != GGUF_MAGIC:
                return None
            version, _n_tensors, n_kv = struct.unpack("<IQQ", hdr[4:24])
            if version not in (2, 3):
                return None
            for _ in range(n_kv):
                key = _skip_gguf_value(f, GGUF_TYPE_STRING, _file_size=file_size)
                raw_t = f.read(4)
                if len(raw_t) < 4:
                    return None
                (vtype,) = struct.unpack("<I", raw_t)
                val = _skip_gguf_value(
                    f, vtype, _file_size=file_size, _discard=(key != "general.architecture")
                )
                if key == "general.architecture" and isinstance(val, str) and val.strip():
                    return val.strip()
    except (OSError, ValueError, struct.error):
        return None
    return None


def cvec_engine_args(
    control_vector: Path | str | None,
    *,
    scale: float = 1.0,
    mode: str | None = None,
    arch: str = "qwen35moe",
    gguf: Path | str | None = None,
    allow_unsupported_family: bool = False,
    warn_unsupported: bool = True,
    ballast_diagnostics: Mapping[str, Any] | None = None,
    ballast_protected: bool = False,
    layer_index_offset: int = 0,
    num_streams: int | None = None,
    warn_ballast: bool = True,
) -> tuple[list[str], dict[str, Any] | None]:
    """Validate and build Strata engine CLI args for control vector projection (issue #1116, #1280).

    When `gguf` carries a readable `general.architecture` header, validates that actual architecture with
    `check_cvec_family` and refuses mismatches against an explicit `--arch`. Records `sha256` of the cvec
    file when it exists on disk.
    """
    if control_vector is None:
        if mode is not None:
            raise ValueError("cvec_mode cannot be set without control_vector (issue #1116)")
        return [], None
    gguf_arch = read_gguf_architecture(gguf) if gguf is not None else None
    effective_arch = gguf_arch or arch
    if gguf_arch is not None and arch and gguf_arch.strip().lower() != str(arch).strip().lower():
        if not is_supported_cvec_family(gguf_arch):
            check_cvec_family(gguf_arch, allow_unsupported=allow_unsupported_family, warn=warn_unsupported)
        raise ValueError(
            f"GGUF general.architecture is {gguf_arch!r}, which does not match --arch {arch!r}; "
            "pass matching --arch for the GGUF model (issue #1280)"
        )
    check_cvec_family(effective_arch, allow_unsupported=allow_unsupported_family, warn=warn_unsupported)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)):
        raise ValueError(f"control_vector_scale must be a finite number, got {scale!r} (issue #1116)")
    effective_mode = "project" if mode is None else str(mode).strip().lower()
    if effective_mode not in VALID_CVEC_MODES:
        raise ValueError(f"cvec_mode must be one of {VALID_CVEC_MODES}, got {mode!r} (issue #1116)")
    cvec_path = Path(control_vector)
    scale_val = float(scale)
    spec = f"{cvec_path}:{scale_val}"
    args = ["--control-vector-scaled", spec, "--cvec-mode", effective_mode]
    info: dict[str, Any] = {
        "path": str(cvec_path),
        "scale": scale_val,
        "mode": effective_mode,
        "arch": effective_arch,
        "sha256": sha256_file(cvec_path) if cvec_path.is_file() else None,
    }
    if (
        is_multi_stream_cvec_arch(effective_arch, num_streams=num_streams)
        or ballast_diagnostics is not None
        or ballast_protected
    ):
        file_dirs: dict[int, list[float]] | None = None
        file_protected = bool(ballast_protected)
        if cvec_path.is_file():
            try:
                cv_meta, file_dirs = read_control_vector_gguf(cvec_path)
                if cv_meta.get("controlvector.ballast_protected") is True:
                    file_protected = True
            except ValueError:
                file_dirs = None
        info["ballast_safety"] = check_cvec_ballast_safety(
            file_dirs,
            arch=effective_arch,
            num_streams=num_streams,
            ballast_diagnostics=ballast_diagnostics,
            ballast_protected=file_protected,
            layer_index_offset=layer_index_offset,
            warn=warn_ballast,
            _warn_stacklevel=3,
        )
    return args, info


def request_payload(body: dict[str, Any], *, cvec: int | bool | None = None) -> dict[str, Any]:
    """Attach Strata's per-request `cvec: 0 | 1` toggle to a request payload (issue #1116).

    Sets both `cvec` (`0` or `1`, the engine protocol key) and `experimental_speed_projection` (`False` or `True`, the
    JSON field Strata's HTTP server translates into `cvec=0|1`). Returns a shallow copy without mutating `body`.
    """
    out = dict(body)
    if cvec is None:
        return out
    if isinstance(cvec, bool):
        enabled = cvec
    elif isinstance(cvec, int) and cvec in (0, 1):
        enabled = bool(cvec)
    else:
        raise ValueError(f"cvec must be 0, 1, bool, or None, got {cvec!r} (issue #1116)")
    out["cvec"] = int(enabled)
    out["experimental_speed_projection"] = enabled
    return out
