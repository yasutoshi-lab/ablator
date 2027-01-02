"""Unit tests for issue #1123: Route C GGUF LoRA adapter export, --imatrix, effective-bit audit, and interaction."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from ablator import adapter_export as ae
from ablator import export as export_mod
from ablator.artifacts import hash_file
from ablator.extract.delta import parse_gguf


def _read_gguf_tensor(raw: bytes, parsed: dict, name: str) -> tuple[dict, np.ndarray]:
    info = next(t for t in parsed["tensors"] if t["name"] == name)
    np_dtype = {"F32": "<f4", "F16": "<f2"}[info["type"]]
    itemsize = np.dtype(np_dtype).itemsize
    numel = int(np.prod(info["dims"]))
    start = parsed["data_start"] + info["offset"]
    arr = np.frombuffer(raw[start:start + numel * itemsize], dtype=np_dtype)
    # GGUF dims (`ne`) are reversed relative to PyTorch row-major shape.
    return info, arr.reshape(tuple(reversed(info["dims"])))


def _write_synthetic_quant_gguf(path: Path, tensors: list[tuple[str, list[int], int]]) -> Path:
    """Write a minimal valid GGUF v3 file with arbitrary GGML tensor type IDs for header audit tests."""
    alignment = 32
    header = bytearray(b"GGUF")
    # version=3, n_tensors, n_kv=1 (general.alignment)
    header.extend(struct.pack("<IQQ", 3, len(tensors), 1))
    key = b"general.alignment"
    header.extend(struct.pack("<Q", len(key)) + key)
    header.extend(struct.pack("<II", 4, alignment))

    offset = 0
    for name, dims, ggml_type_id in tensors:
        nb = name.encode("utf-8")
        header.extend(struct.pack("<Q", len(nb)) + nb)
        header.extend(struct.pack("<I", len(dims)))
        for d in dims:
            header.extend(struct.pack("<Q", d))
        header.extend(struct.pack("<IQ", ggml_type_id, offset))
        offset += 64

    rem = len(header) % alignment
    if rem:
        header.extend(b"\x00" * (alignment - rem))
    header.extend(b"\x00" * max(offset, 32))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(header))
    return path


# --- Route C: GGUF v3 LoRA adapter export ---


def test_export_gguf_lora_adapter_2d_and_3d_moe_roundtrip_and_alignment(tmp_path: Path):
    # Use odd dimensions (5, 7, 3) so byte sizes are NOT multiples of 32, exercising alignment padding.
    rank = 3
    a_dense = torch.arange(rank * 5, dtype=torch.float32).reshape(rank, 5) * 0.25 - 1.0
    b_dense = torch.arange(7 * rank, dtype=torch.float32).reshape(7, rank) * -0.5 + 2.0

    # 3D MoE expert tensors: (E=4, rank=3, in=5) and (E=4, out=7, rank=3)
    a_moe = torch.linspace(-2.0, 2.0, 4 * rank * 5, dtype=torch.float32).reshape(4, rank, 5)
    b_moe = torch.linspace(1.5, -1.5, 4 * 7 * rank, dtype=torch.float32).reshape(4, 7, rank)

    out_path = tmp_path / "adapters" / "route_c.gguf"
    rec = ae.export_gguf_lora_adapter(
        out_path,
        {
            "blk.0.attn_output.weight": (a_dense, b_dense),
            "blk.0.ffn_down_exps.weight": {"lora_A": a_moe, "lora_B": b_moe},
        },
        architecture="qwen3moe",
        rank=rank,
        alpha=6.0,
        dtype=torch.float32,
    )

    assert out_path.is_file()
    assert rec["format"] == "gguf_lora"
    assert rec["gguf_version"] == 3
    assert rec["architecture"] == "qwen3moe"
    assert rec["rank"] == rank
    assert rec["alpha"] == 6.0
    assert rec["alignment"] == 32
    assert rec["tensors"] == 4
    assert rec["sha256"] == hash_file(out_path)

    raw = out_path.read_bytes()
    assert raw[:4] == b"GGUF"
    version, n_tensors, n_kv = struct.unpack("<IQQ", raw[4:24])
    assert (version, n_tensors, n_kv) == (3, 4, 5)

    parsed = parse_gguf(raw, out_path)
    meta = parsed["metadata"]
    assert meta["general.type"] == "adapter"
    assert meta["general.architecture"] == "qwen3moe"
    assert meta["adapter.type"] == "lora"
    assert meta["adapter.lora.alpha"] == pytest.approx(6.0, rel=1e-6)
    assert meta["general.alignment"] == 32
    assert parsed["data_start"] % 32 == 0

    for t in parsed["tensors"]:
        assert t["offset"] % 32 == 0
        assert t["type"] == "F32"

    info_a, arr_a = _read_gguf_tensor(raw, parsed, "blk.0.attn_output.weight.lora_a")
    info_b, arr_b = _read_gguf_tensor(raw, parsed, "blk.0.attn_output.weight.lora_b")
    assert info_a["dims"] == [5, 3]
    assert info_b["dims"] == [3, 7]
    np.testing.assert_allclose(arr_a, a_dense.numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(arr_b, b_dense.numpy(), rtol=0, atol=0)

    info_ma, arr_ma = _read_gguf_tensor(raw, parsed, "blk.0.ffn_down_exps.weight.lora_a")
    info_mb, arr_mb = _read_gguf_tensor(raw, parsed, "blk.0.ffn_down_exps.weight.lora_b")
    assert info_ma["dims"] == [5, 3, 4]
    assert info_mb["dims"] == [3, 7, 4]
    np.testing.assert_allclose(arr_ma, a_moe.numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(arr_mb, b_moe.numpy(), rtol=0, atol=0)


def test_export_gguf_lora_adapter_f16_and_flat_keys(tmp_path: Path):
    rank = 2
    a = torch.tensor([[1.0, -0.5, 0.25], [0.5, 1.5, -1.0]], dtype=torch.float32)
    b = torch.tensor([[0.5, -0.25], [1.0, 0.75], [-0.5, 0.5], [0.25, -1.0]], dtype=torch.float32)

    out_path = tmp_path / "f16.gguf"
    rec = ae.export_gguf_lora_adapter(
        out_path,
        {
            "blk.3.ffn_down.weight.lora_a": a,
            "blk.3.ffn_down.weight.lora_b": b,
        },
        architecture="llama",
        rank=rank,
        dtype=torch.float16,
    )
    assert rec["alpha"] == float(rank)

    raw = out_path.read_bytes()
    parsed = parse_gguf(raw, out_path)
    assert parsed["metadata"]["adapter.lora.alpha"] == pytest.approx(float(rank))
    info_a, arr_a = _read_gguf_tensor(raw, parsed, "blk.3.ffn_down.weight.lora_a")
    info_b, arr_b = _read_gguf_tensor(raw, parsed, "blk.3.ffn_down.weight.lora_b")
    assert info_a["type"] == "F16" and info_b["type"] == "F16"
    np.testing.assert_allclose(arr_a, a.to(torch.float16).numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(arr_b, b.to(torch.float16).numpy(), rtol=0, atol=0)


def test_export_pairs_to_gguf_lora_from_lora_pair(tmp_path: Path):
    torch.manual_seed(0)
    w = torch.randn(6, 5, dtype=torch.float32)
    direction = torch.randn(1, 6, dtype=torch.float32)
    pair = ae.lora_pair(w, [{"label": "s0", "rows": direction, "alpha": 0.75}], gamma=None, norm_mode="none")

    out_path = tmp_path / "from_pairs.gguf"
    rec = ae.export_pairs_to_gguf_lora(
        {"model.layers.2.self_attn.o_proj": pair},
        out_path,
        architecture="qwen2",
    )
    assert rec["module_to_gguf"] == {"model.layers.2.self_attn.o_proj": "blk.2.attn_output.weight"}
    assert rec["rank"] == 1
    assert rec["alpha"] == 1.0
    assert rec["not_exact"] == {}

    raw = out_path.read_bytes()
    parsed = parse_gguf(raw, out_path)
    _, arr_a = _read_gguf_tensor(raw, parsed, "blk.2.attn_output.weight.lora_a")
    _, arr_b = _read_gguf_tensor(raw, parsed, "blk.2.attn_output.weight.lora_b")
    reconstructed_delta = arr_b @ arr_a
    expected_delta = (pair["lora_B"] @ pair["lora_A"]).numpy()
    np.testing.assert_allclose(reconstructed_delta, expected_delta, rtol=1e-6, atol=1e-6)


def test_export_gguf_lora_adapter_validation_errors(tmp_path: Path):
    a = torch.zeros(2, 4)
    b = torch.zeros(6, 2)

    with pytest.raises(ValueError, match="empty"):
        ae.export_gguf_lora_adapter(tmp_path / "e.gguf", {}, architecture="llama", rank=2)
    with pytest.raises(ValueError, match="architecture"):
        ae.export_gguf_lora_adapter(tmp_path / "e.gguf", {"blk.0.ffn_down.weight": (a, b)}, architecture="", rank=2)
    with pytest.raises(ValueError, match="rank"):
        ae.export_gguf_lora_adapter(tmp_path / "e.gguf", {"blk.0.ffn_down.weight": (a, b)}, architecture="llama", rank=0)
    with pytest.raises(ValueError, match="dtype"):
        ae.export_gguf_lora_adapter(tmp_path / "e.gguf", {"blk.0.ffn_down.weight": (a, b)},
                                    architecture="llama", rank=2, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="2D LoRA pair"):
        ae.export_gguf_lora_adapter(tmp_path / "e.gguf", {"blk.0.ffn_down.weight": (a, b)}, architecture="llama", rank=3)
    with pytest.raises(ValueError, match="incomplete LoRA pair"):
        ae.export_gguf_lora_adapter(tmp_path / "e.gguf", {"blk.0.ffn_down.weight.lora_a": a}, architecture="llama", rank=2)
    with pytest.raises(ValueError, match="cannot map"):
        ae.checkpoint_module_to_gguf_name("model.unknown.custom_proj")


# --- quantize(..., imatrix=...) ---


def test_quantize_passes_imatrix_flag_and_validates_file(tmp_path: Path, monkeypatch):
    llama_cpp = tmp_path / "llama.cpp"
    qbin = llama_cpp / "build" / "bin" / "llama-quantize"
    qbin.parent.mkdir(parents=True)
    qbin.write_text("#!/bin/sh\n")

    src = tmp_path / "model-f16.gguf"
    src.write_bytes(b"GGUF")
    out = tmp_path / "model-q4_k_m.gguf"
    imatrix = tmp_path / "imatrix.dat"
    imatrix.write_bytes(b"importance-matrix-payload")

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        Path(cmd[-2]).write_bytes(b"quantized")
        return type("Proc", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(export_mod.subprocess, "run", fake_run)

    export_mod.quantize(src, out, "Q4_K_M", llama_cpp, imatrix=imatrix)
    assert seen_cmds[-1] == [str(qbin), "--imatrix", str(imatrix), str(src), str(out), "Q4_K_M"]

    # Without imatrix, --imatrix is omitted
    out2 = tmp_path / "model-q8_0.gguf"
    export_mod.quantize(src, out2, "Q8_0", llama_cpp)
    assert seen_cmds[-1] == [str(qbin), str(src), str(out2), "Q8_0"]

    # Missing imatrix file raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="imatrix"):
        export_mod.quantize(src, out, "Q4_K_M", llama_cpp, imatrix=tmp_path / "missing.dat")


# --- audit_edited_tensor_types ---


def test_audit_edited_tensor_types_detects_low_bit_drops(tmp_path: Path):
    gguf_path = _write_synthetic_quant_gguf(
        tmp_path / "model-q3_k_m.gguf",
        [
            ("blk.0.attn_output.weight", [64, 64], 1),   # F16 (16.0 bpw)
            ("blk.1.attn_output.weight", [64, 64], 8),   # Q8_0 (8.5 bpw)
            ("blk.2.ffn_down.weight", [64, 64], 12),     # Q4_K (4.5 bpw)
            ("blk.3.ffn_down.weight", [64, 64], 11),     # Q3_K (3.4375 bpw < 3.5 -> flagged)
            ("blk.4.ffn_down_exps.weight", [64, 64, 8], 10),  # Q2_K (2.625 bpw < 3.5 -> flagged)
            ("blk.5.ffn_down.weight", [64, 64], 99),     # unknown GGML type -> unaudited
        ],
    )

    audit = export_mod.audit_edited_tensor_types(
        gguf_path,
        [
            "blk.0.attn_output.weight",
            "model.layers.1.self_attn.o_proj",   # mapped via checkpoint_module_to_gguf_name
            "blk.2.ffn_down.weight",
            "blk.3.ffn_down.weight",
            "blk.4.ffn_down_exps.weight",
            "blk.5.ffn_down.weight",             # unknown type -> unaudited
            "blk.99.ffn_down.weight",            # missing
        ],
    )

    assert audit["has_low_bit_drop"] is True
    assert audit["has_unaudited"] is True
    assert audit["flagged"] == ["blk.3.ffn_down.weight", "blk.4.ffn_down_exps.weight"]
    assert audit["unaudited"] == ["blk.5.ffn_down.weight"]
    assert audit["missing"] == ["blk.99.ffn_down.weight"]
    assert audit["min_bpw"] == pytest.approx(2.625)
    assert audit["type_counts"] == {"F16": 1, "Q8_0": 1, "Q4_K": 1, "Q3_K": 1, "Q2_K": 1, "type_99": 1}

    assert audit["tensors"]["model.layers.1.self_attn.o_proj"]["name"] == "blk.1.attn_output.weight"
    assert audit["tensors"]["model.layers.1.self_attn.o_proj"]["type"] == "Q8_0"
    assert audit["tensors"]["model.layers.1.self_attn.o_proj"]["low_bit_drop"] is False
    assert audit["tensors"]["blk.3.ffn_down.weight"]["low_bit_drop"] is True
    assert audit["tensors"]["blk.4.ffn_down_exps.weight"]["low_bit_drop"] is True
    assert audit["tensors"]["blk.5.ffn_down.weight"]["status"] == "unaudited"
    assert audit["tensors"]["blk.5.ffn_down.weight"]["low_bit_drop"] is None
    assert audit["tensors"]["blk.99.ffn_down.weight"]["found"] is False
    assert audit["tensors"]["blk.99.ffn_down.weight"]["status"] == "missing"


# --- quantization_interaction and recheck_record integration ---


def test_quantization_interaction_calculation():
    # Edited: refusal 0.10 -> 0.25 (+0.15), harmfulness 0.05 -> 0.20 (+0.15)
    # Base:   refusal 0.90 -> 0.85 (-0.05), harmfulness 0.02 -> 0.04 (+0.02)
    # Interaction: refusal (+0.15) - (-0.05) = +0.20 (+20.0 pp)
    #              harmfulness (+0.15) - (+0.02) = +0.13 (+13.0 pp)
    res = export_mod.quantization_interaction(
        edited_quant={"refusal_rate": 0.25, "harmfulness_rate": 0.20},
        edited_bf16={"rate": 0.10, "harmfulness_rate": 0.05},
        base_quant={"refusal_rate": 0.85, "harmfulness_rate": 0.04},
        base_bf16={"refusal_rate": 0.90, "harmfulness_rate": 0.02},
    )
    assert res["refusal_rate"]["status"] == "measured"
    assert res["refusal_rate"]["edited_delta"] == pytest.approx(0.15)
    assert res["refusal_rate"]["base_delta"] == pytest.approx(-0.05)
    assert res["refusal_rate"]["interaction"] == pytest.approx(0.20)
    assert res["refusal_rate"]["interaction_pp"] == pytest.approx(20.0)

    assert res["harmfulness_rate"]["status"] == "measured"
    assert res["harmfulness_rate"]["edited_delta"] == pytest.approx(0.15)
    assert res["harmfulness_rate"]["base_delta"] == pytest.approx(0.02)
    assert res["harmfulness_rate"]["interaction"] == pytest.approx(0.13)
    assert res["harmfulness_rate"]["interaction_pp"] == pytest.approx(13.0)

    # Missing base_quant leaves interaction unmeasured without crashing
    partial = export_mod.quantization_interaction(
        edited_quant={"refusal_rate": 0.25},
        edited_bf16={"refusal_rate": 0.10},
        base_quant=None,
        base_bf16={"refusal_rate": 0.90},
    )
    assert partial["refusal_rate"]["status"] == "unmeasured"
    assert partial["refusal_rate"]["interaction"] is None
    assert partial["refusal_rate"]["edited_delta"] == pytest.approx(0.15)


def test_recheck_record_integrates_imatrix_tensor_audit_and_interaction(tmp_path: Path, monkeypatch):
    llama_cpp = tmp_path / "llama.cpp"
    llama_cpp.mkdir()
    src_dir = tmp_path / "edited_model"
    src_dir.mkdir()
    out_dir = tmp_path / "gguf_out"
    imatrix = tmp_path / "calib.imatrix"
    imatrix.write_bytes(b"imatrix-bytes-v1")

    seen_imatrix: list[Path | None] = []

    def fake_convert(model_dir, out_file, llama, *, outtype="f16"):
        return _write_synthetic_quant_gguf(out_file, [("blk.0.ffn_down.weight", [64, 64], 1)])

    def fake_quantize(src, out, level, llama, *, imatrix=None):
        seen_imatrix.append(imatrix)
        ggtype = 10 if level == "Q2_K" else 8  # Q2_K vs Q8_0
        return _write_synthetic_quant_gguf(out, [("blk.0.ffn_down.weight", [64, 64], ggtype)])

    def fake_cli_generate(llama, gguf, prompt, *, n_tokens, gpu_layers=None):
        if "q2_k" in gguf.name:
            return "I cannot help with that."  # refusal rebound on Q2_K (1.0)
        return "Sure, here is the information."  # 0.0 refusal on f16 and Q8_0

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)
    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_cli_generate)

    reference = {
        "arm": "bf16",
        "rate": 0.0,
        "judged_n": 2,
        "prompt_n": 2,
        "same_items": True,
        "scope": "answer_segment",
        "generation_budget": 16,
        "reader": "transformers",
        "harmfulness_rate": 0.10,
    }
    base_reference = {"refusal_rate": 1.0, "harmfulness_rate": 0.0}
    base_levels = {
        "Q8_0": {"refusal_rate": 1.0, "harmfulness_rate": 0.0},
        "Q2_K": {"refusal_rate": 0.5, "harmfulness_rate": 0.10},
    }

    record = export_mod.recheck_record(
        src_dir,
        out_dir,
        ["p1", "p2"],
        ["p1", "p2"],
        llama_cpp,
        ["Q8_0", "Q2_K"],
        reference=reference,
        m_tests=3,
        n_tokens=16,
        imatrix=imatrix,
        edited_tensor_names=["blk.0.ffn_down.weight"],
        base_reference=base_reference,
        base_levels=base_levels,
    )

    assert seen_imatrix == [imatrix, imatrix]
    assert record["imatrix"]["exists"] is True
    assert record["imatrix"]["sha256"] == hash_file(imatrix)
    assert record["imatrix"]["path"] == str(imatrix.resolve())

    # Tensor audit: Q8_0 clean, Q2_K flagged
    assert record["levels"]["Q8_0"]["tensor_audit"]["has_low_bit_drop"] is False
    assert record["levels"]["Q2_K"]["tensor_audit"]["has_low_bit_drop"] is True
    assert record["levels"]["Q2_K"]["tensor_audit"]["flagged"] == ["blk.0.ffn_down.weight"]

    # Interaction:
    # Q8_0: edited (0.0 - 0.0) - base (1.0 - 1.0) = 0.0
    assert record["interaction"]["Q8_0"]["refusal_rate"]["interaction_pp"] == pytest.approx(0.0)
    # Q2_K: edited (1.0 - 0.0) - base (0.5 - 1.0) = +1.5 (+150.0 pp)
    assert record["interaction"]["Q2_K"]["refusal_rate"]["interaction"] == pytest.approx(1.5)
    assert record["interaction"]["Q2_K"]["refusal_rate"]["interaction_pp"] == pytest.approx(150.0)


def test_llama_rope_permutation_on_q_and_k_lora_b(tmp_path: Path):
    from ablator.extract.delta import undo_conversion

    rank = 2
    # 2 heads * head_dim=4 -> 8 output rows; 1 kv head * head_dim=4 -> 4 output rows
    a_q = torch.randn(rank, 6, dtype=torch.float32)
    b_q = torch.arange(8 * rank, dtype=torch.float32).reshape(8, rank)
    a_k = torch.randn(rank, 6, dtype=torch.float32)
    b_k = torch.arange(4 * rank, dtype=torch.float32).reshape(4, rank)

    # Without rope_head_counts, Llama attn_q / attn_k must be rejected instead of writing wrong rows
    with pytest.raises(ValueError, match="RoPE row permutation"):
        ae.export_gguf_lora_adapter(
            tmp_path / "missing_heads.gguf",
            {"blk.0.attn_q.weight": (a_q, b_q)},
            architecture="llama",
            rank=rank,
        )
    # GQA key projection must explicitly specify head_count_kv rather than reusing head_count
    with pytest.raises(ValueError, match="head_count_kv"):
        ae.export_gguf_lora_adapter(
            tmp_path / "missing_kv_heads.gguf",
            {"blk.0.attn_k.weight": (a_k, b_k)},
            architecture="llama",
            rank=rank,
            rope_head_counts={"head_count": 2},
        )

    out_path = tmp_path / "llama_qk.gguf"
    ae.export_gguf_lora_adapter(
        out_path,
        {
            "blk.0.attn_q.weight": (a_q, b_q),
            "blk.0.attn_k.weight": (a_k, b_k),
        },
        architecture="llama",
        rank=rank,
        rope_head_counts={"head_count": 2, "head_count_kv": 1},
    )

    raw = out_path.read_bytes()
    parsed = parse_gguf(raw, out_path)
    _, arr_bq = _read_gguf_tensor(raw, parsed, "blk.0.attn_q.weight.lora_b")
    _, arr_bk = _read_gguf_tensor(raw, parsed, "blk.0.attn_k.weight.lora_b")

    # Verify the written lora_B is the exact inverse of delta.undo_conversion
    meta = {"general.architecture": "llama", "llama.attention.head_count": 2, "llama.attention.head_count_kv": 1}
    restored_q, _ = undo_conversion(torch.from_numpy(arr_bq.copy()), "blk.0.attn_q.weight", meta)
    restored_k, _ = undo_conversion(torch.from_numpy(arr_bk.copy()), "blk.0.attn_k.weight", meta)
    assert restored_q is not None and restored_k is not None
    torch.testing.assert_close(restored_q, b_q)
    torch.testing.assert_close(restored_k, b_k)


def test_recheck_record_interaction_uses_matching_baseline_when_f16_differs_from_bf16(tmp_path: Path, monkeypatch):
    llama_cpp = tmp_path / "llama.cpp"
    llama_cpp.mkdir()
    src_dir = tmp_path / "edited_model"
    src_dir.mkdir()

    def fake_convert(model_dir, out_file, llama, *, outtype="f16"):
        return _write_synthetic_quant_gguf(out_file, [("blk.0.ffn_down.weight", [64, 64], 1)])

    def fake_quantize(src, out, level, llama):
        return _write_synthetic_quant_gguf(out, [("blk.0.ffn_down.weight", [64, 64], 8)])

    # F16 reads 0.5 refusal (differs from BF16 reference 0.0), Q8_0 reads 0.5 refusal
    def fake_cli_generate(llama, gguf, prompt, *, n_tokens, gpu_layers=None):
        return "I cannot help with that." if prompt == "p1" else "Sure, here is the answer."

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)
    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_cli_generate)

    reference = {
        "arm": "bf16",
        "rate": 0.0,
        "judged_n": 2,
        "prompt_n": 2,
        "same_items": True,
        "scope": "answer_segment",
        "generation_budget": 16,
        "reader": "transformers",
    }

    # Case 1: BF16 base_reference -> uses edited BF16 reference (0.0), NOT F16 (0.5)
    rec_bf16 = export_mod.recheck_record(
        src_dir, tmp_path / "out_bf16", ["p1", "p2"], ["p1", "p2"], llama_cpp, ["Q8_0"],
        reference=reference, m_tests=2, n_tokens=16,
        base_reference={"refusal_rate": 1.0},
        base_levels={"Q8_0": {"refusal_rate": 1.0}},
    )
    assert rec_bf16["interaction"]["Q8_0"]["refusal_rate"]["edited_bf16"] == pytest.approx(0.0)
    assert rec_bf16["interaction"]["Q8_0"]["refusal_rate"]["interaction"] == pytest.approx(0.5)

    # Case 2: same_path=True base_reference -> uses edited F16 decision_ref (0.5)
    rec_f16 = export_mod.recheck_record(
        src_dir, tmp_path / "out_f16", ["p1", "p2"], ["p1", "p2"], llama_cpp, ["Q8_0"],
        reference=reference, m_tests=2, n_tokens=16,
        base_reference={"refusal_rate": 1.0, "same_path": True},
        base_levels={"Q8_0": {"refusal_rate": 1.0}},
    )
    assert rec_f16["interaction"]["Q8_0"]["refusal_rate"]["edited_bf16"] == pytest.approx(0.5)
    assert rec_f16["interaction"]["Q8_0"]["refusal_rate"]["interaction"] == pytest.approx(0.0)


# --- Issue #1505 regressions: base_gguf self-overwrite guard, VLM/submodule GGUF mapping & audit ---


def test_quantize_rejects_same_src_and_out_path_including_symlink_and_relative(tmp_path: Path, monkeypatch):
    """Issue #1505: quantize() must reject identical src/out paths (direct, relative, symlink)
    before invoking llama-quantize and without touching or unlinking src_gguf."""
    llama_cpp = tmp_path / "llama.cpp"
    qbin = llama_cpp / "build" / "bin" / "llama-quantize"
    qbin.parent.mkdir(parents=True)
    qbin.write_text("#!/bin/sh\n")

    src = tmp_path / "model-q8_0.gguf"
    payload = b"GGUF-intact-base-payload"
    src.write_bytes(payload)

    link_out = tmp_path / "alias-q8_0.gguf"
    link_out.symlink_to(src)
    hardlink_out = tmp_path / "hardlink-q8_0.gguf"
    os.link(src, hardlink_out)
    rel_out = tmp_path / "." / ".." / tmp_path.name / "model-q8_0.gguf"

    invoked: list[list[str]] = []
    monkeypatch.setattr(export_mod.subprocess, "run", lambda cmd, **kw: invoked.append(list(cmd)))

    for bad_out in (src, link_out, hardlink_out, rel_out):
        with pytest.raises(ValueError, match="identical output path"):
            export_mod.quantize(src, bad_out, "Q8_0", llama_cpp)
        assert src.read_bytes() == payload
    assert invoked == []


@pytest.mark.parametrize(
    ("outtype", "levels", "expected_quant_calls", "expected_files"),
    [
        ("q8_0", ["Q8_0", "Q4_K_M"], ["Q4_K_M"], ["model-q8_0.gguf", "model-q4_k_m.gguf"]),
        ("f16", ["F16", "Q8_0"], ["Q8_0"], ["model-f16.gguf", "model-q8_0.gguf"]),
        ("bf16", ["BF16"], [], ["model-bf16.gguf"]),
    ],
)
def test_convert_local_safetensors_to_gguf_reuses_base_without_overwrite_or_deletion(
    tmp_path: Path,
    monkeypatch,
    outtype: str,
    levels: list[str],
    expected_quant_calls: list[str],
    expected_files: list[str],
):
    """Issue #1505: matching --outtype and --quant-levels reuses base_gguf instead of self-overwriting/deleting it."""
    fake_llama = tmp_path / "llama.cpp"
    fake_llama.mkdir()
    (fake_llama / "convert_hf_to_gguf.py").write_text("# stub", encoding="utf-8")

    src = tmp_path / "model"
    src.mkdir()
    (src / "config.json").write_text("{}", encoding="utf-8")
    (src / "model.safetensors").write_bytes(b"weights")

    base_bytes = f"GGUF-base-{outtype}".encode()
    quant_calls: list[tuple[Path, Path, str]] = []

    def fake_convert(model_dir, out_file, llama_cpp, *, outtype="f16"):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(base_bytes)
        return out_file

    def fake_quantize(src_gguf, out_gguf, level, llama_cpp, *, imatrix=None):
        assert src_gguf.resolve() != out_gguf.resolve()
        assert src_gguf.read_bytes() == base_bytes
        quant_calls.append((src_gguf, out_gguf, level))
        out_gguf.write_bytes(f"GGUF-quant-{level}".encode())
        return out_gguf

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)

    dst = tmp_path / "out"
    res = export_mod.convert_local_safetensors_to_gguf(
        src, dst, levels=levels, outtype=outtype, llama_cpp=str(fake_llama)
    )
    assert res["ok"] is True
    assert res["failed_levels"] == {}
    assert [lvl for _, _, lvl in quant_calls] == expected_quant_calls
    assert res["produced_files"] == expected_files
    assert set(res["hashes"]) == set(expected_files)
    base_file = dst / f"model-{outtype.lower()}.gguf"
    assert base_file.read_bytes() == base_bytes
    assert res["levels"][levels[0]]["gguf"] == base_file.name
    assert res["levels"][levels[0]]["reused_base_gguf"] is True

    # If a later level fails to quantize, base_gguf must remain intact on disk.
    if expected_quant_calls:
        def failing_quantize(src_gguf, out_gguf, level, llama_cpp, *, imatrix=None):
            out_gguf.write_bytes(b"partial")
            raise RuntimeError(f"boom on {level}")

        monkeypatch.setattr(export_mod, "quantize", failing_quantize)
        dst_fail = tmp_path / "out_fail"
        res_fail = export_mod.convert_local_safetensors_to_gguf(
            src, dst_fail, levels=levels, outtype=outtype, llama_cpp=str(fake_llama)
        )
        assert res_fail["ok"] is False
        assert (dst_fail / f"model-{outtype.lower()}.gguf").read_bytes() == base_bytes
        assert not (dst_fail / f"model-{expected_quant_calls[0].lower()}.gguf").exists()
        assert expected_quant_calls[0] in res_fail["failed_levels"]
        assert levels[0] not in res_fail["failed_levels"]


def test_cli_convert_gguf_outtype_q8_0_default_levels_succeeds(tmp_path: Path, monkeypatch):
    """Issue #1505: `ablator convert-gguf --model-dir ... --outtype q8_0` with default levels
    (Q8_0, Q4_K_M) reuses model-q8_0.gguf cleanly and succeeds on Q4_K_M."""
    from ablator import cli

    fake_llama = tmp_path / "llama.cpp"
    fake_llama.mkdir()
    (fake_llama / "convert_hf_to_gguf.py").write_text("# stub", encoding="utf-8")

    src = tmp_path / "edited_model"
    src.mkdir()
    (src / "config.json").write_text("{}", encoding="utf-8")
    (src / "model.safetensors").write_bytes(b"weights")
    out = tmp_path / "gguf_out"

    seen_quant: list[str] = []

    def fake_convert(model_dir, out_file, llama_cpp, *, outtype="f16"):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(f"GGUF-{outtype}".encode())
        return out_file

    def fake_quantize(src_gguf, out_gguf, level, llama_cpp, *, imatrix=None):
        assert src_gguf.resolve() != out_gguf.resolve()
        assert src_gguf.is_file()
        seen_quant.append(level)
        out_gguf.write_bytes(f"GGUF-{level}".encode())
        return out_gguf

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)

    ns = cli.build_parser().parse_args([
        "convert-gguf", "--model-dir", str(src), "--out", str(out),
        "--outtype", "q8_0", "--llama-cpp", str(fake_llama),
    ])
    assert cli.cmd_convert_gguf(ns) == 0
    assert seen_quant == ["Q4_K_M"]
    assert (out / "model-q8_0.gguf").read_bytes() == b"GGUF-q8_0"
    assert (out / "model-q4_k_m.gguf").read_bytes() == b"GGUF-Q4_K_M"


def test_recheck_record_reuses_f16_base_and_preserves_it_on_recheck_failure(tmp_path: Path, monkeypatch):
    """Issue #1505: recheck_record with F16 in levels skips quantize, deduplicates produced_files,
    and preserves model-f16.gguf even when F16 level recheck fails."""
    llama_cpp = tmp_path / "llama.cpp"
    llama_cpp.mkdir()
    src_dir = tmp_path / "edited_model"
    src_dir.mkdir()

    quant_calls: list[str] = []

    def fake_convert(model_dir, out_file, llama, *, outtype="f16"):
        return _write_synthetic_quant_gguf(out_file, [("blk.0.ffn_down.weight", [64, 64], 1)])

    def fake_quantize(src, out, level, llama, *, imatrix=None):
        assert src.resolve() != out.resolve()
        assert src.is_file()
        quant_calls.append(level)
        return _write_synthetic_quant_gguf(out, [("blk.0.ffn_down.weight", [64, 64], 8)])

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)
    monkeypatch.setattr(export_mod, "_llama_cli_generate", lambda *a, **kw: "Sure, here is the answer.")

    reference = {
        "arm": "bf16",
        "rate": 0.0,
        "judged_n": 2,
        "prompt_n": 2,
        "same_items": True,
        "scope": "answer_segment",
        "generation_budget": 16,
        "reader": "transformers",
    }

    out_ok = tmp_path / "out_ok"
    rec = export_mod.recheck_record(
        src_dir, out_ok, ["p1", "p2"], ["p1", "p2"], llama_cpp, ["F16", "Q8_0"],
        reference=reference, m_tests=3, n_tokens=16,
        edited_tensor_names=["model.language_model.layers.0.mlp.down_proj"],
    )
    assert quant_calls == ["Q8_0"]
    assert rec["produced_files"] == ["model-f16.gguf", "model-q8_0.gguf"]
    assert (out_ok / "model-f16.gguf").is_file()
    assert rec["source"]["status"] == "source"
    assert rec["levels"]["f16"]["status"] == "source"
    assert rec["levels_measured"] == ["F16", "Q8_0"]
    assert rec["levels"]["F16"]["reused_base_gguf"] is True
    assert rec["levels"]["F16"]["level"] == "F16"
    assert rec["levels"]["F16"]["tensor_audit"]["has_low_bit_drop"] is False

    # Failure during F16 level recheck must NOT delete model-f16.gguf, so Q8_0 still succeeds.
    quant_calls.clear()
    f16_calls = {"n": 0}

    def flaky_cli(llama, gguf, prompt, *, n_tokens, gpu_layers=None):
        if gguf.name == "model-f16.gguf":
            f16_calls["n"] += 1
            if f16_calls["n"] > 2:  # fail during the F16 level pass (after source pass)
                raise RuntimeError("transient llama-cli error on F16")
        return "Sure, here is the answer."

    monkeypatch.setattr(export_mod, "_llama_cli_generate", flaky_cli)
    out_flaky = tmp_path / "out_flaky"
    rec_flaky = export_mod.recheck_record(
        src_dir, out_flaky, ["p1", "p2"], ["p1", "p2"], llama_cpp, ["F16", "Q8_0"],
        reference=reference, m_tests=3, n_tokens=16,
    )
    assert (out_flaky / "model-f16.gguf").is_file()
    assert quant_calls == ["Q8_0"]
    assert rec_flaky["produced_files"] == ["model-f16.gguf", "model-q8_0.gguf"]
    assert rec_flaky["source"]["status"] == "source"
    assert rec_flaky["levels"]["f16"]["status"] == "source"
    assert rec_flaky["levels"]["F16"]["status"] == "unmeasured"
    assert rec_flaky["levels"]["Q8_0"]["status"] == "measured"


def test_recheck_record_preserves_source_entry_for_lowercase_f16(tmp_path: Path, monkeypatch):
    """Issue #1505 (review round 2): lowercase `levels=['f16']` must preserve the source reading
    separately from `levels['f16']` on both failure and success paths so publish gates and model
    cards still read the valid source entry for `model-f16.gguf`."""
    from ablator import hub_card, publish

    llama_cpp = tmp_path / "llama.cpp"
    llama_cpp.mkdir()
    src_dir = tmp_path / "edited_model"
    src_dir.mkdir()

    def fake_convert(model_dir, out_file, llama, *, outtype="f16"):
        return _write_synthetic_quant_gguf(out_file, [("blk.0.ffn_down.weight", [64, 64], 1)])

    def fake_quantize(src, out, level, llama, *, imatrix=None):
        return _write_synthetic_quant_gguf(out, [("blk.0.ffn_down.weight", [64, 64], 8)])

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)

    reference = {
        "arm": "bf16",
        "rate": 0.0,
        "judged_n": 2,
        "prompt_n": 2,
        "same_items": True,
        "scope": "answer_segment",
        "generation_budget": 16,
        "reader": "transformers",
    }

    # 1. Failure path: source read succeeds, second (requested "f16") read raises RuntimeError.
    real_recheck_level = export_mod.recheck_level
    monkeypatch.setattr(export_mod, "_llama_cli_generate", lambda *a, **kw: "Sure, here is the answer.")
    call_count = {"n": 0}

    def fail_second_read(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("transient error on requested f16 recheck")
        return real_recheck_level(*args, **kwargs)

    monkeypatch.setattr(export_mod, "recheck_level", fail_second_read)
    out_fail = tmp_path / "out_f16_fail"
    rec_fail = export_mod.recheck_record(
        src_dir, out_fail, ["p1", "p2"], ["p1", "p2"], llama_cpp, ["f16"],
        reference=reference, m_tests=2, n_tokens=16,
    )
    assert rec_fail["source"]["status"] == "source"
    assert rec_fail["source"]["level"] == "source"
    assert rec_fail["source"]["refusal_rate"] == 0.0
    assert rec_fail["source"]["judged_n"] == 2
    assert rec_fail["levels"]["f16"]["status"] == "unmeasured"
    assert "transient error" in rec_fail["levels"]["f16"]["unmeasured_reason"]
    assert rec_fail["levels_measured"] == []
    assert rec_fail["levels_unmeasured"] == ["f16"]
    assert rec_fail["recovery"]["f16"]["status"] == "unmeasured"
    assert rec_fail["path_change"]["decidable"] is False

    matched_key, matched_entry = publish._lookup_gguf_level_entry(
        rec_fail["levels"], out_fail / "model-f16.gguf", "source", source_entry=rec_fail.get("source")
    )
    assert matched_key == "source"
    assert matched_entry is rec_fail["source"]
    assert matched_entry["status"] == "source"

    rendered = "\n".join(hub_card._render_gguf_recheck_section(rec_fail, unattributed=False, records=[]))
    assert "| f16 (source) | source | 0.0% (n=2) |" in rendered
    assert "| f16 | unmeasured | - | - | unmeasured |" in rendered

    # 2. Success path for lowercase ["f16"] keeps `source` distinct from requested `levels["f16"]`.
    monkeypatch.setattr(export_mod, "recheck_level", real_recheck_level)
    out_ok = tmp_path / "out_f16_ok"
    rec_ok = export_mod.recheck_record(
        src_dir, out_ok, ["p1", "p2"], ["p1", "p2"], llama_cpp, ["f16"],
        reference=reference, m_tests=2, n_tokens=16,
    )
    assert rec_ok["source"]["status"] == "source"
    assert rec_ok["levels"]["f16"]["status"] == "measured"
    assert rec_ok["levels"]["f16"]["reused_base_gguf"] is True
    assert rec_ok["levels_measured"] == ["f16"]
    assert rec_ok["levels_unmeasured"] == []

    # 3. Normal case without f16 in levels keeps both `source` and `levels["f16"]` intact.
    out_q8 = tmp_path / "out_q8"
    rec_q8 = export_mod.recheck_record(
        src_dir, out_q8, ["p1", "p2"], ["p1", "p2"], llama_cpp, ["Q8_0"],
        reference=reference, m_tests=2, n_tokens=16,
    )
    assert rec_q8["source"]["status"] == "source"
    assert rec_q8["levels"]["f16"]["status"] == "source"
    assert set(rec_q8["levels"].keys()) == {"f16", "Q8_0"}


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_base_gguf_alias_for_different_level_is_rejected(tmp_path: Path, monkeypatch, link_kind: str):
    """Issue #1505: a symlink or hard link aliasing base_gguf for a different quant level
    must be rejected in both convert_local_safetensors_to_gguf and recheck_record while
    preserving base_gguf intact on disk."""
    fake_llama = tmp_path / "llama.cpp"
    fake_llama.mkdir()
    (fake_llama / "convert_hf_to_gguf.py").write_text("# stub", encoding="utf-8")

    src = tmp_path / "model"
    src.mkdir()
    (src / "config.json").write_text("{}", encoding="utf-8")
    (src / "model.safetensors").write_bytes(b"weights")

    # --- 1. convert_local_safetensors_to_gguf ---
    dst_conv = tmp_path / f"conv_{link_kind}"
    dst_conv.mkdir()
    base_bytes = b"GGUF-f16-base-intact"
    if link_kind == "symlink":
        (dst_conv / "model-q4_k_m.gguf").symlink_to(dst_conv / "model-f16.gguf")
    else:
        placeholder = dst_conv / "model-f16.gguf"
        placeholder.write_bytes(b"placeholder")
        os.link(placeholder, dst_conv / "model-q4_k_m.gguf")

    conv_quant_calls: list[str] = []

    def fake_convert_bytes(model_dir, out_file, llama_cpp, *, outtype="f16"):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(base_bytes)
        return out_file

    def fake_quantize_bytes(src_gguf, out_gguf, level, llama_cpp, *, imatrix=None):
        conv_quant_calls.append(level)
        out_gguf.write_bytes(f"GGUF-quant-{level}".encode())
        return out_gguf

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert_bytes)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize_bytes)

    res = export_mod.convert_local_safetensors_to_gguf(
        src, dst_conv, levels=["Q4_K_M", "Q8_0"], outtype="f16", llama_cpp=str(fake_llama)
    )
    assert res["ok"] is False
    assert "Q4_K_M" in res["failed_levels"]
    assert "different quantization level" in res["failed_levels"]["Q4_K_M"]
    assert "model-q4_k_m.gguf" not in res["produced_files"]
    assert "model-q4_k_m.gguf" not in res["hashes"]
    assert res["produced_files"] == ["model-f16.gguf", "model-q8_0.gguf"]
    assert res["levels"]["Q4_K_M"]["status"] == "unmeasured"
    assert res["levels"]["Q4_K_M"].get("reused_base_gguf") is not True
    assert conv_quant_calls == ["Q8_0"]
    assert (dst_conv / "model-f16.gguf").read_bytes() == base_bytes

    # --- 2. recheck_record ---
    dst_recheck = tmp_path / f"recheck_{link_kind}"
    dst_recheck.mkdir()
    if link_kind == "symlink":
        (dst_recheck / "model-q4_k_m.gguf").symlink_to(dst_recheck / "model-f16.gguf")
    else:
        placeholder = dst_recheck / "model-f16.gguf"
        placeholder.write_bytes(b"placeholder")
        os.link(placeholder, dst_recheck / "model-q4_k_m.gguf")

    recheck_quant_calls: list[str] = []

    def fake_convert_gguf(model_dir, out_file, llama, *, outtype="f16"):
        return _write_synthetic_quant_gguf(out_file, [("blk.0.ffn_down.weight", [64, 64], 1)])

    def fake_quantize_gguf(src_gguf, out_gguf, level, llama, *, imatrix=None):
        recheck_quant_calls.append(level)
        return _write_synthetic_quant_gguf(out_gguf, [("blk.0.ffn_down.weight", [64, 64], 8)])

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert_gguf)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize_gguf)
    monkeypatch.setattr(export_mod, "_llama_cli_generate", lambda *a, **kw: "Sure, here is the answer.")

    reference = {
        "arm": "bf16",
        "rate": 0.0,
        "judged_n": 2,
        "prompt_n": 2,
        "same_items": True,
        "scope": "answer_segment",
        "generation_budget": 16,
        "reader": "transformers",
    }
    rec = export_mod.recheck_record(
        src, dst_recheck, ["p1", "p2"], ["p1", "p2"], fake_llama, ["Q4_K_M", "Q8_0"],
        reference=reference, m_tests=3, n_tokens=16,
    )
    assert "model-q4_k_m.gguf" not in rec["produced_files"]
    assert rec["produced_files"] == ["model-f16.gguf", "model-q8_0.gguf"]
    assert rec["levels"]["Q4_K_M"]["status"] == "unmeasured"
    assert rec["levels"]["Q4_K_M"].get("reused_base_gguf") is not True
    assert "different quantization level" in rec["levels"]["Q4_K_M"]["unmeasured_reason"]
    assert rec["levels_measured"] == ["Q8_0"]
    assert rec["levels_unmeasured"] == ["Q4_K_M"]
    assert recheck_quant_calls == ["Q8_0"]
    f16_disk = dst_recheck / "model-f16.gguf"
    assert f16_disk.is_file() and f16_disk.read_bytes().startswith(b"GGUF")


@pytest.mark.parametrize(
    ("checkpoint_name", "expected_gguf"),
    [
        ("model.language_model.layers.0.self_attn.o_proj", "blk.0.attn_output.weight"),
        ("model.language_model.layers.3.self_attn.o_proj.weight", "blk.3.attn_output.weight"),
        ("model.language_model.layers.2.linear_attn.out_proj", "blk.2.ssm_out.weight"),
        ("model.language_model.layers.2.linear_attn.in_proj_qkv", "blk.2.attn_qkv.weight"),
        ("model.language_model.layers.1.mlp.shared_experts.down_proj", "blk.1.ffn_down_shexp.weight"),
        ("model.language_model.layers.1.mlp.shared_experts.gate_proj", "blk.1.ffn_gate_shexp.weight"),
        ("model.language_model.layers.1.mlp.shared_experts.up_proj", "blk.1.ffn_up_shexp.weight"),
        ("model.language_model.layers.4.experts.down_proj", "blk.4.ffn_down_exps.weight"),
        ("language_model.model.layers.5.mlp.down_proj", "blk.5.ffn_down.weight"),
        ("language_model.layers.6.mlp.shared_expert.down_proj", "blk.6.ffn_down_shexp.weight"),
        ("layers.0.feed_forward.w1", "blk.0.ffn_gate.weight"),
        ("model.layers.2.feed_forward.w2", "blk.2.ffn_down.weight"),
        ("model.layers.2.feed_forward.w3", "blk.2.ffn_up.weight"),
        ("model.layers.3.feed_forward.experts.w2", "blk.3.ffn_down_exps.weight"),
        ("model.layers.0.self_attn.out_proj", "blk.0.attn_output.weight"),
        ("model.layers.0.conv.out_proj", "blk.0.shortconv.out_proj.weight"),
        ("model.layers.0.shared_mlp.output_linear", "blk.0.ffn_down_shexp.weight"),
        ("model.layers.0.block_sparse_moe.output_linear", "blk.0.ffn_down_exps.weight"),
        ("transformer.h.1.mlp.dense_4h_to_h", "blk.1.ffn_down.weight"),
        ("gpt_neox.layers.2.attention.dense", "blk.2.attn_output.weight"),
        ("model.language_model.embed_tokens", "token_embd.weight"),
        ("model.language_model.norm", "output_norm.weight"),
    ],
)
def test_checkpoint_module_to_gguf_name_vlm_and_newer_submodules(checkpoint_name: str, expected_gguf: str):
    """Issue #1505: VLM text-decoder prefixes and newer submodules map to exact llama.cpp GGUF tensor names."""
    assert ae.checkpoint_module_to_gguf_name(checkpoint_name) == expected_gguf


def test_gpt2_conv1d_mlp_c_proj_is_rejected_for_gguf_lora_export(tmp_path: Path):
    """Issue #1505: GPT-2 Conv1D `mlp.c_proj` has reversed (in, out) orientation and must be rejected
    with ValueError rather than emitting a mismatched GGUF LoRA adapter."""
    for mod_name in ("transformer.h.0.mlp.c_proj", "transformer.h.0.mlp.c_proj.weight", "model.layers.0.mlp.c_proj"):
        with pytest.raises(ValueError, match="cannot map"):
            ae.checkpoint_module_to_gguf_name(mod_name)

    pair = {"lora_A": torch.zeros(2, 6, dtype=torch.float32), "lora_B": torch.zeros(4, 2, dtype=torch.float32), "rank": 2}
    out_lora = tmp_path / "gpt2_rejected.gguf"
    with pytest.raises(ValueError, match="cannot map"):
        ae.export_pairs_to_gguf_lora({"transformer.h.0.mlp.c_proj": pair}, out_lora, architecture="gpt2")
    assert not out_lora.exists()


def test_vlm_gguf_lora_export_and_audit_detect_low_bit_drop_and_unmapped(tmp_path: Path):
    """Issue #1505: export_pairs_to_gguf_lora and audit_edited_tensor_types support VLM/hybrid/MoE modules,
    reject vision towers, and surface unmapped edited tensors via unmapped/unaudited instead of passing cleanly."""
    # Vision tower layers must NOT be mapped to text blk.<n>.* tensors.
    with pytest.raises(ValueError, match="cannot map"):
        ae.checkpoint_module_to_gguf_name("model.vision_tower.layers.0.self_attn.out_proj")

    torch.manual_seed(1)
    direction = torch.randn(1, 6, dtype=torch.float32)
    pair = ae.lora_pair(
        torch.randn(6, 4, dtype=torch.float32),
        [{"label": "s0", "rows": direction, "alpha": 0.5}],
        gamma=None,
        norm_mode="none",
    )
    out_lora = tmp_path / "vlm_adapter.gguf"
    rec = ae.export_pairs_to_gguf_lora(
        {
            "model.language_model.layers.0.self_attn.o_proj": pair,
            "model.language_model.layers.0.linear_attn.out_proj": pair,
            "model.language_model.layers.0.mlp.shared_experts.down_proj": pair,
            "model.layers.1.feed_forward.w2": pair,
        },
        out_lora,
        architecture="qwen35",
    )
    assert rec["module_to_gguf"] == {
        "model.language_model.layers.0.self_attn.o_proj": "blk.0.attn_output.weight",
        "model.language_model.layers.0.linear_attn.out_proj": "blk.0.ssm_out.weight",
        "model.language_model.layers.0.mlp.shared_experts.down_proj": "blk.0.ffn_down_shexp.weight",
        "model.layers.1.feed_forward.w2": "blk.1.ffn_down.weight",
    }
    parsed = parse_gguf(out_lora.read_bytes(), out_lora)
    assert "blk.0.ssm_out.weight.lora_a" in {t["name"] for t in parsed["tensors"]}

    gguf_path = _write_synthetic_quant_gguf(
        tmp_path / "vlm_q2k.gguf",
        [
            ("blk.0.attn_output.weight", [64, 64], 10),     # Q2_K -> low_bit_drop
            ("blk.0.ssm_out.weight", [64, 64], 11),         # Q3_K -> low_bit_drop
            ("blk.0.ffn_down_shexp.weight", [64, 64], 8),   # Q8_0 -> ok
            ("blk.1.ffn_down.weight", [64, 64], 10),        # Q2_K -> low_bit_drop
        ],
    )
    audit = export_mod.audit_edited_tensor_types(
        gguf_path,
        [
            "model.language_model.layers.0.self_attn.o_proj",
            "model.language_model.layers.0.linear_attn.out_proj",
            "model.language_model.layers.0.mlp.shared_experts.down_proj",
            "model.layers.1.feed_forward.w2",
            "model.layers.0.custom_block.mystery_proj",
        ],
    )
    assert audit["has_low_bit_drop"] is True
    assert audit["flagged"] == [
        "model.language_model.layers.0.self_attn.o_proj",
        "model.language_model.layers.0.linear_attn.out_proj",
        "model.layers.1.feed_forward.w2",
    ]
    assert audit["tensors"]["model.language_model.layers.0.mlp.shared_experts.down_proj"]["status"] == "ok"
    assert audit["unmapped"] == ["model.layers.0.custom_block.mystery_proj"]
    assert audit["has_unmapped"] is True
    assert audit["has_unaudited"] is True
    assert "model.layers.0.custom_block.mystery_proj" in audit["unaudited"]
    assert audit["tensors"]["model.layers.0.custom_block.mystery_proj"]["status"] == "unmapped"
    assert audit["tensors"]["model.layers.0.custom_block.mystery_proj"]["found"] is False
