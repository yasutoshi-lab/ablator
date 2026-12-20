"""Unit tests for issue #1123: Route C GGUF LoRA adapter export, --imatrix, effective-bit audit, and interaction."""

from __future__ import annotations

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
