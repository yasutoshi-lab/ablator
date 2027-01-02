"""Comprehensive tests for MoE-Suika lossless BF16 Phase-4 offload (issue #1416, arXiv:2612.32217).

Covers:
1. Exhaustive 16-bit bit-exact roundtrip across ALL 65,536 BF16 bit patterns (0x0000..0xFFFF) for BOTH
   NumPy reference AND PyTorch on-device decoder, across Compact & Parallel and Marlin g128 & GGUF Q4_0 g32.
2. Non-divisible shapes, empty tensors, structured BF16 numpy views, adversarial W4 drafts, W4Draft
   immutability, and W4Draft.from_external ingestion.
3. Bijective storage permutation caching & llama.cpp block_q4_0 nibble alignment.
4. Realistic Gaussian BF16 compression ratio (Compact < Parallel < 16 bpw).
5. Offline sidecar + W4Draft save/load, reuse on re-enable, strict JSON type validation, and tamper detection.
6. Startup probe R_io = (1 - h0) * b_C / (B_PCIe * t_C) auto-selection across regimes, boundaries, and errors.
7. Strict Phase-4-only boundary guard (4 barriers, RuntimeError non-ValueError inheritance, post-enable mutation
   invalidation via sync_hot_experts AND direct `.data` writes, edit phase "4" rejection).
8. Dual GPU VRAM (free+cached, mocked CUDA & multi-device) and Host RAM budget guards, accurate meta-param trunk
   estimation, transactional rollback on mid-enable failure, and verify_sha256=False truthful accounting.
9. End-to-end expert_offload.py integration (hot+anchor hits, h0_source derivation, env config, release/restore)
   and manifest.yaml audit recording.
"""

from __future__ import annotations

import dataclasses
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from accelerate import cpu_offload
from transformers import AutoModelForCausalLM

from ablator import expert_offload, moe_suika
from ablator import manifest as manifest_mod
from ablator.edit.undo import WeightUndo
from ablator.edit.weights import apply_edit, find_edit_modules

try:
    from transformers import Qwen3MoeConfig
except ImportError:
    Qwen3MoeConfig = None


def _tiny_bf16_moe(
    *,
    num_experts: int = 8,
    num_experts_per_tok: int = 2,
    num_hidden_layers: int = 2,
    hidden_size: int = 32,
    moe_intermediate_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
):
    if Qwen3MoeConfig is None:
        pytest.skip("transformers build has no Qwen3MoeConfig")
    torch.manual_seed(1416)
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        moe_intermediate_size=moe_intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=hidden_size // 2,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )
    config._experts_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    return model.eval()


def _logits(model, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=ids).logits


# ---------------------------------------------------------------------------
# 1. Exhaustive 65,536 BF16 Bit-Pattern Exactness (NumPy + PyTorch On-Device)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["compact", "parallel"])
@pytest.mark.parametrize("layout", ["marlin_g128", "gguf_q4_0_g32"])
def test_exhaustive_all_65536_bf16_bit_patterns_exact_roundtrip(fmt: str, layout: str):
    """Every single one of the 65,536 possible 16-bit BF16 words roundtrips with 0-bit error on BOTH decoders."""
    all_u16 = np.arange(65536, dtype=np.uint16)

    # 1) 1D torch.bfloat16 view (+0.0, -0.0, all 254 subnormals, all normals, +-Inf, all 254 NaN payloads).
    t_bf16 = torch.from_numpy(all_u16.copy()).view(torch.bfloat16)
    encoded, draft = moe_suika.encode_bf16_residual(t_bf16, fmt=fmt, layout=layout, tensor_name="all_65536_1d")

    # NumPy reference decoder.
    restored_t = moe_suika.restore_bf16_tensor(encoded, draft, verify_sha256=True)
    assert restored_t.dtype == torch.bfloat16
    assert restored_t.shape == t_bf16.shape
    restored_u16 = restored_t.view(torch.uint16).numpy()
    assert np.array_equal(restored_u16, all_u16)

    # Vectorized PyTorch on-device decoder (must match NumPy bit-for-bit across all 65,536 values!).
    dev_draft = moe_suika.upload_w4_draft_to_device(draft, "cpu")
    restored_dev, h2d_bytes = moe_suika.restore_bf16_tensor_on_device(encoded, dev_draft, verify_sha256=True)
    assert h2d_bytes == 0  # CPU execution has no PCIe H2D transfer
    assert restored_dev.dtype == torch.bfloat16
    assert np.array_equal(restored_dev.view(torch.uint16).numpy(), all_u16)

    specials = [
        0x0000,  # +0.0
        0x8000,  # -0.0
        0x0001,  # smallest positive subnormal
        0x007F,  # largest positive subnormal
        0x8001,  # smallest magnitude negative subnormal
        0x807F,  # largest magnitude negative subnormal
        0x0080,  # smallest positive normal
        0x7F7F,  # max finite positive BF16
        0x8080,  # smallest magnitude negative normal
        0xFF7F,  # max magnitude negative BF16
        0x7F80,  # +Inf
        0xFF80,  # -Inf
        0x7F81,  # positive signaling NaN payload 0x01
        0x7FC0,  # canonical positive quiet NaN
        0x7FFF,  # positive quiet NaN max payload 0x7F
        0xFF81,  # negative signaling NaN payload 0x01
        0xFFC0,  # negative quiet NaN
        0xFFFF,  # negative quiet NaN max payload 0x7F
    ]
    for pattern in specials:
        assert int(restored_u16[pattern]) == pattern

    # 2) Shuffled 2D (256, 256) layout (exercises Marlin 16x64 2D tiles & mixed normals+NaNs per group).
    rng = np.random.default_rng(1416)
    shuffled = rng.permutation(all_u16).reshape(256, 256)
    enc_2d, draft_2d = moe_suika.encode_bf16_residual(shuffled, fmt=fmt, layout=layout)
    rec_2d = moe_suika.restore_bf16_u16(enc_2d, draft_2d, verify_sha256=True)
    assert rec_2d.shape == (256, 256)
    assert np.array_equal(rec_2d, shuffled)

    dev_draft_2d = moe_suika.upload_w4_draft_to_device(draft_2d, "cpu")
    rec_2d_dev, _ = moe_suika.restore_bf16_tensor_on_device(enc_2d, dev_draft_2d, verify_sha256=True)
    assert np.array_equal(rec_2d_dev.view(torch.uint16).numpy(), shuffled)


@pytest.mark.parametrize("fmt", ["compact", "parallel"])
@pytest.mark.parametrize("layout", ["marlin_g128", "gguf_q4_0_g32"])
@pytest.mark.parametrize(
    "shape",
    [
        (0,),
        (1,),
        (7,),
        (31,),
        (33,),
        (127,),
        (129,),
        (13, 17),
        (16, 64),
        (17, 65),
        (3, 19, 71),
    ],
)
def test_non_divisible_and_edge_shapes_bit_exact(fmt: str, layout: str, shape: tuple[int, ...]):
    """Non-divisible 1D/2D/3D shapes and empty tensors roundtrip bit-exactly on NumPy and PyTorch decoders."""
    numel = int(np.prod(shape)) if shape else 1
    rng = np.random.default_rng(2026 + numel)
    if numel == 0:
        arr = np.empty(shape, dtype=np.uint16)
    else:
        vals = rng.standard_normal(numel).astype(np.float32) * 0.05
        t_u16 = torch.from_numpy(vals).to(torch.bfloat16).view(torch.uint16).numpy().copy()
        specials = [0x0000, 0x8000, 0x0001, 0x807F, 0x7F80, 0xFF80, 0x7F85, 0xFFD3, 0x7F7F, 0xFF7F]
        for idx, pat in enumerate(specials):
            if idx < numel:
                t_u16[idx] = np.uint16(pat)
        arr = t_u16.reshape(shape)

    t_bf16 = moe_suika.raw_u16_to_bf16_tensor(arr, shape)
    enc, draft = moe_suika.encode_bf16_residual(t_bf16, fmt=fmt, layout=layout)
    rec = moe_suika.restore_bf16_tensor(enc, draft, verify_sha256=True)
    assert rec.shape == shape
    assert np.array_equal(rec.view(torch.uint16).numpy(), arr)

    dev_draft = moe_suika.upload_w4_draft_to_device(draft, "cpu")
    rec_dev, _ = moe_suika.restore_bf16_tensor_on_device(enc, dev_draft, verify_sha256=True)
    assert rec_dev.shape == shape
    assert np.array_equal(rec_dev.view(torch.uint16).numpy(), arr)


def test_structured_numpy_bf16_input_and_unsupported_dtype_rejection():
    """Accepts raw uint16 and 2-byte structured BF16 numpy views while refusing lossy/wrong dtypes."""
    raw = np.array([0x3F80, 0xBF80, 0x8000, 0x7F83, 0x0005, 0xFF80], dtype=np.uint16)
    struct_arr = np.empty(raw.shape, dtype=[("bf16", "<u2")])
    struct_arr["bf16"] = raw

    enc, draft = moe_suika.encode_bf16_residual(struct_arr, fmt="compact", layout="gguf_q4_0_g32")
    rec = moe_suika.restore_bf16_u16(enc, draft, verify_sha256=True)
    assert np.array_equal(rec, raw)

    for bad in (
        torch.randn(8, dtype=torch.float32),
        torch.randn(8, dtype=torch.float16),
        np.zeros(8, dtype=np.float16),
        np.zeros(8, dtype=np.int16),
        [1.0, 2.0],
    ):
        with pytest.raises(TypeError):
            moe_suika.bf16_to_raw_u16(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("fmt", ["compact", "parallel"])
def test_adversarial_mismatched_draft_and_external_draft_ingestion(fmt: str):
    """Adversarial scales/codes remain 100% lossless on both decoders, and W4Draft is immutable."""
    rng = np.random.default_rng(77)
    w_bf16 = torch.from_numpy((rng.standard_normal((32, 64)) * 0.03).astype(np.float32)).to(torch.bfloat16)
    orig_u16 = w_bf16.view(torch.uint16).numpy().copy()

    bad_q = rng.integers(0, 16, size=orig_u16.size, dtype=np.uint8)
    packed_q = moe_suika._pack_4bit(bad_q)
    n_groups = (orig_u16.size + 127) // 128
    bad_scales = np.array(
        [0x0000, 0x8000, 0x0001, 0x7F80, 0xFF80, 0x7FC1, 0x7F7F, 0xBF80] * ((n_groups + 7) // 8),
        dtype="<u2",
    )[:n_groups]

    # External draft ingestion API (`W4Draft.from_external`).
    ext_draft = moe_suika.W4Draft.from_external(
        packed_q, bad_scales, shape=orig_u16.shape, layout="marlin_g128", scale_dtype="bf16"
    )
    # W4Draft.scales_u16 is read-only to prevent silent post-binding tampering.
    assert ext_draft.scales_u16.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        ext_draft.scales_u16[0] = 0

    # Forged digest on direct W4Draft construction is rejected immediately.
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="digest mismatch"):
        moe_suika.W4Draft(
            layout="marlin_g128",
            group_size=128,
            scale_dtype="bf16",
            shape=orig_u16.shape,
            numel=orig_u16.size,
            packed_q=packed_q,
            scales_u16=bad_scales,
            draft_sha256="0" * 64,
        )

    enc, _ = moe_suika.encode_bf16_residual(w_bf16, ext_draft, fmt=fmt, layout="marlin_g128")
    rec_np = moe_suika.restore_bf16_u16(enc, ext_draft, verify_sha256=True)
    assert np.array_equal(rec_np, orig_u16)

    dev_draft = moe_suika.upload_w4_draft_to_device(ext_draft, "cpu")
    rec_dev, _ = moe_suika.restore_bf16_tensor_on_device(enc, dev_draft, verify_sha256=True)
    assert np.array_equal(rec_dev.view(torch.uint16).numpy(), orig_u16)

    # Metadata-only sidecar without inline payload rejects missing payload_host cleanly.
    meta_only = enc.without_payload()
    assert meta_only.payload == b""
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="payload_host"):
        moe_suika.restore_bf16_tensor_on_device(meta_only, dev_draft, verify_sha256=True)


@pytest.mark.parametrize("fmt", ["compact", "parallel"])
def test_custom_external_storage_permutation_roundtrip_and_mismatch_rejection(tmp_path: Path, fmt: str):
    """External checkpoints with custom Marlin repack order roundtrip bit-exactly via explicit permutation=..."""
    rng = np.random.default_rng(14160)
    shape = (32, 64)
    numel = 32 * 64
    w_bf16 = torch.from_numpy((rng.standard_normal(shape) * 0.03).astype(np.float32)).to(torch.bfloat16)
    orig_u16 = w_bf16.view(torch.uint16).numpy().copy()

    # Build a custom bijective permutation (reversed within each 128-element group, distinct from built-in marlin).
    inv = np.arange(numel, dtype=np.int64).reshape(-1, 128)[:, ::-1].reshape(-1)
    perm = np.empty_like(inv)
    perm[inv] = np.arange(numel, dtype=np.int64)
    gids = (inv // 128).astype(np.int64)
    custom_perm = moe_suika.StoragePermutation(
        layout="marlin_g128",
        name="upstream_vllm_marlin_custom_rev128_v1",
        shape=shape,
        numel=numel,
        group_size=128,
        perm=perm,
        inv=inv,
        group_ids_storage=gids,
    )
    assert custom_perm.verify_bijection()

    q_storage = rng.integers(0, 16, size=numel, dtype=np.uint8)
    packed_q = moe_suika._pack_4bit(q_storage)
    scales_u16 = np.full(numel // 128, 0x3B80, dtype="<u2")

    ext_draft = moe_suika.W4Draft.from_external(
        packed_q,
        scales_u16,
        shape=shape,
        layout="marlin_g128",
        scale_dtype="bf16",
        permutation=custom_perm,
    )
    assert ext_draft.permutation_name == custom_perm.name

    # Save & reload W4Draft preserves permutation_name and digest.
    dr_path = tmp_path / f"custom_{fmt}.w4draft"
    moe_suika.save_w4_draft(dr_path, ext_draft)
    reloaded_draft = moe_suika.load_w4_draft(dr_path)
    assert reloaded_draft.permutation_name == custom_perm.name
    assert reloaded_draft.draft_sha256 == ext_draft.draft_sha256

    enc, _ = moe_suika.encode_bf16_residual(
        w_bf16, reloaded_draft, fmt=fmt, layout="marlin_g128", permutation=custom_perm
    )
    assert enc.permutation_name == custom_perm.name

    # Bit-exact restore on BOTH NumPy and PyTorch on-device decoders with custom_perm.
    rec_np = moe_suika.restore_bf16_u16(enc, reloaded_draft, verify_sha256=True, permutation=custom_perm)
    assert np.array_equal(rec_np, orig_u16)

    dev_draft = moe_suika.upload_w4_draft_to_device(reloaded_draft, "cpu")
    dev_perm = moe_suika.build_device_permutation(custom_perm, "cpu")
    rec_dev, _ = moe_suika.restore_bf16_tensor_on_device(
        enc, dev_draft, dev_perm=dev_perm, verify_sha256=True
    )
    assert np.array_equal(rec_dev.view(torch.uint16).numpy(), orig_u16)

    # Omitting custom permutation (falling back to built-in marlin) MUST fail cleanly on BOTH decoders!
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="permutation mismatch"):
        moe_suika.restore_bf16_u16(enc, reloaded_draft, verify_sha256=True)
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="permutation mismatch"):
        moe_suika.restore_bf16_tensor_on_device(enc, dev_draft, verify_sha256=True)


# ---------------------------------------------------------------------------
# 2. Storage Permutation pi(i) Bijection, Caching, & Backend Nibble Layout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["marlin_g128", "gguf_q4_0_g32"])
@pytest.mark.parametrize("shape", [(0,), (1,), (32,), (128,), (17, 65), (32, 128), (4, 16, 64)])
def test_storage_permutation_bijection_roundtrip_and_caching(layout: str, shape: tuple[int, ...]):
    sp = moe_suika.build_storage_permutation(shape, layout)
    assert sp.verify_bijection()
    assert sp is moe_suika.build_storage_permutation(shape, layout)  # cached
    assert sp.perm.flags.writeable is False and sp.inv.flags.writeable is False
    n = sp.numel
    x = np.arange(n, dtype=np.int64)
    stored = sp.to_storage(x)
    restored = sp.to_logical(stored)
    assert np.array_equal(restored, x)
    if n >= 32:
        assert not np.array_equal(stored, x)


def test_gguf_q4_0_storage_matches_llamacpp_block_q4_0_nibble_layout():
    """Verify GGUF Q4_0 packs logical 0..15 into low nibbles and 16..31 into high nibbles of bytes 0..15."""
    sp = moe_suika.build_storage_permutation((32,), "gguf_q4_0_g32")
    q_logical = np.arange(32, dtype=np.uint8) % 16
    q_storage = sp.to_storage(q_logical)
    packed = np.frombuffer(moe_suika._pack_4bit(q_storage), dtype=np.uint8)
    assert packed.size == 16
    for j in range(16):
        assert int(packed[j] & 0x0F) == int(q_logical[j])
        assert int((packed[j] >> 4) & 0x0F) == int(q_logical[j + 16])


# ---------------------------------------------------------------------------
# 3. Realistic Compression Ratio (BPW) on Gaussian / LLM BF16 Expert Weights
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["marlin_g128", "gguf_q4_0_g32"])
def test_compression_ratio_compact_vs_parallel_on_realistic_bf16_weights(layout: str):
    """Compact achieves ~7.7-8.2 bpw (< Parallel ~9.1-9.5 bpw < raw 16.0 bpw) with 100% bit-exactness."""
    gen = torch.Generator().manual_seed(1416)
    w_bf16 = (torch.randn((512, 256), generator=gen, dtype=torch.float32) * 0.02).to(torch.bfloat16)

    draft = moe_suika.quantize_w4_draft(w_bf16, layout=layout)
    enc_c, _ = moe_suika.encode_bf16_residual(w_bf16, draft, fmt="compact", layout=layout)
    enc_p, _ = moe_suika.encode_bf16_residual(w_bf16, draft, fmt="parallel", layout=layout)

    assert enc_c.bpw < 8.5, f"Expected Compact bpw < 8.5 on Gaussian BF16 weights, got {enc_c.bpw:.3f}"
    assert enc_p.bpw < 10.0, f"Expected Parallel bpw < 10.0 on Gaussian BF16 weights, got {enc_p.bpw:.3f}"
    assert enc_c.bpw < enc_p.bpw < 16.0
    assert enc_c.h2d_reduction_ratio > 0.48
    assert enc_p.h2d_reduction_ratio > 0.38

    rec_c = moe_suika.restore_bf16_tensor(enc_c, draft, verify_sha256=True)
    rec_p = moe_suika.restore_bf16_tensor(enc_p, draft, verify_sha256=True)
    assert torch.equal(rec_c.view(torch.uint16), w_bf16.view(torch.uint16))
    assert torch.equal(rec_p.view(torch.uint16), w_bf16.view(torch.uint16))


# ---------------------------------------------------------------------------
# 4. Offline Sidecar + W4Draft Persistence, Strict Validation, & Tamper Detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["compact", "parallel"])
@pytest.mark.parametrize("layout", ["marlin_g128", "gguf_q4_0_g32"])
def test_sidecar_and_draft_save_load_roundtrip_and_tamper_detection(tmp_path: Path, fmt: str, layout: str):
    gen = torch.Generator().manual_seed(99)
    w_bf16 = (torch.randn((64, 128), generator=gen, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    sc_path = tmp_path / f"expert__{layout}__{fmt}.suika"
    dr_path = tmp_path / f"expert__{layout}.w4draft"

    encoded, draft, save_meta = moe_suika.generate_offline_sidecar(
        w_bf16,
        sc_path,
        draft_path=dr_path,
        fmt=fmt,
        layout=layout,
        tensor_name="layers.0.mlp.experts.gate_up_proj[0]",
        verify_roundtrip=True,
    )
    assert sc_path.is_file() and dr_path.is_file()
    assert save_meta["format"] == fmt
    assert save_meta["layout"] == layout
    assert save_meta["group_size"] == moe_suika.LAYOUT_GROUP_SIZES[layout]
    assert save_meta["raw_bf16_sha256"] == encoded.raw_bf16_sha256
    assert save_meta["compressed_bytes"] == len(encoded.payload)

    loaded = moe_suika.load_sidecar(sc_path, verify_payload_sha256=True)
    loaded_draft = moe_suika.load_w4_draft(dr_path)
    assert loaded == encoded
    assert loaded_draft.draft_sha256 == draft.draft_sha256
    assert loaded_draft.packed_q == draft.packed_q
    assert np.array_equal(loaded_draft.scales_u16, draft.scales_u16)
    restored = moe_suika.restore_bf16_tensor(loaded, loaded_draft, verify_sha256=True)
    assert torch.equal(restored.view(torch.uint16), w_bf16.view(torch.uint16))

    # 1) On-disk 1-bit payload tamper detected by load_sidecar().
    tampered_path = tmp_path / f"tampered_{fmt}_{layout}.suika"
    raw_file = bytearray(sc_path.read_bytes())
    raw_file[-1] ^= 0x01
    tampered_path.write_bytes(bytes(raw_file))
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="SHA-256"):
        moe_suika.load_sidecar(tampered_path, verify_payload_sha256=True)

    # 2) Forged payload + payload_sha256 still caught via raw_bf16_sha256 on restore!
    loaded_unchecked = moe_suika.load_sidecar(tampered_path, verify_payload_sha256=False)
    forged = dataclasses.replace(
        loaded_unchecked,
        payload_sha256=moe_suika.hashlib.sha256(loaded_unchecked.payload).hexdigest(),
    )
    with pytest.raises(moe_suika.MoESuikaIntegrityError):
        moe_suika.restore_bf16_u16(forged, draft, verify_sha256=True)

    # 3) On-disk 1-bit tamper in W4Draft detected by load_w4_draft().
    tampered_dr = tmp_path / f"tampered_{layout}.w4draft"
    dr_bytes = bytearray(dr_path.read_bytes())
    dr_bytes[-1] ^= 0x01
    tampered_dr.write_bytes(bytes(dr_bytes))
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="digest mismatch"):
        moe_suika.load_w4_draft(tampered_dr)

    # 4) Mismatched draft rejected cleanly.
    other_w = (torch.randn((64, 128), generator=torch.Generator().manual_seed(100)) * 0.02).to(torch.bfloat16)
    other_draft = moe_suika.quantize_w4_draft(other_w, layout=layout)
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="digest mismatch"):
        moe_suika.restore_bf16_u16(loaded, other_draft, verify_sha256=True)


def test_load_sidecar_rejects_bad_magic_and_malformed_json_types(tmp_path: Path):
    """Non-integer shape dimensions (floats/bools) and bad headers raise MoESuikaIntegrityError."""
    bad_magic = tmp_path / "bad_magic.suika"
    bad_magic.write_bytes(b"BADMAGIC" + b"\x00" * 32)
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="magic"):
        moe_suika.load_sidecar(bad_magic)

    # Craft a sidecar with float shape dimension [64.7, 128] -> MUST raise MoESuikaIntegrityError, not truncate!
    meta = {
        "schema_version": 1,
        "format": "compact",
        "layout": "marlin_g128",
        "group_size": 128,
        "scale_dtype": "bf16",
        "center_exp_offset": 2,
        "permutation": "marlin_g128_tile16x64_lop3_v1",
        "shape": [64.7, 128],
        "numel": 8192,
        "uncompressed_bytes": 16384,
        "compressed_bytes": 4,
        "escape_count": 0,
        "raw_bf16_sha256": "0" * 64,
        "payload_sha256": "0" * 64,
        "draft_sha256": "0" * 64,
    }
    mb = json.dumps(meta).encode("utf-8")
    hdr = struct.pack("<8sIIQ", moe_suika.SIDECAR_MAGIC, 1, len(mb), 4)
    bad_type = tmp_path / "float_shape.suika"
    bad_type.write_bytes(hdr + mb + b"1234")
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="integer"):
        moe_suika.load_sidecar(bad_type, verify_payload_sha256=False)

    # Forged numel != prod(shape) in W4Draft file MUST raise MoESuikaIntegrityError!
    w4_meta = {
        "schema_version": 1,
        "layout": "marlin_g128",
        "group_size": 128,
        "scale_dtype": "bf16",
        "shape": [16, 16],
        "numel": 128,  # forged! prod([16, 16]) == 256
        "draft_sha256": "0" * 64,
    }
    w4_mb = json.dumps(w4_meta).encode("utf-8")
    w4_q = bytes(128)
    w4_s = bytes(4)
    w4_hdr = moe_suika._W4DRAFT_HEADER_STRUCT.pack(
        moe_suika.W4DRAFT_MAGIC, moe_suika.W4DRAFT_VERSION, len(w4_mb), len(w4_q), len(w4_s)
    )
    bad_draft = tmp_path / "forged_numel.w4draft"
    bad_draft.write_bytes(w4_hdr + w4_mb + w4_q + w4_s)
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="numel"):
        moe_suika.load_w4_draft(bad_draft)


# ---------------------------------------------------------------------------
# 5. Startup Probe R_io Auto-Selection (Eq.6-7)
# ---------------------------------------------------------------------------


def test_compute_r_io_and_mode_selection_regimes():
    """Verify Eq.6-7 R_io across boundary == 1.0, PCIe Gen5 x16 -> Parallel, and long-context -> Compact."""
    r = moe_suika.compute_r_io(
        cache_hit_rate_h0=0.5,
        compact_bytes_per_expert=4_000_000.0,
        pcie_bandwidth_bps=20_000_000_000.0,
        compact_decode_seconds=50e-6,
    )
    assert r == pytest.approx(2.0)

    sel_boundary = moe_suika.select_suika_mode(
        cache_hit_rate_h0=0.5,
        compact_bytes_per_expert=2_000_000.0,
        pcie_bandwidth_bps=20_000_000_000.0,
        compact_decode_seconds=50e-6,
    )
    assert sel_boundary.r_io == pytest.approx(1.0)
    assert sel_boundary.mode == "compact"
    assert sel_boundary.regime == "io_bound"

    sel_just_below = moe_suika.select_suika_mode(
        cache_hit_rate_h0=0.5001,
        compact_bytes_per_expert=2_000_000.0,
        pcie_bandwidth_bps=20_000_000_000.0,
        compact_decode_seconds=50e-6,
    )
    assert sel_just_below.r_io < 1.0
    assert sel_just_below.mode == "parallel"
    assert sel_just_below.regime == "decode_bound"

    # High-bandwidth PCIe Gen5 x16 (~56 GB/s) -> Parallel wins (avoids Compact losing to DFloat11/Parallel).
    sel_gen5 = moe_suika.select_suika_mode(
        cache_hit_rate_h0=0.75,
        compact_bytes_per_expert=6_000_000.0,
        pcie_bandwidth_bps=56_000_000_000.0,
        compact_decode_seconds=47.4e-6,
    )
    assert sel_gen5.r_io < 1.0
    assert sel_gen5.mode == "parallel"

    # Long-context 16K-32K KV growth reduces GPU cache slots, lowering h0 and pushing R_io >= 1 -> Compact.
    total_vram = 24 * 1024**3
    fixed_res = int(18.4 * 1024**3)
    total_exp_cache = 8 * 1024**3
    h0_short = moe_suika.estimate_long_context_cache_hit_rate(
        total_vram_bytes=total_vram,
        fixed_resident_bytes=fixed_res,
        kv_cache_bytes=int(0.5 * 1024**3),
        total_expert_bytes=total_exp_cache,
    )
    h0_long = moe_suika.estimate_long_context_cache_hit_rate(
        total_vram_bytes=total_vram,
        fixed_resident_bytes=fixed_res,
        kv_cache_bytes=int(4.5 * 1024**3),
        total_expert_bytes=total_exp_cache,
    )
    assert h0_long < h0_short

    sel_short = moe_suika.select_suika_mode(
        cache_hit_rate_h0=h0_short,
        compact_bytes_per_expert=3_000_000.0,
        pcie_bandwidth_bps=40_000_000_000.0,
        compact_decode_seconds=47.4e-6,
    )
    sel_long = moe_suika.select_suika_mode(
        cache_hit_rate_h0=h0_long,
        compact_bytes_per_expert=3_000_000.0,
        pcie_bandwidth_bps=40_000_000_000.0,
        compact_decode_seconds=47.4e-6,
    )
    assert sel_short.mode == "parallel"
    assert sel_long.mode == "compact"
    assert sel_long.r_io >= 1.0 > sel_short.r_io

    # h0 == 1.0 -> 0 misses -> R_io == 0.0 -> parallel.
    sel_full_hit = moe_suika.select_suika_mode(
        cache_hit_rate_h0=1.0,
        compact_bytes_per_expert=6_000_000.0,
        pcie_bandwidth_bps=12_000_000_000.0,
        compact_decode_seconds=47.4e-6,
    )
    assert sel_full_hit.r_io == 0.0
    assert sel_full_hit.mode == "parallel"


@pytest.mark.parametrize(
    ("kwargs", "exc_cls"),
    [
        ({"cache_hit_rate_h0": -0.01, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5}, ValueError),
        ({"cache_hit_rate_h0": 1.01, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5}, ValueError),
        ({"cache_hit_rate_h0": float("nan"), "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5}, ValueError),
        ({"cache_hit_rate_h0": True, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5}, TypeError),
        ({"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": 0, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5}, ValueError),
        ({"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": -10, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5}, ValueError),
        ({"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 0, "compact_decode_seconds": 1e-5}, ValueError),
        ({"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": float("inf"), "compact_decode_seconds": 1e-5}, ValueError),
        ({"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 0}, ValueError),
        ({"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": -1e-5}, ValueError),
    ],
)
def test_compute_r_io_rejects_invalid_inputs(kwargs: dict, exc_cls: type[Exception]):
    with pytest.raises(exc_cls):
        moe_suika.compute_r_io(**kwargs)


def test_startup_probe_harness_switches_between_compact_and_parallel():
    """Startup probe verifies on-device bit-exactness and switches mode cleanly across regimes."""
    res_compact = moe_suika.probe_suika_codec_mode(
        sample_shape=(128, 128),
        layout="marlin_g128",
        cache_hit_rate_h0=0.2,
        pcie_bandwidth_bps=12_000_000_000.0,
        measure_decode_fn=lambda fmt, enc, draft: 1e-6 if fmt == "compact" else 0.5e-6,
    )
    assert res_compact.bit_exact_verified is True
    assert res_compact.selected_mode == "compact"
    assert res_compact.decode_backend == "torch_cpu"
    assert res_compact.r_io >= 1.0
    assert res_compact.compact_bpw < res_compact.parallel_bpw < 16.0
    assert res_compact.probe_elapsed_seconds >= 0.0
    d = res_compact.to_dict()
    assert d["selected_mode"] == "compact" and d["decode_backend"] == "torch_cpu"

    res_parallel = moe_suika.probe_suika_codec_mode(
        sample_shape=(128, 128),
        layout="gguf_q4_0_g32",
        cache_hit_rate_h0=0.8,
        pcie_bandwidth_bps=60_000_000_000.0,
        measure_decode_fn=lambda fmt, enc, draft: 50e-6 if fmt == "compact" else 10e-6,
    )
    assert res_parallel.bit_exact_verified is True
    assert res_parallel.selected_mode == "parallel"
    assert res_parallel.r_io < 1.0
    # 128*128*2 = 32,768 B -> BF16 H2D at 60 GB/s is ~0.55 us, while parallel decode is 10 us -> net-gain negative!
    assert res_parallel.net_gain_positive is False
    assert res_parallel.recommended_runtime_mode == "standard_bf16_offload"
    assert res_parallel.fallback_reason is not None and "slower_than_standard_bf16_offload" in res_parallel.fallback_reason

    # Realistic 4 MiB expert over PCIe Gen4 (~20 GB/s -> 200 us BF16 H2D) with fast fused decode (35 us) -> net-gain positive!
    sel_fast = moe_suika.select_suika_mode(
        cache_hit_rate_h0=0.3,
        compact_bytes_per_expert=2_000_000.0,
        pcie_bandwidth_bps=20_000_000_000.0,
        compact_decode_seconds=35e-6,
        parallel_bytes_per_expert=2_350_000.0,
        parallel_decode_seconds=18e-6,
        uncompressed_bytes_per_expert=4_000_000.0,
    )
    assert sel_fast.mode == "compact"
    assert sel_fast.net_gain_positive is True
    assert sel_fast.recommended_runtime_mode == "compact"
    assert sel_fast.predicted_miss_speedup is not None and sel_fast.predicted_miss_speedup > 1.4

    # Same 4 MiB expert with slow eager PyTorch decode (2.0 ms >> 0.2 ms BF16 H2D) -> net-gain negative!
    sel_slow = moe_suika.select_suika_mode(
        cache_hit_rate_h0=0.3,
        compact_bytes_per_expert=2_000_000.0,
        pcie_bandwidth_bps=20_000_000_000.0,
        compact_decode_seconds=2.0e-3,
        parallel_bytes_per_expert=2_350_000.0,
        parallel_decode_seconds=1.5e-3,
        uncompressed_bytes_per_expert=4_000_000.0,
    )
    assert sel_slow.net_gain_positive is False
    assert sel_slow.recommended_runtime_mode == "standard_bf16_offload"
    assert sel_slow.predicted_miss_speedup is not None and sel_slow.predicted_miss_speedup < 0.2


# ---------------------------------------------------------------------------
# 6. Strict Phase-4-Only Boundary Guard & Dual VRAM / Host RAM Budget Guards
# ---------------------------------------------------------------------------


def test_phase4_boundary_guard_enforces_4_barriers_and_model_state():
    """Enforces frozen post-edit boundary, rejects edit phase '4', and raises non-ValueError RuntimeError."""
    assert moe_suika.require_phase4_boundary(phase="phase4")["allowed"] is True
    assert moe_suika.require_phase4_boundary(stage="frozen_eval")["allowed"] is True
    assert moe_suika.require_phase4_boundary(stage="frozen_serving")["allowed"] is True

    barrier_ids = {b["id"] for b in moe_suika.PHASE3_INCOMPATIBILITY_BARRIERS}
    assert barrier_ids == {
        "unedited_w4_draft_drift",
        "post_hoc_projection_rounding_non_associativity",
        "gate_up_proj_nonlinearity",
        "w4_draft_vram_occupancy",
    }

    for bad_kwargs in (
        {"phase": "phase3"},
        {"phase": "phase1"},
        {"phase": "phase2"},
        {"phase": "4"},  # ablator edit's internal final-edit phase (mutable!)
        {"phase": "edit_phase4"},
        {"phase": ""},
        {"phase": "phase4", "editing_active": True},
        {"phase": "phase4", "mutable_weights": True},
        {"phase": "phase4", "weights_frozen": False},
    ):
        verdict = moe_suika.check_phase4_boundary(**bad_kwargs)
        assert verdict["allowed"] is False
        assert verdict["reason"]
        with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError) as exc_info:
            moe_suika.require_phase4_boundary(**bad_kwargs)
        # Must NOT be a ValueError so Phase-3 search `except ValueError` never swallows it!
        assert isinstance(exc_info.value, RuntimeError)
        assert not isinstance(exc_info.value, ValueError)
        assert len(exc_info.value.barriers) == 4
        msg = str(exc_info.value)
        assert "gate_up_proj" in msg and "18.4 GiB" in msg

    # Model-state checks: model.training=True and requires_grad=True pinned expert parameter.
    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    hooked.train()
    assert moe_suika.check_phase4_boundary(phase="phase4", model=hooked)["allowed"] is False
    hooked.eval()
    assert moe_suika.check_phase4_boundary(phase="phase4", model=hooked)["allowed"] is True
    hooked.model.layers[0].mlp.experts.down_proj.requires_grad_(True)
    assert moe_suika.check_phase4_boundary(phase="phase4", model=hooked)["allowed"] is False
    expert_offload.unpin_offloaded_experts(hooked)


def test_vram_and_host_ram_budget_guards_including_mocked_cuda_free_vram(monkeypatch):
    """VRAM guard uses free+cached VRAM (not raw total) and Host RAM guard protects against RAM oversubscription."""
    gib = 1024**3
    # 30B-class MoE: W4 draft + trunk = 18.4 GiB, long-context KV = 3.0 GiB, headroom = 1.0 GiB -> 22.4 GiB.
    fit_24g = moe_suika.check_moe_suika_vram_budget(
        total_vram_bytes=24 * gib,
        w4_draft_bytes=int(14.4 * gib),
        trunk_bytes=4 * gib,
        kv_cache_bytes=3 * gib,
        headroom_bytes=1 * gib,
    )
    assert fit_24g["fits"] is True and fit_24g["recommended_mode"] == "moe_suika"

    no_fit_16g = moe_suika.check_moe_suika_vram_budget(
        total_vram_bytes=16 * gib,
        w4_draft_bytes=int(14.4 * gib),
        trunk_bytes=4 * gib,
        kv_cache_bytes=3 * gib,
        headroom_bytes=1 * gib,
    )
    assert no_fit_16g["fits"] is False and no_fit_16g["fallback_mode"] == "standard_bf16_offload"

    # Mocked CUDA device: total = 24 GiB, free = 2 GiB, cached_free = 0 -> required 15 GiB MUST NOT fit!
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (2 * gib, 24 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 0)
    cuda_tight = moe_suika.check_moe_suika_vram_budget(
        w4_draft_bytes=14 * gib,
        trunk_bytes=0,
        kv_cache_bytes=0,
        headroom_bytes=1 * gib,
        device=0,
    )
    assert cuda_tight["fits"] is False
    assert cuda_tight["budget_bytes"] == 2 * gib
    assert "cuda_free_plus_cached_vram" in cuda_tight["budget_source"]

    # Zero double-counting when trunk & staging are already resident on GPU, while suika_workspace_bytes IS charged.
    no_dbl = moe_suika.check_moe_suika_vram_budget(
        available_vram_bytes=4 * gib,
        w4_draft_bytes=2 * gib,
        trunk_bytes=10 * gib,
        staging_bytes=3 * gib,
        suika_workspace_bytes=int(0.5 * gib),
        kv_cache_bytes=0,
        headroom_bytes=1 * gib,
        trunk_already_resident=True,
        staging_already_allocated=True,
    )
    assert no_dbl["fits"] is True
    assert no_dbl["breakdown"]["effective_trunk_bytes"] == 0
    assert no_dbl["breakdown"]["effective_staging_bytes"] == 0
    assert no_dbl["breakdown"]["suika_workspace_bytes"] == int(0.5 * gib)
    assert no_dbl["required_bytes"] == int(3.5 * gib)

    # Oversized Suika workspace pushes over budget even with resident trunk/staging excluded.
    ws_over = moe_suika.check_moe_suika_vram_budget(
        available_vram_bytes=4 * gib,
        w4_draft_bytes=2 * gib,
        trunk_bytes=10 * gib,
        staging_bytes=3 * gib,
        suika_workspace_bytes=int(1.5 * gib),
        kv_cache_bytes=0,
        headroom_bytes=1 * gib,
        trunk_already_resident=True,
        staging_already_allocated=True,
    )
    assert ws_over["fits"] is False

    # Host RAM budget guard.
    host_ok = moe_suika.check_moe_suika_host_ram_budget(
        host_sidecar_bytes=4 * gib,
        host_draft_bytes=0,
        temp_build_bytes=256 * 1024**2,
        headroom_bytes=1 * gib,
        available_host_ram_bytes=16 * gib,
    )
    assert host_ok["fits"] is True

    host_tight = moe_suika.check_moe_suika_host_ram_budget(
        host_sidecar_bytes=12 * gib,
        host_draft_bytes=4 * gib,
        temp_build_bytes=1 * gib,
        headroom_bytes=1 * gib,
        available_host_ram_bytes=8 * gib,
    )
    assert host_tight["fits"] is False
    assert host_tight["fallback_mode"] == "standard_bf16_offload"


def test_nested_cgroup_v2_and_v1_host_ram_detection_and_actual_slab_fallback(tmp_path: Path):
    """Host RAM detection walks nested systemd cgroup v2/v1 hierarchies and running slab check catches heavy tails."""
    gib = 1024**3
    # 1) Nested cgroup v2: root is "max", slice has 6 GiB limit (1 GiB used -> 5 GiB rem), leaf scope has 3 GiB (1 GiB used -> 2 GiB rem).
    cg_root = tmp_path / "cg2"
    leaf = cg_root / "user.slice" / "app.scope"
    leaf.mkdir(parents=True)
    (cg_root / "memory.max").write_text("max\n", encoding="utf-8")
    (cg_root / "memory.current").write_text("0\n", encoding="utf-8")
    (cg_root / "user.slice" / "memory.max").write_text(f"{6 * gib}\n", encoding="utf-8")
    (cg_root / "user.slice" / "memory.current").write_text(f"{1 * gib}\n", encoding="utf-8")
    (leaf / "memory.max").write_text(f"{3 * gib}\n", encoding="utf-8")
    (leaf / "memory.current").write_text(f"{1 * gib}\n", encoding="utf-8")

    proc_cg = tmp_path / "proc_cgroup_v2"
    proc_cg.write_text("0::/user.slice/app.scope\n", encoding="utf-8")
    proc_mem = tmp_path / "proc_meminfo"
    proc_mem.write_text(f"MemTotal: {64 * 1024 * 1024} kB\nMemAvailable: {32 * 1024 * 1024} kB\n", encoding="utf-8")

    avail, src = moe_suika._detect_host_ram_available_bytes(
        proc_meminfo_path=proc_mem, proc_cgroup_path=proc_cg, cgroup_root=cg_root
    )
    assert avail == 2 * gib
    assert "cgroup_hierarchy_remaining" in src

    # 2) Nested cgroup v1 fallback.
    cg1_root = tmp_path / "cg1"
    leaf1 = cg1_root / "memory" / "kubepods" / "pod1"
    leaf1.mkdir(parents=True)
    (leaf1 / "memory.limit_in_bytes").write_text(f"{4 * gib}\n", encoding="utf-8")
    (leaf1 / "memory.usage_in_bytes").write_text(f"{3 * gib}\n", encoding="utf-8")
    proc_cg1 = tmp_path / "proc_cgroup_v1"
    proc_cg1.write_text("4:memory:/kubepods/pod1\n", encoding="utf-8")
    avail1, _ = moe_suika._detect_host_ram_available_bytes(
        proc_meminfo_path=proc_mem, proc_cgroup_path=proc_cg1, cgroup_root=cg1_root
    )
    assert avail1 == 1 * gib

    # 3) Running actual-slab Host RAM fallback catches heavy-tail/high-entropy weights whose actual slab > 0.80x BF16!
    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    # Fill expert weights with uniform random 16-bit bit patterns (high escape rate -> > 1.0x BF16 compressed slab!).
    rng = np.random.default_rng(42)
    with torch.no_grad():
        for layer in hooked.model.layers:
            for p in layer.mlp.experts.parameters(recurse=False):
                rand_u16 = rng.integers(0, 65536, size=p.shape, dtype=np.uint16)
                p.copy_(torch.from_numpy(rand_u16).view(torch.bfloat16))
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    total_draft = sum(
        int(p.shape[0]) * moe_suika.estimate_w4_draft_bytes(int(p[0].numel()), layout="marlin_g128")
        for _, m in expert_offload._iter_pinned_modules(hooked)
        for p in m.parameters(recurse=False)
    )
    max_single = max(
        int(p[0].numel()) * 2
        for _, m in expert_offload._iter_pinned_modules(hooked)
        for p in m.parameters(recurse=False)
    )
    # Choose available RAM so pre-check (0.80x BF16 + drafts + host perm cache + max_mod_chunks + 8192) PASSES,
    # while actual heavy-tail slab + peak copy (~1.15x BF16 + ~0.575x BF16 peak copy) FAILS!
    per_mod_bf16 = [
        sum(
            int(p.shape[0]) * int(p[0].numel()) * 2
            for p in m.parameters(recurse=False)
            if int(p.shape[0]) > 0
        )
        for _, m in expert_offload._iter_pinned_modules(hooked)
    ]
    unique_shapes = {
        tuple(int(d) for d in p.shape[1:])
        for _, m in expert_offload._iter_pinned_modules(hooked)
        for p in m.parameters(recurse=False)
    }
    perm_host_b = sum(moe_suika.math.prod(sh) * 24 for sh in unique_shapes)
    pre_sidecar = sum(moe_suika.math.ceil(b * 0.80) + 4096 for b in per_mod_bf16)
    pre_temp = max(max_single * 4, max(moe_suika.math.ceil(b * 0.80) + 4096 for b in per_mod_bf16))
    pre_est = pre_sidecar + total_draft + perm_host_b + pre_temp
    tight_avail = pre_est + 512
    rec = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="compact",
        total_vram_bytes=2 * gib,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=tight_avail,
        host_headroom_bytes=0,
        enforce_host_ram_budget=True,
    )
    assert rec["enabled"] is False
    assert rec["fallback_mode"] == "standard_bf16_offload"
    assert rec["host_ram_budget"]["fits"] is False
    assert expert_offload.get_moe_suika_stats(hooked)["enabled_modules"] == 0
    assert len(moe_suika._DEVICE_PERM_CACHE) == 0

    # 4) Injected power-of-two allocator rounding (simulating CachingHostAllocator) is rejected when rounded > budget!
    # Also verify simultaneous peak chunk+slab copy (temp_build_bytes = mod_slab_len) is accounted for!
    norm_model = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(norm_model, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(norm_model, pin=False)
    rec_exact = expert_offload.enable_moe_suika_offload(
        norm_model,
        phase="phase4",
        mode="compact",
        total_vram_bytes=2 * gib,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * gib,
        host_headroom_bytes=0,
        enforce_host_ram_budget=True,
    )
    assert rec_exact["enabled"] is True
    assert rec_exact["host_ram_budget"]["breakdown"]["host_perm_cache_bytes"] > 0
    exact_slab = rec_exact["compressed_sidecar_bytes"]
    exact_draft = rec_exact["w4_draft_bytes"]
    exact_perm_host = rec_exact["host_ram_budget"]["breakdown"]["host_perm_cache_bytes"]
    expert_offload.disable_moe_suika_offload(norm_model)

    # Set budget enough for exact logical slab, NOT enough if allocator rounds 2x!
    def _pow2_fn(n: int) -> int:
        return (1 << (n - 1).bit_length()) if n > 0 else 0

    rec_pow2_reject = expert_offload.enable_moe_suika_offload(
        norm_model,
        phase="phase4",
        mode="compact",
        total_vram_bytes=2 * gib,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=exact_draft + exact_perm_host + int(exact_slab * 1.4),
        host_headroom_bytes=0,
        enforce_host_ram_budget=True,
        pin_alloc_bytes_fn=lambda n: max(_pow2_fn(n), n * 2),
    )
    assert rec_pow2_reject["enabled"] is False
    assert rec_pow2_reject["fallback_mode"] == "standard_bf16_offload"
    assert rec_pow2_reject["host_ram_budget"]["fits"] is False
    expert_offload.unpin_offloaded_experts(norm_model)
    expert_offload.unpin_offloaded_experts(hooked)


def test_cuda_host_register_failure_clears_last_error_and_falls_back_to_pow2(monkeypatch):
    """Mocked cudart.cudaHostRegister failure calls _clear_cuda_last_error() and accounts for power-of-two fallback."""
    cleared = [0]

    class _FakeCudart:
        def cudaHostRegister(self, ptr, nbytes, flags):
            return 712  # cudaErrorHostMemoryAlreadyRegistered

        def cudaHostUnregister(self, ptr):
            return 0

    monkeypatch.setattr(expert_offload, "_cuda_host_register_available", lambda: True)
    monkeypatch.setattr(expert_offload, "_clear_cuda_last_error", lambda: cleared.__setitem__(0, cleared[0] + 1) or 712)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: _FakeCudart())

    # Intercept `torch.empty(..., pin_memory=True)` on CPU-only CI to return a plain CPU tensor cleanly.
    real_empty = torch.empty

    def _fake_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _fake_empty)

    chunks = [b"x" * 5000]
    slab_owner = expert_offload._allocate_host_payload_slab(chunks, want_pin=True, try_host_register=True)
    assert cleared[0] == 1
    assert slab_owner.register_failed is True
    assert slab_owner._registered is False
    assert slab_owner.allocated_bytes == 8192  # next power of two >= 5000!
    assert slab_owner.tensor is not None and slab_owner.tensor.numel() == 5000
    slab_owner.release()

    # Pre-fallback peak OOM guard refuses allocating rounded pinned copy when (pow2 + n) > max_fallback_peak_bytes!
    slab_oom = expert_offload._allocate_host_payload_slab(
        [b"y" * 5000], want_pin=True, try_host_register=True, max_fallback_peak_bytes=10000
    )
    assert cleared[0] == 2
    assert slab_oom.register_failed is True
    assert slab_oom.fallback_over_budget is True
    assert slab_oom.tensor is None
    assert slab_oom.allocated_bytes == 8192

    # CPU-only enable_moe_suika_offload MUST NOT probe _cuda_host_register_available() (no stray CUDA context init!).
    probe_called = [0]

    def _forbid_cuda_probe():
        probe_called[0] += 1
        raise AssertionError("CPU-only enable must not probe CUDA host register!")

    monkeypatch.setattr(expert_offload, "_cuda_host_register_available", _forbid_cuda_probe)
    m_cpu = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_cpu, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(m_cpu, pin=False)
    rec_cpu = expert_offload.enable_moe_suika_offload(
        m_cpu,
        phase="phase4",
        mode="compact",
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    assert rec_cpu["enabled"] is True
    assert probe_called[0] == 0
    expert_offload.unpin_offloaded_experts(m_cpu)


def test_trunk_bytes_estimation_counts_meta_parameters_accurately():
    """Offloaded meta parameters under cpu_offload must NOT collapse to data_ptr==0 in trunk estimation."""
    plain = _tiny_bf16_moe(dtype=torch.bfloat16)
    expected_non_expert = 0
    expert_ids = {
        id(p)
        for layer in plain.model.layers
        for p in layer.mlp.experts.parameters(recurse=False)
    }
    seen_ptrs: set[int] = set()
    for p in plain.parameters():
        if id(p) in expert_ids:
            continue
        if p.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(p.data_ptr())
        expected_non_expert += p.numel() * p.element_size()

    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False, promote_non_experts=False)
    pinned = expert_offload._iter_pinned_modules(hooked)
    total, resident_cuda, offloaded_trunk = expert_offload._estimate_trunk_bytes_by_residency(hooked, pinned)
    assert total == expert_offload._estimate_non_expert_trunk_bytes(hooked, pinned)
    assert resident_cuda == {}
    assert offloaded_trunk == total
    # Exact check: equals expected_non_expert (plus at most one tied lm_head copy if meta untied it).
    tied_extra = (
        plain.lm_head.weight.numel() * plain.lm_head.weight.element_size()
        if plain.lm_head.weight.data_ptr() == plain.model.embed_tokens.weight.data_ptr()
        else 0
    )
    assert total in (expected_non_expert, expected_non_expert + tied_extra)
    assert total > 4096
    expert_offload.unpin_offloaded_experts(hooked)


# ---------------------------------------------------------------------------
# 7. End-to-End expert_offload.py Integration, Mutation Safety, Rollback & Audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["marlin_g128", "gguf_q4_0_g32"])
@pytest.mark.parametrize("mode", ["compact", "parallel"])
def test_expert_offload_phase4_integration_sidecar_reuse_and_bit_exact_logits(
    tmp_path: Path, layout: str, mode: str
):
    """Phase-4 MoE-Suika integrates cleanly, persists+reuses sidecars+drafts, and matches BF16 logits bit-for-bit."""
    ids = torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(7))
    plain = _tiny_bf16_moe(dtype=torch.bfloat16)
    ref_logits = _logits(plain, ids)

    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    assert torch.equal(_logits(hooked, ids), ref_logits)

    # 1) Refuses Phase 3 activation cleanly.
    with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
        expert_offload.enable_moe_suika_offload(hooked, phase="phase3", layout=layout, mode=mode)

    # 2) Tight VRAM budget -> clean fallback.
    fb_vram = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        layout=layout,
        mode=mode,
        total_vram_bytes=1024,
        headroom_bytes=512,
        enforce_vram_budget=True,
    )
    assert fb_vram["enabled"] is False and fb_vram["fallback_mode"] == "standard_bf16_offload"

    # 3) Tight Host RAM budget -> clean fallback.
    fb_ram = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        layout=layout,
        mode=mode,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=1024,
        host_headroom_bytes=512,
        enforce_host_ram_budget=True,
    )
    assert fb_ram["enabled"] is False and fb_ram["fallback_mode"] == "standard_bf16_offload"
    assert fb_ram["host_ram_budget"]["fits"] is False

    # 4) First Phase-4 enable builds & saves sidecars + drafts + index with layout & mode in filenames.
    sc_dir = tmp_path / f"sidecars_{layout}_{mode}"
    rec = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        layout=layout,
        mode=mode,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
        sidecar_dir=sc_dir,
        verify_sha256=True,
        verify_on_forward=True,
    )
    assert rec["enabled"] is True
    assert rec["selected_mode"] == mode
    assert rec["modules"] == 2
    assert rec["experts_encoded"] == 32
    assert rec["experts_verified"] == 32
    assert rec["sha256_all_match"] is True
    assert rec["built_sidecars"] == 32 and rec["reused_sidecars"] == 0
    assert len(list(sc_dir.glob(f"*__{layout}__{mode}.suika"))) == 32
    assert len(list(sc_dir.glob(f"*__{layout}.w4draft"))) == 32
    assert (sc_dir / f"sidecar_index__{layout}__{mode}.json").is_file()

    assert torch.equal(_logits(hooked, ids), ref_logits)
    stats = expert_offload.get_moe_suika_stats(hooked)
    assert stats["enabled_modules"] == 2
    assert stats["experts_restored"] > 0
    assert stats["sha256_checks_passed"] == stats["experts_restored"]
    assert stats["sidecar_payload_bytes"] < stats["uncompressed_bf16_bytes_restored"]
    assert f"moe_suika_{mode}" in expert_offload.get_expert_execution_provenance(hooked)["paths_used"]

    # 5) Re-enabling with the same sidecar_dir REUSES all 32 sidecar+draft pairs without re-encoding!
    rec_reuse = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        layout=layout,
        mode=mode,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
        sidecar_dir=sc_dir,
        reuse_sidecars=True,
        verify_sha256=True,
    )
    assert rec_reuse["enabled"] is True
    assert rec_reuse["reused_sidecars"] == 32 and rec_reuse["built_sidecars"] == 0
    assert rec_reuse["expert_tensors_encoded"] == 32
    assert rec_reuse["payload_slab_bytes"] == rec_reuse["compressed_sidecar_bytes"]
    # Verify single contiguous slab per module and zero duplicate payload bytes in SuikaEncodedTensor metadata!
    for _, m in expert_offload._iter_pinned_modules(hooked):
        st = m._ablator_moe_suika
        assert st.payload_slab is not None
        assert st.payload_slab.numel() == st.compressed_sidecar_bytes
        for per_e in st.entries.values():
            for _, enc_meta, _ in per_e:
                assert enc_meta.payload == b""
    assert torch.equal(_logits(hooked, ids), ref_logits)

    # 6) Corrupt one on-disk .w4draft -> reuse cleanly detects MoESuikaIntegrityError and rebuilds ONLY that one!
    first_dr = min(sc_dir.glob(f"*__{layout}.w4draft"))
    corrupted = bytearray(first_dr.read_bytes())
    corrupted[-1] ^= 0xFF
    first_dr.write_bytes(bytes(corrupted))
    rec_heal = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        layout=layout,
        mode=mode,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
        sidecar_dir=sc_dir,
        reuse_sidecars=True,
        verify_sha256=True,
    )
    assert rec_heal["enabled"] is True
    assert rec_heal["built_sidecars"] == 1 and rec_heal["reused_sidecars"] == 31
    assert torch.equal(_logits(hooked, ids), ref_logits)

    # 6b) Custom-permutation sidecar+draft with same filename/layout MUST NOT be reused blindly -> rebuilt cleanly!
    if layout == "marlin_g128":
        first_sc = min(sc_dir.glob(f"*__{layout}__{mode}.suika"))
        # Parse which (mod, pname, eid) this file belongs to and overwrite it with a custom-permutation artifact.
        m0 = hooked.model.layers[0].mlp.experts
        p0 = m0._parameters["down_proj"]
        exp_w0 = p0.data[0]
        sh0 = tuple(int(d) for d in exp_w0.shape)
        n0 = int(exp_w0.numel())
        inv_rev = np.arange(n0, dtype=np.int64)[::-1].copy()
        perm_rev = np.empty_like(inv_rev)
        perm_rev[inv_rev] = np.arange(n0, dtype=np.int64)
        custom_p = moe_suika.StoragePermutation(
            layout="marlin_g128",
            name="foreign_custom_perm_v99",
            shape=sh0,
            numel=n0,
            group_size=128,
            perm=perm_rev,
            inv=inv_rev,
            group_ids_storage=(inv_rev // 128).astype(np.int64),
        )
        q_raw = np.zeros((n0 + 1) // 2, dtype=np.uint8)
        s_raw = np.full((n0 + 127) // 128, 0x3B80, dtype="<u2")
        cust_dr = moe_suika.W4Draft.from_external(q_raw, s_raw, shape=sh0, layout="marlin_g128", permutation=custom_p)
        cust_enc, _ = moe_suika.encode_bf16_residual(
            exp_w0, cust_dr, fmt=mode, layout="marlin_g128", permutation=custom_p
        )
        safe_m0 = m0._ablator_module_name.replace("/", "_").replace("..", "_")
        tgt_sc = sc_dir / f"{safe_m0}__down_proj__e0000__{layout}__{mode}.suika"
        tgt_dr = sc_dir / f"{safe_m0}__down_proj__e0000__{layout}.w4draft"
        moe_suika.save_sidecar(tgt_sc, cust_enc)
        moe_suika.save_w4_draft(tgt_dr, cust_dr)
        assert first_sc.is_file()
        rec_perm_heal = expert_offload.enable_moe_suika_offload(
            hooked,
            phase="phase4",
            layout=layout,
            mode=mode,
            total_vram_bytes=2 * 1024**3,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=4 * 1024**3,
            host_headroom_bytes=64 * 1024**2,
            sidecar_dir=sc_dir,
            reuse_sidecars=True,
            verify_sha256=True,
        )
        assert rec_perm_heal["enabled"] is True
        assert rec_perm_heal["built_sidecars"] == 1 and rec_perm_heal["reused_sidecars"] == 31
        assert torch.equal(_logits(hooked, ids), ref_logits)

    # 7) unpin clears _DEVICE_PERM_CACHE cleanly (no VRAM/memory leak across disable/unpin).
    expert_offload.unpin_offloaded_experts(hooked)
    assert len(moe_suika._DEVICE_PERM_CACHE) == 0


def test_post_enable_weight_mutation_invalidates_suika_and_never_serves_stale_logits(monkeypatch):
    """O(1) forward check (no CRC overhead), full CRC32 via verify_on_forward/audit, AND Phase-3 apply_edit."""
    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(13))
    plain = _tiny_bf16_moe(dtype=torch.bfloat16)
    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    mod0 = hooked.model.layers[0].mlp.experts
    mod1 = hooked.model.layers[1].mlp.experts

    # Case A0: verify_on_forward=False (default hot path) does ZERO per-forward CRC32 scans (O(1) write-trap!),
    # yet STILL catches `.data[eid].copy_(...)` AND single-element `.data[eid, 3, 5] += 1.0` on the VERY NEXT forward!
    expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 0, mod1: 0})
    expert_offload.populate_hot_experts(
        hooked,
        counts={mod0: [0, 10, 9, 8, 7, 6, 5, 4], mod1: [0, 10, 9, 8, 7, 6, 5, 4]},
        max_bytes=1024 * 1024,
    )
    expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="compact",
        verify_on_forward=False,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    crc_calls = [0]
    real_crc = expert_offload._expert_u16_crc32

    def spy_crc(t):
        crc_calls[0] += 1
        return real_crc(t)

    monkeypatch.setattr(expert_offload, "_expert_u16_crc32", spy_crc)
    assert torch.equal(_logits(hooked, ids), _logits(plain, ids))
    assert crc_calls[0] == 0  # ZERO per-forward CRC32 cost on default hot Phase-4 forward!
    assert expert_offload.audit_moe_suika_freshness(hooked)["ok"] is True
    assert crc_calls[0] == 32  # Boundary audit checked all 32 expert tensors!
    crc_calls[0] = 0

    # Verify EVERY post-enable mutation pattern is caught on FIRST forward in O(1)
    # with default verify_on_forward=False (0 CRC calls!), unwrapping plain params & clearing hot/anchor caches!
    def _mutate_copy(t):
        t.data[0].copy_(t.data[0].clone() + 0.5)

    def _mutate_scalar(t):
        for eid in range(t.shape[0]):
            t.data[eid, 3, 5] += 1.0

    def _mutate_mul(t):
        t.data.mul_(2.0)

    def _mutate_u16(t):
        t.view(torch.uint16)[0, 0, 0] = 0x3F80

    def _mutate_unbind(t):
        t.unbind(0)[0].zero_()

    for mut_fn in (_mutate_copy, _mutate_scalar, _mutate_mul, _mutate_u16, _mutate_unbind):
        expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 0, mod1: 0})
        expert_offload.enable_moe_suika_offload(
            hooked,
            phase="phase4",
            mode="compact",
            verify_on_forward=False,
            total_vram_bytes=2 * 1024**3,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=4 * 1024**3,
            host_headroom_bytes=64 * 1024**2,
        )
        crc_calls[0] = 0
        with torch.no_grad():
            mut_fn(hooked.model.layers[0].mlp.experts.down_proj)
            mut_fn(plain.model.layers[0].mlp.experts.down_proj)
        edited_ref_m = _logits(plain, ids)
        with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
            _logits(hooked, ids)
        assert crc_calls[0] == 0  # Caught via O(1) __torch_dispatch__ write-trap, ZERO CRC overhead!
        assert expert_offload.get_moe_suika_stats(hooked)["enabled_modules"] == 0
        assert getattr(mod0, "_ablator_anchor", None) is None
        assert not isinstance(mod0._parameters["down_proj"], expert_offload._Phase4MutationGuardTensor)
        assert torch.equal(_logits(hooked, ids), edited_ref_m)

    # Verify `p.data = new` raises MoESuikaPhaseBoundaryError loudly,
    # disable() after a trapped write also clears derived hot/anchor caches, and deepcopy/torch.save succeed!
    expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 0, mod1: 0})
    expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="compact",
        verify_on_forward=False,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    import copy as _copy
    import io as _io

    sd_buf = _io.BytesIO()
    torch.save(hooked.state_dict(), sd_buf)
    assert sd_buf.tell() > 0
    dc_param = _copy.deepcopy(mod0._parameters["down_proj"])
    assert isinstance(dc_param, torch.nn.Parameter)
    assert not isinstance(dc_param, expert_offload._Phase4MutationGuardTensor)

    with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
        hooked.model.layers[0].mlp.experts.down_proj.data = torch.zeros_like(
            hooked.model.layers[0].mlp.experts.down_proj
        )
    # Disabling after a trapped mutation also discards derived anchor/hot caches (#1416).
    expert_offload.disable_moe_suika_offload(hooked)
    assert getattr(mod0, "_ablator_anchor", None) is None

    # EVERY pre-existing alias captured BEFORE enable_moe_suika_offload
    # MUST be caught on the VERY FIRST forward even with verify_on_forward=False — BOTH with soft-dirty AND when
    # OS soft-dirty is unavailable (automatic CRC32 content-check fallback)!
    for alias_kind in ("backing", "pre_param_ref", "pre_param_view", "pre_data_alias", "pre_data_alias_no_soft_dirty"):
        pre_p = mod0._parameters["down_proj"]
        backing_t = mod0._ablator_host_bindings["down_proj"][2]
        pre_view = pre_p[0]
        pre_data = pre_p.data
        expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 0, mod1: 0})
        with monkeypatch.context() as mp:
            if alias_kind == "pre_data_alias_no_soft_dirty":
                mp.setattr(expert_offload, "_soft_dirty_tracking_available", lambda: False)
            expert_offload.enable_moe_suika_offload(
                hooked,
                phase="phase4",
                mode="compact",
                verify_on_forward=False,
                total_vram_bytes=2 * 1024**3,
                headroom_bytes=64 * 1024**2,
                kv_cache_bytes=0,
                available_host_ram_bytes=4 * 1024**3,
                host_headroom_bytes=64 * 1024**2,
            )
            with torch.no_grad():
                if alias_kind == "backing":
                    backing_t.add_(0.25)
                    plain.model.layers[0].mlp.experts.down_proj.data.add_(0.25)
                elif alias_kind == "pre_param_ref":
                    pre_p.add_(0.25)
                    plain.model.layers[0].mlp.experts.down_proj.data.add_(0.25)
                elif alias_kind == "pre_param_view":
                    pre_view.add_(0.25)
                    plain.model.layers[0].mlp.experts.down_proj.data[0].add_(0.25)
                else:
                    for eid in range(pre_data.shape[0]):
                        pre_data[eid, 3, 5] += 0.25
                        plain.model.layers[0].mlp.experts.down_proj.data[eid, 3, 5] += 0.25
            edited_alias_ref = _logits(plain, ids)
            # ALWAYS caught on FIRST forward (soft-dirty on Linux; automatic CRC32 fallback when unavailable)!
            with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
                _logits(hooked, ids)
        assert expert_offload.get_moe_suika_stats(hooked)["enabled_modules"] == 0
        assert getattr(mod0, "_ablator_anchor", None) is None
        assert torch.equal(_logits(hooked, ids), edited_alias_ref)

    # Verify copy/deepcopy, no-op same-storage to(bfloat16), and direct disable after pre-alias write:
    # (1) no-op `model.to(torch.bfloat16)` does NOT raise or invalidate;
    # (2) `copy.deepcopy(model)` produces an independent working copy WITHOUT invalidating the original;
    # (3) `disable_moe_suika_offload` after a pre-alias write (without intervening forward) clears anchor/hot caches!
    pre_alias_dis = mod0._parameters["down_proj"].data
    expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 0, mod1: 0})
    expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="compact",
        verify_on_forward=False,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    ref_active_logits = _logits(hooked, ids)
    mod0.to(torch.bfloat16)  # no-op same-dtype cast hits set_data: MUST NOT raise or invalidate!
    assert expert_offload.get_moe_suika_stats(hooked)["enabled_modules"] == 2
    assert torch.equal(_logits(hooked, ids), ref_active_logits)

    cloned_model = _copy.deepcopy(hooked)
    assert getattr(cloned_model.model.layers[0].mlp.experts, "_ablator_moe_suika", None) is None
    assert torch.equal(_logits(cloned_model, ids), ref_active_logits)
    # Forwarding the deepcopied model MUST NOT invalidate the original model!
    assert expert_offload.get_moe_suika_stats(hooked)["enabled_modules"] == 2
    assert torch.equal(_logits(hooked, ids), ref_active_logits)

    if expert_offload._soft_dirty_tracking_available():
        with torch.no_grad():
            for eid in range(pre_alias_dis.shape[0]):
                pre_alias_dis[eid, 1, 2] += 0.5
                plain.model.layers[0].mlp.experts.down_proj.data[eid, 1, 2] += 0.5
        # Calling disable() directly without an intervening forward MUST latch soft-dirty and clear anchor cache!
        expert_offload.disable_moe_suika_offload(hooked)
        assert getattr(mod0, "_ablator_anchor", None) is None
        assert torch.equal(_logits(hooked, ids), _logits(plain, ids))
    else:
        expert_offload.disable_moe_suika_offload(hooked)

    # Multi-model concurrent soft-dirty isolation: enabling Model B MUST preserve Model A's dirty latch!
    if expert_offload._soft_dirty_tracking_available():
        pre_a = mod0._parameters["down_proj"].data
        expert_offload.enable_moe_suika_offload(
            hooked,
            phase="phase4",
            mode="compact",
            verify_on_forward=False,
            total_vram_bytes=2 * 1024**3,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=4 * 1024**3,
            host_headroom_bytes=64 * 1024**2,
        )
        with torch.no_grad():
            for eid in range(pre_a.shape[0]):
                pre_a[eid, 2, 4] += 0.5
                plain.model.layers[0].mlp.experts.down_proj.data[eid, 2, 4] += 0.5
        edited_concurrent_ref = _logits(plain, ids)
        # Enabling an unrelated Model B triggers process clear_refs, which MUST latch Model A's dirty pages first!
        model_b = _tiny_bf16_moe(dtype=torch.bfloat16)
        cpu_offload(model_b, execution_device=torch.device("cpu"))
        expert_offload.pin_offloaded_experts(model_b, pin=False)
        expert_offload.enable_moe_suika_offload(
            model_b,
            phase="phase4",
            mode="compact",
            total_vram_bytes=2 * 1024**3,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=4 * 1024**3,
            host_headroom_bytes=64 * 1024**2,
        )
        with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
            _logits(hooked, ids)
        assert torch.equal(_logits(hooked, ids), edited_concurrent_ref)
        expert_offload.unpin_offloaded_experts(model_b)

    # Case A1: Single-element `.data[eid, 3, 5] += 1.0` WITH verify_on_forward=True -> caught on forward!
    expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 0, mod1: 0})
    expert_offload.populate_hot_experts(
        hooked,
        counts={mod0: [0, 10, 9, 8, 7, 6, 5, 4], mod1: [0, 10, 9, 8, 7, 6, 5, 4]},
        max_bytes=1024 * 1024,
    )
    expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="compact",
        verify_on_forward=True,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    with torch.no_grad():
        for eid in range(hooked.model.layers[0].mlp.experts.down_proj.shape[0]):
            hooked.model.layers[0].mlp.experts.down_proj.data[eid, 3, 5] += 1.0
            plain.model.layers[0].mlp.experts.down_proj.data[eid, 3, 5] += 1.0
    edited_ref = _logits(plain, ids)

    # First forward detects mutation via full-tensor CRC32, detaches Suika + hot + anchor, and raises!
    with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError) as exc_a:
        _logits(hooked, ids)
    assert not isinstance(exc_a.value, ValueError)
    assert expert_offload.get_moe_suika_stats(hooked)["enabled_modules"] == 0
    assert expert_offload.get_moe_suika_record(hooked)["invalidated"] is True
    assert getattr(mod0, "_ablator_hot", None) is None
    assert getattr(mod0, "_ablator_anchor", None) is None
    # Subsequent forward after catching error MUST match authoritative host BF16 weights bit-for-bit!
    assert torch.equal(_logits(hooked, ids), edited_ref)

    # Case B: Phase-3 `apply_edit` + `WeightUndo` WITH BOTH hot pool AND anchor slots populated!
    expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 0, mod1: 0})
    expert_offload.populate_hot_experts(
        hooked,
        counts={mod0: [0, 10, 9, 8, 7, 6, 5, 4], mod1: [0, 10, 9, 8, 7, 6, 5, 4]},
        max_bytes=1024 * 1024,
    )
    expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="parallel",
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    mods_h = find_edit_modules(hooked, moe_experts="all", targets="out")
    mods_p = find_edit_modules(plain, moe_experts="all", targets="out")
    d = torch.randn(hooked.config.hidden_size, generator=torch.Generator().manual_seed(77), dtype=torch.float32)
    d = d / d.norm()
    # Apply exact same fused-expert edit to host-only `plain` to obtain authoritative post-edit logits reference!
    # (Using attn_alphas={} because apply_edit edits fused_modules before attn_modules and aborts on raise.)
    apply_edit(
        plain,
        d,
        attn_alphas={},
        mlp_alphas={0: 1.0},
        attn_modules=mods_p["attn"],
        mlp_modules=mods_p["mlp"],
        fused_modules=mods_p["fused"],
    )
    post_edit_ref = _logits(plain, ids)

    undo = WeightUndo()
    with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
        apply_edit(
            hooked,
            d,
            attn_alphas={},
            mlp_alphas={0: 1.0},
            attn_modules=mods_h["attn"],
            mlp_modules=mods_h["mlp"],
            fused_modules=mods_h["fused"],
            undo=undo,
        )
    # Suika AND hot pool AND anchor slots were ALL invalidated & detached before raising!
    assert expert_offload.get_moe_suika_stats(hooked)["enabled_modules"] == 0
    assert expert_offload.get_moe_suika_record(hooked)["invalidated"] is True
    assert getattr(mod0, "_ablator_hot", None) is None
    assert getattr(mod0, "_ablator_anchor", None) is None
    # Forward immediately after catching error MUST match authoritative post-edit reference BIT-FOR-BIT!
    assert torch.equal(_logits(hooked, ids), post_edit_ref)
    # Restoring via WeightUndo succeeds cleanly (no stale hot/anchor cache!), returning exact pre-edit logits!
    undo.restore()
    assert torch.equal(_logits(hooked, ids), edited_ref)
    expert_offload.unpin_offloaded_experts(hooked)


def test_transactional_rollback_on_mid_enable_failure(monkeypatch):
    """Failure while building layer 1 rolls back layer 0 completely so no partial MoE-Suika state remains."""
    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)

    real_encode = moe_suika.encode_bf16_residual
    calls = [0]

    def fail_on_layer1(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 17:  # first expert of layer 1 (layer 0 has 16 experts across 2 params)
            raise RuntimeError("injected mid-enable failure")
        return real_encode(*args, **kwargs)

    monkeypatch.setattr(moe_suika, "encode_bf16_residual", fail_on_layer1)
    with pytest.raises(RuntimeError, match="injected mid-enable failure"):
        expert_offload.enable_moe_suika_offload(
            hooked,
            phase="phase4",
            mode="compact",
            total_vram_bytes=2 * 1024**3,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=4 * 1024**3,
            host_headroom_bytes=64 * 1024**2,
        )

    assert hooked.model.layers[0].mlp.experts._ablator_moe_suika is None
    assert hooked.model.layers[1].mlp.experts._ablator_moe_suika is None
    assert expert_offload.get_moe_suika_stats(hooked)["enabled_modules"] == 0
    assert expert_offload.get_moe_suika_record(hooked) is None
    expert_offload.unpin_offloaded_experts(hooked)


def test_expert_offload_auto_mode_hot_anchor_hits_h0_derivation_and_release_consistency():
    """Auto mode derives h0 from resident cache, hits hot+anchor with 0 sidecar reads, and updates record on release."""
    ids = torch.randint(0, 64, (1, 4), generator=torch.Generator().manual_seed(11))
    plain = _tiny_bf16_moe(dtype=torch.bfloat16)
    ref_logits = _logits(plain, ids)

    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)

    mod0 = hooked.model.layers[0].mlp.experts
    mod1 = hooked.model.layers[1].mlp.experts
    # Populate anchor + hot experts covering experts 0, 1, 2, 3 so forward deterministically hits resident cache!
    expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 0, mod1: 0})
    expert_offload.populate_hot_experts(
        hooked,
        counts={mod0: [0, 10, 9, 8, 0, 0, 0, 0], mod1: [0, 10, 9, 8, 0, 0, 0, 0]},
        max_bytes=1024 * 1024,
    )

    # 1) cache_hit_rate_h0=None derives h0 from resident hot/anchor slots (h0_source == 'estimated_from_resident_cache').
    rec = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="auto",
        layout="marlin_g128",
        cache_hit_rate_h0=None,
        pcie_bandwidth_bps=10_000_000_000.0,
        measure_decode_fn=lambda fmt, enc, draft: 1e-8,
        measure_verify_fn=lambda w: 0.0,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    assert rec["enabled"] is True
    assert rec["h0_source"] == "estimated_from_resident_cache"
    assert rec["cache_hit_rate_h0"] == pytest.approx(0.5)  # 4/8 experts resident per layer
    assert rec["selected_mode"] == "compact"
    assert torch.equal(_logits(hooked, ids), ref_logits)
    stats = expert_offload.get_moe_suika_stats(hooked)
    assert stats["hot_or_anchor_hits"] > 0
    assert stats["baseline_kind"] == "routed_cold_bf16_equivalent"

    # 2) Deep copy guard on get_moe_suika_record & release_runtime_buffers updates enabled=False.
    snap = expert_offload.get_moe_suika_record(hooked)
    assert snap is not None
    snap["vram_budget"]["fits"] = False
    assert expert_offload.get_moe_suika_record(hooked)["vram_budget"]["fits"] is True

    rel = expert_offload.release_runtime_buffers(hooked)
    assert rel["moe_suika_bytes"] > 0
    rec_after = expert_offload.get_moe_suika_record(hooked)
    assert rec_after is not None and rec_after["enabled"] is False and rec_after["released"] is True

    # 3) With NO hot/anchor cache active, h0 defaults cleanly to 0.0 (no fake 0.95) and slow auto-probe falls back!
    rec_slow_fb = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="auto",
        layout="marlin_g128",
        cache_hit_rate_h0=None,
        pcie_bandwidth_bps=20_000_000_000.0,
        measure_decode_fn=lambda fmt, enc, draft: 2.0e-3,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    assert rec_slow_fb["enabled"] is False
    assert rec_slow_fb["fallback_mode"] == "standard_bf16_offload"
    assert rec_slow_fb["cache_hit_rate_h0"] == 0.0
    assert rec_slow_fb["h0_source"] == "no_resident_expert_cache"
    assert rec_slow_fb["probe"]["net_gain_positive"] is False
    assert len(moe_suika._DEVICE_PERM_CACHE) == 0

    # 4) Explicit mode="compact" WITH require_net_speedup=True ALSO runs probe & falls back when slow!
    rec_forced_slow = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="compact",
        require_net_speedup=True,
        pcie_bandwidth_bps=20_000_000_000.0,
        measure_decode_fn=lambda fmt, enc, draft: 2.0e-3,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    assert rec_forced_slow["enabled"] is False
    assert rec_forced_slow["net_speedup_verified"] is True

    # 5) verify_on_forward=True includes CRC32 overhead in net-gain check: fast decode + slow CRC -> fallback!
    rec_crc_over = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="auto",
        verify_on_forward=True,
        pcie_bandwidth_bps=10_000_000_000.0,
        measure_decode_fn=lambda fmt, enc, draft: 1e-8,
        measure_verify_fn=lambda w: 5.0e-3,  # CRC32 slower than BF16 H2D -> MUST reject net gain!
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    assert rec_crc_over["enabled"] is False
    assert rec_crc_over["fallback_mode"] == "standard_bf16_offload"
    assert rec_crc_over["probe"]["net_gain_positive"] is False

    # 5b) Real measured verify_on_forward=True overhead includes BOTH CRC32 AND full verified-restore delta!
    probe_ver = moe_suika.probe_suika_codec_mode(
        sample_shape=(128, 128),
        layout="marlin_g128",
        cache_hit_rate_h0=0.0,
        pcie_bandwidth_bps=10_000_000_000.0,
        include_forward_verify_overhead=True,
    )
    assert probe_ver.selection.extra_miss_overhead_seconds > 0.0

    # 6) Alternate-mode rescue: R_io >= 0.8 selects compact (220 us >= 200 us BF16 H2D),
    # while parallel (150 us < 200 us BF16 H2D) beats BF16 -> runtime recommendation switches to parallel.
    sel_rescue = moe_suika.select_suika_mode(
        cache_hit_rate_h0=0.0,
        compact_bytes_per_expert=2_000_000.0,
        pcie_bandwidth_bps=20_000_000_000.0,
        compact_decode_seconds=120e-6,
        threshold=0.8,
        parallel_bytes_per_expert=2_400_000.0,
        parallel_decode_seconds=30e-6,
        uncompressed_bytes_per_expert=4_000_000.0,
    )
    assert sel_rescue.mode == "compact"
    assert sel_rescue.net_gain_positive is True
    assert sel_rescue.recommended_runtime_mode == "parallel"

    # 6b) Every EXPLICITLY_FORBIDDEN_PHASES entry is rejected cleanly.
    for bad_p in sorted(moe_suika.EXPLICITLY_FORBIDDEN_PHASES):
        v_bad = moe_suika.check_phase4_boundary(phase=bad_p)
        assert v_bad["allowed"] is False
        assert v_bad["reason"]

    # 7) Fail-closed API defaults: calling enable/benchmark/audit without explicit phase raises PhaseBoundaryError!
    with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
        expert_offload.enable_moe_suika_offload(hooked)
    with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
        moe_suika.benchmark_moe_suika_vs_baseline(hooked, ids)
    with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
        moe_suika.build_moe_suika_audit_record(
            layout="marlin_g128",
            selected_mode="compact",
            baseline_bf16_h2d_bytes=1000,
            suika_h2d_bytes=500,
        )
    expert_offload.unpin_offloaded_experts(hooked)


def test_verify_sha256_false_truthful_reporting_and_audit_refusal(tmp_path: Path):
    """verify_sha256=False reports sha256_all_match=None (never True) and is refused for manifest audits."""
    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)

    rec = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="compact",
        verify_sha256=False,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    assert rec["enabled"] is True
    assert rec["experts_verified"] == 0
    assert rec["sha256_all_match"] is None

    # Audit record distinguishes output parity vs unverified SHA-256.
    audit_unverified = moe_suika.build_moe_suika_audit_record(
        phase="phase4",
        layout="marlin_g128",
        selected_mode="compact",
        baseline_bf16_h2d_bytes=1000,
        suika_h2d_bytes=500,
        experts_verified=0,
        experts_total=16,
        sha256_all_match=None,
        logits_bitwise_equal=True,
        tokens_matched=8,
        tokens_total=8,
    )
    assert audit_unverified["parity"]["output_parity_passed"] is True
    assert audit_unverified["parity"]["sha256_all_match"] is None
    assert audit_unverified["parity"]["passed"] is False

    # Manifest audit run refuses verify_sha256=False cleanly.
    ids = torch.randint(0, 64, (1, 4), generator=torch.Generator().manual_seed(5))
    with pytest.raises(ValueError, match="verify_sha256=True"):
        moe_suika.benchmark_moe_suika_vs_baseline(
            hooked, ids, phase="phase4", verify_sha256=False, run_dir=tmp_path
        )
    expert_offload.unpin_offloaded_experts(hooked)


def test_env_config_reader_pin_wiring_and_non_bf16_fallback_manifest_status(tmp_path: Path, monkeypatch, capsys):
    """requested_moe_suika_config wires into pin_offloaded_experts with fail-closed Phase-4 gating."""
    assert expert_offload.requested_moe_suika_config({}) == {
        "enabled": False,
        "layout": "marlin_g128",
        "mode": "auto",
        "phase": None,
    }
    assert expert_offload.requested_moe_suika_config(
        {
            expert_offload.MOE_SUIKA_ENV: "1",
            expert_offload.MOE_SUIKA_LAYOUT_ENV: "gguf_q4_0_g32",
            expert_offload.MOE_SUIKA_MODE_ENV: "compact",
            expert_offload.MOE_SUIKA_PHASE_ENV: "phase4",
        }
    ) == {"enabled": True, "layout": "gguf_q4_0_g32", "mode": "compact", "phase": "phase4"}
    # When ABULATOR_MOE_SUIKA is disabled, stale layout/mode env vars MUST NOT disrupt non-Suika loads!
    assert expert_offload.requested_moe_suika_config(
        {
            expert_offload.MOE_SUIKA_ENV: "0",
            expert_offload.MOE_SUIKA_LAYOUT_ENV: "unknown",
            expert_offload.MOE_SUIKA_MODE_ENV: "fast",
        }
    ) == {"enabled": False, "layout": "marlin_g128", "mode": "auto", "phase": None}
    with pytest.raises(ValueError):
        expert_offload.requested_moe_suika_config({expert_offload.MOE_SUIKA_ENV: "maybe"})
    with pytest.raises(ValueError):
        expert_offload.requested_moe_suika_config(
            {expert_offload.MOE_SUIKA_ENV: "1", expert_offload.MOE_SUIKA_LAYOUT_ENV: "unknown"}
        )

    # Stale invalid mode env when ABULATOR_MOE_SUIKA=0 or moe_suika=False MUST NOT break pin_offloaded_experts!
    monkeypatch.setenv(expert_offload.MOE_SUIKA_ENV, "0")
    monkeypatch.setenv(expert_offload.MOE_SUIKA_MODE_ENV, "invalid_mode")
    m_disabled = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_disabled, execution_device=torch.device("cpu"))
    pin_dis = expert_offload.pin_offloaded_experts(m_disabled, pin=False)
    assert pin_dis["modules"] == 2 and "moe_suika" not in pin_dis
    expert_offload.unpin_offloaded_experts(m_disabled)

    # Invalid mode env when ABULATOR_MOE_SUIKA=1 fails BEFORE mutating/pinning ANY module!
    monkeypatch.setenv(expert_offload.MOE_SUIKA_ENV, "1")
    m_bad_env = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_bad_env, execution_device=torch.device("cpu"))
    with pytest.raises(ValueError, match="ABULATOR_MOE_SUIKA_MODE"):
        expert_offload.pin_offloaded_experts(m_bad_env, pin=False)
    assert expert_offload._iter_pinned_modules(m_bad_env) == []

    # Env wiring in pin_offloaded_experts:
    monkeypatch.setenv(expert_offload.MOE_SUIKA_ENV, "1")
    monkeypatch.setenv(expert_offload.MOE_SUIKA_LAYOUT_ENV, "gguf_q4_0_g32")
    monkeypatch.setenv(expert_offload.MOE_SUIKA_MODE_ENV, "compact")
    monkeypatch.delenv(expert_offload.MOE_SUIKA_PHASE_ENV, raising=False)
    ids = torch.randint(0, 64, (1, 4), generator=torch.Generator().manual_seed(9))
    plain = _tiny_bf16_moe(dtype=torch.bfloat16)
    ref_logits = _logits(plain, ids)

    # 1) phase=None & ABULATOR_MOE_SUIKA_PHASE unset refuses automatic activation fail-closed with accurate warning!
    m_no_phase = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_no_phase, execution_device=torch.device("cpu"))
    pin_no_phase = expert_offload.pin_offloaded_experts(m_no_phase, pin=False)
    assert pin_no_phase["moe_suika"]["enabled"] is False
    assert "phase4_not_confirmed" in pin_no_phase["moe_suika"]["reason"]
    assert "ABULATOR_MOE_SUIKA=1" in capsys.readouterr().err
    expert_offload.unpin_offloaded_experts(m_no_phase)

    # 1b) explicit moe_suika=True without phase warns with "moe_suika=True" AND ignores invalid ABULATOR_MOE_SUIKA env!
    monkeypatch.setenv(expert_offload.MOE_SUIKA_ENV, "invalid_ignored_when_explicit_true")
    m_arg_no_phase = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_arg_no_phase, execution_device=torch.device("cpu"))
    pin_arg_no_phase = expert_offload.pin_offloaded_experts(m_arg_no_phase, pin=False, moe_suika=True)
    assert pin_arg_no_phase["moe_suika"]["enabled"] is False
    assert "moe_suika=True" in capsys.readouterr().err
    expert_offload.unpin_offloaded_experts(m_arg_no_phase)

    # 1c) moe_suika_kwargs containing "phase" MUST NOT raise duplicate-kwarg TypeError!
    m_kw_phase = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_kw_phase, execution_device=torch.device("cpu"))
    pin_kw = expert_offload.pin_offloaded_experts(
        m_kw_phase,
        pin=False,
        moe_suika=True,
        moe_suika_kwargs={
            "phase": "phase4",
            "total_vram_bytes": 2 * 1024**3,
            "headroom_bytes": 64 * 1024**2,
            "kv_cache_bytes": 0,
            "available_host_ram_bytes": 4 * 1024**3,
            "host_headroom_bytes": 64 * 1024**2,
        },
    )
    assert pin_kw["moe_suika"]["enabled"] is True
    assert torch.equal(_logits(m_kw_phase, ids), ref_logits)
    expert_offload.unpin_offloaded_experts(m_kw_phase)
    monkeypatch.setenv(expert_offload.MOE_SUIKA_ENV, "1")

    # 2) phase="phase3", editing_active=True, weights_frozen=False, stage="phase3", bogus layout/mode,
    # unknown kwargs, negative headroom, out-of-range h0, AND trainable offloaded expert requires_grad=True
    # ALL fail BEFORE pinning ANY module (zero partial mutation)!
    for bad_call in (
        {"phase": "phase3", "exc": moe_suika.MoESuikaPhaseBoundaryError},
        {"phase": "phase4", "moe_suika_kwargs": {"editing_active": True}, "exc": moe_suika.MoESuikaPhaseBoundaryError},
        {"phase": "phase4", "moe_suika_kwargs": {"weights_frozen": False}, "exc": moe_suika.MoESuikaPhaseBoundaryError},
        {"phase": "phase4", "moe_suika_kwargs": {"stage": "phase3"}, "exc": moe_suika.MoESuikaPhaseBoundaryError},
        {"phase": "phase4", "moe_suika_kwargs": {"layout": "bogus"}, "exc": ValueError},
        {"phase": "phase4", "moe_suika_kwargs": {"mode": "fast"}, "exc": ValueError},
        {"phase": "phase4", "moe_suika_kwargs": {"unknown_kwarg": 123}, "exc": TypeError},
        {"phase": "phase4", "moe_suika_kwargs": {"headroom_bytes": -1}, "exc": ValueError},
        {"phase": "phase4", "moe_suika_kwargs": {"cache_hit_rate_h0": 2.0}, "exc": ValueError},
    ):
        exc_type = bad_call["exc"]
        m_bad = _tiny_bf16_moe(dtype=torch.bfloat16)
        cpu_offload(m_bad, execution_device=torch.device("cpu"))
        with pytest.raises(exc_type):
            expert_offload.pin_offloaded_experts(
                m_bad,
                pin=False,
                moe_suika=True,
                phase=bad_call["phase"],
                moe_suika_kwargs=bad_call.get("moe_suika_kwargs"),
            )
        assert expert_offload._iter_pinned_modules(m_bad) == []
        assert not hasattr(m_bad, "_ablator_offload_policy")

    # Rollback on activation failure inside pin_offloaded_experts leaves ZERO pinned modules / policy!
    m_rb = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_rb, execution_device=torch.device("cpu"))
    real_enable = expert_offload.enable_moe_suika_offload
    monkeypatch.setattr(
        expert_offload,
        "enable_moe_suika_offload",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("injected enable failure")),
    )
    with pytest.raises(RuntimeError, match="injected enable failure"):
        expert_offload.pin_offloaded_experts(m_rb, pin=False, moe_suika=True, phase="phase4")
    monkeypatch.setattr(expert_offload, "enable_moe_suika_offload", real_enable)
    assert expert_offload._iter_pinned_modules(m_rb) == []
    assert not hasattr(m_rb, "_ablator_offload_policy")

    # Already-pinned expert with requires_grad=True is rejected cleanly BEFORE modifying model!
    m_grad = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_grad, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(m_grad, pin=False, moe_suika=False)
    m_grad.model.layers[0].mlp.experts.down_proj.requires_grad_(True)
    with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
        expert_offload.pin_offloaded_experts(m_grad, pin=False, moe_suika=True, phase="phase4")
    expert_offload.unpin_offloaded_experts(m_grad)

    # 2a) stage="frozen_eval" via moe_suika_kwargs without phase= IS accepted cleanly, AND calling
    # pin_offloaded_experts again on an already-pinned model with moe_suika=True activates Suika cleanly!
    m_stage = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_stage, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(m_stage, pin=False, moe_suika=False)
    pin_stage = expert_offload.pin_offloaded_experts(
        m_stage,
        pin=False,
        moe_suika=True,
        moe_suika_kwargs={
            "stage": "frozen_eval",
            "total_vram_bytes": 2 * 1024**3,
            "headroom_bytes": 64 * 1024**2,
            "kv_cache_bytes": 0,
            "available_host_ram_bytes": 4 * 1024**3,
            "host_headroom_bytes": 64 * 1024**2,
        },
    )
    assert pin_stage["moe_suika"]["enabled"] is True
    assert torch.equal(_logits(m_stage, ids), ref_logits)
    expert_offload.unpin_offloaded_experts(m_stage)

    # 2b) ABULATOR_MOE_SUIKA=1 + ABULATOR_MOE_SUIKA_PHASE=phase4 activates through normal provenance-style call (no phase= arg)!
    monkeypatch.setenv(expert_offload.MOE_SUIKA_PHASE_ENV, "phase4")
    m_env_p4 = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_env_p4, execution_device=torch.device("cpu"))
    pin_env_p4 = expert_offload.pin_offloaded_experts(
        m_env_p4,
        pin=False,
        moe_suika_kwargs={
            "total_vram_bytes": 2 * 1024**3,
            "headroom_bytes": 64 * 1024**2,
            "kv_cache_bytes": 0,
            "available_host_ram_bytes": 4 * 1024**3,
            "host_headroom_bytes": 64 * 1024**2,
        },
    )
    assert pin_env_p4["moe_suika"]["enabled"] is True
    assert torch.equal(_logits(m_env_p4, ids), ref_logits)
    expert_offload.unpin_offloaded_experts(m_env_p4)

    # 2c) Explicit phase="phase3" ALWAYS overrides ABULATOR_MOE_SUIKA_PHASE=phase4!
    m_override = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_override, execution_device=torch.device("cpu"))
    with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
        expert_offload.pin_offloaded_experts(m_override, pin=False, phase="phase3")
    assert expert_offload._iter_pinned_modules(m_override) == []
    monkeypatch.delenv(expert_offload.MOE_SUIKA_PHASE_ENV, raising=False)

    # 3) phase="phase4" activates MoE-Suika from env vars and serves bit-exact BF16 logits!
    m_p4 = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_p4, execution_device=torch.device("cpu"))
    pin_p4 = expert_offload.pin_offloaded_experts(
        m_p4,
        pin=False,
        phase="phase4",
        moe_suika_kwargs={
            "total_vram_bytes": 2 * 1024**3,
            "headroom_bytes": 64 * 1024**2,
            "kv_cache_bytes": 0,
            "available_host_ram_bytes": 4 * 1024**3,
            "host_headroom_bytes": 64 * 1024**2,
        },
    )
    assert pin_p4["moe_suika"]["enabled"] is True
    assert pin_p4["moe_suika"]["layout"] == "gguf_q4_0_g32"
    assert pin_p4["moe_suika"]["selected_mode"] == "compact"
    assert torch.equal(_logits(m_p4, ids), ref_logits)
    expert_offload.unpin_offloaded_experts(m_p4)

    # Clear env vars before testing non-BF16 fallback below.
    monkeypatch.delenv(expert_offload.MOE_SUIKA_ENV, raising=False)
    monkeypatch.delenv(expert_offload.MOE_SUIKA_LAYOUT_ENV, raising=False)
    monkeypatch.delenv(expert_offload.MOE_SUIKA_MODE_ENV, raising=False)

    # Non-BF16 FP32 model falls back and records status == "fallback" (not "ok") in manifest.
    run_dir = tmp_path / "run_fp32"
    run_dir.mkdir()
    manifest_mod.init_manifest(run_dir, model="tiny-moe-fp32", config="phase4-fp32", seed=1)
    hooked = _tiny_bf16_moe(dtype=torch.float32)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    ids = torch.randint(0, 64, (1, 4), generator=torch.Generator().manual_seed(3))
    audit = moe_suika.benchmark_moe_suika_vs_baseline(
        hooked, ids, phase="phase4", enforce_vram_budget=False, warmup_iters=0, benchmark_iters=1, run_dir=run_dir
    )
    assert audit["selected_mode"] == "standard_bf16_offload"
    reloaded = manifest_mod.load(run_dir)
    assert reloaded["events"][-1]["status"] == "fallback"
    expert_offload.unpin_offloaded_experts(hooked)


def test_benchmark_and_manifest_audit_recording_and_clean_state_restore(tmp_path: Path):
    """End-to-end Phase-4 benchmark measures baseline & Suika transfer bytes, records manifest, and restores prior state."""
    run_dir = tmp_path / "run_suika"
    run_dir.mkdir()
    manifest_mod.init_manifest(run_dir, model="tiny-moe-bf16", config="phase4-suika", seed=1416)

    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(23))
    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)

    audit = moe_suika.benchmark_moe_suika_vs_baseline(
        hooked,
        ids,
        phase="phase4",
        layout="marlin_g128",
        mode="auto",
        cache_hit_rate_h0=0.3,
        pcie_bandwidth_bps=12_000_000_000.0,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
        warmup_iters=1,
        benchmark_iters=2,
        run_dir=run_dir,
    )
    assert audit["schema"] == "moe_suika_phase4_audit_v1"
    assert audit["phase"] == "phase4"
    assert audit["selected_mode"] in ("compact", "parallel")
    assert audit["decode_backend"] == "torch_cpu"
    assert audit["draft_residency"] == "cpu"
    assert audit["h2d_transfer"]["measurement"] == "cpu_logical_transfer_bytes"
    assert audit["h2d_transfer"]["baseline_kind"] == "measured_baseline_offload_transfer"
    assert audit["h2d_transfer"]["baseline_bf16_bytes"] > 0
    assert audit["h2d_transfer"]["suika_compressed_bytes"] < audit["h2d_transfer"]["baseline_bf16_bytes"]
    assert audit["h2d_transfer"]["reduction_ratio"] > 0.25
    assert audit["throughput"]["measurement_kind"] == "prefill_forward_tokens_per_sec"
    assert audit["throughput"]["speedup"] is not None and audit["throughput"]["speedup"] > 0
    assert audit["parity"]["passed"] is True
    assert audit["parity"]["logits_bitwise_equal"] is True
    assert audit["parity"]["sha256_all_match"] is True
    assert audit["parity"]["token_match_rate"] == 1.0
    # Benchmark restores disabled state on exit (keep_enabled=False default)!
    assert expert_offload.get_moe_suika_stats(hooked)["enabled_modules"] == 0

    reloaded = manifest_mod.load(run_dir)
    assert "moe_suika" in reloaded
    assert reloaded["moe_suika"]["h2d_transfer"]["reduction_ratio"] == audit["h2d_transfer"]["reduction_ratio"]
    assert reloaded["events"][0]["event"] == "moe_suika_audit"
    expected_status = "ok" if audit["throughput"]["speedup"] >= 1.0 else "degraded"
    assert reloaded["events"][0]["status"] == expected_status

    # Verify ALL 5 manifest statuses: "ok", "unmeasured", "degraded" (speedup<1 or bytes_saved<=0), "error", "fallback".
    ok_audit = moe_suika.build_moe_suika_audit_record(
        phase="phase4",
        layout="marlin_g128",
        selected_mode="compact",
        baseline_bf16_h2d_bytes=1000,
        suika_h2d_bytes=500,
        baseline_tokens_per_sec=100.0,
        suika_tokens_per_sec=145.0,
        experts_verified=16,
        experts_total=16,
        sha256_all_match=True,
        logits_bitwise_equal=True,
        tokens_matched=8,
        tokens_total=8,
    )
    moe_suika.record_moe_suika_audit_to_manifest(run_dir, None, ok_audit)
    assert manifest_mod.load(run_dir)["events"][-1]["status"] == "ok"

    unmeas_audit = moe_suika.build_moe_suika_audit_record(
        phase="phase4",
        layout="marlin_g128",
        selected_mode="compact",
        baseline_bf16_h2d_bytes=1000,
        suika_h2d_bytes=500,
        experts_verified=16,
        experts_total=16,
        sha256_all_match=True,
        logits_bitwise_equal=True,
        tokens_matched=8,
        tokens_total=8,
    )
    moe_suika.record_moe_suika_audit_to_manifest(run_dir, None, unmeas_audit)
    assert manifest_mod.load(run_dir)["events"][-1]["status"] == "unmeasured"

    deg_audit = moe_suika.build_moe_suika_audit_record(
        phase="phase4",
        layout="marlin_g128",
        selected_mode="compact",
        baseline_bf16_h2d_bytes=1000,
        suika_h2d_bytes=500,
        baseline_tokens_per_sec=100.0,
        suika_tokens_per_sec=40.0,
        experts_verified=16,
        experts_total=16,
        sha256_all_match=True,
        logits_bitwise_equal=True,
        tokens_matched=8,
        tokens_total=8,
    )
    moe_suika.record_moe_suika_audit_to_manifest(run_dir, None, deg_audit)
    assert manifest_mod.load(run_dir)["events"][-1]["status"] == "degraded"

    no_save_audit = moe_suika.build_moe_suika_audit_record(
        phase="phase4",
        layout="marlin_g128",
        selected_mode="compact",
        baseline_bf16_h2d_bytes=1000,
        suika_h2d_bytes=1200,
        baseline_tokens_per_sec=100.0,
        suika_tokens_per_sec=150.0,
        experts_verified=16,
        experts_total=16,
        sha256_all_match=True,
        logits_bitwise_equal=True,
        tokens_matched=8,
        tokens_total=8,
    )
    moe_suika.record_moe_suika_audit_to_manifest(run_dir, None, no_save_audit)
    assert manifest_mod.load(run_dir)["events"][-1]["status"] == "degraded"

    err_audit = moe_suika.build_moe_suika_audit_record(
        phase="phase4",
        layout="marlin_g128",
        selected_mode="compact",
        baseline_bf16_h2d_bytes=1000,
        suika_h2d_bytes=500,
        baseline_tokens_per_sec=100.0,
        suika_tokens_per_sec=150.0,
        experts_verified=16,
        experts_total=16,
        sha256_all_match=False,
        logits_bitwise_equal=False,
        tokens_matched=0,
        tokens_total=8,
    )
    moe_suika.record_moe_suika_audit_to_manifest(run_dir, None, err_audit)
    assert manifest_mod.load(run_dir)["events"][-1]["status"] == "error"

    # Mixed-dtype model (layer 0 BF16 + layer 1 FP32): benchmark MUST include skipped layer 1's standard-offload
    # transfer bytes in suika_compressed_bytes so reduction ratio is NEVER overstated!
    mixed = _tiny_bf16_moe(dtype=torch.bfloat16)
    mixed.model.layers[1].mlp.experts.to(torch.float32)
    # Cast layer 1 experts output back via a thin forward hook? Actually Qwen3Moe MLP casts hidden or fails on dtype
    # mismatch; wrap layer 1 experts forward to cast input/output cleanly so mixed BF16+FP32 runs end-to-end!
    orig_l1_fwd = mixed.model.layers[1].mlp.experts.forward

    def _cast_l1_fwd(hidden_states, top_k_index, top_k_weights, *a, **kw):
        out = orig_l1_fwd(hidden_states.float(), top_k_index, top_k_weights.float(), *a, **kw)
        return out.to(hidden_states.dtype)

    mixed.model.layers[1].mlp.experts.forward = _cast_l1_fwd
    cpu_offload(mixed, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(mixed, pin=False)
    mixed_audit = moe_suika.benchmark_moe_suika_vs_baseline(
        mixed,
        ids,
        phase="phase4",
        layout="marlin_g128",
        mode="compact",
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
        warmup_iters=0,
        benchmark_iters=1,
        keep_enabled=True,
    )
    l0_suika_only = expert_offload.get_moe_suika_stats(mixed)["sidecar_payload_bytes"]
    l1_skipped_std = expert_offload.get_offload_transfer_stats(mixed)["logical_copy_bytes"]
    assert l0_suika_only > 0 and l1_skipped_std > 0
    assert mixed_audit["h2d_transfer"]["suika_compressed_bytes"] == l0_suika_only + l1_skipped_std
    assert mixed_audit["parity"]["passed"] is True
    expert_offload.unpin_offloaded_experts(mixed)

    # Benchmark restores an ALREADY-ENABLED prior MoE-Suika configuration cleanly on exit!
    prior_rec = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        layout="gguf_q4_0_g32",
        mode="compact",
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    assert prior_rec["enabled"] is True
    ref_prior_logits = _logits(hooked, ids)
    moe_suika.benchmark_moe_suika_vs_baseline(
        hooked,
        ids,
        phase="phase4",
        layout="marlin_g128",
        mode="parallel",
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
        warmup_iters=0,
        benchmark_iters=1,
        keep_enabled=False,
    )
    restored_rec = expert_offload.get_moe_suika_record(hooked)
    assert restored_rec is not None and restored_rec["enabled"] is True
    assert restored_rec["layout"] == "gguf_q4_0_g32" and restored_rec["selected_mode"] == "compact"
    assert expert_offload.get_moe_suika_stats(hooked)["enabled_modules"] == 2
    assert torch.equal(_logits(hooked, ids), ref_prior_logits)

    # keep_enabled=True when benchmark's enable falls back (tight VRAM) preserves caller's prior valid state!
    moe_suika.benchmark_moe_suika_vs_baseline(
        hooked,
        ids,
        phase="phase4",
        layout="marlin_g128",
        mode="parallel",
        total_vram_bytes=1024,
        headroom_bytes=512,
        warmup_iters=0,
        benchmark_iters=1,
        keep_enabled=True,
    )
    kept_prior = expert_offload.get_moe_suika_record(hooked)
    assert kept_prior is not None and kept_prior["enabled"] is True
    assert kept_prior["layout"] == "gguf_q4_0_g32" and kept_prior["selected_mode"] == "compact"
    assert torch.equal(_logits(hooked, ids), ref_prior_logits)

    # Pre-benchmark mutation of prior state MUST NOT be restored as stale sidecars on benchmark exit!
    with torch.no_grad():
        hooked.model.layers[0].mlp.experts.down_proj.data[0, 3, 5] += 1.0
    moe_suika.benchmark_moe_suika_vs_baseline(
        hooked,
        ids,
        phase="phase4",
        layout="marlin_g128",
        mode="parallel",
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
        warmup_iters=0,
        benchmark_iters=1,
        keep_enabled=False,
    )
    assert expert_offload.get_moe_suika_stats(hooked)["enabled_modules"] == 0
    inv_rec = expert_offload.get_moe_suika_record(hooked)
    assert inv_rec is not None and inv_rec["enabled"] is False and inv_rec["invalidated"] is True
    # Subsequent forward reflects edited weights (NOT stale pre-edit logits!).
    assert not torch.equal(_logits(hooked, ids), ref_prior_logits)

    # Also verify VRAM-fallback audit records status == "fallback".
    expert_offload.disable_moe_suika_offload(hooked)
    fb_audit = moe_suika.benchmark_moe_suika_vs_baseline(
        hooked,
        ids,
        phase="phase4",
        layout="gguf_q4_0_g32",
        total_vram_bytes=1024,
        headroom_bytes=512,
        warmup_iters=0,
        benchmark_iters=1,
        run_dir=run_dir,
    )
    assert fb_audit["selected_mode"] == "standard_bf16_offload"
    reloaded2 = manifest_mod.load(run_dir)
    assert reloaded2["events"][-1]["status"] == "fallback"
    expert_offload.unpin_offloaded_experts(hooked)


def test_benchmark_synchronizes_all_model_cuda_devices_and_skips_sync_on_cpu(monkeypatch):
    """Syncs EVERY model CUDA device (not just current) and skips sync on CPU-only models."""
    ids = torch.randint(0, 64, (1, 4), generator=torch.Generator().manual_seed(41))
    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)

    synced: list[object] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: synced.append(dev))

    # 1) CPU-only model on a CUDA-capable host MUST NOT call torch.cuda.synchronize()!
    moe_suika.benchmark_moe_suika_vs_baseline(
        hooked,
        ids,
        phase="phase4",
        mode="compact",
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
        warmup_iters=0,
        benchmark_iters=1,
    )
    assert synced == []

    # 2) Multi-GPU pinned modules (cuda:0 and cuda:1): synchronize MUST be called explicitly with BOTH devices!
    class _StubExpertMod(torch.nn.Module):
        def __init__(self, dev: torch.device):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(2, 4, 4, dtype=torch.bfloat16), requires_grad=False)
            self._ablator_pinned = {"device": dev, "names": ["w"]}
            self._ablator_moe_suika = None
            self._ablator_baseline_logical_bytes = 0
            self._ablator_baseline_cuda_h2d_bytes = 0

    class _StubMultiGpuModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.e0 = _StubExpertMod(torch.device("cuda:0"))
            self.e1 = _StubExpertMod(torch.device("cuda:1"))

        def forward(self, input_ids):
            return torch.zeros((input_ids.shape[0], input_ids.shape[1], 8), dtype=torch.bfloat16)

    stub = _StubMultiGpuModel().eval()
    moe_suika.benchmark_moe_suika_vs_baseline(
        stub,
        ids,
        phase="phase4",
        mode="compact",
        total_vram_bytes=1024,
        headroom_bytes=512,
        warmup_iters=0,
        benchmark_iters=1,
    )
    assert synced == [
        torch.device("cuda:0"),
        torch.device("cuda:1"),
        torch.device("cuda:0"),
        torch.device("cuda:1"),
    ]
    expert_offload.unpin_offloaded_experts(hooked)


def test_multi_gpu_kv_attribution_soft_dirty_probe_latch_and_fallback_disable(monkeypatch: pytest.MonkeyPatch):
    """Multi-GPU KV VRAM split, probe-time soft-dirty latch, CRC fallback on disable, and deterministic h0 scaling."""
    mib = 1024**2

    # 1) Multi-GPU KV-cache VRAM attribution: EVERY execution device reserves its proportional share of KV!
    class _StubExpertMod(torch.nn.Module):
        def __init__(self, dev: torch.device):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(4, 32, 32, dtype=torch.bfloat16), requires_grad=False)
            self._ablator_pinned = {"device": dev, "names": ["w"]}
            self._ablator_moe_suika = None

    class _StubUnevenMultiGpuModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.e0 = _StubExpertMod(torch.device("cuda:0"))
            self.e1 = _StubExpertMod(torch.device("cuda:1"))
            self.e2 = _StubExpertMod(torch.device("cuda:1"))
            self.config = type(
                "_Cfg",
                (),
                {
                    "num_hidden_layers": 12,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 4,
                    "hidden_size": 512,
                    "head_dim": 64,
                },
            )()

    stub = _StubUnevenMultiGpuModel().eval()
    # 1a) Explicit kv_cache_bytes=300 MiB across 3 layers (1 on cuda:0, 2 on cuda:1) -> 100 MiB vs 200 MiB!
    # Give cuda:0 plenty of free VRAM (4 GiB), and cuda:1 only 180 MiB (fits without KV, MUST fail WITH 200 MiB KV!).
    rec_explicit = expert_offload.enable_moe_suika_offload(
        stub,
        phase="phase4",
        mode="compact",
        kv_cache_bytes=300 * mib,
        headroom_bytes=16 * mib,
        free_vram_fn=lambda dev: 4096 * mib if str(dev) == "cuda:0" else 180 * mib,
    )
    assert rec_explicit["enabled"] is False
    per_dev = rec_explicit["vram_budget"]["per_device"]
    assert per_dev["cuda:0"]["fits"] is True
    assert per_dev["cuda:1"]["fits"] is False
    assert per_dev["cuda:0"]["breakdown"]["kv_cache_bytes"] == 100 * mib
    assert per_dev["cuda:1"]["breakdown"]["kv_cache_bytes"] == 200 * mib

    # 1b) Auto-estimated kv_cache_bytes=None from model.config ALSO attributes proportionally across cuda:0 & cuda:1!
    est_kv = expert_offload.estimate_kv_cache_bytes(stub, batch_size=1, max_seq_len=16384)
    assert est_kv > 0
    rec_auto_kv = expert_offload.enable_moe_suika_offload(
        stub,
        phase="phase4",
        mode="compact",
        kv_cache_bytes=None,
        batch_size=1,
        max_seq_len=16384,
        headroom_bytes=16 * mib,
        free_vram_fn=lambda dev: 4096 * mib if str(dev) == "cuda:0" else 1 * mib,
    )
    assert rec_auto_kv["enabled"] is False
    per_dev_auto = rec_auto_kv["vram_budget"]["per_device"]
    assert per_dev_auto["cuda:0"]["breakdown"]["kv_cache_bytes"] == moe_suika.math.ceil(est_kv * 1 / 3)
    assert per_dev_auto["cuda:1"]["breakdown"]["kv_cache_bytes"] == moe_suika.math.ceil(est_kv * 2 / 3)

    # 1c) Mixed dense + MoE multi-GPU model: KV-cache attribution MUST follow attention-layer placement (NOT just
    # expert-layer count)! Here 4 layers: 2 dense layers on cuda:0 + 1 MoE layer on cuda:0 + 1 MoE layer on cuda:1
    # => 3/4 (75%) of KV cache lives on cuda:0, 1/4 (25%) on cuda:1 (expert count alone would underestimate cuda:0 at 50%!).
    class _FakeOffloadHook:
        def __init__(self, exec_dev: torch.device):
            self.execution_device = exec_dev

    class _StubAttn(torch.nn.Module):
        def __init__(self, exec_dev: torch.device):
            super().__init__()
            self._hf_hook = _FakeOffloadHook(exec_dev)

    class _StubDecoderLayer(torch.nn.Module):
        def __init__(self, attn_dev: torch.device, expert_dev: torch.device | None):
            super().__init__()
            self.self_attn = _StubAttn(attn_dev)
            if expert_dev is not None:
                self.experts = _StubExpertMod(expert_dev)

    class _StubMixedDenseMoEModel(torch.nn.Module):
        def __init__(self, *, layer_types: list[str] | None = None):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList(
                [
                    _StubDecoderLayer(torch.device("cuda:0"), None),  # dense layer 0 on cuda:0
                    _StubDecoderLayer(torch.device("cuda:0"), None),  # dense layer 1 on cuda:0
                    _StubDecoderLayer(torch.device("cuda:0"), torch.device("cuda:0")),  # MoE layer 2 on cuda:0
                    _StubDecoderLayer(torch.device("cuda:1"), torch.device("cuda:1")),  # MoE layer 3 on cuda:1
                ]
            )
            self.config = type(
                "_Cfg",
                (),
                {
                    "num_hidden_layers": 4,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 4,
                    "hidden_size": 512,
                    "head_dim": 64,
                    "layer_types": layer_types,
                },
            )()

    mixed_dense_moe = _StubMixedDenseMoEModel().eval()
    # Give cuda:0 260 MiB (fits 50%=200 MiB + 16 MiB headroom, MUST fail with true 75%=300 MiB KV share!)
    rec_mixed_kv = expert_offload.enable_moe_suika_offload(
        mixed_dense_moe,
        phase="phase4",
        mode="compact",
        kv_cache_bytes=400 * mib,
        headroom_bytes=16 * mib,
        free_vram_fn=lambda dev: 260 * mib if str(dev) == "cuda:0" else 4096 * mib,
    )
    assert rec_mixed_kv["enabled"] is False
    per_mixed = rec_mixed_kv["vram_budget"]["per_device"]
    assert per_mixed["cuda:0"]["breakdown"]["kv_cache_bytes"] == 300 * mib
    assert per_mixed["cuda:1"]["breakdown"]["kv_cache_bytes"] == 100 * mib
    assert per_mixed["cuda:0"]["fits"] is False
    assert per_mixed["cuda:1"]["fits"] is True

    # 1d) Hybrid linear_attention + full_attention placement: linear_attention layers on cuda:0 hold 0 KV while
    # full_attention layer on cuda:1 holds 100% of KV!
    hybrid_attn = _StubMixedDenseMoEModel(
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    ).eval()
    rec_hyb_kv = expert_offload.enable_moe_suika_offload(
        hybrid_attn,
        phase="phase4",
        mode="compact",
        kv_cache_bytes=400 * mib,
        headroom_bytes=16 * mib,
        free_vram_fn=lambda dev: 4096 * mib if str(dev) == "cuda:0" else 300 * mib,
    )
    assert rec_hyb_kv["enabled"] is False
    per_hyb = rec_hyb_kv["vram_budget"]["per_device"]
    assert per_hyb["cuda:0"]["breakdown"]["kv_cache_bytes"] == 0
    assert per_hyb["cuda:1"]["breakdown"]["kv_cache_bytes"] == 400 * mib
    assert per_hyb["cuda:0"]["fits"] is True
    assert per_hyb["cuda:1"]["fits"] is False

    # 1e) VLM-wrapped layout (model.language_model.layers, e.g. Qwen3.5/Qwen4-MoE ImageTextToText) + SequentialHook +
    # sliding_window weighting + unplaced layer attribution!
    class _FakeSeqHook:
        def __init__(self, inner_hooks: list[object]):
            self.hooks = inner_hooks

    class _StubVlmWrappedHybridModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Wrap 3 layers under model.language_model.layers (VLM path) with sliding_window=4096 vs max_seq_len=16384:
            # - layer 0 (cuda:0 via SequentialHook): sliding_attention -> weight 4096
            # - layer 1 (cuda:1): full_attention -> weight 16384
            # - layer 2 (unplaced -> split 50/50 across the 2 MoE devices): sliding_attention -> +2048 each
            # Total weight = 4096 + 16384 + 4096 = 24576 -> cuda:0 gets 6144/24576 = 25%, cuda:1 gets 18432/24576 = 75%!
            l0 = _StubDecoderLayer(torch.device("cuda:0"), torch.device("cuda:0"))
            l0.self_attn._hf_hook = _FakeSeqHook([_FakeOffloadHook(torch.device("cuda:0"))])
            l1 = _StubDecoderLayer(torch.device("cuda:1"), torch.device("cuda:1"))
            l2 = torch.nn.Module()  # unplaced attention layer (no hook, no params)
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList([l0, l1, l2])
            self.config = type(
                "_Cfg",
                (),
                {
                    "text_config": type(
                        "_TxtCfg",
                        (),
                        {
                            "num_hidden_layers": 3,
                            "num_attention_heads": 8,
                            "num_key_value_heads": 4,
                            "hidden_size": 512,
                            "head_dim": 64,
                            "sliding_window": 4096,
                            "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
                        },
                    )()
                },
            )()

    vlm_hybrid = _StubVlmWrappedHybridModel().eval()
    rec_vlm_kv = expert_offload.enable_moe_suika_offload(
        vlm_hybrid,
        phase="phase4",
        mode="compact",
        kv_cache_bytes=400 * mib,
        max_seq_len=16384,
        headroom_bytes=16 * mib,
        free_vram_fn=lambda dev: 4096 * mib if str(dev) == "cuda:0" else 260 * mib,
    )
    assert rec_vlm_kv["enabled"] is False
    per_vlm = rec_vlm_kv["vram_budget"]["per_device"]
    assert per_vlm["cuda:0"]["breakdown"]["kv_cache_bytes"] == 100 * mib  # 6144 / 24576 = 25%
    assert per_vlm["cuda:1"]["breakdown"]["kv_cache_bytes"] == 300 * mib  # 18432 / 24576 = 75%
    assert per_vlm["cuda:0"]["fits"] is True
    assert per_vlm["cuda:1"]["fits"] is False

    # 2) disable_moe_suika_offload() clears stale anchor cache after pre-alias write EVEN when soft-dirty is unavailable!
    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(91))
    plain = _tiny_bf16_moe(dtype=torch.bfloat16)
    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    mod0 = hooked.model.layers[0].mlp.experts
    mod1 = hooked.model.layers[1].mlp.experts
    pre_alias = mod0._parameters["down_proj"].data
    expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 0, mod1: 0})
    with monkeypatch.context() as mp:
        mp.setattr(expert_offload, "_soft_dirty_tracking_available", lambda: False)
        expert_offload.enable_moe_suika_offload(
            hooked,
            phase="phase4",
            mode="compact",
            verify_on_forward=False,
            total_vram_bytes=2 * 1024**3,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=4 * 1024**3,
            host_headroom_bytes=64 * 1024**2,
        )
        assert mod0._ablator_moe_suika._soft_dirty_armed is False
        with torch.no_grad():
            for eid in range(pre_alias.shape[0]):
                pre_alias[eid, 0, 0] += 0.5
                plain.model.layers[0].mlp.experts.down_proj.data[eid, 0, 0] += 0.5
        expert_offload.disable_moe_suika_offload(hooked)
    assert getattr(mod0, "_ablator_anchor", None) is None
    assert torch.equal(_logits(hooked, ids), _logits(plain, ids))

    # 3) _soft_dirty_tracking_available() MUST latch inherited active states BEFORE resetting clear_refs (fork safety)!
    if expert_offload._soft_dirty_tracking_available():
        pre_alias_fork = mod0._parameters["down_proj"].data
        expert_offload.enable_moe_suika_offload(
            hooked,
            phase="phase4",
            mode="compact",
            verify_on_forward=False,
            total_vram_bytes=2 * 1024**3,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=4 * 1024**3,
            host_headroom_bytes=64 * 1024**2,
        )
        st0 = mod0._ablator_moe_suika
        with torch.no_grad():
            for eid in range(pre_alias_fork.shape[0]):
                pre_alias_fork[eid, 1, 1] += 0.25
        # Simulate a forked child's first probe by invalidating _SOFT_DIRTY_CAPABLE cache!
        monkeypatch.setattr(expert_offload, "_SOFT_DIRTY_CAPABLE", (None, False))
        assert expert_offload._soft_dirty_tracking_available() is True
        # Active state's dirty edit MUST already be latched before clear_refs wiped PTEs!
        assert st0._mutated_reason is not None
        with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
            _logits(hooked, ids)

        # 3b) Concurrent pre-existing-alias write occurring AFTER _latch_active_soft_dirty() and BEFORE clear_refs
        # wipes PTEs MUST STILL be caught via _SOFT_DIRTY_EPOCH seqlock mismatch (zero race window)!
        pre_alias_race = mod0._parameters["down_proj"].data
        expert_offload.enable_moe_suika_offload(
            hooked,
            phase="phase4",
            mode="compact",
            verify_on_forward=False,
            total_vram_bytes=2 * 1024**3,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=4 * 1024**3,
            host_headroom_bytes=64 * 1024**2,
        )
        st_race = mod0._ablator_moe_suika
        armed_ep = st_race._armed_epoch
        real_latch = expert_offload._latch_active_soft_dirty
        injected_write = [False]

        def _latch_then_concurrent_write():
            real_latch()
            if not injected_write[0]:
                injected_write[0] = True
                # Simulate another thread writing via pre-existing alias right BEFORE clear_refs wipes bit 55!
                with torch.no_grad():
                    for eid in range(pre_alias_race.shape[0]):
                        pre_alias_race[eid, 1, 2] += 0.5

        with monkeypatch.context() as mp:
            mp.setattr(expert_offload, "_latch_active_soft_dirty", _latch_then_concurrent_write)
            new_ep = expert_offload._reset_soft_dirty_refs()
        assert injected_write[0] is True
        assert new_ep is not None and new_ep > armed_ep
        # Even though clear_refs wiped bit 55 AFTER our write, epoch mismatch forces CRC32 and catches the edit!
        assert st_race._mutated_reason is None
        with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
            _logits(hooked, ids)

        # 3c) On an UNMUTATED active model after another model's clear_refs reset, each routed expert verifies ONCE
        # via CRC32 and then returns to 0-CRC32 pagemap scanning on subsequent clean forwards!
        expert_offload.enable_moe_suika_offload(
            hooked,
            phase="phase4",
            mode="compact",
            verify_on_forward=False,
            total_vram_bytes=2 * 1024**3,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=4 * 1024**3,
            host_headroom_bytes=64 * 1024**2,
        )
        assert expert_offload._reset_soft_dirty_refs() is not None
        crc_after_reset = [0]
        real_crc_ep = expert_offload._expert_u16_crc32

        def _count_ep_crc(t):
            crc_after_reset[0] += 1
            return real_crc_ep(t)

        with monkeypatch.context() as mp:
            mp.setattr(expert_offload, "_expert_u16_crc32", _count_ep_crc)
            mp.setattr(expert_offload, "_pages_have_soft_dirty", lambda p0, npages: False)
            _logits(hooked, ids)
            first_fwd_crcs = crc_after_reset[0]
            _logits(hooked, ids)
            second_fwd_crcs = crc_after_reset[0] - first_fwd_crcs
        assert first_fwd_crcs > 0
        assert second_fwd_crcs == 0

        # 3d) Repeated _reset_soft_dirty_refs() MUST NOT run full-model CRC32 scans during _latch_active_soft_dirty(),
        # while direct disable_moe_suika_offload() after a reset-window write (without forward) MUST still discard
        # stale anchor/hot caches AND KeyboardInterrupt during clear_refs MUST keep _SOFT_DIRTY_EPOCH even!
        crc_on_reset = [0]

        def _count_reset_crc(t):
            crc_on_reset[0] += 1
            return real_crc_ep(t)

        with monkeypatch.context() as mp:
            mp.setattr(expert_offload, "_expert_u16_crc32", _count_reset_crc)
            mp.setattr(expert_offload, "_pages_have_soft_dirty", lambda p0, npages: False)
            assert expert_offload._reset_soft_dirty_refs() is not None
            assert expert_offload._reset_soft_dirty_refs() is not None
        assert crc_on_reset[0] == 0

        # KeyboardInterrupt during clear_refs open() MUST restore even parity on _SOFT_DIRTY_EPOCH!
        import builtins as _builtins

        real_open = _builtins.open

        def _interrupt_clear_refs(file, *args, **kwargs):
            if str(file) == "/proc/self/clear_refs":
                raise KeyboardInterrupt("simulated interrupt")
            return real_open(file, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(_builtins, "open", _interrupt_clear_refs)
            with pytest.raises(KeyboardInterrupt):
                expert_offload._reset_soft_dirty_refs()
        assert (expert_offload._SOFT_DIRTY_EPOCH & 1) == 0
        expert_offload.disable_moe_suika_offload(hooked)

        # Direct disable() after a reset-window concurrent alias write (with NO intervening forward) MUST still
        # detect the stale-epoch mutation and discard anchor cache so subsequent forwards see updated weights!
        plain_dis_race = _tiny_bf16_moe(dtype=torch.bfloat16)
        hooked_dis_race = _tiny_bf16_moe(dtype=torch.bfloat16)
        cpu_offload(hooked_dis_race, execution_device=torch.device("cpu"))
        expert_offload.pin_offloaded_experts(hooked_dis_race, pin=False)
        dm0 = hooked_dis_race.model.layers[0].mlp.experts
        dm1 = hooked_dis_race.model.layers[1].mlp.experts
        pre_dis_race = dm0._parameters["down_proj"].data
        expert_offload.populate_anchor_slots(hooked_dis_race, anchor_expert_ids={dm0: 0, dm1: 0})
        expert_offload.enable_moe_suika_offload(
            hooked_dis_race,
            phase="phase4",
            mode="compact",
            verify_on_forward=False,
            total_vram_bytes=2 * 1024**3,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=4 * 1024**3,
            host_headroom_bytes=64 * 1024**2,
        )
        wrote_dis_race = [False]

        def _latch_then_dis_write():
            real_latch()
            if not wrote_dis_race[0]:
                wrote_dis_race[0] = True
                with torch.no_grad():
                    for eid in range(pre_dis_race.shape[0]):
                        pre_dis_race[eid, 0, 2] += 0.5
                        plain_dis_race.model.layers[0].mlp.experts.down_proj.data[eid, 0, 2] += 0.5

        with monkeypatch.context() as mp:
            mp.setattr(expert_offload, "_latch_active_soft_dirty", _latch_then_dis_write)
            assert expert_offload._reset_soft_dirty_refs() is not None
        assert wrote_dis_race[0] is True
        expert_offload.disable_moe_suika_offload(hooked_dis_race)
        assert getattr(dm0, "_ablator_anchor", None) is None
        assert torch.equal(_logits(hooked_dis_race, ids), _logits(plain_dis_race, ids))
        expert_offload.unpin_offloaded_experts(hooked_dis_race)

    # 4) Pageable CPU buffer charges CRC32 cost INSIDE probe_suika_codec_mode (not just pagemap scan)!
    in_probe_pageable = [False]
    crc_probe_pageable = [0]
    real_crc = expert_offload._expert_u16_crc32
    real_probe_fn = moe_suika.probe_suika_codec_mode

    def _counting_crc_pageable(t):
        if in_probe_pageable[0]:
            crc_probe_pageable[0] += 1
        return real_crc(t)

    def _wrapped_probe_pageable(*args, **kwargs):
        in_probe_pageable[0] = True
        try:
            return real_probe_fn(*args, **kwargs)
        finally:
            in_probe_pageable[0] = False

    with monkeypatch.context() as mp:
        mp.setattr(expert_offload, "_expert_u16_crc32", _counting_crc_pageable)
        mp.setattr(moe_suika, "probe_suika_codec_mode", _wrapped_probe_pageable)
        expert_offload.enable_moe_suika_offload(
            hooked,
            phase="phase4",
            mode="auto",
            verify_on_forward=False,
            pcie_bandwidth_bps=10_000_000_000.0,
            measure_decode_fn=lambda fmt, enc, draft: 1e-8,
            total_vram_bytes=2 * 1024**3,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=4 * 1024**3,
            host_headroom_bytes=64 * 1024**2,
        )
    assert crc_probe_pageable[0] == 3

    # 5) verify_on_forward=True scales t_crc by 1/(1 - h0) (deterministic fake clock, zero CPU-load flakiness)
    # and rejects non-finite cache_hit_rate_h0 upfront with a clear ValueError naming cache_hit_rate_h0!
    with pytest.raises(ValueError, match="cache_hit_rate_h0"):
        moe_suika.probe_suika_codec_mode(
            sample_shape=(32, 32),
            layout="marlin_g128",
            cache_hit_rate_h0=float("nan"),
            include_forward_verify_overhead=True,
            device="cpu",
        )

    import zlib as _zlib

    fake_now = [0.0]
    real_zlib_crc32 = _zlib.crc32
    real_restore_dev = moe_suika.restore_bf16_tensor_on_device

    def _fake_clock() -> float:
        return fake_now[0]

    def _timed_crc32(data, value=0):
        fake_now[0] += 1.0e-3
        return real_zlib_crc32(data, value)

    def _timed_restore(*args, **kwargs):
        fake_now[0] += 2.0e-4
        return real_restore_dev(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(moe_suika.time, "perf_counter", _fake_clock)
        mp.setattr(_zlib, "crc32", _timed_crc32)
        mp.setattr(moe_suika, "restore_bf16_tensor_on_device", _timed_restore)
        probe_h0_low = moe_suika.probe_suika_codec_mode(
            sample_shape=(32, 32),
            layout="marlin_g128",
            cache_hit_rate_h0=0.0,
            pcie_bandwidth_bps=10_000_000_000.0,
            measure_decode_fn=lambda fmt, enc, draft: 1e-8,
            include_forward_verify_overhead=True,
            device="cpu",
            warmup_iters=0,
            probe_iters=1,
        )
        probe_h0_high = moe_suika.probe_suika_codec_mode(
            sample_shape=(32, 32),
            layout="marlin_g128",
            cache_hit_rate_h0=0.95,
            pcie_bandwidth_bps=10_000_000_000.0,
            measure_decode_fn=lambda fmt, enc, draft: 1e-8,
            include_forward_verify_overhead=True,
            device="cpu",
            warmup_iters=0,
            probe_iters=1,
        )
    # t_crc=1ms, t_verify_delta=0.2ms -> h0=0.0 gives ~1.2ms; h0=0.95 gives 20*1ms + 0.2ms = 20.2ms!
    assert probe_h0_low.selection.extra_miss_overhead_seconds == pytest.approx(1.2e-3, rel=1e-4)
    assert probe_h0_high.selection.extra_miss_overhead_seconds == pytest.approx(20.2e-3, rel=1e-4)

    expert_offload.unpin_offloaded_experts(hooked)


def test_incremental_host_ram_fail_closed_pagemap_scoped_rollback_and_sticky_pinned(monkeypatch: pytest.MonkeyPatch):
    """Verify incremental host-RAM guard, fail-closed pagemap reads, scoped rollback, and sticky-dirty pinned probe."""
    gib = 1024**3
    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(109))

    # 1) Incremental host-RAM enforcement stops mid-module BEFORE encoding every incompressible expert!
    heavy = _tiny_bf16_moe(dtype=torch.bfloat16)
    rng = np.random.default_rng(77)
    with torch.no_grad():
        for layer in heavy.model.layers:
            for pname in ("gate_up_proj", "down_proj"):
                p = layer.mlp.experts._parameters[pname]
                raw = rng.integers(0, 65536, size=tuple(p.shape), dtype=np.uint16)
                p.copy_(moe_suika.raw_u16_to_bf16_tensor(raw, tuple(p.shape)))
    cpu_offload(heavy, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(heavy, pin=False)

    pinned_heavy = expert_offload._iter_pinned_modules(heavy)
    total_expert_tensors = sum(
        int(m._parameters[pn].shape[0])
        for _, m in pinned_heavy
        for pn in m._ablator_pinned["names"]
    )
    per_mod_bf16 = [
        sum(int(p.shape[0]) * int(p[0].numel()) * 2 for p in m.parameters(recurse=False))
        for _, m in pinned_heavy
    ]
    max_single = max(int(p[0].numel()) * 2 for _, m in pinned_heavy for p in m.parameters(recurse=False))
    total_draft = sum(
        int(p.shape[0]) * moe_suika.estimate_w4_draft_bytes(int(p[0].numel()), layout="marlin_g128")
        for _, m in pinned_heavy
        for p in m.parameters(recurse=False)
    )
    unique_shapes = {
        tuple(int(d) for d in p.shape[1:]) for _, m in pinned_heavy for p in m.parameters(recurse=False)
    }
    perm_host_b = sum(moe_suika.math.prod(sh) * 24 for sh in unique_shapes)
    pre_sidecar = sum(moe_suika.math.ceil(b * 0.80) + 4096 for b in per_mod_bf16)
    pre_temp = max(max_single * 4, max(moe_suika.math.ceil(b * 0.80) + 4096 for b in per_mod_bf16))
    tight_avail = pre_sidecar + total_draft + perm_host_b + pre_temp + 256

    encode_calls = [0]
    real_encode = moe_suika.encode_bf16_residual

    def _counting_encode(*args, **kwargs):
        encode_calls[0] += 1
        return real_encode(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(moe_suika, "encode_bf16_residual", _counting_encode)
        rec_inc = expert_offload.enable_moe_suika_offload(
            heavy,
            phase="phase4",
            mode="compact",
            total_vram_bytes=2 * gib,
            headroom_bytes=64 * 1024**2,
            kv_cache_bytes=0,
            available_host_ram_bytes=tight_avail,
            host_headroom_bytes=0,
            enforce_host_ram_budget=True,
        )
    assert rec_inc["enabled"] is False
    assert rec_inc["fallback_mode"] == "standard_bf16_offload"
    assert rec_inc["host_ram_budget"]["fits"] is False
    # Stopped incrementally mid-build rather than encoding all experts across the module!
    assert 0 < encode_calls[0] < total_expert_tensors
    assert len(moe_suika._DEVICE_PERM_CACHE) == 0
    expert_offload.unpin_offloaded_experts(heavy)

    # 2) Fail-closed pagemap reads: OSError or short pread MUST return None and trigger CRC32 fallback (never clean!).
    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    mod0 = hooked.model.layers[0].mlp.experts

    if expert_offload._soft_dirty_tracking_available():
        for fail_kind in ("oserror", "short_read"):
            pre_data = mod0._parameters["down_proj"].data
            expert_offload.enable_moe_suika_offload(
                hooked,
                phase="phase4",
                mode="compact",
                verify_on_forward=False,
                total_vram_bytes=2 * gib,
                headroom_bytes=64 * 1024**2,
                kv_cache_bytes=0,
                available_host_ram_bytes=4 * gib,
                host_headroom_bytes=64 * 1024**2,
            )
            st0 = mod0._ablator_moe_suika
            assert st0._soft_dirty_armed is True
            with torch.no_grad():
                for eid in range(pre_data.shape[0]):
                    pre_data[eid, 0, 1] += 0.5
            with monkeypatch.context() as mp:
                if fail_kind == "oserror":
                    mp.setattr(os, "pread", lambda fd, n, off: (_ for _ in ()).throw(OSError("EIO")))
                else:
                    mp.setattr(os, "pread", lambda fd, n, off: b"\x00")
                assert expert_offload._pages_have_soft_dirty(1, 1) is None
                # Forward MUST NOT trust unreadable pagemap as clean -> falls back to CRC32 and catches the edit!
                with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
                    _logits(hooked, ids)

    # 3) Sticky-dirty pinned memory (e.g. PYTORCH_CUDA_ALLOC_CONF=pinned_use_cuda_host_register:True where clear_refs
    # leaves soft-dirty bit 55 set): probe MUST charge CRC32 INSIDE probe_suika_codec_mode AND arming MUST leave
    # _soft_dirty_armed=False!
    if expert_offload._soft_dirty_tracking_available():
        in_probe_sticky = [False]
        crc_probe_calls = [0]
        real_crc = expert_offload._expert_u16_crc32
        real_probe = moe_suika.probe_suika_codec_mode

        def _count_sticky_crc(t):
            if in_probe_sticky[0]:
                crc_probe_calls[0] += 1
            return real_crc(t)

        def _wrapped_probe_sticky(*args, **kwargs):
            in_probe_sticky[0] = True
            try:
                return real_probe(*args, **kwargs)
            finally:
                in_probe_sticky[0] = False

        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "is_pinned", lambda self: True)
            mp.setattr(expert_offload, "_pages_have_soft_dirty", lambda p0, npages: True)
            mp.setattr(expert_offload, "_expert_u16_crc32", _count_sticky_crc)
            mp.setattr(moe_suika, "probe_suika_codec_mode", _wrapped_probe_sticky)
            rec_sticky = expert_offload.enable_moe_suika_offload(
                hooked,
                phase="phase4",
                mode="auto",
                require_net_speedup=False,
                verify_on_forward=False,
                pcie_bandwidth_bps=10_000_000_000.0,
                measure_decode_fn=lambda fmt, enc, draft: 1e-8,
                total_vram_bytes=2 * gib,
                headroom_bytes=64 * 1024**2,
                kv_cache_bytes=0,
                available_host_ram_bytes=4 * gib,
                host_headroom_bytes=64 * 1024**2,
            )
            assert rec_sticky["enabled"] is True
            assert crc_probe_calls[0] == 3
            assert mod0._ablator_moe_suika._soft_dirty_armed is False
            assert mod0._ablator_moe_suika not in expert_offload._ACTIVE_SUIKA_STATES
        expert_offload.disable_moe_suika_offload(hooked)

    expert_offload.unpin_offloaded_experts(hooked)

    # 4) Scoped rollback in pin_offloaded_experts: when layer 0 is ALREADY pinned (with hot pool + anchor + policy)
    # and layer 1 is newly pinned with an injected MoE-Suika activation failure, ONLY layer 1 is rolled back,
    # weights_map entries are restored to their exact original tensors, AND promote_offloaded_non_experts never runs!
    plain_sc = _tiny_bf16_moe(dtype=torch.bfloat16)
    ref_sc = _logits(plain_sc, ids)
    scoped = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(scoped, execution_device=torch.device("cpu"))
    # First pin ONLY layer 0 by temporarily detaching layer 1's offload hook during the first pin call.
    m0 = scoped.model.layers[0].mlp.experts
    m1 = scoped.model.layers[1].mlp.experts
    l1_hook = m1._hf_hook
    orig_l1_down_t, _, _ = expert_offload._read(l1_hook.weights_map, "down_proj")
    delattr(m1, "_hf_hook")
    expert_offload.pin_offloaded_experts(scoped, pin=False, promote_non_experts=False)
    m1._hf_hook = l1_hook
    expert_offload.populate_anchor_slots(scoped, anchor_expert_ids={m0: 0})
    expert_offload.populate_hot_experts(scoped, counts={m0: [0, 10, 9, 0, 0, 0, 0, 0]}, max_bytes=1024 * 1024)
    prior_hot = m0._ablator_hot
    prior_anchor = m0._ablator_anchor
    prior_staging = m0._ablator_staging
    prior_pools = scoped._ablator_staging_pools
    prior_policy = scoped._ablator_offload_policy

    promote_calls = [0]
    patch_calls = [0]
    real_promote = expert_offload.promote_offloaded_non_experts
    real_patch = expert_offload.patch_offload_hooks

    def _counting_promote(*args, **kwargs):
        promote_calls[0] += 1
        return real_promote(*args, **kwargs)

    def _counting_patch(*args, **kwargs):
        patch_calls[0] += 1
        return real_patch(*args, **kwargs)

    # 4a) Activation failure during enable_moe_suika_offload rolls back layer 1 without promoting non-experts or patching hooks!
    with monkeypatch.context() as mp:
        mp.setattr(expert_offload, "promote_offloaded_non_experts", _counting_promote)
        mp.setattr(expert_offload, "patch_offload_hooks", _counting_patch)
        mp.setattr(
            expert_offload,
            "enable_moe_suika_offload",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("injected scoped failure")),
        )
        with pytest.raises(RuntimeError, match="injected scoped failure"):
            expert_offload.pin_offloaded_experts(
                scoped, pin=False, promote_non_experts=True, moe_suika=True, phase="phase4"
            )

    assert promote_calls[0] == 0
    assert patch_calls[0] == 0
    assert hasattr(m0, "_ablator_pinned")
    assert m0._ablator_hot is prior_hot
    assert m0._ablator_anchor is prior_anchor
    assert m0._ablator_staging is prior_staging
    assert scoped._ablator_staging_pools is prior_pools
    assert scoped._ablator_offload_policy is prior_policy
    assert not hasattr(m1, "_ablator_pinned")
    assert hasattr(m1, "_hf_hook")
    assert expert_offload._read(m1._hf_hook.weights_map, "down_proj")[0] is orig_l1_down_t
    assert torch.equal(_logits(scoped, ids), ref_sc)

    # 4b) Failure during commit phase (_arm_soft_dirty_tracking) ALSO cleanly rolls back Suika on layer 0 + layer 1!
    with monkeypatch.context() as mp:
        mp.setattr(expert_offload, "promote_offloaded_non_experts", _counting_promote)
        mp.setattr(expert_offload, "patch_offload_hooks", _counting_patch)
        mp.setattr(
            expert_offload,
            "_arm_soft_dirty_tracking",
            lambda states: (_ for _ in ()).throw(RuntimeError("injected commit failure")),
        )
        with pytest.raises(RuntimeError, match="injected commit failure"):
            expert_offload.pin_offloaded_experts(
                scoped,
                pin=False,
                promote_non_experts=True,
                moe_suika=True,
                phase="phase4",
                moe_suika_kwargs={
                    "mode": "compact",
                    "total_vram_bytes": 2 * gib,
                    "headroom_bytes": 64 * 1024**2,
                    "kv_cache_bytes": 0,
                    "available_host_ram_bytes": 4 * gib,
                    "host_headroom_bytes": 64 * 1024**2,
                },
            )

    assert promote_calls[0] == 0
    assert patch_calls[0] == 0
    assert getattr(m0, "_ablator_moe_suika", None) is None
    assert not isinstance(m0._parameters["down_proj"].data, expert_offload._Phase4MutationGuardTensor)
    assert hasattr(m0, "_ablator_pinned")
    assert not hasattr(m1, "_ablator_pinned")
    assert hasattr(m1, "_hf_hook")
    assert expert_offload._read(m1._hf_hook.weights_map, "down_proj")[0] is orig_l1_down_t
    assert torch.equal(_logits(scoped, ids), ref_sc)
    expert_offload.unpin_offloaded_experts(scoped)

    # 5) Invalid non-expert promotion arguments/env fail upfront BEFORE pinning or encoding any MoE-Suika expert!
    bad_prom = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(bad_prom, execution_device=torch.device("cpu"))
    enc_bad_prom = [0]

    def _forbid_encode(*args, **kwargs):
        enc_bad_prom[0] += 1
        raise AssertionError("must not encode MoE-Suika experts when promotion args are invalid")

    with monkeypatch.context() as mp:
        mp.setattr(moe_suika, "encode_bf16_residual", _forbid_encode)
        with pytest.raises(ValueError, match="max_bytes"):
            expert_offload.pin_offloaded_experts(
                bad_prom,
                pin=False,
                promote_non_experts=True,
                non_expert_max_bytes=-1,
                moe_suika=True,
                phase="phase4",
            )
        mp.setenv(expert_offload.NON_EXPERT_RESERVE_MB_ENV, "not_an_int")
        with pytest.raises(ValueError, match=expert_offload.NON_EXPERT_RESERVE_MB_ENV):
            expert_offload.pin_offloaded_experts(
                bad_prom,
                pin=False,
                promote_non_experts=True,
                moe_suika=True,
                phase="phase4",
            )
    assert enc_bad_prom[0] == 0
    assert expert_offload._iter_pinned_modules(bad_prom) == []
    assert not hasattr(bad_prom, "_ablator_moe_suika_record")

    # 6) Newly offloaded candidate expert with trainable backing tensor (requires_grad=True in weights_map)
    # MUST be rejected by Phase-4 boundary check BEFORE pinning replaces it with requires_grad=False!
    m_trainable = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(m_trainable, execution_device=torch.device("cpu"))
    tr_ex = m_trainable.model.layers[0].mlp.experts
    tr_wmap = tr_ex._hf_hook.weights_map
    tr_t, tr_d, tr_k = expert_offload._read(tr_wmap, "down_proj")
    tr_d[tr_k] = tr_t.detach().clone().requires_grad_(True)
    with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError, match="offloaded expert parameter.*requires_grad=True"):
        expert_offload.pin_offloaded_experts(m_trainable, pin=False, moe_suika=True, phase="phase4")
    assert expert_offload._iter_pinned_modules(m_trainable) == []
    assert tr_d[tr_k].requires_grad is True

    # 7) Partial offload (layer 0 resident with AlignDevicesHook(offload=False) & default requires_grad=True,
    # layer 1 cpu_offloaded) MUST pass Phase-4 boundary, pin+enable, and benchmark cleanly (never falsely
    # rejecting resident experts or triggering disk reads on disk-offloaded weights_map loaders)!
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    partial_ref = _tiny_bf16_moe(dtype=torch.bfloat16)
    ref_partial_logits = _logits(partial_ref, ids)
    partial_m = _tiny_bf16_moe(dtype=torch.bfloat16)
    # Keep layer 0 resident with AlignDevicesHook(offload=False) & PyTorch default requires_grad=True!
    add_hook_to_module(partial_m.model.layers[0].mlp.experts, AlignDevicesHook(execution_device="cpu", offload=False))
    assert partial_m.model.layers[0].mlp.experts.down_proj.requires_grad is True
    # Offload ONLY layer 1!
    cpu_offload(partial_m.model.layers[1], execution_device=torch.device("cpu"))
    assert moe_suika.check_phase4_boundary(phase="phase4", model=partial_m)["allowed"] is True
    pin_partial = expert_offload.pin_offloaded_experts(
        partial_m,
        pin=False,
        moe_suika=True,
        phase="phase4",
        moe_suika_kwargs={
            "mode": "compact",
            "total_vram_bytes": 2 * gib,
            "headroom_bytes": 64 * 1024**2,
            "kv_cache_bytes": 0,
            "available_host_ram_bytes": 4 * gib,
            "host_headroom_bytes": 64 * 1024**2,
        },
    )
    assert pin_partial["modules"] == 1
    assert pin_partial["moe_suika"]["enabled"] is True
    assert torch.equal(_logits(partial_m, ids), ref_partial_logits)
    audit_partial = moe_suika.benchmark_moe_suika_vs_baseline(
        partial_m,
        ids,
        phase="phase4",
        mode="compact",
        total_vram_bytes=2 * gib,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * gib,
        host_headroom_bytes=64 * 1024**2,
        warmup_iters=0,
        benchmark_iters=1,
    )
    assert audit_partial["parity"]["passed"] is True
    expert_offload.unpin_offloaded_experts(partial_m)

    # Disk-offloaded OffloadedWeightsLoader (not in in-memory state_dict) MUST NOT invoke __getitem__ disk I/O!
    disk_m = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(disk_m, execution_device=torch.device("cpu"))
    disk_ex = disk_m.model.layers[0].mlp.experts
    disk_reads = [0]

    class _FakeDiskWeightsMap:
        def __init__(self) -> None:
            self.prefix = "model.layers.0.mlp.experts."
            self.state_dict: dict[str, torch.Tensor] = {}

        def __getitem__(self, key: str):
            disk_reads[0] += 1
            raise AssertionError("check_phase4_boundary must not trigger disk I/O on disk-offloaded weights")

    disk_ex._hf_hook.weights_map = _FakeDiskWeightsMap()
    assert moe_suika.check_phase4_boundary(phase="phase4", model=disk_m)["allowed"] is True
    assert disk_reads[0] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU (conftest masks CUDA on CPU CI)")
def test_cuda_real_bf16_moe_suika_probe_and_actual_h2d_reduction():
    """Real CUDA GPU verification: compressed-payload-only H2D, GPU-resident W4 draft, and bit-exact BF16 logits."""
    device = torch.device("cuda:0")
    probe = moe_suika.probe_suika_codec_mode(
        sample_shape=(256, 256),
        layout="marlin_g128",
        cache_hit_rate_h0=0.4,
        device=device,
    )
    assert probe.bit_exact_verified is True
    assert probe.decode_backend == "torch_cuda"
    assert probe.pcie_bandwidth_source.startswith("measured_cuda_h2d")
    assert probe.pcie_bandwidth_bps > 0

    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(31)).to(device)
    plain = _tiny_bf16_moe(dtype=torch.bfloat16).to(device)
    ref_logits = _logits(plain, ids)

    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=device)
    expert_offload.pin_offloaded_experts(hooked, pin=True)
    assert torch.equal(_logits(hooked, ids), ref_logits)

    audit = moe_suika.benchmark_moe_suika_vs_baseline(
        hooked,
        ids,
        phase="phase4",
        layout="marlin_g128",
        mode="compact",
        warmup_iters=1,
        benchmark_iters=2,
    )
    assert audit["draft_residency"] == "cuda"
    assert audit["decode_backend"] == "torch_cuda"
    assert audit["h2d_transfer"]["measurement"] == "actual_cuda_h2d_bytes"
    assert audit["h2d_transfer"]["reduction_ratio"] > 0.30
    assert audit["parity"]["passed"] is True
    assert audit["parity"]["logits_bitwise_equal"] is True

    # Verify real CUDA cudaHostRegister failure (error 712) clears sticky error and succeeds cleanly!
    cudart = torch.cuda.cudart()
    real_reg = cudart.cudaHostRegister
    failed_once = [False]

    def _fail_first_reg(ptr, nbytes, flags):
        if not failed_once[0]:
            failed_once[0] = True
            # Trigger real CUDA error 712 by registering ptr twice!
            e1 = real_reg(ptr, nbytes, flags)
            assert int(e1) == 0
            e2 = real_reg(ptr, nbytes, flags)
            cudart.cudaHostUnregister(ptr)
            return e2
        return real_reg(ptr, nbytes, flags)

    orig_cudart = torch.cuda.cudart

    class _WrappedCudart:
        def cudaHostRegister(self, ptr, nbytes, flags):
            return _fail_first_reg(ptr, nbytes, flags)

        def cudaHostUnregister(self, ptr):
            return cudart.cudaHostUnregister(ptr)

        def __getattr__(self, name: str):
            return getattr(cudart, name)

    torch.cuda.cudart = lambda: _WrappedCudart()
    try:
        rec_fb = expert_offload.enable_moe_suika_offload(
            hooked, phase="phase4", layout="marlin_g128", mode="compact", verify_sha256=True
        )
        assert rec_fb["enabled"] is True and failed_once[0] is True
        assert torch.equal(_logits(hooked, ids), ref_logits)
    finally:
        torch.cuda.cudart = orig_cudart

    expert_offload.unpin_offloaded_experts(hooked)


def test_phase4_moe_suika_zero_picked_avoids_full_expert_allocation(monkeypatch):
    """#1506: _moe_suika_routed_forward short-circuits when n_picked == 0 without allocating
    full (num_experts, ...) buffers, while still preserving exact shape/dtype/device."""
    hooked = _tiny_bf16_moe(num_experts=6, num_hidden_layers=1)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False, promote_non_experts=False)
    rec = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        layout="marlin_g128",
        mode="compact",
        verify_sha256=False,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        available_host_ram_bytes=4 * 1024**3,
        host_headroom_bytes=64 * 1024**2,
    )
    assert rec["enabled"] is True

    experts = hooked.model.layers[0].mlp.experts
    num_experts = experts.num_experts
    real_empty = expert_offload.torch.empty
    real_zeros = expert_offload.torch.zeros

    def _forbid_full_expert_alloc(fn):
        def _wrapped(*args, **kwargs):
            shape = args[0] if args and isinstance(args[0], (tuple, list)) else args
            if shape and isinstance(shape[0], int) and shape[0] == num_experts and len(shape) >= 2:
                raise AssertionError(f"Unexpected full-expert allocation of shape {tuple(shape)} when n_picked==0")
            return fn(*args, **kwargs)
        return _wrapped

    monkeypatch.setattr(expert_offload.torch, "empty", _forbid_full_expert_alloc(real_empty))
    monkeypatch.setattr(expert_offload.torch, "zeros", _forbid_full_expert_alloc(real_zeros))

    try:
        with torch.no_grad():
            h_empty = torch.empty(0, 32, dtype=torch.bfloat16)
            out_empty = experts(
                h_empty,
                torch.empty(0, 2, dtype=torch.long),
                torch.empty(0, 2, dtype=torch.bfloat16),
            )
            assert out_empty.shape == (0, 32) and out_empty.dtype == torch.bfloat16

            h_masked = torch.randn(2, 32, dtype=torch.bfloat16)
            out_masked = experts(
                h_masked,
                torch.full((2, 2), num_experts, dtype=torch.long),
                torch.ones(2, 2, dtype=torch.bfloat16),
            )
            assert out_masked.shape == (2, 32) and out_masked.dtype == torch.bfloat16
            assert torch.equal(out_masked, torch.zeros_like(h_masked))
    finally:
        expert_offload.unpin_offloaded_experts(hooked)
