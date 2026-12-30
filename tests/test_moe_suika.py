"""Comprehensive tests for MoE-Suika lossless BF16 Phase-4 offload (issue #1416, arXiv:2612.32217).

Covers:
1. Exhaustive 16-bit bit-exact roundtrip across ALL 65,536 BF16 bit patterns (0x0000..0xFFFF) including
   +0.0, -0.0, all positive/negative subnormals, normals, +Inf, -Inf, and all signaling/quiet NaN payloads,
   across BOTH Compact & Parallel formats and BOTH Marlin group-128 & GGUF Q4_0 group-32 permutations pi(i).
2. Non-divisible shapes, empty tensors, numpy uint16 / structured BF16 / torch.bfloat16 inputs, and adversarial
   W4 drafts (mismatched codes, NaN/Inf/negative/subnormal scales).
3. Bijective storage permutation verification for Marlin group-128 (16x64 + lop3) and GGUF Q4_0 group-32.
4. Compression ratio (bpw) verification on realistic Gaussian / LLM BF16 expert weights (Compact < Parallel < 16).
5. Offline sidecar save/load roundtrip and strict SHA-256 tamper / mismatch detection.
6. Startup probe R_io = (1 - h0) * b_C / (B_PCIe * t_C) auto-selection across PCIe Gen5 x16, long-context
   16K-32K KV cache regimes, boundary R_io == 1.0, and invalid input validation.
7. Strict Phase-4-only boundary guard (4 barriers) and VRAM budget guard with standard BF16 offload fallback.
8. End-to-end expert_offload.py integration (CPU + CUDA) and manifest.yaml audit recording.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from accelerate import cpu_offload
from transformers import AutoModelForCausalLM

from ablator import expert_offload, moe_suika
from ablator import manifest as manifest_mod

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
# 1. Exhaustive 65,536 BF16 Bit-Pattern Exactness (Compact & Parallel x Marlin & GGUF)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["compact", "parallel"])
@pytest.mark.parametrize("layout", ["marlin_g128", "gguf_q4_0_g32"])
def test_exhaustive_all_65536_bf16_bit_patterns_exact_roundtrip(fmt: str, layout: str):
    """Every single one of the 65,536 possible 16-bit BF16 words roundtrips with 0-bit error."""
    all_u16 = np.arange(65536, dtype=np.uint16)

    # 1) 1D torch.bfloat16 view (covers +0.0, -0.0, all 254 subnormals, all normals, +-Inf, all 254 NaN payloads).
    t_bf16 = torch.from_numpy(all_u16.copy()).view(torch.bfloat16)
    encoded, draft = moe_suika.encode_bf16_residual(t_bf16, fmt=fmt, layout=layout, tensor_name="all_65536_1d")
    restored_t = moe_suika.restore_bf16_tensor(encoded, draft, verify_sha256=True)
    assert restored_t.dtype == torch.bfloat16
    assert restored_t.shape == t_bf16.shape
    restored_u16 = restored_t.view(torch.uint16).numpy()
    assert np.array_equal(restored_u16, all_u16)

    # Explicitly assert critical special bit patterns preserved identically.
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
    """Non-divisible 1D/2D/3D shapes and empty tensors roundtrip bit-exactly with mixed specials."""
    numel = int(np.prod(shape)) if shape else 1
    rng = np.random.default_rng(2026 + numel)
    if numel == 0:
        arr = np.empty(shape, dtype=np.uint16)
    else:
        # Mix realistic normal BF16 values with explicit special patterns.
        vals = (rng.standard_normal(numel).astype(np.float32) * 0.05)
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


def test_structured_numpy_bf16_input_and_unsupported_dtype_rejection():
    """Accepts raw uint16 and 2-byte structured BF16 numpy views while refusing lossy/wrong dtypes."""
    raw = np.array([0x3F80, 0xBF80, 0x8000, 0x7F83, 0x0005, 0xFF80], dtype=np.uint16)
    struct_arr = np.empty(raw.shape, dtype=[("bf16", "<u2")])
    struct_arr["bf16"] = raw

    enc, draft = moe_suika.encode_bf16_residual(struct_arr, fmt="compact", layout="gguf_q4_0_g32")
    rec = moe_suika.restore_bf16_u16(enc, draft, verify_sha256=True)
    assert np.array_equal(rec, raw)

    # Refuse float32, float16, int16 so callers never accidentally reinterpret non-BF16 bits.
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
def test_adversarial_mismatched_draft_still_lossless_via_escape(fmt: str):
    """Even under corrupted/stale/NaN/negative/zero W4 draft scales and random codes, codec stays 100% lossless."""
    rng = np.random.default_rng(77)
    w_bf16 = torch.from_numpy((rng.standard_normal((32, 64)) * 0.03).astype(np.float32)).to(torch.bfloat16)
    orig_u16 = w_bf16.view(torch.uint16).numpy().copy()

    # Construct an adversarial W4Draft with random Q and pathological scales (NaN, Inf, -0, subnormal, negative, max).
    bad_q = rng.integers(0, 16, size=orig_u16.size, dtype=np.uint8)
    packed_q = moe_suika._pack_4bit(bad_q)
    n_groups = (orig_u16.size + 127) // 128
    bad_scales = np.array(
        [0x0000, 0x8000, 0x0001, 0x7F80, 0xFF80, 0x7FC1, 0x7F7F, 0xBF80] * ((n_groups + 7) // 8),
        dtype="<u2",
    )[:n_groups]
    bad_draft = moe_suika.W4Draft(
        layout="marlin_g128",
        group_size=128,
        scale_dtype="bf16",
        shape=orig_u16.shape,
        numel=orig_u16.size,
        packed_q=packed_q,
        scales_u16=bad_scales,
        draft_sha256=moe_suika._compute_draft_sha256(
            layout="marlin_g128",
            group_size=128,
            scale_dtype="bf16",
            shape=orig_u16.shape,
            packed_q=packed_q,
            scales_u16=bad_scales,
        ),
    )

    enc, _ = moe_suika.encode_bf16_residual(w_bf16, bad_draft, fmt=fmt, layout="marlin_g128")
    rec = moe_suika.restore_bf16_u16(enc, bad_draft, verify_sha256=True)
    assert np.array_equal(rec, orig_u16)


# ---------------------------------------------------------------------------
# 2. Storage Permutation pi(i) Bijection & Backend Layout Authenticity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["marlin_g128", "gguf_q4_0_g32"])
@pytest.mark.parametrize("shape", [(0,), (1,), (32,), (128,), (17, 65), (32, 128), (4, 16, 64)])
def test_storage_permutation_bijection_roundtrip(layout: str, shape: tuple[int, ...]):
    sp = moe_suika.build_storage_permutation(shape, layout)
    assert sp.verify_bijection()
    n = sp.numel
    x = np.arange(n, dtype=np.int64)
    stored = sp.to_storage(x)
    restored = sp.to_logical(stored)
    assert np.array_equal(restored, x)
    if n >= 32:
        # Both Marlin and GGUF Q4_0 permutations are genuinely non-trivial.
        assert not np.array_equal(stored, x)


def test_gguf_q4_0_storage_matches_llamacpp_block_q4_0_nibble_layout():
    """Verify GGUF Q4_0 packs logical 0..15 into low nibbles and 16..31 into high nibbles of bytes 0..15."""
    sp = moe_suika.build_storage_permutation((32,), "gguf_q4_0_g32")
    q_logical = np.arange(32, dtype=np.uint8) % 16
    q_storage = sp.to_storage(q_logical)
    packed = np.frombuffer(moe_suika._pack_4bit(q_storage), dtype=np.uint8)
    assert packed.size == 16
    for j in range(16):
        lo_nib = int(packed[j] & 0x0F)
        hi_nib = int((packed[j] >> 4) & 0x0F)
        assert lo_nib == int(q_logical[j])
        assert hi_nib == int(q_logical[j + 16])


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
# 4. Offline Sidecar Save/Load & SHA-256 Tamper Detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["compact", "parallel"])
@pytest.mark.parametrize("layout", ["marlin_g128", "gguf_q4_0_g32"])
def test_sidecar_save_load_roundtrip_and_tamper_detection(tmp_path: Path, fmt: str, layout: str):
    gen = torch.Generator().manual_seed(99)
    w_bf16 = (torch.randn((64, 128), generator=gen, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    sc_path = tmp_path / f"expert_{fmt}_{layout}.suika"

    encoded, draft, save_meta = moe_suika.generate_offline_sidecar(
        w_bf16,
        sc_path,
        fmt=fmt,
        layout=layout,
        tensor_name="layers.0.mlp.experts.gate_up_proj[0]",
        verify_roundtrip=True,
    )
    assert sc_path.is_file()
    assert save_meta["format"] == fmt
    assert save_meta["layout"] == layout
    assert save_meta["group_size"] == moe_suika.LAYOUT_GROUP_SIZES[layout]
    assert save_meta["raw_bf16_sha256"] == encoded.raw_bf16_sha256
    assert save_meta["compressed_bytes"] == len(encoded.payload)

    loaded = moe_suika.load_sidecar(sc_path, verify_payload_sha256=True)
    assert loaded == encoded
    restored = moe_suika.restore_bf16_tensor(loaded, draft, verify_sha256=True)
    assert torch.equal(restored.view(torch.uint16), w_bf16.view(torch.uint16))

    # 1) On-disk 1-bit payload tamper detected by load_sidecar().
    tampered_path = tmp_path / f"tampered_{fmt}_{layout}.suika"
    raw_file = bytearray(sc_path.read_bytes())
    raw_file[-1] ^= 0x01
    tampered_path.write_bytes(bytes(raw_file))
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="SHA-256"):
        moe_suika.load_sidecar(tampered_path, verify_payload_sha256=True)

    # 2) Even if payload_sha256 is bypassed on load, restore_bf16_u16 catches bit-flip via raw_bf16_sha256!
    loaded_unchecked = moe_suika.load_sidecar(tampered_path, verify_payload_sha256=False)
    # Recompute payload_sha256 to simulate an attacker modifying payload + payload_sha256 but not raw_bf16_sha256.
    forged = dataclasses.replace(
        loaded_unchecked,
        payload_sha256=moe_suika.hashlib.sha256(loaded_unchecked.payload).hexdigest(),
    )
    with pytest.raises(moe_suika.MoESuikaIntegrityError):
        moe_suika.restore_bf16_u16(forged, draft, verify_sha256=True)

    # 3) Mismatched draft (different weights / layout) rejected cleanly.
    other_w = (torch.randn((64, 128), generator=torch.Generator().manual_seed(100)) * 0.02).to(torch.bfloat16)
    other_draft = moe_suika.quantize_w4_draft(other_w, layout=layout)
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="digest mismatch"):
        moe_suika.restore_bf16_u16(loaded, other_draft, verify_sha256=True)

    # 4) Bad magic / truncated file rejected cleanly.
    bad_magic = tmp_path / "bad_magic.suika"
    bad_magic.write_bytes(b"BADMAGIC" + b"\x00" * 32)
    with pytest.raises(moe_suika.MoESuikaIntegrityError, match="magic"):
        moe_suika.load_sidecar(bad_magic)


# ---------------------------------------------------------------------------
# 5. Startup Probe R_io Auto-Selection (Eq.6-7)
# ---------------------------------------------------------------------------


def test_compute_r_io_and_mode_selection_regimes():
    """Verify Eq.6-7 R_io across boundary == 1.0, PCIe Gen5 x16 -> Parallel, and long-context -> Compact."""
    # Exact formula check.
    r = moe_suika.compute_r_io(
        cache_hit_rate_h0=0.5,
        compact_bytes_per_expert=4_000_000.0,
        pcie_bandwidth_bps=20_000_000_000.0,
        compact_decode_seconds=50e-6,
    )
    assert r == pytest.approx((0.5 * 4e6) / (20e9 * 50e-6))
    assert r == pytest.approx(2.0)

    # Exact boundary R_io == 1.0 -> MUST select compact.
    sel_boundary = moe_suika.select_suika_mode(
        cache_hit_rate_h0=0.5,
        compact_bytes_per_expert=2_000_000.0,
        pcie_bandwidth_bps=20_000_000_000.0,
        compact_decode_seconds=50e-6,
    )
    assert sel_boundary.r_io == pytest.approx(1.0)
    assert sel_boundary.mode == "compact"
    assert sel_boundary.regime == "io_bound"

    # Just below 1.0 -> MUST select parallel.
    sel_just_below = moe_suika.select_suika_mode(
        cache_hit_rate_h0=0.5001,
        compact_bytes_per_expert=2_000_000.0,
        pcie_bandwidth_bps=20_000_000_000.0,
        compact_decode_seconds=50e-6,
    )
    assert sel_just_below.r_io < 1.0
    assert sel_just_below.mode == "parallel"
    assert sel_just_below.regime == "decode_bound"

    # High-bandwidth PCIe Gen5 x16 (~56 GB/s) with moderate cache hit rate (h0=0.75) -> Parallel wins
    # (prevents Compact from losing to DFloat11/Parallel on Gen5 x16!).
    sel_gen5 = moe_suika.select_suika_mode(
        cache_hit_rate_h0=0.75,
        compact_bytes_per_expert=6_000_000.0,
        pcie_bandwidth_bps=56_000_000_000.0,
        compact_decode_seconds=47.4e-6,
    )
    assert sel_gen5.r_io < 1.0
    assert sel_gen5.mode == "parallel"

    # Long-context 16K-32K: expanding KV shrinks GPU expert cache slots, lowering h0 -> pushes R_io >= 1 -> Compact!
    total_vram = 24 * 1024**3
    fixed_res = int(18.4 * 1024**3)
    total_exp_cache = 8 * 1024**3
    h0_short = moe_suika.estimate_long_context_cache_hit_rate(
        total_vram_bytes=total_vram,
        fixed_resident_bytes=fixed_res,
        kv_cache_bytes=int(0.5 * 1024**3),  # short context
        total_expert_bytes=total_exp_cache,
    )
    h0_long = moe_suika.estimate_long_context_cache_hit_rate(
        total_vram_bytes=total_vram,
        fixed_resident_bytes=fixed_res,
        kv_cache_bytes=int(4.5 * 1024**3),  # long 16K-32K context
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
    "kwargs",
    [
        {"cache_hit_rate_h0": -0.01, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5},
        {"cache_hit_rate_h0": 1.01, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5},
        {"cache_hit_rate_h0": float("nan"), "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5},
        {"cache_hit_rate_h0": True, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5},
        {"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": 0, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5},
        {"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": -10, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 1e-5},
        {"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 0, "compact_decode_seconds": 1e-5},
        {"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": float("inf"), "compact_decode_seconds": 1e-5},
        {"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": 0},
        {"cache_hit_rate_h0": 0.5, "compact_bytes_per_expert": 100, "pcie_bandwidth_bps": 1e9, "compact_decode_seconds": -1e-5},
    ],
)
def test_compute_r_io_rejects_invalid_inputs(kwargs: dict):
    with pytest.raises(ValueError):
        moe_suika.compute_r_io(**kwargs)


def test_startup_probe_harness_switches_between_compact_and_parallel():
    """Startup probe runs fast, verifies bit-exactness, and switches mode cleanly across regimes."""
    # Slow PCIe + fast decode -> Compact
    res_compact = moe_suika.probe_suika_codec_mode(
        sample_shape=(128, 128),
        layout="marlin_g128",
        cache_hit_rate_h0=0.2,
        pcie_bandwidth_bps=12_000_000_000.0,
        measure_decode_fn=lambda fmt, enc, draft: 1e-6 if fmt == "compact" else 0.5e-6,
    )
    assert res_compact.bit_exact_verified is True
    assert res_compact.selected_mode == "compact"
    assert res_compact.r_io >= 1.0
    assert res_compact.compact_bpw < res_compact.parallel_bpw < 16.0
    assert res_compact.probe_elapsed_seconds < 5.0
    d = res_compact.to_dict()
    assert d["selected_mode"] == "compact" and d["bit_exact_verified"] is True

    # Fast PCIe Gen5 + high hit rate + slower compact decode -> Parallel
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


# ---------------------------------------------------------------------------
# 6. Strict Phase-4-Only Boundary Guard & VRAM Budget Guard
# ---------------------------------------------------------------------------


def test_phase4_boundary_guard_enforces_4_barriers():
    ok = moe_suika.require_phase4_boundary(phase="phase4")
    assert ok["allowed"] is True
    assert len(ok["barriers"]) == 4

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
        assert len(exc_info.value.barriers) == 4
        msg = str(exc_info.value)
        assert "gate_up_proj" in msg and "18.4 GiB" in msg and "Phase 4" in msg


def test_vram_budget_guard_30b_scenario_and_fallback():
    gib = 1024**3
    # 30B-class MoE: W4 draft + trunk = 18.4 GiB, long-context KV = 3.0 GiB, headroom = 1.0 GiB -> 22.4 GiB required.
    fit_24g = moe_suika.check_moe_suika_vram_budget(
        total_vram_bytes=24 * gib,
        w4_draft_bytes=int(14.4 * gib),
        trunk_bytes=4 * gib,
        kv_cache_bytes=3 * gib,
        headroom_bytes=1 * gib,
    )
    assert fit_24g["fits"] is True
    assert fit_24g["allow_auto_enable"] is True
    assert fit_24g["recommended_mode"] == "moe_suika"
    assert fit_24g["fallback_mode"] is None
    assert fit_24g["margin_bytes"] > 0

    # Same 30B model on 16 GiB GPU -> cleanly falls back to standard BF16 offload!
    no_fit_16g = moe_suika.check_moe_suika_vram_budget(
        total_vram_bytes=16 * gib,
        w4_draft_bytes=int(14.4 * gib),
        trunk_bytes=4 * gib,
        kv_cache_bytes=3 * gib,
        headroom_bytes=1 * gib,
    )
    assert no_fit_16g["fits"] is False
    assert no_fit_16g["allow_auto_enable"] is False
    assert no_fit_16g["recommended_mode"] == "standard_bf16_offload"
    assert no_fit_16g["fallback_mode"] == "standard_bf16_offload"
    assert no_fit_16g["margin_bytes"] < 0
    assert "exceeds" in no_fit_16g["reason"]

    # Long-context KV overflow on 24 GiB GPU (e.g., 6 GiB KV) -> clean fallback.
    kv_overflow = moe_suika.check_moe_suika_vram_budget(
        total_vram_bytes=24 * gib,
        w4_draft_bytes=int(14.4 * gib),
        trunk_bytes=4 * gib,
        kv_cache_bytes=6 * gib,
        headroom_bytes=1 * gib,
    )
    assert kv_overflow["fits"] is False
    assert kv_overflow["fallback_mode"] == "standard_bf16_offload"


# ---------------------------------------------------------------------------
# 7. End-to-End expert_offload.py Integration & Manifest Audit Recording
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["marlin_g128", "gguf_q4_0_g32"])
@pytest.mark.parametrize("mode", ["compact", "parallel"])
def test_expert_offload_phase4_integration_bit_exact_logits_and_h2d_reduction(
    tmp_path: Path, layout: str, mode: str
):
    """Phase-4 MoE-Suika integrates into expert_offload.py with 100% bitwise logit equality & H2D savings."""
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

    # 2) Tight VRAM budget triggers clean fallback to standard BF16 offload.
    fb = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        layout=layout,
        mode=mode,
        total_vram_bytes=1024,  # intentionally too small
        headroom_bytes=512,
        enforce_vram_budget=True,
    )
    assert fb["enabled"] is False
    assert fb["fallback_mode"] == "standard_bf16_offload"
    assert torch.equal(_logits(hooked, ids), ref_logits)

    # 3) Enable in Phase 4 with sufficient VRAM budget & sidecar persistence.
    sc_dir = tmp_path / f"sidecars_{layout}_{mode}"
    rec = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        layout=layout,
        mode=mode,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
        sidecar_dir=sc_dir,
        verify_sha256=True,
    )
    assert rec["enabled"] is True
    assert rec["selected_mode"] == mode
    assert rec["modules"] == 2
    assert rec["experts_encoded"] == 2 * 2 * 8  # 2 layers * 2 fused params * 8 experts
    assert rec["experts_verified"] == rec["experts_encoded"]
    assert rec["sha256_all_match"] is True
    assert rec["saved_sidecars"] == rec["experts_encoded"]
    assert len(list(sc_dir.glob("*.suika"))) == rec["experts_encoded"]

    # Forward produces 100% bit-for-bit identical BF16 logits!
    suika_logits = _logits(hooked, ids)
    assert torch.equal(suika_logits, ref_logits)

    stats = expert_offload.get_moe_suika_stats(hooked)
    assert stats["enabled_modules"] == 2
    assert stats["experts_restored"] > 0
    assert stats["sha256_checks_passed"] == stats["experts_restored"]
    assert stats["suika_h2d_bytes"] < stats["baseline_bf16_h2d_bytes"]
    assert stats["h2d_reduction_ratio"] > 0.25

    prov = expert_offload.get_expert_execution_provenance(hooked)
    assert f"moe_suika_{mode}" in prov["paths_used"]

    # 4) Phase-3 edit sync (`sync_hot_experts`) and training mode are refused while MoE-Suika is active!
    with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
        expert_offload.sync_hot_experts(hooked)

    hooked.train()
    try:
        with pytest.raises(moe_suika.MoESuikaPhaseBoundaryError):
            _logits(hooked, ids)
    finally:
        hooked.eval()

    # 5) Clean disable & unpin restore normal execution.
    dis = expert_offload.disable_moe_suika_offload(hooked)
    assert dis["modules"] == 2 and dis["released_bytes"] > 0
    assert torch.equal(_logits(hooked, ids), ref_logits)
    expert_offload.unpin_offloaded_experts(hooked)


def test_expert_offload_auto_mode_with_hot_and_anchor_coexistence():
    """MoE-Suika mode='auto' uses R_io probe and honors GPU-resident hot pool & anchor slots with 0 H2D bytes."""
    ids = torch.randint(0, 64, (1, 4), generator=torch.Generator().manual_seed(11))
    plain = _tiny_bf16_moe(dtype=torch.bfloat16)
    ref_logits = _logits(plain, ids)

    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)

    # Populate anchor slots + hot experts before enabling MoE-Suika.
    mod0 = hooked.model.layers[0].mlp.experts
    mod1 = hooked.model.layers[1].mlp.experts
    expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 0, mod1: 1})
    expert_offload.populate_hot_experts(
        hooked,
        counts={mod0: [0, 10, 0, 0, 0, 0, 0, 0], mod1: [10, 0, 0, 0, 0, 0, 0, 0]},
        max_bytes=1024 * 1024,
    )

    # 1) IO-bound regime (R_io >= 1.0) selects Compact automatically.
    rec = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="auto",
        layout="marlin_g128",
        cache_hit_rate_h0=0.2,
        pcie_bandwidth_bps=10_000_000_000.0,
        measure_decode_fn=lambda fmt, enc, draft: 1e-8,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
    )
    assert rec["enabled"] is True
    assert rec["selected_mode"] == "compact"
    assert rec["probe"] is not None
    assert rec["probe"]["r_io"] >= 1.0
    assert torch.equal(_logits(hooked, ids), ref_logits)

    # 2) High-bandwidth / decode-bound regime (R_io < 1.0) selects Parallel automatically.
    rec_p = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        mode="auto",
        layout="marlin_g128",
        cache_hit_rate_h0=0.8,
        pcie_bandwidth_bps=60_000_000_000.0,
        measure_decode_fn=lambda fmt, enc, draft: 50e-6,
        total_vram_bytes=2 * 1024**3,
        headroom_bytes=64 * 1024**2,
        kv_cache_bytes=0,
    )
    assert rec_p["enabled"] is True
    assert rec_p["selected_mode"] == "parallel"
    assert rec_p["probe"]["r_io"] < 1.0
    assert torch.equal(_logits(hooked, ids), ref_logits)

    # release_runtime_buffers frees MoE-Suika state while preserving model provenance record.
    rel = expert_offload.release_runtime_buffers(hooked)
    assert rel["moe_suika_bytes"] > 0
    assert expert_offload.get_moe_suika_record(hooked) is not None
    expert_offload.unpin_offloaded_experts(hooked)


def test_non_bf16_pinned_model_is_skipped_cleanly():
    """FP32 pinned experts are cleanly skipped with standard BF16 offload fallback."""
    hooked = _tiny_bf16_moe(dtype=torch.float32)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    rec = expert_offload.enable_moe_suika_offload(hooked, phase="phase4", enforce_vram_budget=False)
    assert rec["enabled"] is False
    assert rec["fallback_mode"] == "standard_bf16_offload"
    assert len(rec["skipped_modules"]) == 2
    expert_offload.unpin_offloaded_experts(hooked)


def test_benchmark_and_manifest_audit_recording(tmp_path: Path):
    """End-to-end Phase-4 benchmark measures H2D reduction, speedup, parity, and records to manifest.yaml."""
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
        warmup_iters=1,
        benchmark_iters=2,
        run_dir=run_dir,
    )
    assert audit["schema"] == "moe_suika_phase4_audit_v1"
    assert audit["phase"] == "phase4"
    assert audit["selected_mode"] in ("compact", "parallel")
    assert audit["probe"] is not None
    assert audit["vram_budget"]["fits"] is True
    assert audit["h2d_transfer"]["baseline_bf16_bytes"] > 0
    assert audit["h2d_transfer"]["suika_compressed_bytes"] < audit["h2d_transfer"]["baseline_bf16_bytes"]
    assert audit["h2d_transfer"]["reduction_ratio"] > 0.25
    assert audit["throughput"]["speedup"] is not None and audit["throughput"]["speedup"] > 0
    assert audit["parity"]["passed"] is True
    assert audit["parity"]["logits_bitwise_equal"] is True
    assert audit["parity"]["sha256_all_match"] is True
    assert audit["parity"]["token_match_rate"] == 1.0

    # Reload manifest.yaml from disk and verify durable schema & event recording.
    reloaded = manifest_mod.load(run_dir)
    assert "moe_suika" in reloaded
    assert reloaded["moe_suika"]["h2d_transfer"]["reduction_ratio"] == audit["h2d_transfer"]["reduction_ratio"]
    assert reloaded["moe_suika"]["parity"]["passed"] is True
    events = reloaded["events"]
    assert len(events) == 1
    assert events[0]["event"] == "moe_suika_audit"
    assert events[0]["status"] == "ok"
    assert events[0]["details"]["selected_mode"] == audit["selected_mode"]

    # Also verify VRAM-fallback audit records status == "fallback" cleanly.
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
    assert len(reloaded2["events"]) == 2
    assert reloaded2["events"][-1]["status"] == "fallback"
    expert_offload.unpin_offloaded_experts(hooked)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_real_bf16_moe_suika_probe_and_bit_exact_forward(tmp_path: Path):
    """Real CUDA GPU verification: live PCIe H2D startup probe + bit-exact BF16 offloaded MoE forward."""
    device = torch.device("cuda:0")
    probe = moe_suika.probe_suika_codec_mode(
        sample_shape=(256, 256),
        layout="marlin_g128",
        cache_hit_rate_h0=0.4,
        device=device,
    )
    assert probe.bit_exact_verified is True
    assert probe.pcie_bandwidth_source.startswith("measured_cuda_h2d")
    assert probe.pcie_bandwidth_bps > 0
    assert probe.selected_mode in ("compact", "parallel")

    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(31), device=device)
    plain = _tiny_bf16_moe(dtype=torch.bfloat16).to(device)
    ref_logits = _logits(plain, ids)

    hooked = _tiny_bf16_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=device)
    expert_offload.pin_offloaded_experts(hooked, pin=True)
    assert torch.equal(_logits(hooked, ids), ref_logits)

    rec = expert_offload.enable_moe_suika_offload(
        hooked,
        phase="phase4",
        layout="marlin_g128",
        mode="compact",
        verify_sha256=True,
    )
    assert rec["enabled"] is True
    assert rec["vram_budget"]["fits"] is True
    cuda_suika_logits = _logits(hooked, ids)
    assert torch.equal(cuda_suika_logits, ref_logits)
    expert_offload.unpin_offloaded_experts(hooked)
