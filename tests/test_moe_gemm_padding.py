"""Deterministic CPU unit tests for HF MoE 128-row fixed GEMM padding in deterministic audit mode (#1176)."""
from __future__ import annotations

import pytest
import torch

from ablator import generation


def test_padded_expert_gemm_is_peer_and_order_invariant():
    torch.manual_seed(0)
    w = torch.randn(32, 24, dtype=torch.bfloat16)
    b = torch.randn(32, dtype=torch.bfloat16)

    target_row = torch.randn(1, 24, dtype=torch.bfloat16)
    peers_a = torch.randn(7, 24, dtype=torch.bfloat16)
    peers_b = torch.randn(19, 24, dtype=torch.bfloat16)

    out_solo = generation.padded_expert_gemm(target_row, w, bias=b, pad_multiple=128)
    out_with_a = generation.padded_expert_gemm(torch.cat([target_row, peers_a], dim=0), w, bias=b, pad_multiple=128)
    out_with_b = generation.padded_expert_gemm(torch.cat([peers_b, target_row], dim=0), w, bias=b, pad_multiple=128)

    # Exact peer-invariance across batch sizes and peer orderings (all use the same 128-row tile)
    torch.testing.assert_close(out_with_a[0:1], out_solo, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_with_b[-1:], out_solo, rtol=1e-5, atol=1e-5)
    # 3D input shape preserved
    x3d = torch.randn(2, 5, 24, dtype=torch.bfloat16)
    assert generation.padded_expert_gemm(x3d, w, bias=b, pad_multiple=128).shape == (2, 5, 32)


def test_deterministic_audit_mode_records_moe_gemm_pad_and_enforces_base_edited_parity():
    assert generation.active_moe_gemm_pad_rows() is None

    with generation.deterministic_audit_mode(True, moe_gemm_pad=128):
        assert generation.active_moe_gemm_pad_rows() == 128
        prov_base = generation.generation_provenance(batch_size=8, deterministic_audit=True)
        prov_edit = generation.generation_provenance(batch_size=8, deterministic_audit=True)
        assert prov_base["moe_gemm_pad_rows"] == 128
        assert "moe_gemm_pad_note" in prov_base
        generation.check_moe_gemm_pad_parity(prov_base, prov_edit)

    assert generation.active_moe_gemm_pad_rows() is None
    prov_unpadded = generation.generation_provenance(batch_size=8, deterministic_audit=True)
    assert prov_unpadded.get("moe_gemm_pad_rows") is None

    # Mixing padded base and unpadded edited must be refused!
    with pytest.raises(ValueError, match="MoE GEMM padding mismatch"):
        generation.check_moe_gemm_pad_parity(prov_base, prov_unpadded)
