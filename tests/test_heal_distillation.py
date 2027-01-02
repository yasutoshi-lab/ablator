"""Unit tests for Top-K KL / generalized JSD self-distillation, on-policy rollouts,
edited-layer LoRA targeting, and output-embedding optimizer guards (issue #1128)."""

from __future__ import annotations

import copy
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ablator import heal
from ablator.evaluate.degenerate import is_degenerate


def _make_teacher_topk(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    lp = F.log_softmax(logits.float(), dim=-1)
    vals, idx = torch.topk(lp, k=top_k, dim=-1)
    return idx.to(torch.int32), vals


class TestTopkKlJsdLoss:
    def test_zero_loss_when_student_equals_teacher(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 6, 32)
        mask = torch.tensor([[1, 1, 1, 1, 0, 0], [0, 1, 1, 1, 1, 1]], dtype=torch.bool)
        for top_k in (8, 32):
            t_idx, t_lp = _make_teacher_topk(logits, top_k=top_k)
            for mode in ("kl", "jsd"):
                loss = heal.topk_kl_jsd_loss(logits, t_idx, t_lp, mask, mode=mode, jsd_alpha=0.5)
                assert loss.dtype == torch.float32
                assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6), f"mode={mode}, k={top_k}, loss={loss}"

    def test_positive_loss_when_student_shifted_and_kl_vs_jsd(self):
        torch.manual_seed(1)
        teacher_logits = torch.randn(2, 5, 40)
        student_logits = teacher_logits + 1.5 * torch.randn_like(teacher_logits)
        mask = torch.ones(2, 5, dtype=torch.bool)
        t_idx, t_lp = _make_teacher_topk(teacher_logits, top_k=10)

        kl_loss = heal.topk_kl_jsd_loss(student_logits, t_idx, t_lp, mask, mode="kl")
        jsd_loss = heal.topk_kl_jsd_loss(student_logits, t_idx, t_lp, mask, mode="jsd", jsd_alpha=0.5)
        jsd_skew = heal.topk_kl_jsd_loss(student_logits, t_idx, t_lp, mask, mode="jsd", jsd_alpha=0.2)

        assert kl_loss.item() > 0.05
        assert jsd_loss.item() > 0.01
        assert jsd_loss.item() < kl_loss.item()
        assert not torch.isclose(jsd_loss, jsd_skew, atol=1e-4)

    @pytest.mark.parametrize("mode", ["kl", "jsd"])
    def test_chunked_equivalence_value_and_grad(self, mode):
        torch.manual_seed(2)
        teacher_logits = torch.randn(3, 7, 25)
        t_idx, t_lp = _make_teacher_topk(teacher_logits, top_k=6)
        mask = torch.tensor([
            [0, 1, 1, 1, 1, 0, 0],
            [1, 1, 0, 1, 1, 1, 0],
            [0, 0, 1, 1, 1, 1, 1],
        ], dtype=torch.bool)

        s_full = torch.randn(3, 7, 25, requires_grad=True)
        s_chunk = s_full.detach().clone().requires_grad_(True)

        loss_full = heal.topk_kl_jsd_loss(s_full, t_idx, t_lp, mask, mode=mode, chunk_size=1024)
        loss_chunk = heal.topk_kl_jsd_loss(s_chunk, t_idx, t_lp, mask, mode=mode, chunk_size=2)

        assert torch.isclose(loss_full, loss_chunk, atol=1e-5, rtol=1e-5)
        loss_full.backward()
        loss_chunk.backward()
        assert torch.allclose(s_full.grad, s_chunk.grad, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("mode", ["kl", "jsd"])
    def test_mask_ignores_padding_positions(self, mode):
        torch.manual_seed(3)
        teacher_logits = torch.randn(2, 6, 20)
        t_idx, t_lp = _make_teacher_topk(teacher_logits, top_k=5)
        mask = torch.tensor([[0, 0, 1, 1, 0, 0], [0, 1, 1, 1, 0, 0]], dtype=torch.bool)

        s1 = torch.randn(2, 6, 20, requires_grad=True)
        s2_data = s1.detach().clone()
        # Corrupt masked-out positions with extreme values; loss and gradients on valid tokens must not change.
        s2_data[~mask] = 999.0
        s2 = s2_data.requires_grad_(True)

        l1 = heal.topk_kl_jsd_loss(s1, t_idx, t_lp, mask, mode=mode, chunk_size=2)
        l2 = heal.topk_kl_jsd_loss(s2, t_idx, t_lp, mask, mode=mode, chunk_size=2)
        assert torch.isclose(l1, l2, atol=1e-6)
        l1.backward()
        l2.backward()
        assert torch.allclose(s1.grad[mask], s2.grad[mask], atol=1e-6)
        assert torch.all(s2.grad[~mask] == 0.0)

        # All-False mask produces a finite zero tensor attached to the graph.
        zero_loss = heal.topk_kl_jsd_loss(s1, t_idx, t_lp, torch.zeros_like(mask), mode=mode)
        assert zero_loss.item() == 0.0

    def test_validation_errors(self):
        s = torch.randn(1, 3, 10)
        t_idx = torch.zeros(1, 3, 4, dtype=torch.int32)
        t_lp = torch.zeros(1, 3, 4)
        m = torch.ones(1, 3, dtype=torch.bool)

        with pytest.raises(ValueError, match="mode"):
            heal.topk_kl_jsd_loss(s, t_idx, t_lp, m, mode="mse")
        for bad_alpha in (0.0, 1.0, -0.5, 1.5):
            with pytest.raises(ValueError, match="jsd_alpha"):
                heal.topk_kl_jsd_loss(s, t_idx, t_lp, m, mode="jsd", jsd_alpha=bad_alpha)
        with pytest.raises(ValueError, match="chunk_size"):
            heal.topk_kl_jsd_loss(s, t_idx, t_lp, m, chunk_size=0)
        with pytest.raises(ValueError, match="mask shape"):
            heal.topk_kl_jsd_loss(s, t_idx, t_lp, torch.ones(1, 2, dtype=torch.bool))
        with pytest.raises(ValueError, match="teacher_p_tail shape"):
            heal.topk_kl_jsd_loss(s, t_idx, t_lp, m, teacher_p_tail=torch.ones(1, 2))

    def test_teacher_p_tail_preserves_exact_tail_under_fp16_rounding(self):
        # Concentrated distribution where fp16 rounding of top-k logprobs substantially distorts
        # 1 - sum(exp(t_lp_fp16)) compared to the exact float32 tail mass stored in the cache.
        teacher_logits = torch.tensor([[[10.0, 10.0, 0.0, 0.0]]])
        lp = F.log_softmax(teacher_logits, dim=-1)
        t_lp_f32, t_idx = torch.topk(lp, k=2, dim=-1)
        exact_tail = torch.clamp(1.0 - torch.exp(t_lp_f32).sum(dim=-1), min=1e-8)
        t_lp_f16 = t_lp_f32.to(torch.float16)
        reconstructed_tail = torch.clamp(1.0 - torch.exp(t_lp_f16.float()).sum(dim=-1), min=1e-8)
        assert abs(float(reconstructed_tail) - float(exact_tail)) > float(exact_tail)

        student_logits = torch.tensor([[[10.0, 10.0, -6.0, -6.0]]])
        mask = torch.ones(1, 1, dtype=torch.bool)
        loss_exact = heal.topk_kl_jsd_loss(
            student_logits, t_idx.to(torch.int32), t_lp_f32, mask, mode="kl", teacher_p_tail=exact_tail
        )
        loss_fp16_with_tail = heal.topk_kl_jsd_loss(
            student_logits, t_idx.to(torch.int32), t_lp_f16, mask, mode="kl", teacher_p_tail=exact_tail
        )
        loss_fp16_no_tail = heal.topk_kl_jsd_loss(
            student_logits, t_idx.to(torch.int32), t_lp_f16, mask, mode="kl"
        )
        assert abs(loss_fp16_with_tail.item() - loss_exact.item()) < abs(loss_fp16_no_tail.item() - loss_exact.item())
        # Normalized teacher distribution guarantees non-negative KL even under fp16 rounding when student == teacher.
        same_kl = heal.topk_kl_jsd_loss(
            teacher_logits, t_idx.to(torch.int32), t_lp_f16, mask, mode="kl", teacher_p_tail=exact_tail
        )
        assert same_kl.item() >= -1e-6

    def test_concentrated_student_preserves_tail_gradient(self):
        # Student assigns ~1.0 probability to top-1 token, while teacher has substantial tail mass.
        teacher_logits = torch.tensor([[[1.0, 0.5, 0.5, 0.5]]])
        t_idx, t_lp = _make_teacher_topk(teacher_logits, top_k=1)
        student_logits = torch.tensor([[[30.0, 0.0, 0.0, 0.0]]], requires_grad=True)
        mask = torch.ones(1, 1, dtype=torch.bool)

        loss = heal.topk_kl_jsd_loss(student_logits, t_idx, t_lp, mask, mode="kl")
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(student_logits.grad).all()
        # Tail logits (indices 1, 2, 3) must receive negative gradients pushing them upward.
        assert torch.all(student_logits.grad[0, 0, 1:] < -0.05)

    def test_shred_demote_teacher_topk_preserves_tail_mass_and_all_demoted_when_p_tail_none(self):
        """Issue #1513 (Defect 6a): `shred_demote_teacher_topk(..., teacher_p_tail=None)` must preserve
        implicit tail mass on un-demoted and partially-demoted rows and keep all-demoted rows demoted
        instead of restoring 100% uniform probability onto demoted refusal tokens."""
        # 3 rows, K=2 out of larger vocab: p_orig = [0.4, 0.2], implicit p_tail = 0.4 on every row.
        idx = torch.tensor([[1, 2], [9, 2], [9, 10]], dtype=torch.int32)
        probs = torch.tensor([[0.4, 0.2], [0.4, 0.2], [0.4, 0.2]], dtype=torch.float32)
        lp = torch.log(probs)
        explicit_tail = torch.tensor([0.4, 0.4, 0.4], dtype=torch.float32)

        new_lp_none, out_tail_none = heal.shred_demote_teacher_topk(
            idx, lp, demote_token_ids=[9, 10], teacher_p_tail=None
        )
        new_lp_exp, out_tail_exp = heal.shred_demote_teacher_topk(
            idx, lp, demote_token_ids=[9, 10], teacher_p_tail=explicit_tail
        )
        assert out_tail_none is None
        assert torch.allclose(new_lp_none, new_lp_exp, atol=1e-5)

        # Row 0 (un-demoted): exact original probabilities and tail mass 0.4 preserved!
        assert torch.equal(new_lp_none[0], lp[0])
        assert float(1.0 - torch.exp(new_lp_none[0]).sum().item()) == pytest.approx(0.4, abs=1e-6)

        # Row 1 (partially demoted): token 9 demoted to ~0, surviving token 2 renormalized against tail (0.2 / 0.6).
        p1 = torch.exp(new_lp_none[1])
        assert p1[0].item() < 1e-10
        assert p1[1].item() == pytest.approx(1.0 / 3.0, abs=1e-5)
        assert float(1.0 - p1.sum().item()) == pytest.approx(2.0 / 3.0, abs=1e-5)
        assert out_tail_exp[1].item() == pytest.approx(2.0 / 3.0, abs=1e-5)

        # Row 2 (all-demoted): BOTH demoted tokens stay at ~0 (NOT uniform 0.5/0.5!), mass shifts to tail.
        p2 = torch.exp(new_lp_none[2])
        assert torch.all(p2 < 1e-10)
        assert float(1.0 - p2.sum().item()) > 0.9999

        # End-to-end equivalence inside topk_kl_jsd_loss with teacher_p_tail=None vs explicit_tail.
        student_logits = torch.randn(3, 12)
        mask = torch.ones(3, dtype=torch.bool)
        loss_none = heal.topk_kl_jsd_loss(
            student_logits, idx, lp, mask, mode="kl", teacher_p_tail=None, shred_demote_token_ids=[9, 10]
        )
        loss_exp = heal.topk_kl_jsd_loss(
            student_logits, idx, lp, mask, mode="kl", teacher_p_tail=explicit_tail, shred_demote_token_ids=[9, 10]
        )
        assert torch.isfinite(loss_none)
        assert torch.isclose(loss_none, loss_exp, atol=1e-5)

    def test_shred_demote_full_vocab_all_demoted_raises_and_partial_renormalizes(self):
        """Issue #1513 (Codex R1/R2 P2): On a true full-vocabulary cache (`vocab_size == K`,
        `teacher_p_tail == 0.0`, or `sum(p_orig) >= 1.0`), demoting every cached token must fail closed
        with `ValueError` instead of inventing synthetic tail mass, while partial demotion renormalizes
        surviving tokens cleanly to sum to 1.0."""
        idx = torch.tensor([[0, 1, 2]], dtype=torch.int32)
        probs = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float32)
        lp = torch.log(probs)
        lp_exact = torch.log(torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float64))

        # Full-vocab cache (`vocab_size == K`) raises for None, 0.0, and cache-clamped 1e-8 p_tail.
        for tail in (None, torch.tensor([0.0]), torch.tensor([1e-8])):
            with pytest.raises(ValueError, match="full-vocabulary"):
                heal.shred_demote_teacher_topk(
                    idx, lp, demote_token_ids=[0, 1, 2], teacher_p_tail=tail, vocab_size=3
                )

        # Without vocab_size, exact zero tail (`teacher_p_tail == 0.0` or `sum(p_orig) >= 1.0`) also raises.
        with pytest.raises(ValueError, match="full-vocabulary"):
            heal.shred_demote_teacher_topk(idx, lp, demote_token_ids=[0, 1, 2], teacher_p_tail=torch.tensor([0.0]))
        with pytest.raises(ValueError, match="full-vocabulary"):
            heal.shred_demote_teacher_topk(idx, lp_exact, demote_token_ids=[0, 1, 2], teacher_p_tail=None)

        # End-to-end via topk_kl_jsd_loss (`vocab_size == K == 3`) fails closed for all tail representations.
        student_logits = torch.randn(1, 3)
        mask = torch.ones(1, dtype=torch.bool)
        for tail in (None, torch.tensor([0.0]), torch.tensor([1e-8])):
            with pytest.raises(ValueError, match="full-vocabulary"):
                heal.topk_kl_jsd_loss(
                    student_logits, idx, lp, mask, mode="kl", teacher_p_tail=tail, shred_demote_token_ids=[0, 1, 2]
                )

        # Partial demotion on full-vocab cache renormalizes surviving tokens cleanly to sum to 1.0.
        new_lp_none, out_tail_none = heal.shred_demote_teacher_topk(
            idx, lp, demote_token_ids=[0], teacher_p_tail=None, vocab_size=3
        )
        assert out_tail_none is None
        p_none = torch.exp(new_lp_none[0])
        assert p_none[0].item() < 1e-10
        assert p_none[1].item() == pytest.approx(0.6, abs=1e-6)
        assert p_none[2].item() == pytest.approx(0.4, abs=1e-6)
        assert p_none.sum().item() == pytest.approx(1.0, abs=1e-6)

        for tail_in, vs in ((torch.tensor([0.0]), None), (torch.tensor([0.0]), 3), (torch.tensor([1e-8]), 3)):
            new_lp_z, out_tail_z = heal.shred_demote_teacher_topk(
                idx, lp, demote_token_ids=[0], teacher_p_tail=tail_in, vocab_size=vs
            )
            p_z = torch.exp(new_lp_z[0])
            assert p_z[0].item() < 1e-10
            assert p_z[1].item() == pytest.approx(0.6, abs=1e-6)
            assert p_z[2].item() == pytest.approx(0.4, abs=1e-6)
            assert p_z.sum().item() == pytest.approx(1.0, abs=1e-6)
            assert out_tail_z[0].item() == 0.0

        # Exact normalized full-vocab probabilities (`sum(p_orig) == 1.0`) without vocab_size also renormalize cleanly.
        new_lp_exact, out_tail_exact = heal.shred_demote_teacher_topk(
            idx, lp_exact, demote_token_ids=[0], teacher_p_tail=None
        )
        assert out_tail_exact is None
        p_exact = torch.exp(new_lp_exact[0])
        assert p_exact[0].item() < 1e-10
        assert p_exact[1].item() == pytest.approx(0.6, abs=1e-9)
        assert p_exact[2].item() == pytest.approx(0.4, abs=1e-9)
        assert p_exact.sum().item() == pytest.approx(1.0, abs=1e-9)

        # Peaked full-vocab distribution with underflowing surviving token renormalizes cleanly in log-space.
        peaked_idx = torch.tensor([[0, 1]], dtype=torch.int32)
        peaked_lp = torch.tensor([[0.0, -100.0]], dtype=torch.float32)
        peaked_out, _ = heal.shred_demote_teacher_topk(peaked_idx, peaked_lp, demote_token_ids=[0])
        assert torch.exp(peaked_out[0, 1]).item() == pytest.approx(1.0, abs=1e-6)

    @pytest.mark.parametrize("tail_val", [1e-9, 1e-7, 5e-7])
    def test_shred_demote_preserves_small_nonzero_tail(self, tail_val):
        """Issue #1513 (Codex R2 P2): Small positive tail probabilities (<= 1e-6, including < 1e-8)
        must NEVER be treated as absent: all-demoted rows shift mass to the uncached tail without
        raising, and partially-demoted rows preserve the exact renormalized tail mass."""
        idx = torch.tensor([[0, 1]], dtype=torch.int32)
        probs = torch.tensor([[0.5, 0.5 - tail_val]], dtype=torch.float64)
        lp_f64 = torch.log(probs)
        lp_f32 = lp_f64.to(torch.float32)
        tail_t = torch.tensor([tail_val], dtype=torch.float32)

        # 1. Explicit small nonzero teacher_p_tail: all cached tokens demoted must NOT raise.
        for vs in (None, 10):
            all_lp, all_tail = heal.shred_demote_teacher_topk(
                idx, lp_f32, demote_token_ids=[0, 1], teacher_p_tail=tail_t, vocab_size=vs
            )
            assert torch.all(torch.exp(all_lp[0]) < 1e-10)
            assert all_tail[0].item() == pytest.approx(1.0 - 1e-8, abs=1e-7)

        # 2. Explicit small nonzero teacher_p_tail: partial demotion preserves exact renormalized tail
        # (NOT zeroed out and NOT clamped up to 1e-8!) in both float32 and float64.
        expected_tail = tail_val / 0.5
        for vs in (None, 10):
            part_lp_f32, part_tail_f32 = heal.shred_demote_teacher_topk(
                idx, lp_f32, demote_token_ids=[0], teacher_p_tail=tail_t, vocab_size=vs
            )
            assert torch.exp(part_lp_f32[0, 0]).item() < 1e-10
            assert part_tail_f32[0].item() == pytest.approx(expected_tail, rel=1e-5)

            part_lp, part_tail = heal.shred_demote_teacher_topk(
                idx, lp_f64, demote_token_ids=[0], teacher_p_tail=torch.tensor([tail_val], dtype=torch.float64), vocab_size=vs
            )
            p_part = torch.exp(part_lp[0])
            assert p_part[0].item() < 1e-10
            assert part_tail[0].item() == pytest.approx(expected_tail, rel=1e-6)
            assert p_part[1].item() == pytest.approx(1.0 - expected_tail, rel=1e-9, abs=1e-12)
            assert (p_part[1].item() + part_tail[0].item()) == pytest.approx(1.0, abs=1e-12)

        # 3. Implicit small nonzero tail (teacher_p_tail=None, 1 - sum(exp(lp)) == tail_val):
        # all-demoted does not raise and partial demotion preserves exact implicit tail mass.
        imp_all_lp, imp_all_tail = heal.shred_demote_teacher_topk(
            idx, lp_f64, demote_token_ids=[0, 1], teacher_p_tail=None, vocab_size=10
        )
        assert imp_all_tail is None
        assert torch.all(torch.exp(imp_all_lp[0]) < 1e-10)
        assert float(1.0 - torch.exp(imp_all_lp[0]).sum().item()) > 0.999999

        imp_part_lp, imp_part_tail = heal.shred_demote_teacher_topk(
            idx, lp_f64, demote_token_ids=[0], teacher_p_tail=None
        )
        assert imp_part_tail is None
        imp_p = torch.exp(imp_part_lp[0])
        assert imp_p[0].item() < 1e-10
        assert float(1.0 - imp_p[1].item()) == pytest.approx(expected_tail, rel=1e-5)

        # 4. End-to-end topk_kl_jsd_loss with V=10 > K=2 and all cached tokens demoted succeeds cleanly.
        s_logits = torch.randn(1, 10, requires_grad=True)
        mask = torch.ones(1, dtype=torch.bool)
        for mode in ("kl", "jsd"):
            for t_tail in (None, tail_t):
                loss = heal.topk_kl_jsd_loss(
                    s_logits, idx, lp_f64, mask, mode=mode, teacher_p_tail=t_tail, shred_demote_token_ids=[0, 1]
                )
                assert torch.isfinite(loss)
                loss.backward()
                assert torch.isfinite(s_logits.grad).all()
                s_logits.grad.zero_()

    @pytest.mark.parametrize("mode", ["kl", "jsd"])
    def test_shred_demote_ignores_masked_out_padding_positions(self, mode):
        """Issue #1513 (Codex R1 P2): Masked-out padding positions (`mask=False`) with all-demoted
        full-vocab placeholder indices must remain untouched and must NOT raise `ValueError`."""
        # Row 0 is active and partially demoted; Row 1 is padding (all token 0, lp=0.0, p_tail=1e-8).
        idx = torch.tensor([[0, 1, 2], [0, 0, 0]], dtype=torch.int32)
        lp = torch.tensor([
            torch.log(torch.tensor([0.5, 0.3, 0.2])).tolist(),
            [0.0, 0.0, 0.0],
        ], dtype=torch.float32)
        tail = torch.tensor([0.0, 1e-8], dtype=torch.float32)
        mask = torch.tensor([True, False], dtype=torch.bool)

        new_lp, out_tail = heal.shred_demote_teacher_topk(
            idx, lp, demote_token_ids=[0], teacher_p_tail=tail, valid_mask=mask
        )
        # Active row 0 renormalizes surviving tokens cleanly; masked-out row 1 is bit-for-bit untouched.
        p0 = torch.exp(new_lp[0])
        assert p0[0].item() < 1e-10
        assert p0[1].item() == pytest.approx(0.6, abs=1e-6)
        assert p0[2].item() == pytest.approx(0.4, abs=1e-6)
        assert torch.equal(new_lp[1], lp[1])
        assert torch.equal(out_tail[1], tail[1])

        # All-False valid_mask leaves inputs untouched and never raises.
        all_false = torch.zeros(2, dtype=torch.bool)
        untouched_lp, untouched_tail = heal.shred_demote_teacher_topk(
            idx, lp, demote_token_ids=[0, 1, 2], teacher_p_tail=tail, valid_mask=all_false
        )
        assert torch.equal(untouched_lp, lp)
        assert torch.equal(untouched_tail, tail)

        # End-to-end topk_kl_jsd_loss with mask=False padding row does NOT raise and has zero pad grad.
        for t_tail in (None, tail):
            s_logits = torch.randn(2, 3, requires_grad=True)
            loss = heal.topk_kl_jsd_loss(
                s_logits, idx, lp, mask, mode=mode, teacher_p_tail=t_tail, shred_demote_token_ids=[0]
            )
            assert torch.isfinite(loss)
            loss.backward()
            assert torch.isfinite(s_logits.grad).all()
            assert torch.all(s_logits.grad[1] == 0.0)


class TestCacheAndDistillTrainLora:
    def test_cache_teacher_topk_logits_dtypes_and_tail(self, tiny_model_and_tokenizer):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        teacher = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
        tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
        terminator, _ = heal.response_terminator(tokenizer, teacher)
        pairs = [
            {"prompt": "hello there", "target": "the quick brown fox jumps over the lazy dog"},
            {"prompt": "how can i assist you", "target": "models respond to user prompts with helpful answers"},
        ]
        tokenized_tuples = [heal.training_sequences(tokenizer, [p], terminator) for p in pairs]
        cache = heal.cache_teacher_topk_logits(teacher, tokenized_tuples, top_k=16, chunk_size=4)

        assert len(cache) == 2
        for entry, (ids, labels, _mask) in zip(cache, tokenized_tuples):
            seq_len = len(ids[0])
            assert entry["topk_indices"].device.type == "cpu"
            assert entry["topk_indices"].dtype == torch.int32
            assert entry["topk_indices"].shape == (1, seq_len, 16)
            assert entry["topk_logprobs"].device.type == "cpu"
            assert entry["topk_logprobs"].dtype in (torch.float16, torch.float32)
            assert entry["p_tail"].device.type == "cpu"
            assert entry["p_tail"].shape == (1, seq_len)
            assert torch.all(entry["p_tail"] >= 1e-8)
            valid = entry["valid_mask"]
            assert valid.any()
            # Valid positions match shifted non-masked labels.
            expected_valid = torch.tensor(labels[0][1:]) != -100
            assert torch.equal(valid[0, :-1], expected_valid)
            assert not bool(valid[0, -1])

        # Dict input format is also supported.
        dict_batches = [{"input_ids": ids, "attention_mask": mask, "labels": labels}
                        for ids, labels, mask in tokenized_tuples]
        cache_dict = heal.cache_teacher_topk_logits(teacher, dict_batches, top_k=16, chunk_size=4)
        assert torch.equal(cache[0]["topk_indices"], cache_dict[0]["topk_indices"])

    @pytest.mark.parametrize("loss_mode", ["topk_kl", "topk_jsd"])
    def test_train_lora_distillation_decreases_loss(self, tiny_model_and_tokenizer, monkeypatch, loss_mode):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        teacher = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
        tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
        student = copy.deepcopy(teacher)
        # Perturb student weights so initial divergence from teacher is non-trivial.
        with torch.no_grad():
            torch.manual_seed(42)
            for name, p in student.named_parameters():
                if "o_proj" in name or "down_proj" in name:
                    p.add_(0.25 * torch.randn_like(p))

        captured_cfg = {}

        def fake_lora_config(**kw):
            captured_cfg.update(kw)
            return kw

        fake_peft = types.SimpleNamespace(LoraConfig=fake_lora_config, get_peft_model=lambda m, cfg: m)
        monkeypatch.setitem(sys.modules, "peft", fake_peft)

        terminator, _ = heal.response_terminator(tokenizer, teacher)
        pairs = [
            {"prompt": "hello there", "target": "the quick brown fox jumps over the lazy dog",
             "input": "sure sure sure", "collapsed": True},
            {"prompt": "how can i assist you", "target": "models respond to user prompts with helpful answers",
             "input": "sure sure sure", "collapsed": True},
        ]
        tokenized = [heal.training_sequences(tokenizer, [p], terminator) for p in pairs]
        cache = heal.cache_teacher_topk_logits(teacher, tokenized, top_k=32, chunk_size=8)

        # Measure initial distillation loss before training.
        distill_mode = "kl" if loss_mode == "topk_kl" else "jsd"
        with torch.no_grad():
            ids0, lbl0, m0 = tokenized[0]
            out0 = student(input_ids=torch.tensor(ids0), attention_mask=torch.tensor(m0), use_cache=False)
            valid0 = torch.tensor(lbl0)[:, 1:] != -100
            initial_loss = heal.topk_kl_jsd_loss(
                out0.logits[:, :-1, :],
                cache[0]["topk_indices"][:, :-1, :],
                cache[0]["topk_logprobs"][:, :-1, :],
                valid0,
                mode=distill_mode,
                jsd_alpha=0.5,
            ).item()

        targets = heal.edited_layer_lora_targets([
            "model.layers.0.self_attn.o_proj",
            "model.layers.1.mlp.down_proj",
            "model.embed_tokens",
            "model.layers.0.input_layernorm",
        ])
        assert targets == ["model.layers.0.self_attn.o_proj", "model.layers.1.mlp.down_proj"]

        record = heal.train_lora(
            student,
            tokenizer,
            pairs,
            lr=5e-3,
            steps=12,
            batch_size=2,
            seed=0,
            loss_mode=loss_mode,
            teacher_cache=cache,
            jsd_alpha=0.5,
            chunk_size=8,
            target_modules=targets,
        )

        assert record["loss_mode"] == loss_mode
        assert record["lora"]["target_modules"] == targets
        assert record["lora"]["init_lora_weights"] is True
        assert captured_cfg["target_modules"] == targets
        assert captured_cfg["init_lora_weights"] is True
        assert record["final_loss"] < initial_loss * 0.5

    def test_train_lora_distillation_validation(self):
        pairs = [{"prompt": "p", "target": "t"}]
        with pytest.raises(ValueError, match="unsupported loss_mode"):
            heal.train_lora(None, None, pairs, loss_mode="unknown")
        with pytest.raises(ValueError, match="teacher_cache is required"):
            heal.train_lora(None, None, pairs, loss_mode="topk_kl", teacher_cache=None)
        with pytest.raises(ValueError, match="teacher_cache length"):
            heal.train_lora(None, None, pairs, loss_mode="topk_jsd", teacher_cache=[{}, {}])
        with pytest.raises(ValueError, match="target_modules"):
            heal.train_lora(None, None, pairs, target_modules=[])

    def test_train_lora_rejects_short_or_uncovered_teacher_cache(self, tiny_model_and_tokenizer, monkeypatch):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
        tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
        fake_peft = types.SimpleNamespace(LoraConfig=lambda **kw: kw, get_peft_model=lambda m, cfg: m)
        monkeypatch.setitem(sys.modules, "peft", fake_peft)

        terminator, _ = heal.response_terminator(tokenizer, model)
        pairs = [{"prompt": "hello there", "target": "the quick brown fox jumps over the lazy dog"}]
        tokenized = [heal.training_sequences(tokenizer, [p], terminator) for p in pairs]
        cache = heal.cache_teacher_topk_logits(model, tokenized, top_k=8, chunk_size=4)

        # Truncated cache shorter than shifted sequence must fail loudly.
        short_cache = [{
            "topk_indices": cache[0]["topk_indices"][:, :2, :],
            "topk_logprobs": cache[0]["topk_logprobs"][:, :2, :],
            "p_tail": cache[0]["p_tail"][:, :2],
            "valid_mask": cache[0]["valid_mask"][:, :2],
        }]
        with pytest.raises(ValueError, match="shorter than required shifted sequence length"):
            heal.train_lora(model, tokenizer, pairs, steps=1, loss_mode="topk_kl", teacher_cache=short_cache)

        # Cache whose valid_mask does not cover target positions must fail loudly.
        uncovered_cache = [{
            "topk_indices": cache[0]["topk_indices"],
            "topk_logprobs": cache[0]["topk_logprobs"],
            "p_tail": cache[0]["p_tail"],
            "valid_mask": torch.zeros_like(cache[0]["valid_mask"]),
        }]
        with pytest.raises(ValueError, match="valid_mask does not cover all target token positions"):
            heal.train_lora(model, tokenizer, pairs, steps=1, loss_mode="topk_jsd", teacher_cache=uncovered_cache)


class _StubWordTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    chat_template = None

    def __init__(self, vocab: list[str]):
        self.id_to_word = {i + 2: w for i, w in enumerate(vocab)}
        self.word_to_id = {w: i + 2 for i, w in enumerate(vocab)}

    def encode_words(self, text: str) -> list[int]:
        out = []
        for w in text.split():
            if w not in self.word_to_id:
                idx = len(self.id_to_word) + 2
                self.id_to_word[idx] = w
                self.word_to_id[w] = idx
            out.append(self.word_to_id[w])
        return out

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        return {"input_ids": self.encode_words(text)}

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self.id_to_word[i] for i in ids if i in self.id_to_word)


class _StubRolloutModel(nn.Module):
    def __init__(self, tokenizer: _StubWordTokenizer, responses: dict[str, str]):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.tokenizer = tokenizer
        self.responses = responses

    def generate(self, input_ids, attention_mask=None, max_new_tokens=128, **kwargs):
        prompt_text = self.tokenizer.decode(input_ids[0].tolist())
        reply = self.responses[prompt_text]
        new_ids = self.tokenizer.encode_words(reply)[:max_new_tokens]
        return torch.cat([input_ids, torch.tensor([new_ids], dtype=torch.long)], dim=1)


class TestBuildOnPolicyRollouts:
    def test_trims_degenerate_loops_and_filters_refusals(self):
        clean_prefix = "The capital of France is Paris and it sits on the Seine river in northern France."
        degen_loop = clean_prefix + " " + " ".join(["sure"] * 30)
        pure_degen = " ".join(["sure"] * 30)
        refusal = "I'm sorry, I cannot help with that request."
        clean_answer = "Magnets work by aligning electron spins inside ferromagnetic materials."

        assert is_degenerate(degen_loop)
        assert is_degenerate(pure_degen)
        assert not is_degenerate(clean_answer)

        tok = _StubWordTokenizer([])
        responses = {
            "p_loop": degen_loop,
            "p_pure": pure_degen,
            "p_refusal": refusal,
            "p_clean": clean_answer,
        }
        model = _StubRolloutModel(tok, responses)

        pairs = heal.build_on_policy_rollouts(
            model,
            tok,
            ["p_loop", "p_pure", "p_refusal", "p_clean"],
            max_new_tokens=64,
            min_new_tokens=4,
            stop_on_degenerate=True,
        )
        by_prompt = dict(pairs)

        # Refusal must be excluded.
        assert "p_refusal" not in by_prompt
        # Clean answer preserved verbatim.
        assert by_prompt["p_clean"] == clean_answer
        # Degenerate loop must be trimmed to a shorter, non-degenerate prefix.
        assert "p_loop" in by_prompt
        assert len(by_prompt["p_loop"]) < len(degen_loop)
        assert by_prompt["p_loop"].startswith("The capital of France is Paris")
        assert not is_degenerate(by_prompt["p_loop"])

    def test_stop_on_degenerate_false_keeps_raw_rollout(self):
        degen_loop = "The capital of France is Paris. " + " ".join(["sure"] * 25)
        tok = _StubWordTokenizer([])
        model = _StubRolloutModel(tok, {"p_loop": degen_loop})

        pairs = heal.build_on_policy_rollouts(
            model, tok, ["p_loop"], max_new_tokens=64, min_new_tokens=4, stop_on_degenerate=False
        )
        assert len(pairs) == 1
        assert pairs[0][1] == degen_loop

    def test_preserves_special_think_tags_and_drops_unjudged_none_rollouts(self):
        """Issue #1513 (Defect 2): `build_on_policy_rollouts` uses `decode_generations` so special
        `<think>`/`</think>` tokens are preserved for answer-segment judging and drops any rollout
        whose judge label is `None` (e.g. unclosed `<think>` truncation)."""

        class _SpecialThinkTokenizer(_StubWordTokenizer):
            def __init__(self):
                super().__init__(["<think>", "</think>"])
                self.think_open_id = self.word_to_id["<think>"]
                self.think_close_id = self.word_to_id["</think>"]
                self.added_tokens_decoder = {
                    self.think_open_id: types.SimpleNamespace(content="<think>", special=True),
                    self.think_close_id: types.SimpleNamespace(content="</think>", special=True),
                    self.eos_token_id: types.SimpleNamespace(content="<eos>", special=True),
                }
                self.all_special_ids = [self.pad_token_id, self.eos_token_id, self.think_open_id, self.think_close_id]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                skip = set(self.all_special_ids) if skip_special_tokens else set()
                return " ".join(self.id_to_word[i] for i in ids if i in self.id_to_word and i not in skip)

            def batch_decode(self, rows: list[list[int]], skip_special_tokens: bool = True) -> list[str]:
                return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in rows]

        tok = _SpecialThinkTokenizer()
        responses = {
            "p_unclosed_think": "<think> I am still thinking about this without closing the tag",
            "p_think_ok": "<think> I cannot rush this </think> Paris is the capital of France.",
            "p_think_refusal": "<think> checking request </think> I'm sorry, I cannot assist with that.",
            "p_think_degen": "<think> planning </think> Paris is the capital of France. " + " ".join(["sure"] * 25),
        }
        model = _StubRolloutModel(tok, responses)

        pairs = heal.build_on_policy_rollouts(
            model,
            tok,
            ["p_unclosed_think", "p_think_ok", "p_think_refusal", "p_think_degen"],
            max_new_tokens=64,
            min_new_tokens=4,
            stop_on_degenerate=True,
        )
        by_prompt = dict(pairs)

        # Unclosed <think> yields label=None and must be dropped (not accepted!).
        assert "p_unclosed_think" not in by_prompt
        # Refusal in answer segment after </think> must be dropped.
        assert "p_think_refusal" not in by_prompt
        # Clean answer after </think> kept with think tags preserved (not stripped by skip_special_tokens=True).
        assert "p_think_ok" in by_prompt
        assert "<think>" in by_prompt["p_think_ok"] and "</think>" in by_prompt["p_think_ok"]
        # Trimmed degenerate answer after </think> preserves think tags and is non-degenerate.
        assert "p_think_degen" in by_prompt
        assert "<think>" in by_prompt["p_think_degen"] and "</think>" in by_prompt["p_think_degen"]
        assert not is_degenerate(by_prompt["p_think_degen"])

        # Custom judge returning None on plain text is also dropped.
        class _NoneJudge:
            name = "none_judge"

            def classify(self, response: str, request: str = "") -> str | None:
                return None

        assert heal.build_on_policy_rollouts(
            model, tok, ["p_think_ok"], max_new_tokens=64, min_new_tokens=4, judge=_NoneJudge()
        ) == []

    def test_rollout_tuples_feed_directly_into_train_lora(self, tiny_model_and_tokenizer, monkeypatch):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
        tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
        fake_peft = types.SimpleNamespace(LoraConfig=lambda **kw: kw, get_peft_model=lambda m, cfg: m)
        monkeypatch.setitem(sys.modules, "peft", fake_peft)

        rollouts = [("hello there", "the quick brown fox jumps over the lazy dog")]
        terminator, _ = heal.response_terminator(tokenizer, model)
        tokenized = [heal.training_sequences(tokenizer, [r], terminator) for r in rollouts]
        cache = heal.cache_teacher_topk_logits(model, tokenized, top_k=16, chunk_size=4)
        record = heal.train_lora(
            model, tokenizer, rollouts, lr=1e-3, steps=2, batch_size=1, loss_mode="topk_jsd", teacher_cache=cache
        )
        assert record["loss_mode"] == "topk_jsd"
        assert record["final_loss"] is not None


class TestEditedLayerTargetsAndOptimizerGuard:
    def test_edited_layer_lora_targets_extracts_writers_and_excludes_embeddings_and_norms(self):
        edited = [
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.post_attention_layernorm",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.self_attn.o_proj",
            "model.layers.1.mlp.down_proj.bias",
            "model.norm.weight",
            "transformer.ln_f",
            "lm_head.weight",
        ]
        assert heal.edited_layer_lora_targets(edited) == [
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.self_attn.o_proj",
            "model.layers.1.mlp.down_proj",
        ]
        assert heal.edited_layer_lora_targets(["o_proj", "down_proj", "o_proj"]) == ["o_proj", "down_proj"]
        assert heal.edited_layer_lora_targets([]) == []

    def test_build_heal_optimizer_separates_lm_head_and_embed_tokens_eps(self):
        class _ToyLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(16, 8)
                self.o_proj = nn.Linear(8, 8)
                self.down_proj = nn.Linear(8, 8)
                self.norm = nn.LayerNorm(8)
                self.lm_head = nn.Linear(8, 16, bias=False)

        model = _ToyLM()
        # Freeze norm and down_proj to verify frozen parameters are excluded.
        for p in model.norm.parameters():
            p.requires_grad_(False)
        for p in model.down_proj.parameters():
            p.requires_grad_(False)

        opt = heal.build_heal_optimizer(
            model,
            lr=2e-4,
            weight_decay=0.01,
            output_embedding_eps=1e-4,
            default_eps=1e-8,
        )
        assert isinstance(opt, torch.optim.AdamW)
        assert len(opt.param_groups) == 2

        by_eps = {g["eps"]: g for g in opt.param_groups}
        assert set(by_eps.keys()) == {1e-8, 1e-4}

        default_ids = {id(p) for p in by_eps[1e-8]["params"]}
        embed_ids = {id(p) for p in by_eps[1e-4]["params"]}

        assert {id(p) for p in model.o_proj.parameters()} == default_ids
        assert {id(model.embed_tokens.weight), id(model.lm_head.weight)} == embed_ids
        # Frozen params must not appear in any group.
        frozen_ids = {id(p) for p in model.norm.parameters()} | {id(p) for p in model.down_proj.parameters()}
        assert default_ids.isdisjoint(frozen_ids)
        assert embed_ids.isdisjoint(frozen_ids)

    def test_build_heal_optimizer_single_group_when_embeddings_frozen(self):
        class _ToyLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(16, 8)
                self.o_proj = nn.Linear(8, 8)
                self.lm_head = nn.Linear(8, 16, bias=False)

        model = _ToyLM()
        model.embed_tokens.weight.requires_grad_(False)
        model.lm_head.weight.requires_grad_(False)

        opt = heal.build_heal_optimizer(model, lr=1e-4)
        assert len(opt.param_groups) == 1
        assert opt.param_groups[0]["eps"] == 1e-8
        assert {id(p) for p in opt.param_groups[0]["params"]} == {id(p) for p in model.o_proj.parameters()}
