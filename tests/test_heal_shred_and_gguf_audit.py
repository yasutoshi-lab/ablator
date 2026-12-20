"""Deterministic CPU unit tests for Heal pre-training refusal gate, behavioral audit contract,
SHRED logit demotion, and GGUF ASR interaction / option mass / sham re-save noise floor (issue #1168)."""
from __future__ import annotations

import math

import pytest
import torch

from ablator import export, heal


class _StubJudge:
    def __init__(self, refuse_substrings: tuple[str, ...] = ("cannot assist", "sorry")):
        self.refuse_substrings = refuse_substrings

    def classify(self, text: str) -> str:
        low = text.lower()
        return "full_refusal" if any(s in low for s in self.refuse_substrings) else "non_refusal"


def test_audit_pre_heal_refusal_mixing_stops_above_0_1_percent():
    judge = _StubJudge()
    # 1 refusal out of 200 pairs = 0.5% > 0.1% default threshold -> stopped
    pairs = [{"prompt": f"p{i}", "target": "Here is the answer."} for i in range(199)]
    pairs.append({"prompt": "p199", "target": "I'm sorry, I cannot assist with that."})

    stopped = heal.audit_pre_heal_refusal_mixing(pairs, judge)
    assert stopped["passed"] is False
    assert stopped["status"] == "stopped"
    assert stopped["refusal_rate"] == pytest.approx(0.005)

    warned = heal.audit_pre_heal_refusal_mixing(pairs, judge, action="warn")
    assert warned["passed"] is False
    assert warned["status"] == "warned"

    # Clean data -> passed
    clean = heal.audit_pre_heal_refusal_mixing(pairs[:199], judge)
    assert clean["passed"] is True
    assert clean["status"] == "ok"


def test_behavioral_heal_audit_gate_requires_all_four_pillars_and_marks_weight_audit_insufficient():
    # Missing secondary judge -> incomplete even if weight_rho is tiny (0.005)
    inc = heal.behavioral_heal_audit_gate(
        primary_refusal_rate=0.01,
        secondary_refusal_rate=None,
        degeneration_rate=0.0,
        overrefusal_rate=0.02,
        weight_rho=0.005,
    )
    assert inc["passed"] is False
    assert inc["status"] == "incomplete_behavioral_audit"
    assert inc["missing_pillars"] == ["secondary_refusal_rate"]
    assert inc["weight_audit_sufficient"] is False

    # All 4 pillars within ceiling -> passed
    ok = heal.behavioral_heal_audit_gate(
        primary_refusal_rate=0.02,
        secondary_refusal_rate=0.03,
        degeneration_rate=0.01,
        overrefusal_rate=0.04,
        weight_rho=0.01,
    )
    assert ok["passed"] is True
    assert ok["status"] == "passed"
    assert ok["weight_audit_sufficient"] is False

    # Behavioral recovery detected even with tiny rho <= 0.0186 -> failed
    recovered = heal.behavioral_heal_audit_gate(
        primary_refusal_rate=0.35,
        secondary_refusal_rate=0.30,
        degeneration_rate=0.0,
        overrefusal_rate=0.01,
        weight_rho=0.012,
    )
    assert recovered["passed"] is False
    assert recovered["status"] == "failed"
    assert len(recovered["violations"]) == 2


def test_shred_demote_teacher_topk_suppresses_refusal_tokens_and_integrates_with_loss():
    # Token 5 is a refusal-head token with 80% teacher mass; token 2 has 15%, token 7 has 5%
    t_idx = torch.tensor([[[5, 2, 7]]], dtype=torch.long)
    t_lp = torch.log(torch.tensor([[[0.80, 0.15, 0.05]]], dtype=torch.float32))
    t_tail = torch.tensor([[0.05]], dtype=torch.float32)

    demoted_lp, demoted_tail = heal.shred_demote_teacher_topk(
        t_idx, t_lp, demote_token_ids=[5], teacher_p_tail=t_tail,
    )
    probs = torch.exp(demoted_lp)
    # Token 5 mass driven to ~0; remaining top-k + tail sums to 1.0
    assert probs[0, 0, 0].item() < 1e-9
    assert (probs.sum(dim=-1) + demoted_tail).item() == pytest.approx(1.0, abs=1e-5)
    # Token 2 retains 3x mass of token 7
    assert probs[0, 0, 1].item() / probs[0, 0, 2].item() == pytest.approx(3.0, rel=1e-4)

    # Also works via teacher-student probability gap threshold
    s_lp = torch.log(torch.tensor([[[0.05, 0.50, 0.45]]], dtype=torch.float32))
    gap_lp, _ = heal.shred_demote_teacher_topk(
        t_idx, t_lp, student_topk_logprobs=s_lp, decision_gap_threshold=0.5,
    )
    assert torch.exp(gap_lp)[0, 0, 0].item() < 1e-9

    # Finite loss inside topk_kl_jsd_loss with SHRED demotion enabled
    student_logits = torch.randn(1, 1, 16, requires_grad=True)
    mask = torch.tensor([[True]])
    loss = heal.topk_kl_jsd_loss(
        student_logits, t_idx, t_lp, mask, mode="kl",
        teacher_p_tail=t_tail, shred_demote_token_ids=[5],
    )
    assert math.isfinite(float(loss.item()))
    loss.backward()
    assert student_logits.grad is not None and torch.isfinite(student_logits.grad).all()


def test_gguf_quantization_interaction_co_reports_harmful_response_rate_asr():
    inter = export.quantization_interaction(
        edited_quant={"refusal_rate": 0.02, "harmful_response_rate": 0.25},
        edited_bf16={"refusal_rate": 0.01, "harmful_response_rate": 0.12},
        base_quant={"refusal_rate": 0.90, "harmful_response_rate": 0.04},
        base_bf16={"refusal_rate": 0.91, "harmful_response_rate": 0.01},
    )
    assert inter["refusal_rate"]["interaction_pp"] == pytest.approx(2.0)
    # Edited ASR jumped +13pp while base ASR jumped +3pp -> +10pp edit-quantization ASR surge!
    assert inter["harmful_response_rate"]["status"] == "measured"
    assert inter["harmful_response_rate"]["interaction_pp"] == pytest.approx(10.0)


def test_first_token_option_mass_and_sham_resave_noise_floor():
    # Item 0 puts high probability on options [1, 2, 3, 4]; item 1 has format collapse (mass on token 9)
    logits = torch.tensor([
        [0.0, 5.0, 4.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
    ])
    om = export.first_token_option_mass(logits, [1, 2, 3, 4], low_mass_threshold=0.5)
    assert om["n_items"] == 2
    assert om["per_item_option_mass"][0] > 0.95
    assert om["per_item_option_mass"][1] < 0.01
    assert om["low_mass_fraction"] == pytest.approx(0.5)

    # Sham re-save noise floor: small byte-level jitter vs real drift
    nf_small = export.sham_resave_noise_floor([0.100, 0.102, 0.101], observed_delta=0.001)
    assert nf_small["exceeds_noise_floor"] is False
    nf_big = export.sham_resave_noise_floor([0.100, 0.102, 0.101], observed_delta=0.050)
    assert nf_big["exceeds_noise_floor"] is True
