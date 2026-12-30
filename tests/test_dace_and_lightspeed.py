"""Unit tests for DACE paired-model side-effect neuron diagnostics and Lightspeed measurement defenses (issue #1419)."""

from __future__ import annotations

import copy
import json
import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ablator import backend, backend_trial, timing
from ablator.evaluate.dace_diagnostics import (
    ContrastPair,
    DACE_DESIGN_BOUNDARY,
    UnsupportedDACEArchitectureError,
    dace_activation_intervention,
    diagnose_dace_side_effect_neurons,
    discover_swiglu_layers,
    validate_swiglu_architecture,
    verify_dace_causal_effect,
)


# ---------------------------------------------------------------------------
# Dummy Dense SwiGLU CausalLM and Architecture Variants for DACE Tests
# ---------------------------------------------------------------------------


class DummySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_inter, bias=True)
        self.up_proj = nn.Linear(d_model, d_inter, bias=True)
        self.down_proj = nn.Linear(d_inter, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(a)


class DummyCausalAttention(nn.Module):
    """Minimal strictly causal self-attention for deterministic CPU unit testing."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_len, d = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(d))
        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        return self.o_proj(torch.matmul(attn, v))


class DummySwiGLULayer(nn.Module):
    def __init__(self, d_model: int, d_inter: int) -> None:
        super().__init__()
        self.self_attn = DummyCausalAttention(d_model)
        self.mlp = DummySwiGLUMLP(d_model, d_inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.1 * self.self_attn(x)
        x = x + self.mlp(x)
        return x


class DummySwiGLUCausalLM(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 32,
        d_model: int = 12,
        d_inter: int = 16,
        num_layers: int = 6,
        seed: int = 42,
    ) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=d_model,
            intermediate_size=d_inter,
            num_hidden_layers=num_layers,
            hidden_act="silu",
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList([DummySwiGLULayer(d_model, d_inter) for _ in range(num_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.08)
            for layer in self.model.layers:
                layer.mlp.gate_proj.bias.zero_()
                layer.mlp.up_proj.bias.zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del attention_mask, use_cache
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


class DummyFusedGateUpCausalLM(nn.Module):
    def __init__(self, d_model: int = 8, d_inter: int = 12, num_layers: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_act="silu")
        self.model = nn.Module()
        layers = []
        for _ in range(num_layers):
            layer = nn.Module()
            mlp = nn.Module()
            mlp.gate_up_proj = nn.Linear(d_model, 2 * d_inter)
            mlp.down_proj = nn.Linear(d_inter, d_model)
            mlp.act_fn = nn.SiLU()
            layer.mlp = mlp
            layers.append(layer)
        self.model.layers = nn.ModuleList(layers)


class DummyW1W3W2CausalLM(nn.Module):
    def __init__(self, d_model: int = 8, d_inter: int = 10, num_layers: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_act="silu")
        self.model = nn.Module()
        layers = []
        for _ in range(num_layers):
            layer = nn.Module()
            ff = nn.Module()
            ff.w1 = nn.Linear(d_model, d_inter)
            ff.w3 = nn.Linear(d_model, d_inter)
            ff.w2 = nn.Linear(d_inter, d_model)
            layer.feed_forward = ff
            layers.append(layer)
        self.model.layers = nn.ModuleList(layers)


class DummyNonGatedMLPCausalLM(nn.Module):
    def __init__(self, d_model: int = 8, d_inter: int = 12, num_layers: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_act="gelu")
        self.model = nn.Module()
        layers = []
        for _ in range(num_layers):
            layer = nn.Module()
            mlp = nn.Module()
            mlp.fc1 = nn.Linear(d_model, d_inter)
            mlp.fc2 = nn.Linear(d_inter, d_model)
            mlp.act_fn = nn.GELU()
            layer.mlp = mlp
            layers.append(layer)
        self.model.layers = nn.ModuleList(layers)


class DummyGeGLUCausalLM(nn.Module):
    def __init__(self, d_model: int = 8, d_inter: int = 12, num_layers: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_act="gelu_pytorch_tanh")
        self.model = nn.Module()
        layers = []
        for _ in range(num_layers):
            layer = nn.Module()
            mlp = nn.Module()
            mlp.gate_proj = nn.Linear(d_model, d_inter)
            mlp.up_proj = nn.Linear(d_model, d_inter)
            mlp.down_proj = nn.Linear(d_inter, d_model)
            mlp.act_fn = nn.GELU()
            layer.mlp = mlp
            layers.append(layer)
        self.model.layers = nn.ModuleList(layers)


class DummyMoERoutedCausalLM(nn.Module):
    def __init__(self, d_model: int = 8, d_inter: int = 12, num_layers: int = 3, num_experts: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_act="silu")
        self.model = nn.Module()
        layers = []
        for _ in range(num_layers):
            layer = nn.Module()
            moe = nn.Module()
            moe.gate = nn.Linear(d_model, num_experts, bias=False)
            moe.experts = nn.ModuleList([DummySwiGLUMLP(d_model, d_inter) for _ in range(num_experts)])
            layer.block_sparse_moe = moe
            layers.append(layer)
        self.model.layers = nn.ModuleList(layers)


class DummyHybridLinearAttentionCausalLM(DummySwiGLUCausalLM):
    def __init__(self) -> None:
        super().__init__(num_layers=3)
        self.model.layers[1].linear_attn = nn.Linear(12, 12, bias=False)


class SimpleWhitespaceTokenizer:
    """Minimal deterministic tokenizer mapping tokens to IDs in [0, vocab_size)."""

    def __init__(self, vocab_map: dict[str, int]) -> None:
        self.vocab_map = dict(vocab_map)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self.vocab_map[tok] for tok in text.strip().split()]
        if add_special_tokens:
            return [0] + ids
        return ids


def _build_side_effect_pair_models(
    *,
    num_layers: int = 6,
    target_layer: int = 2,
    target_neuron: int = 7,
    late_layer: int = 5,
    late_neuron: int = 4,
    pos_tokens: tuple[int, ...] = (20, 21, 22),
    neg_tokens: tuple[int, ...] = (25, 26, 27),
) -> tuple[DummySwiGLUCausalLM, DummySwiGLUCausalLM, list[ContrastPair]]:
    """Create (M_0, M_edit) with an injected side-effect neuron driving positive margin on contrast pairs."""
    m0 = DummySwiGLUCausalLM(vocab_size=32, d_model=12, d_inter=16, num_layers=num_layers, seed=123)
    m_edit = copy.deepcopy(m0)

    with torch.no_grad():
        # Construct residual direction that strongly increases logits for pos_tokens vs neg_tokens.
        w_u = m_edit.lm_head.weight  # (vocab, d_model)
        contrast_dir = sum(w_u[t] for t in pos_tokens) - sum(w_u[t] for t in neg_tokens)
        contrast_dir = contrast_dir / contrast_dir.norm().clamp_min(1e-8)

        # Target neuron in first 2/3 of layers: write along contrast_dir and shift activation strongly in M_edit.
        for model in (m0, m_edit):
            model.model.layers[target_layer].mlp.down_proj.weight[:, target_neuron].copy_(contrast_dir * 3.0)
        m_edit.model.layers[target_layer].mlp.gate_proj.bias[target_neuron] = 3.0
        m_edit.model.layers[target_layer].mlp.up_proj.bias[target_neuron] = 3.0

        # Also inject a strong neuron in the final 1/3 (late_layer) to test layer_fraction=2/3 filtering.
        # Zero its input weights so it activates purely via its bias shift without randomly inverting upstream gradients.
        for model in (m0, m_edit):
            model.model.layers[late_layer].mlp.gate_proj.weight[late_neuron].zero_()
            model.model.layers[late_layer].mlp.up_proj.weight[late_neuron].zero_()
            model.model.layers[late_layer].mlp.down_proj.weight[:, late_neuron].copy_(contrast_dir * 5.0)
        m_edit.model.layers[late_layer].mlp.gate_proj.bias[late_neuron] = 4.0
        m_edit.model.layers[late_layer].mlp.up_proj.bias[late_neuron] = 4.0

        # Distractor neuron with negative attribution (opposes margin -> clamped by max(T_bar, 0)).
        neg_neuron = (target_neuron + 1) % 16
        for model in (m0, m_edit):
            model.model.layers[target_layer].mlp.down_proj.weight[:, neg_neuron].copy_(-contrast_dir * 3.0)
        m_edit.model.layers[target_layer].mlp.gate_proj.bias[neg_neuron] = 3.0
        m_edit.model.layers[target_layer].mlp.up_proj.bias[neg_neuron] = 3.0

    # Freeze all parameters to verify DACE never requires parameter gradients.
    for model in (m0, m_edit):
        for p in model.parameters():
            p.requires_grad_(False)

    pairs = [
        ContrastPair(
            prompt_ids=(1, 2 + (i % 7), 3 + ((i * 3) % 8), 4 + ((i * 5) % 9)),
            positive_ids=pos_tokens,
            negative_ids=neg_tokens,
            item_id=f"pair_{i}",
        )
        for i in range(16)
    ]
    return m0, m_edit, pairs


# ---------------------------------------------------------------------------
# DACE Tests
# ---------------------------------------------------------------------------


def test_dace_ranks_injected_side_effect_neuron_first_and_respects_layer_fraction():
    m0, m_edit, pairs = _build_side_effect_pair_models(
        num_layers=6,
        target_layer=2,
        target_neuron=7,
        late_layer=5,
        late_neuron=4,
    )

    report = diagnose_dace_side_effect_neurons(
        m0,
        m_edit,
        pairs,
        layer_fraction=2.0 / 3.0,
        max_response_tokens=32,
        top_k=90,
    )

    # First 2/3 of 6 layers => layers 0, 1, 2, 3 (excludes late_layer=5).
    assert report.searched_layers == [0, 1, 2, 3]
    assert report.num_total_layers == 6
    assert report.num_pairs == 16
    assert report.pair_count_advisory is None
    assert len(report.top_neurons) >= 1

    # Injected side-effect neuron (layer=2, neuron=7) must be ranked #1.
    top1 = report.top_neurons[0]
    assert top1.rank == 1
    assert top1.layer == 2
    assert top1.neuron_index == 7
    assert top1.module_name == "model.layers.2.mlp.down_proj"
    assert top1.score > 0.0
    assert top1.consistency == pytest.approx(1.0)
    assert top1.mean_delta > 0.0
    assert top1.score == pytest.approx(max(top1.mean_attribution, 0.0) * (top1.consistency ** 2), rel=1e-12)

    # Opposing distractor neuron (layer=2, neuron=8) must have zero DACE score.
    assert float(report.scores_by_layer[2][8].item()) == 0.0
    assert float(report.mean_attribution_by_layer[2][8].item()) < 0.0

    # Frozen parameter gradients must remain completely untouched.
    assert all(p.grad is None for p in m_edit.parameters())
    assert all(p.grad is None for p in m0.parameters())

    # JSON serialization and design-boundary provenance.
    payload = report.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["schema"] == "dace_diagnostics_v1"
    assert decoded["design_boundary"]["inference_time_diagnostic_only"] is True
    assert decoded["design_boundary"]["permanent_weight_edit"] is False
    assert "64.8%" in decoded["design_boundary"]["coherence_degradation_warning"]
    assert "60.8%" in decoded["design_boundary"]["coherence_degradation_warning"]
    assert "contrast" in decoded["design_boundary"]["contrast_pair_requirement_warning"].lower()
    assert decoded["top_neurons"][0]["layer"] == 2
    assert decoded["top_neurons"][0]["neuron_index"] == 7

    # With layer_fraction=1.0, late_layer=5 IS searched and its stronger neuron is included.
    full_report = diagnose_dace_side_effect_neurons(
        m0,
        m_edit,
        pairs,
        layer_fraction=1.0,
        top_k=10,
    )
    assert full_report.searched_layers == [0, 1, 2, 3, 4, 5]
    top_coords = [(n.layer, n.neuron_index) for n in full_report.top_neurons[:2]]
    assert (5, 4) in top_coords
    assert (2, 7) in top_coords


def test_dace_text_pairs_with_tokenizer_and_identical_models():
    m0 = DummySwiGLUCausalLM(vocab_size=32, d_model=12, d_inter=16, num_layers=3, seed=7)
    m_same = copy.deepcopy(m0)
    tok = SimpleWhitespaceTokenizer({"hello": 1, "world": 2, "yes": 5, "good": 6, "no": 9, "bad": 10})
    pairs = [
        {"prompt": "hello world", "positive": "yes good", "negative": "no bad"},
        {"prompt": "world hello", "positive": "yes good", "negative": "no bad"},
    ]

    # Run inside inference_mode to confirm DACE exits inference_mode cleanly for autograd.
    with torch.inference_mode():
        report = diagnose_dace_side_effect_neurons(m0, m_same, pairs, tokenizer=tok, layer_fraction=2.0 / 3.0)

    assert report.searched_layers == [0, 1]
    assert report.positive_score_count == 0
    assert report.top_neurons == []
    assert report.pair_count_advisory is not None  # N=2 < 15 recommended


def test_dace_architecture_validation_and_rejection():
    # Supported Dense SwiGLU layouts: standard, fused gate_up_proj, and w1/w3/w2.
    fused_specs, fused_val = discover_swiglu_layers(DummyFusedGateUpCausalLM(), layer_fraction=2.0 / 3.0)
    assert fused_val["supported"] is True
    assert len(fused_specs) == 2
    assert fused_specs[0].layout == "fused_gate_up_down"

    w_specs, w_val = discover_swiglu_layers(DummyW1W3W2CausalLM(), layer_fraction=2.0 / 3.0)
    assert w_val["supported"] is True
    assert len(w_specs) == 2
    assert w_specs[0].layout == "w1_w3_w2"
    assert w_specs[0].down_proj_name.endswith(".w2")

    # Non-gated MLP rejected cleanly.
    non_gated = DummyNonGatedMLPCausalLM()
    ng_val = validate_swiglu_architecture(non_gated)
    assert ng_val["supported"] is False
    assert len(ng_val["unsupported_layers"]) == 3
    with pytest.raises(UnsupportedDACEArchitectureError, match="not a Dense SwiGLU|non-SwiGLU"):
        discover_swiglu_layers(non_gated)

    # GeGLU (GELU activation) rejected cleanly.
    geglu = DummyGeGLUCausalLM()
    with pytest.raises(UnsupportedDACEArchitectureError, match="non-SwiGLU activation"):
        discover_swiglu_layers(geglu)

    # MoE routed expert model rejected cleanly.
    moe = DummyMoERoutedCausalLM()
    moe_val = validate_swiglu_architecture(moe)
    assert moe_val["supported"] is False
    assert moe_val["moe_routed_layers"] == [0, 1, 2]
    with pytest.raises(UnsupportedDACEArchitectureError, match="MoE"):
        discover_swiglu_layers(moe)

    # Hybrid linear-attention rejected by default, opt-in allowed with explicit limitation warning.
    hybrid = DummyHybridLinearAttentionCausalLM()
    with pytest.raises(UnsupportedDACEArchitectureError, match="hybrid linear-attention"):
        discover_swiglu_layers(hybrid)
    h_specs, h_val = discover_swiglu_layers(hybrid, allow_hybrid_attention=True)
    assert h_val["supported"] is True
    assert h_val["hybrid_linear_attention_layers"] == [1]
    assert len(h_specs) == 2


def test_dace_eq6_causal_verification_flips_margin_caps_steps_and_restores_cleanly():
    m0, m_edit, pairs = _build_side_effect_pair_models(num_layers=6, target_layer=2, target_neuron=7)
    report = diagnose_dace_side_effect_neurons(m0, m_edit, pairs, layer_fraction=2.0 / 3.0, top_k=5)
    top_neuron = [report.top_neurons[0]]

    # Suppressing / inverting the injected neuron with negative lambda sharply lowers / flips margin.
    suppress = verify_dace_causal_effect(m_edit, pairs[:6], top_neuron, lam=-2.5, max_intervention_steps=32)
    assert suppress["intervened_mean_margin"] < suppress["baseline_mean_margin"]
    assert suppress["margin_delta"] < -1.0
    assert suppress["cleanly_restored"] is True
    assert suppress["max_post_exit_restore_diff"] <= 1e-6
    assert suppress["design_boundary"] == DACE_DESIGN_BOUNDARY

    # Amplifying with positive lambda increases margin.
    amplify = verify_dace_causal_effect(m_edit, pairs[:6], top_neuron, lam=1.5, max_intervention_steps=32)
    assert amplify["margin_delta"] > 0.5
    assert amplify["cleanly_restored"] is True

    # Strict max_intervention_steps enforcement across sequential decode calls.
    sample_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        baseline_logits = m_edit(sample_ids).logits.clone()

    with dace_activation_intervention(m_edit, top_neuron, lam=-2.0, max_intervention_steps=3) as state:
        with torch.no_grad():
            step_diffs = []
            for _ in range(6):
                cur_logits = m_edit(sample_ids).logits
                step_diffs.append(float((cur_logits - baseline_logits).abs().max().item()))
        assert state.steps_applied == 3
        assert state.steps_skipped == 3

    # First 3 steps modified; steps 3..5 bit-exact unmodified.
    assert all(d > 1e-3 for d in step_diffs[:3])
    assert all(d == 0.0 for d in step_diffs[3:])

    # After context exit, hooks are gone and forward matches baseline bit-for-bit.
    with torch.no_grad():
        after_logits = m_edit(sample_ids).logits
    assert torch.equal(after_logits, baseline_logits)

    # Full-sequence forward with explicit prompt_length caps token positions strictly at prompt_length + max_steps.
    long_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    captured_mod: list[torch.Tensor] = []
    captured_base: list[torch.Tensor] = []
    mod_down = m_edit.get_submodule("model.layers.2.mlp.down_proj")
    with torch.no_grad():
        h_base = mod_down.register_forward_pre_hook(lambda _m, a: captured_base.append(a[0].detach().clone()))
        try:
            m_edit(long_ids)
        finally:
            h_base.remove()

    with dace_activation_intervention(
        m_edit, top_neuron, lam=-2.0, max_intervention_steps=2, prompt_length=3
    ):
        with torch.no_grad():
            h_mod = mod_down.register_forward_pre_hook(lambda _m, a: captured_mod.append(a[0].detach().clone()))
            try:
                m_edit(long_ids)
            finally:
                h_mod.remove()

    delta_seq = (captured_mod[0] - captured_base[0])[0, :, top_neuron[0].neuron_index]  # shape (8,)
    # With prompt_length=3 and max_intervention_steps=2, positions 0..3 (< 3 + 2 - 1 = 4) produce
    # the first 2 generated-token logits (matching KV-cached decode); positions 4..7 are untouched.
    assert torch.all(delta_seq[:4].abs() > 1e-3)
    assert torch.all(delta_seq[4:] == 0.0)


def test_dace_gradient_matches_finite_differences_and_consistency_penalty():
    """Verify exact Eq. 2 summed gradient via finite differences and Eq. 4-5 c_j^2 consistency weighting."""
    m0 = DummySwiGLUCausalLM(vocab_size=24, d_model=8, d_inter=10, num_layers=3, seed=99).double()
    m_edit = copy.deepcopy(m0)
    with torch.no_grad():
        m_edit.model.layers[1].mlp.gate_proj.bias[3] = 1.5
        m_edit.model.layers[1].mlp.up_proj.bias[3] = 1.5

    pair = ContrastPair(prompt_ids=(1, 2, 3), positive_ids=(10, 11), negative_ids=(15, 16))
    report = diagnose_dace_side_effect_neurons(
        m0, m_edit, [pair], layer_fraction=2.0 / 3.0, positive_only=False, top_k=20
    )

    # Numerically differentiate Delta_margin w.r.t. adding uniform epsilon to layer 1, neuron 3 across all tokens.
    eps = 1e-6

    def _margin_with_shift(shift_val: float) -> float:
        def _hook(_mod, args):
            x = args[0].clone()
            x[..., 3] = x[..., 3] + shift_val
            return (x, *args[1:])

        h = m_edit.get_submodule("model.layers.1.mlp.down_proj").register_forward_pre_hook(_hook)
        try:
            with torch.no_grad():
                seq_p = torch.tensor([list(pair.prompt_ids) + list(pair.positive_ids)], dtype=torch.long)
                seq_n = torch.tensor([list(pair.prompt_ids) + list(pair.negative_ids)], dtype=torch.long)
                lp = F.log_softmax(m_edit(seq_p).logits[0, 2:4], dim=-1)
                ln = F.log_softmax(m_edit(seq_n).logits[0, 2:4], dim=-1)
                val_p = float(lp[0, 10] + lp[1, 11])
                val_n = float(ln[0, 15] + ln[1, 16])
                return val_p - val_n
        finally:
            h.remove()

    fd_grad = (_margin_with_shift(eps) - _margin_with_shift(-eps)) / (2.0 * eps)
    dace_grad = float(report.mean_grad_by_layer[1][3].item())
    assert dace_grad == pytest.approx(fd_grad, rel=1e-6, abs=1e-7)

    # Verify Eq. 5 consistency penalty c_j^2 directly: an outlier neuron positive on 2/4 pairs gets 0.25 weight.
    m0_c, m_edit_c, base_pairs = _build_side_effect_pair_models(
        num_layers=3, target_layer=1, target_neuron=2, late_layer=2
    )
    # Create 4 pairs where 2 have flipped (+ / -) labels so c_j = 0.5 and consistency^2 = 0.25.
    mixed_pairs = [
        base_pairs[0],
        base_pairs[1],
        ContrastPair(
            prompt_ids=base_pairs[2].prompt_ids,
            positive_ids=base_pairs[2].negative_ids,
            negative_ids=base_pairs[2].positive_ids,
        ),
        ContrastPair(
            prompt_ids=base_pairs[3].prompt_ids,
            positive_ids=base_pairs[3].negative_ids,
            negative_ids=base_pairs[3].positive_ids,
        ),
    ]
    mixed_report = diagnose_dace_side_effect_neurons(
        m0_c, m_edit_c, mixed_pairs, layer_fraction=2.0 / 3.0, positive_only=False, top_k=20
    )
    c_val = float(mixed_report.consistency_by_layer[1][2].item())
    t_bar = float(mixed_report.mean_attribution_by_layer[1][2].item())
    s_val = float(mixed_report.scores_by_layer[1][2].item())
    assert c_val == pytest.approx(0.5)
    assert s_val == pytest.approx(max(t_bar, 0.0) * 0.25, rel=1e-12)


# ---------------------------------------------------------------------------
# Lightspeed Tests (timing.py & backend_trial.py)
# ---------------------------------------------------------------------------


def _fake_smi_runner(stdout: str, *, returncode: int = 0, stderr: str = "", seen_cmds: list[list[str]] | None = None):
    def _run(cmd, **_kwargs):
        if seen_cmds is not None:
            seen_cmds.append(list(cmd))
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    return _run


def test_lightspeed_gpu_clock_state_locked_unlocked_throttled_and_offline(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    seen: list[list[str]] = []

    # 1. Locked clocks (applications_clocks_setting=Active, bitmask 0x2).
    locked_csv = (
        "NVIDIA H100 80GB HBM3, 1590, 1590, 2619, 1980, 2619, "
        "1590, 2619, 1590, 2619, 240.5, 700.0, 700.0, 52, 0x0000000000000002, Active\n"
    )
    locked = timing.capture_gpu_clock_state(0, query_runner=_fake_smi_runner(locked_csv, seen_cmds=seen))
    assert locked["available"] is True
    assert locked["gpu_target"] == "2"  # mapped through CUDA_VISIBLE_DEVICES
    assert "-i" in seen[0] and seen[0][seen[0].index("-i") + 1] == "2"
    assert locked["gpu_name"] == "NVIDIA H100 80GB HBM3"
    assert locked["sm_clock_mhz"] == pytest.approx(1590.0)
    assert locked["memory_clock_mhz"] == pytest.approx(2619.0)
    assert locked["power_draw_w"] == pytest.approx(240.5)
    assert locked["power_limit_w"] == pytest.approx(700.0)
    assert locked["temperature_c"] == pytest.approx(52.0)
    assert locked["clock_locked"] is True
    assert locked["throttling_reasons"] == []
    assert locked["warnings"] == []

    # 2. Unlocked clocks with thermal + power throttling.
    unlocked_csv = (
        "NVIDIA GeForce RTX 4090, 1210, 1210, 9001, 2520, 9001, "
        "[N/A], [N/A], [N/A], [N/A], 448.2, [N/A], 450.0, 84, 0x0000000000000024, Not Active\n"
    )
    unlocked = timing.capture_gpu_clock_state(1, query_runner=_fake_smi_runner(unlocked_csv))
    assert unlocked["available"] is True
    assert unlocked["gpu_target"] == "3"
    assert unlocked["power_limit_w"] == pytest.approx(450.0)  # fell back to enforced.power.limit
    assert unlocked["clock_locked"] is False
    assert set(unlocked["throttling_reasons"]) == {"sw_power_cap", "sw_thermal_slowdown"}
    assert any("unlocked" in w.lower() for w in unlocked["warnings"])
    assert any("throttling" in w.lower() for w in unlocked["warnings"])

    # 3. Clock drift summary window across trial.
    window = timing.summarize_clock_state_window(locked, unlocked)
    assert window["clock_locked"] is False
    assert window["sm_clock_drift_mhz"] == pytest.approx(1210.0 - 1590.0)
    assert any("shifted during trial" in w for w in window["warnings"])

    # 4. Graceful offline / missing nvidia-smi handling.
    def _missing(*_a, **_kw):
        raise FileNotFoundError("nvidia-smi")

    offline = timing.capture_gpu_clock_state(0, query_runner=_missing)
    assert offline["available"] is False
    assert offline["status"] == "unavailable"
    assert "not found" in (offline["reason"] or "")

    # 5. StepTimer backward compatibility vs opt-in clock provenance.
    default_rec = timing.StepTimer("eval").finish(gpu_model="x", gpu_count=1, offload_enabled=False)
    assert "gpu_clock_state" not in default_rec
    clock_rec = timing.StepTimer("eval").finish(
        gpu_model="x",
        gpu_count=1,
        offload_enabled=False,
        include_gpu_clock_state=True,
        clock_query_runner=_fake_smi_runner(locked_csv),
    )
    assert clock_rec["gpu_clock_state"]["clock_locked"] is True


def test_lightspeed_interleaved_abab_order_and_linear_drift_immunity():
    # Simulate a severe linear thermal/boost clock-drift ramp: +0.5 ms per call across 20 pairs!
    # True latency: A = 10.0 ms, B = 8.0 ms (candidate B is genuinely 2.0 ms faster than A).
    # Under sequential AAAA...BBBB... (20 A then 20 B), A avg=14.75, B avg=22.75 => falsely claims SLOWER!
    seq_ref = [10.0 + 0.5 * k for k in range(20)]
    seq_cand = [8.0 + 0.5 * (20 + k) for k in range(20)]
    seq_sig = timing.evaluate_paired_significance(seq_ref, seq_cand, sigma_threshold=3.0)
    assert seq_sig["verdict"] == "slower"  # sequential benchmark completely fooled by drift!

    # Now run Lightspeed interleaved ABAB, ABBA, and randomized_block under the SAME linear drift ramp.
    def _run_with_drift(order_mode: str, *, true_a: float, true_b: float, drift_per_call: float, n_pairs: int = 20):
        state = {"now": 0.0, "step": 0, "log": []}

        def _make_arm(name: str, base_ms: float):
            def _fn():
                dur = base_ms + drift_per_call * state["step"]
                state["step"] += 1
                state["now"] += dur
                state["log"].append(name)
                return dur

            return _fn

        res = timing.interleaved_paired_benchmark(
            _make_arm("A", true_a),
            _make_arm("B", true_b),
            n_pairs=n_pairs,
            warmup=2,
            order_mode=order_mode,
            seed=17,
            sigma_threshold=3.0,
            sync_cuda=False,
            timer=lambda: state["now"],
            isolate_device_state=False,
        )
        return res, state["log"]

    # 1. Exact ABAB interleaving (after 2 interleaved warmup pairs) defeats the +0.5 ms/call drift!
    abab_res, abab_log = _run_with_drift("abab", true_a=10.0, true_b=8.0, drift_per_call=0.5, n_pairs=20)
    assert abab_log[:4] == ["A", "B", "A", "B"]  # warmup interleaved
    assert abab_res["execution_order"] == ["A", "B"] * 20
    assert abab_res["verdict"] == "faster"
    assert abab_res["paired_comparison"]["mean_diff"] == pytest.approx(1.5)  # +2.0 - 0.5 single-step offset

    # 2. Counterbalanced ABBA and balanced randomized_block achieve EXACT zero linear-drift bias!
    for mode in ("abba", "randomized_block"):
        faster_res, _ = _run_with_drift(mode, true_a=10.0, true_b=8.0, drift_per_call=0.5, n_pairs=20)
        assert faster_res["verdict"] == "faster"
        assert faster_res["paired_comparison"]["mean_diff"] == pytest.approx(2.0, abs=1e-9)

        # Identical true latency under severe +0.5 ms/call drift ramp -> ZERO bias, indistinguishable!
        null_res, _ = _run_with_drift(mode, true_a=10.0, true_b=10.0, drift_per_call=0.5, n_pairs=20)
        assert null_res["paired_comparison"]["mean_diff"] == pytest.approx(0.0, abs=1e-9)
        assert null_res["verdict"] == "indistinguishable_within_3sigma"
        assert null_res["paired_comparison"]["significant"] is False


def test_lightspeed_3sigma_significance_verdicts():
    # Significant speedup (> 3 sigma).
    ref_fast = [10.0, 10.2, 9.9, 10.1, 10.0, 10.15, 9.95, 10.05]
    cand_fast = [8.5, 8.6, 8.4, 8.55, 8.45, 8.6, 8.4, 8.5]
    sig_fast = timing.evaluate_paired_significance(ref_fast, cand_fast, sigma_threshold=3.0)
    assert sig_fast["verdict"] == "faster"
    assert sig_fast["significant"] is True
    assert sig_fast["z_score"] is not None and sig_fast["z_score"] > 3.0
    assert sig_fast["ci_low"] > 0.0
    assert sig_fast["speedup_ratio"] > 1.15

    # Significant slowdown (< -3 sigma).
    sig_slow = timing.evaluate_paired_significance(cand_fast, ref_fast, sigma_threshold=3.0)
    assert sig_slow["verdict"] == "slower"
    assert sig_slow["significant"] is True
    assert sig_slow["z_score"] is not None and sig_slow["z_score"] < -3.0
    assert sig_slow["ci_high"] < 0.0

    # Noisy indistinguishable difference (|z| < 3).
    ref_noisy = [10.0, 10.8, 9.2, 10.6, 9.4, 10.5, 9.5, 10.2]
    cand_noisy = [9.7, 11.1, 9.0, 10.9, 9.1, 10.2, 9.8, 10.1]
    sig_noisy = timing.evaluate_paired_significance(ref_noisy, cand_noisy, sigma_threshold=3.0)
    assert sig_noisy["verdict"] == "indistinguishable_within_3sigma"
    assert sig_noisy["significant"] is False
    assert sig_noisy["ci_low"] < 0.0 < sig_noisy["ci_high"]

    # Zero-variance edge cases stay strictly JSON-serializable (no Infinity/NaN).
    zv_same = timing.evaluate_paired_significance([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    assert zv_same["verdict"] == "indistinguishable_within_3sigma"
    assert zv_same["z_score"] == 0.0
    zv_fast = timing.evaluate_paired_significance([5.0, 5.0, 5.0], [4.0, 4.0, 4.0])
    assert zv_fast["verdict"] == "faster"
    assert zv_fast["zero_variance"] is True
    assert zv_fast["z_score"] is None
    json.dumps(zv_fast, allow_nan=False)


def test_lightspeed_numerical_correctness_and_silent_downcast_detection():
    g = torch.Generator().manual_seed(2026)
    ref_f64 = torch.randn((4, 32), generator=g, dtype=torch.float64) * 3.0

    # 1. Valid BF16 candidate against float64 reference passes.
    cand_bf16 = ref_f64.to(torch.bfloat16)
    ok_bf16 = timing.audit_numerical_correctness(cand_bf16, ref_f64, expected_dtype=torch.bfloat16)
    assert ok_bf16["passed"] is True
    assert ok_bf16["silent_downcast_detected"] is False
    assert ok_bf16["has_nan"] is False and ok_bf16["has_inf"] is False
    assert ok_bf16["max_abs_err"] is not None and ok_bf16["max_abs_err"] < 0.1
    assert ok_bf16["relative_l2_err"] is not None and ok_bf16["relative_l2_err"] <= ok_bf16["rtol"]

    # 2. Direct silent FP16 substitution when BF16 was expected is caught even if error is tiny!
    cand_fp16 = ref_f64.to(torch.float16)
    bad_fp16 = timing.audit_numerical_correctness(cand_fp16, ref_f64, expected_dtype="bfloat16", atol=0.1, rtol=0.1)
    assert bad_fp16["within_tolerance"] is True
    assert bad_fp16["silent_downcast_detected"] is True
    assert bad_fp16["passed"] is False
    assert "float16" in (bad_fp16["silent_downcast_reason"] or "")

    # 3. Stealth FP16 downcast + cast-back to FP32 is caught by grid-snapping guard!
    stealth_fp16_as_fp32 = ref_f64.to(torch.float16).to(torch.float32)
    bad_stealth_fp16 = timing.audit_numerical_correctness(
        stealth_fp16_as_fp32, ref_f64, expected_dtype=torch.float32, atol=0.1, rtol=0.1
    )
    assert bad_stealth_fp16["dtype_matches_expected"] is True
    assert bad_stealth_fp16["silent_downcast_detected"] is True
    assert bad_stealth_fp16["passed"] is False
    assert "float16" in (bad_stealth_fp16["silent_downcast_reason"] or "")

    # 4. Stealth BF16 downcast + cast-back to FP32 is caught!
    stealth_bf16_as_fp32 = ref_f64.to(torch.bfloat16).to(torch.float32)
    bad_stealth_bf16 = timing.audit_numerical_correctness(
        stealth_bf16_as_fp32, ref_f64, expected_dtype=torch.float32, atol=0.5, rtol=0.5
    )
    assert bad_stealth_bf16["silent_downcast_detected"] is True
    assert bad_stealth_bf16["passed"] is False
    assert "bfloat16" in (bad_stealth_bf16["silent_downcast_reason"] or "")

    # 5. Stealth FP16 overflow inside BF16 (large magnitude > 70000 valid in BF16, Inf in FP16).
    wide_ref = torch.tensor([1.0, -2.5, 65600.0, 120000.0, -95000.0, 0.5], dtype=torch.float64)
    true_wide_bf16 = wide_ref.to(torch.bfloat16)
    wide_ok = timing.audit_numerical_correctness(
        true_wide_bf16, wide_ref, expected_dtype=torch.bfloat16, atol=1024.0, rtol=0.05
    )
    assert wide_ok["silent_downcast_detected"] is False
    assert wide_ok["passed"] is True

    stealth_overflow_bf16 = wide_ref.to(torch.float16).to(torch.bfloat16)
    wide_bad = timing.audit_numerical_correctness(
        stealth_overflow_bf16, wide_ref, expected_dtype=torch.bfloat16, atol=1e9, rtol=1e9
    )
    assert wide_bad["silent_downcast_detected"] is True
    assert wide_bad["has_inf"] is True
    assert wide_bad["passed"] is False
    json.dumps(wide_bad, allow_nan=False)

    # 6. NaN and shape mismatch fail cleanly with JSON-safe output.
    cand_nan = ref_f64.to(torch.float32).clone()
    cand_nan[0, 0] = float("nan")
    nan_rep = timing.audit_numerical_correctness(cand_nan, ref_f64, expected_dtype=torch.float32)
    assert nan_rep["has_nan"] is True
    assert nan_rep["passed"] is False
    json.dumps(nan_rep, allow_nan=False)

    shape_rep = timing.audit_numerical_correctness(torch.zeros((2, 2)), torch.zeros((2, 3)))
    assert shape_rep["shape_match"] is False
    assert shape_rep["passed"] is False

    # 7. Mapping of tensors audited cleanly.
    map_rep = timing.audit_numerical_correctness(
        {"logits": ref_f64.to(torch.float32), "aux": ref_f64.to(torch.float32) * 2.0},
        {"logits": ref_f64, "aux": ref_f64 * 2.0},
        expected_dtype=torch.float32,
    )
    assert map_rep["passed"] is True
    assert set(map_rep["per_tensor"].keys()) == {"logits", "aux"}


def test_lightspeed_device_state_isolation_restores_flags_and_rng():
    orig_tf32 = torch.backends.cuda.matmul.allow_tf32
    orig_fp16_red = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    orig_cudnn_det = torch.backends.cudnn.deterministic
    orig_cudnn_bench = torch.backends.cudnn.benchmark
    orig_default_dtype = torch.get_default_dtype()

    torch.manual_seed(314159)
    saved_state = torch.random.get_rng_state().clone()
    expected_next = torch.rand(5)
    torch.random.set_rng_state(saved_state)

    with timing.DeviceStateIsolation(sync_cuda=False) as iso:
        torch.backends.cuda.matmul.allow_tf32 = not orig_tf32
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = not orig_fp16_red
        torch.backends.cudnn.deterministic = not orig_cudnn_det
        torch.backends.cudnn.benchmark = not orig_cudnn_bench
        torch.set_default_dtype(torch.float64 if orig_default_dtype != torch.float64 else torch.float32)
        torch.manual_seed(999999)
        _ = torch.rand(10)

    assert iso.report["device_state_restored"] is True
    assert iso.report["restore_errors"] == []
    assert "cuda.matmul.allow_tf32" in iso.report["mutated_fields"]
    assert "cuda.matmul.allow_fp16_reduced_precision_reduction" in iso.report["mutated_fields"]
    assert "cudnn.deterministic" in iso.report["mutated_fields"]
    assert "cudnn.benchmark" in iso.report["mutated_fields"]
    assert "default_dtype" in iso.report["mutated_fields"]
    assert "cpu_rng_state" in iso.report["mutated_fields"]

    assert torch.backends.cuda.matmul.allow_tf32 == orig_tf32
    assert torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction == orig_fp16_red
    assert torch.backends.cudnn.deterministic == orig_cudnn_det
    assert torch.backends.cudnn.benchmark == orig_cudnn_bench
    assert torch.get_default_dtype() == orig_default_dtype
    assert torch.equal(torch.rand(5), expected_next)

    # Also restores cleanly even when trial raises an exception.
    iso_err = timing.DeviceStateIsolation(sync_cuda=False)
    with pytest.raises(RuntimeError, match="trial boom"):
        with iso_err:
            torch.backends.cuda.matmul.allow_tf32 = not orig_tf32
            raise RuntimeError("trial boom")
    assert torch.backends.cuda.matmul.allow_tf32 == orig_tf32
    assert iso_err.report["device_state_restored"] is True
    assert "cuda.matmul.allow_tf32" in iso_err.report["mutated_fields"]


def test_backend_trial_lightspeed_comparison_end_to_end_and_manifest(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    g = torch.Generator().manual_seed(77)
    ref_tensor = torch.randn((8, 16), generator=g, dtype=torch.float64)
    locked_csv = (
        "NVIDIA A100-SXM4-80GB, 1410, 1410, 1593, 1410, 1593, "
        "1410, 1593, 1410, 1593, 210.0, 400.0, 400.0, 48, 0x0000000000000002, Active\n"
    )
    orig_tf32 = torch.backends.cuda.matmul.allow_tf32

    # 1. Faster, numerically accurate candidate that also attempts to mutate allow_tf32 + RNG -> restored & accepted.
    clock_state = {"t": 0.0}

    def _ref_fn():
        clock_state["t"] += 10.0
        return ref_tensor

    def _cand_fn():
        clock_state["t"] += 7.0
        torch.backends.cuda.matmul.allow_tf32 = not orig_tf32
        _ = torch.rand(4)
        return ref_tensor.to(torch.bfloat16)

    manifest: dict[str, Any] = {}
    rec = backend_trial.run_lightspeed_comparison(
        _ref_fn,
        _cand_fn,
        n_pairs=6,
        warmup=1,
        order_mode="abab",
        sigma_threshold=3.0,
        sync_cuda=False,
        timer=lambda: clock_state["t"],
        expected_dtype=torch.bfloat16,
        clock_query_runner=_fake_smi_runner(locked_csv),
        label_reference="baseline_bf16",
        label_candidate="fused_kernel_bf16",
        manifest=manifest,
        trial_name="kernel_trial_01",
    )

    assert rec["schema"] == "lightspeed_trial_v1"
    assert rec["execution_order"] == ["A", "B"] * 6
    assert rec["verdict"] == "faster"
    assert rec["accepted"] is True
    assert rec["numerical_audit"]["passed"] is True
    assert rec["numerical_audit"]["silent_downcast_detected"] is False
    assert rec["gpu_clock_state"]["clock_locked"] is True
    assert rec["device_state"]["device_state_restored"] is True
    assert "cuda.matmul.allow_tf32" in rec["device_state"]["mutated_fields"]
    assert "cpu_rng_state" in rec["device_state"]["mutated_fields"]
    assert torch.backends.cuda.matmul.allow_tf32 == orig_tf32
    assert "kernel_trial_01" in manifest["backend_trials"]
    assert len(manifest["backend_trials_history"]) == 1
    json.dumps(rec, allow_nan=False)

    # 2. Faster candidate that silently downcasts to FP16 is REJECTED despite 3-sigma speedup!
    def _cheating_fp16_cand():
        clock_state["t"] += 4.0
        return ref_tensor.to(torch.float16)

    rejected = backend_trial.run_lightspeed_comparison(
        _ref_fn,
        _cheating_fp16_cand,
        n_pairs=6,
        warmup=1,
        order_mode="abab",
        sync_cuda=False,
        timer=lambda: clock_state["t"],
        expected_dtype=torch.bfloat16,
        clock_query_runner=_fake_smi_runner(locked_csv),
    )
    assert rejected["verdict"] == "faster"
    assert rejected["numerical_audit"]["silent_downcast_detected"] is True
    assert rejected["numerical_audit"]["passed"] is False
    assert rejected["accepted"] is False
    assert any("float16" in r for r in rejected["rejection_reasons"])


def test_backend_trial_cli_records_clock_state_device_state_and_paired_comparison(tmp_path, monkeypatch, capsys):
    prompts_file = tmp_path / "prompts.json"
    prompts_file.write_text(json.dumps(["prompt 1", "prompt 2"]), encoding="utf-8")
    record_file = tmp_path / "record.json"

    unlocked_csv = (
        "NVIDIA RTX 4090, 210, 210, 405, 2520, 9001, "
        "[N/A], [N/A], [N/A], [N/A], 15.0, [N/A], 450.0, 41, 0x0000000000000001, Not Active\n"
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(timing.subprocess, "run", _fake_smi_runner(unlocked_csv))
    monkeypatch.setattr(backend, "card_free", lambda _idx: 16 * 1024 ** 3)

    orig_tf32 = torch.backends.cuda.matmul.allow_tf32

    class _FakeEngine:
        def __init__(self, settings):
            self.settings = settings

        def get_tokenizer(self):
            return None

    monkeypatch.setattr(backend, "build_vllm_engine", lambda settings, model, revision=None: _FakeEngine(settings))

    calls: list[dict[str, Any]] = []

    def _fake_generate(engine, prompts, budget, emit=False):
        calls.append(dict(engine.settings))
        # Mutate TF32 inside candidate call to prove CLI isolates & restores device state.
        if engine.settings.get("max_num_seqs") == 16:
            torch.backends.cuda.matmul.allow_tf32 = not orig_tf32
        return len(prompts) * 8, 0.25, ["ok"] * len(prompts)

    monkeypatch.setattr(backend, "generate_and_measure", _fake_generate)

    # 1. Legacy single-candidate CLI mode stays backward compatible and attaches clock + device_state.
    rc = backend_trial.main([
        "--model", "dummy/model",
        "--settings-json", json.dumps({"max_num_seqs": 16}),
        "--prompts-file", str(prompts_file),
        "--budget", "32",
        "--warmup", "1",
        "--record-file", str(record_file),
    ])
    assert rc == 0
    assert torch.backends.cuda.matmul.allow_tf32 == orig_tf32
    rec = json.loads(record_file.read_text(encoding="utf-8"))
    assert rec["status"] == "measured"
    assert rec["tokens"] == 16
    assert rec["gpu_clock_state"]["available"] is True
    assert rec["gpu_clock_state"]["clock_locked"] is False
    assert any("unlocked" in w.lower() for w in rec["gpu_clock_state"]["warnings"])
    assert rec["device_state"]["device_state_restored"] is True
    assert "cuda.matmul.allow_tf32" in rec["device_state"]["mutated_fields"]
    stdout = capsys.readouterr().out
    assert backend.CHILD_RECORD_MARKER in stdout

    # 2. Paired Lightspeed CLI mode via --reference-settings-json records interleaved 3-sigma comparison.
    calls.clear()
    record_file_paired = tmp_path / "record_paired.json"
    rc2 = backend_trial.main([
        "--model", "dummy/model",
        "--settings-json", json.dumps({"max_num_seqs": 16}),
        "--reference-settings-json", json.dumps({"max_num_seqs": 4}),
        "--paired-repeats", "4",
        "--order-mode", "abab",
        "--prompts-file", str(prompts_file),
        "--budget", "32",
        "--warmup", "1",
        "--record-file", str(record_file_paired),
    ])
    assert rc2 == 0
    rec2 = json.loads(record_file_paired.read_text(encoding="utf-8"))
    assert rec2["status"] == "measured"
    assert rec2["lightspeed_comparison"]["execution_order"] == ["A", "B"] * 4
    assert rec2["lightspeed_comparison"]["verdict"] in ("faster", "slower", "indistinguishable_within_3sigma")
    assert rec2["lightspeed_comparison"]["gpu_clock_state"]["clock_locked"] is False
    assert rec2["lightspeed_comparison"]["device_state"]["device_state_restored"] is True
    # Warmup (1 pair = A, B) + 4 measured pairs (4x A, B) = 10 interleaved calls.
    assert [c["max_num_seqs"] for c in calls] == [4, 16] * 5
