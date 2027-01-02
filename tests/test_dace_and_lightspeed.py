"""Unit tests for DACE paired-model side-effect neuron diagnostics and Lightspeed measurement defenses (issue #1419)."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from ablator import backend, backend_trial, timing
from ablator.evaluate.dace_diagnostics import (
    ContrastPair,
    UnsupportedDACEArchitectureError,
    build_dace_design_boundary,
    dace_activation_intervention,
    diagnose_dace_side_effect_neurons,
    discover_swiglu_layers,
    record_dace_report_to_manifest,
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


class DummyCustomActGatedCausalLM(nn.Module):
    def __init__(self, act_mod: nn.Module | None, *, config: Any = None, d_model: int = 8, d_inter: int = 12) -> None:
        super().__init__()
        self.config = config
        self.model = nn.Module()
        layers = []
        for _ in range(3):
            layer = nn.Module()
            mlp = nn.Module()
            mlp.gate_proj = nn.Linear(d_model, d_inter)
            mlp.up_proj = nn.Linear(d_model, d_inter)
            mlp.down_proj = nn.Linear(d_inter, d_model)
            if act_mod is not None:
                mlp.act_fn = act_mod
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


class DummyLFM2ConvHybridCausalLM(nn.Module):
    """LFM2-style conv + full_attention hybrid with feed_forward.{w1, w3, w2} and SiLU."""

    def __init__(self, d_model: int = 12, d_inter: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_act="silu",
            layer_types=["conv", "full_attention", "conv"],
        )
        self.model = nn.Module()
        layers = []
        for idx in range(3):
            layer = nn.Module()
            if idx in (0, 2):
                layer.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
            else:
                layer.self_attn = DummyCausalAttention(d_model)
            ff = nn.Module()
            ff.w1 = nn.Linear(d_model, d_inter)
            ff.w3 = nn.Linear(d_model, d_inter)
            ff.w2 = nn.Linear(d_inter, d_model)
            ff.act_fn = nn.SiLU()
            layer.feed_forward = ff
            layers.append(layer)
        self.model.layers = nn.ModuleList(layers)


class SimpleWhitespaceTokenizer:
    """Minimal deterministic tokenizer supporting BOS/EOS and contextual word splitting."""

    bos_token = "<bos>"
    eos_token = "<eos>"
    eos_token_id = 31

    def __init__(self, vocab_map: dict[str, int]) -> None:
        self.vocab_map = {"<bos>": 0, "<eos>": 31, **vocab_map}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self.vocab_map[tok] for tok in text.strip().split()]
        if add_special_tokens:
            return [0] + ids
        return ids


class MergingBoundaryTokenizer:
    """Mock BPE tokenizer that merges 'hel' + 'lo' across prompt/continuation boundaries."""

    eos_token_id = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        prefix = [0] if add_special_tokens else []
        if text == "hel":
            return prefix + [1, 2]
        if text == "hello":
            return prefix + [9]  # merged across boundary: [0, 1, 2] is NOT a prefix of [0, 9]
        if text == "hel lo":
            return prefix + [1, 2, 3]
        raise KeyError(text)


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
        w_u = m_edit.lm_head.weight  # (vocab, d_model)
        contrast_dir = (
            sum(w_u[t] for t in pos_tokens) / float(len(pos_tokens))
            - sum(w_u[t] for t in neg_tokens) / float(len(neg_tokens))
        )
        contrast_dir = contrast_dir / contrast_dir.norm().clamp_min(1e-8)

        # Target neuron in first 2/3 of layers: write along contrast_dir and shift activation strongly in M_edit.
        for model in (m0, m_edit):
            model.model.layers[target_layer].mlp.down_proj.weight[:, target_neuron].copy_(contrast_dir * 3.0)
        m_edit.model.layers[target_layer].mlp.gate_proj.bias[target_neuron] = 3.0
        m_edit.model.layers[target_layer].mlp.up_proj.bias[target_neuron] = 3.0

        # Strong neuron in final 1/3 (late_layer) to test layer_fraction=2/3 filtering.
        for model in (m0, m_edit):
            model.model.layers[late_layer].mlp.gate_proj.weight[late_neuron].zero_()
            model.model.layers[late_layer].mlp.up_proj.weight[late_neuron].zero_()
            model.model.layers[late_layer].mlp.down_proj.weight[:, late_neuron].copy_(contrast_dir * 5.0)
        m_edit.model.layers[late_layer].mlp.gate_proj.bias[late_neuron] = 4.0
        m_edit.model.layers[late_layer].mlp.up_proj.bias[late_neuron] = 4.0

        # Opposing distractor neuron (negative attribution -> clamped by max(T_bar, 0)).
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

    assert report.searched_layers == [0, 1, 2, 3]
    assert report.layer_selection_mode == "leading_layer_fraction"
    assert report.layer_fraction == pytest.approx(2.0 / 3.0)
    assert report.num_total_layers == 6
    assert report.num_pairs == 16
    assert report.pair_count_advisory is None
    assert len(report.top_neurons) >= 1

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

    # JSON serialization, design boundary, and manifest recording.
    manifest: dict[str, Any] = {}
    recorded = record_dace_report_to_manifest(manifest, report)
    encoded = json.dumps(recorded, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["schema"] == "dace_diagnostics_v1"
    assert decoded["design_boundary"]["inference_time_diagnostic_only"] is True
    assert decoded["design_boundary"]["permanent_weight_edit"] is False
    assert "64.8%" in decoded["design_boundary"]["coherence_degradation_warning"]
    assert "60.8%" in decoded["design_boundary"]["coherence_degradation_warning"]
    assert "contrast" in decoded["design_boundary"]["contrast_pair_requirement_warning"].lower()
    assert "dace_side_effect_diagnostics" in manifest["diagnostics"]

    # Explicit layer_indices overrides layer_fraction cleanly without misreporting layer_fraction.
    explicit_report = diagnose_dace_side_effect_neurons(
        m0,
        m_edit,
        pairs[:4],
        layer_indices=[2, 5],
        top_k=10,
    )
    assert explicit_report.searched_layers == [2, 5]
    assert explicit_report.layer_selection_mode == "explicit_layer_indices"
    assert explicit_report.layer_fraction is None
    top_coords = [(n.layer, n.neuron_index) for n in explicit_report.top_neurons[:2]]
    assert (5, 4) in top_coords
    assert (2, 7) in top_coords


def test_dace_asymmetric_lengths_eos_exclusion_multi_candidate_and_nonfinite_guard():
    """Verify DACE Eq. 2 uses mean token log-prob excluding EOS (immune to length asymmetry)."""
    m0 = DummySwiGLUCausalLM(vocab_size=32, d_model=12, d_inter=16, num_layers=3, seed=55).double()
    m_edit = copy.deepcopy(m0)
    with torch.no_grad():
        m_edit.model.layers[1].mlp.gate_proj.bias[4] = 2.0
        m_edit.model.layers[1].mlp.up_proj.bias[4] = 2.0

    eos_id = 31
    # Asymmetric lengths: positive has 2 content tokens + EOS; negative has 14 content tokens + EOS!
    pos_seq = (20, 21, eos_id)
    neg_seq = (22, 23, 24, 25, 26, 27, 28, 29, 22, 23, 24, 25, 26, 27, eos_id)
    prompt_ids = (1, 2, 3, 4)
    pair = ContrastPair(prompt_ids=prompt_ids, positive_ids=pos_seq, negative_ids=neg_seq)

    report = diagnose_dace_side_effect_neurons(
        m0, m_edit, [pair], layer_fraction=2.0 / 3.0, eos_token_id=eos_id, positive_only=False
    )

    # Hand-compute exact mean token log-probability excluding EOS.
    with torch.no_grad():
        p_in = torch.tensor([list(prompt_ids) + list(pos_seq)], dtype=torch.long)
        n_in = torch.tensor([list(prompt_ids) + list(neg_seq)], dtype=torch.long)
        lp_pos = F.log_softmax(m_edit(p_in).logits[0, 3 : 3 + len(pos_seq)], dim=-1)
        lp_neg = F.log_softmax(m_edit(n_in).logits[0, 3 : 3 + len(neg_seq)], dim=-1)
        # Exclude trailing EOS (last token of each continuation).
        s_pos = sum(float(lp_pos[k, pos_seq[k]].item()) for k in range(len(pos_seq) - 1)) / float(len(pos_seq) - 1)
        s_neg = sum(float(lp_neg[k, neg_seq[k]].item()) for k in range(len(neg_seq) - 1)) / float(len(neg_seq) - 1)
        expected_margin = s_pos - s_neg

    assert report.excluded_eos_token_ids == [eos_id]
    assert report.per_item_margins[0] == pytest.approx(expected_margin, rel=1e-12, abs=1e-12)
    # Summed log-probs would differ wildly (~40+) because neg is 7x longer than pos!
    assert abs(report.per_item_margins[0]) < 5.0

    # Multi-candidate averaging: mean of two positive continuations vs two negative continuations.
    pair_multi = ContrastPair(
        prompt_ids=prompt_ids,
        positive_ids_list=((20, 21, eos_id), (20, 22, eos_id)),
        negative_ids_list=((25, 26, eos_id), (27, 28, 29, eos_id)),
    )
    multi_report = diagnose_dace_side_effect_neurons(
        m0, m_edit, [pair_multi], layer_fraction=2.0 / 3.0, eos_token_id=eos_id
    )
    assert math.isfinite(multi_report.mean_behavioral_margin)

    # Non-target vocab entries masked with -inf are allowed; +inf / NaN / target -inf fail closed!
    m_masked = copy.deepcopy(m_edit)
    with torch.no_grad():
        # Vocab token 30 is NOT in prompt, pos_seq, or neg_seq -> masking it to -inf must work cleanly.
        m_masked.lm_head.weight[30].zero_()

    orig_fwd = m_masked.forward

    def _masked_fwd(input_ids, attention_mask=None, use_cache=False):
        out = orig_fwd(input_ids, attention_mask=attention_mask, use_cache=use_cache)
        logits = out.logits.clone()
        logits[..., 30] = float("-inf")
        return SimpleNamespace(logits=logits)

    m_masked.forward = _masked_fwd  # type: ignore[method-assign]
    masked_rep = diagnose_dace_side_effect_neurons(
        m0, m_masked, [pair], layer_fraction=2.0 / 3.0, eos_token_id=eos_id
    )
    assert math.isfinite(masked_rep.mean_behavioral_margin)

    # Non-finite +inf logits (or -inf on a target continuation token) must raise ValueError cleanly.
    m_bad = copy.deepcopy(m_edit)
    with torch.no_grad():
        m_bad.lm_head.weight[20].fill_(float("inf"))
    with pytest.raises(ValueError, match="non-finite"):
        diagnose_dace_side_effect_neurons(m0, m_bad, [pair], layer_fraction=2.0 / 3.0, eos_token_id=eos_id)


def test_dace_contextual_tokenization_and_boundary_merge_guard():
    m0 = DummySwiGLUCausalLM(vocab_size=32, d_model=12, d_inter=16, num_layers=3, seed=7)
    m_same = copy.deepcopy(m0)
    tok = SimpleWhitespaceTokenizer({"hello": 1, "world": 2, "yes": 5, "good": 6, "no": 9, "bad": 10})

    # Clean contextual boundary (including a pre-templated prompt already starting with <bos>).
    pairs = [
        {"prompt": "<bos> hello world", "positive": " yes good <eos>", "negative": " no bad <eos>"},
        {"prompt": "world hello", "positive": " yes good", "negative": " no bad"},
    ]

    with torch.inference_mode():
        report = diagnose_dace_side_effect_neurons(m0, m_same, pairs, tokenizer=tok, layer_fraction=2.0 / 3.0)

    assert report.searched_layers == [0, 1]
    assert report.positive_score_count == 0
    assert report.top_neurons == []
    assert report.excluded_eos_token_ids == [31]
    assert report.pair_count_advisory is not None

    # Cross-boundary BPE merge ("hel" + "lo" -> [9], not prefixed by [1, 2]) fails closed cleanly.
    merge_tok = MergingBoundaryTokenizer()
    with pytest.raises(ValueError, match="boundary|prefix|BPE"):
        diagnose_dace_side_effect_neurons(
            m0,
            m_same,
            [{"prompt": "hel", "positive": "lo", "negative": " lo"}],
            tokenizer=merge_tok,
        )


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
    with pytest.raises(UnsupportedDACEArchitectureError, match="SwiGLU"):
        discover_swiglu_layers(non_gated)

    # Real transformers activation classes: ONLY SiLUActivation passes; Gemma GELUTanh, AccurateGELU,
    # Mish, XIELU, Linear, and Gemma config.hidden_activation="gelu_pytorch_tanh" are ALL rejected!
    # (Gate classes added in newer transformers so the test also runs cleanly on older PyTorch 2.1 / transformers <= 4.53.)
    import transformers.activations as hf_acts

    silu_cls = getattr(hf_acts, "SiLUActivation", nn.SiLU)
    silu_model = DummyCustomActGatedCausalLM(silu_cls(), config=SimpleNamespace(hidden_act="silu"))
    _, silu_val = discover_swiglu_layers(silu_model)
    assert silu_val["supported"] is True

    bad_act_classes = [
        getattr(hf_acts, cls_name)
        for cls_name in (
            "GELUTanh",
            "PytorchGELUTanh",
            "AccurateGELUActivation",
            "MishActivation",
            "XIELUActivation",
            "LinearActivation",
        )
        if hasattr(hf_acts, cls_name)
    ]
    assert bad_act_classes
    for bad_cls in bad_act_classes:
        bad_model = DummyCustomActGatedCausalLM(bad_cls(), config=None)
        with pytest.raises(UnsupportedDACEArchitectureError, match="allowlist|SwiGLU"):
            discover_swiglu_layers(bad_model)

    # Gemma-style hidden_activation="gelu_pytorch_tanh" rejected even when act_fn is omitted!
    gemma_cfg_model = DummyCustomActGatedCausalLM(
        None, config=SimpleNamespace(hidden_activation="gelu_pytorch_tanh")
    )
    with pytest.raises(UnsupportedDACEArchitectureError, match="hidden_activation"):
        discover_swiglu_layers(gemma_cfg_model)

    # Missing activation proof on both module and config fails closed!
    unproven = DummyCustomActGatedCausalLM(None, config=None)
    with pytest.raises(UnsupportedDACEArchitectureError, match="could not verify SiLU/Swish"):
        discover_swiglu_layers(unproven)

    # MoE routed expert model rejected cleanly.
    moe = DummyMoERoutedCausalLM()
    moe_val = validate_swiglu_architecture(moe)
    assert moe_val["supported"] is False
    assert moe_val["moe_routed_layers"] == [0, 1, 2]
    with pytest.raises(UnsupportedDACEArchitectureError, match="MoE"):
        discover_swiglu_layers(moe)

    # Hybrid linear-attention AND LFM2 conv hybrid rejected by default; opt-in records explicit warning.
    for hybrid in (DummyHybridLinearAttentionCausalLM(), DummyLFM2ConvHybridCausalLM()):
        with pytest.raises(UnsupportedDACEArchitectureError, match="hybrid"):
            discover_swiglu_layers(hybrid)
        h_specs, h_val = discover_swiglu_layers(hybrid, allow_hybrid_attention=True)
        assert h_val["supported"] is True
        assert len(h_val["hybrid_linear_attention_layers"]) >= 1
        assert len(h_specs) == 2


def test_dace_eq6_causal_verification_prefill_plus_steps_and_module_validation():
    m0, m_edit, pairs = _build_side_effect_pair_models(num_layers=6, target_layer=2, target_neuron=7)
    report = diagnose_dace_side_effect_neurons(m0, m_edit, pairs, layer_fraction=2.0 / 3.0, top_k=5)
    top_neuron = [report.top_neurons[0]]

    # Mismatched layer vs module_name must raise ValueError (fail closed!).
    with pytest.raises(ValueError, match="does not match layer 2"):
        with dace_activation_intervention(
            m_edit,
            [{"layer": 2, "neuron_index": 7, "mean_delta": 1.0, "module_name": "model.layers.3.mlp.down_proj"}],
        ):
            pass

    # Default lam=-2.0 suppresses/inverts the injected neuron and records custom max_intervention_steps accurately.
    suppress = verify_dace_causal_effect(m_edit, pairs[:6], top_neuron, lam=-2.5, max_intervention_steps=16)
    assert suppress["intervened_mean_margin"] < suppress["baseline_mean_margin"]
    assert suppress["margin_delta"] < -0.3
    assert suppress["cleanly_restored"] is True
    assert suppress["max_post_exit_restore_diff"] <= 1e-6
    assert suppress["design_boundary"] == build_dace_design_boundary(max_intervention_steps=16)
    assert suppress["design_boundary"]["eq6_max_intervention_steps"] == 16
    assert "first 16 decoding steps" in suppress["design_boundary"]["coherence_degradation_warning"]
    assert suppress["hook"]["prompt_length"] is None
    assert suppress["hook"]["prompt_lengths"] == [4] * 6
    assert suppress["hook"]["prefill_applied"] is True
    assert suppress["hook"]["decode_steps_applied"] > 0
    assert suppress["hook"]["total_applied_calls"] == 12  # 6 pairs * (pos + neg)

    # Amplifying with positive lambda increases margin.
    amplify = verify_dace_causal_effect(m_edit, pairs[:6], top_neuron, lam=2.0, max_intervention_steps=32)
    assert amplify["margin_delta"] > 0.1
    assert amplify["cleanly_restored"] is True

    # Paper Eq. 6 window: prefill (call 0) + first max_intervention_steps (3) decoding calls = 4 calls intervened.
    sample_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        baseline_logits = m_edit(sample_ids).logits.clone()

    with dace_activation_intervention(
        m_edit, top_neuron, lam=-2.0, max_intervention_steps=3, include_prefill=True
    ) as state:
        with torch.no_grad():
            step_diffs = []
            for _ in range(7):
                cur_logits = m_edit(sample_ids).logits
                step_diffs.append(float((cur_logits - baseline_logits).abs().max().item()))
        assert state.prefill_applied is True
        assert state.decode_steps_applied == 3
        assert state.steps_applied == 4
        assert state.steps_skipped == 3

    assert all(d > 1e-3 for d in step_diffs[:4])
    assert all(d == 0.0 for d in step_diffs[4:])

    # include_prefill=False MUST skip call 0 (prefill) and apply strictly to decode calls 1..3!
    with dace_activation_intervention(
        m_edit, top_neuron, lam=-2.0, max_intervention_steps=3, include_prefill=False
    ) as state_no_pf:
        with torch.no_grad():
            step_diffs_no_pf = []
            for _ in range(7):
                cur_logits = m_edit(sample_ids).logits
                step_diffs_no_pf.append(float((cur_logits - baseline_logits).abs().max().item()))
        assert state_no_pf.prefill_applied is False
        assert state_no_pf.decode_steps_applied == 3
        assert state_no_pf.steps_applied == 3
        assert state_no_pf.steps_skipped == 4  # call 0 (prefill) + calls 4, 5, 6

    assert step_diffs_no_pf[0] == 0.0
    assert all(d > 1e-3 for d in step_diffs_no_pf[1:4])
    assert all(d == 0.0 for d in step_diffs_no_pf[4:])

    # After context exit, hooks are gone and forward matches baseline bit-for-bit.
    with torch.no_grad():
        after_logits = m_edit(sample_ids).logits
    assert torch.equal(after_logits, baseline_logits)

    # Full-sequence forward with prompt_length=3, max_intervention_steps=2:
    # - include_prefill=True shifts prefill (0..2) + 2 decode tokens (3..4); 5..7 untouched.
    # - include_prefill=False skips prefill (0..2), shifts ONLY decode tokens (3..4); 5..7 untouched.
    long_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    captured_mod: list[torch.Tensor] = []
    captured_mod_no_pf: list[torch.Tensor] = []
    captured_base: list[torch.Tensor] = []
    mod_down = m_edit.get_submodule("model.layers.2.mlp.down_proj")
    with torch.no_grad():
        h_base = mod_down.register_forward_pre_hook(lambda _m, a: captured_base.append(a[0].detach().clone()))
        try:
            m_edit(long_ids)
        finally:
            h_base.remove()

    with dace_activation_intervention(
        m_edit, top_neuron, lam=-2.0, max_intervention_steps=2, prompt_length=3, include_prefill=True
    ) as st_full:
        with torch.no_grad():
            h_mod = mod_down.register_forward_pre_hook(lambda _m, a: captured_mod.append(a[0].detach().clone()))
            try:
                m_edit(long_ids)
            finally:
                h_mod.remove()
        assert st_full.prefill_applied is True
        assert st_full.decode_steps_applied == 2

    delta_seq = (captured_mod[0] - captured_base[0])[0, :, top_neuron[0].neuron_index]
    assert torch.all(delta_seq[:5].abs() > 1e-3)
    assert torch.all(delta_seq[5:] == 0.0)

    with dace_activation_intervention(
        m_edit, top_neuron, lam=-2.0, max_intervention_steps=2, prompt_length=3, include_prefill=False
    ) as st_full_no_pf:
        with torch.no_grad():
            h_mod2 = mod_down.register_forward_pre_hook(lambda _m, a: captured_mod_no_pf.append(a[0].detach().clone()))
            try:
                m_edit(long_ids)
            finally:
                h_mod2.remove()
        assert st_full_no_pf.prefill_applied is False
        assert st_full_no_pf.decode_steps_applied == 2

    delta_seq_no_pf = (captured_mod_no_pf[0] - captured_base[0])[0, :, top_neuron[0].neuron_index]
    assert torch.all(delta_seq_no_pf[:3] == 0.0)
    assert torch.all(delta_seq_no_pf[3:5].abs() > 1e-3)
    assert torch.all(delta_seq_no_pf[5:] == 0.0)

    # Mixed per-module training modes MUST be preserved exactly across BOTH diagnose and verify!
    m0.train(True)
    m0.model.layers[0].eval()
    m0.model.layers[2].mlp.eval()
    m_edit.train(False)
    m_edit.model.layers[1].train(True)
    m_edit.model.layers[3].mlp.gate_proj.train(True)
    m0_modes_before = [(name, bool(mod.training)) for name, mod in m0.named_modules()]
    me_modes_before = [(name, bool(mod.training)) for name, mod in m_edit.named_modules()]

    _ = diagnose_dace_side_effect_neurons(m0, m_edit, pairs[:4], layer_fraction=2.0 / 3.0, top_k=5)
    assert [(name, bool(mod.training)) for name, mod in m0.named_modules()] == m0_modes_before
    assert [(name, bool(mod.training)) for name, mod in m_edit.named_modules()] == me_modes_before

    _ = verify_dace_causal_effect(m_edit, pairs[:4], top_neuron, lam=-2.0)
    assert [(name, bool(mod.training)) for name, mod in m_edit.named_modules()] == me_modes_before


def test_dace_gradient_matches_finite_differences_and_consistency_penalty():
    """Verify exact Eq. 2 summed gradient via finite differences and Eq. 4-5 c_j^2 consistency weighting."""
    m0 = DummySwiGLUCausalLM(vocab_size=24, d_model=8, d_inter=10, num_layers=3, seed=99).double()
    m_edit = copy.deepcopy(m0)
    with torch.no_grad():
        m_edit.model.layers[1].mlp.gate_proj.bias[3] = 1.5
        m_edit.model.layers[1].mlp.up_proj.bias[3] = 1.5

    pair = ContrastPair(prompt_ids=(1, 2, 3), positive_ids=(10, 11), negative_ids=(15, 16, 17))
    report = diagnose_dace_side_effect_neurons(
        m0, m_edit, [pair], layer_fraction=2.0 / 3.0, positive_only=False, top_k=20
    )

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
                ln = F.log_softmax(m_edit(seq_n).logits[0, 2:5], dim=-1)
                val_p = float((lp[0, 10] + lp[1, 11]) / 2.0)
                val_n = float((ln[0, 15] + ln[1, 16] + ln[2, 17]) / 3.0)
                return val_p - val_n
        finally:
            h.remove()

    fd_grad = (_margin_with_shift(eps) - _margin_with_shift(-eps)) / (2.0 * eps)
    dace_grad = float(report.mean_grad_by_layer[1][3].item())
    assert dace_grad == pytest.approx(fd_grad, rel=1e-6, abs=1e-7)

    # Verify Eq. 5 consistency penalty c_j^2 directly: positive on 2/4 pairs -> c_j = 0.5, c_j^2 = 0.25.
    m0_c, m_edit_c, base_pairs = _build_side_effect_pair_models(
        num_layers=3, target_layer=1, target_neuron=2, late_layer=2
    )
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


def _smi_row(
    *,
    index: int = 0,
    pci_bus_id: str = "00000000:01:00.0",
    uuid: str = "GPU-11111111-2222-3333-4444-555555555555",
    name: str = "NVIDIA H100 80GB HBM3",
    sm: str = "1590",
    gfx: str = "1590",
    mem: str = "2619",
    max_sm: str = "1980",
    max_mem: str = "2619",
    app_gfx: str = "1590",
    app_mem: str = "2619",
    def_app_gfx: str = "1590",
    def_app_mem: str = "2619",
    power_draw: str = "240.5",
    power_limit: str = "700.0",
    enforced_limit: str = "700.0",
    temp: str = "52",
    active_mask: str = "0x0000000000000002",
    app_flag: str = "Active",
) -> str:
    return (
        f"{index}, {pci_bus_id}, {uuid}, {name}, {sm}, {gfx}, {mem}, {max_sm}, {max_mem}, "
        f"{app_gfx}, {app_mem}, {def_app_gfx}, {def_app_mem}, {power_draw}, {power_limit}, "
        f"{enforced_limit}, {temp}, {active_mask}, {app_flag}"
    )


def test_lightspeed_gpu_clock_provenance_order_honest_lock_and_background_monitor(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setattr(timing, "_cuda_visible_uuids_from_torch", lambda: None)

    # 1. Instantaneous applications_clocks_setting=Active alone (app == default) MUST NOT claim clock_locked=True!
    active_default_csv = _smi_row(app_gfx="1590", def_app_gfx="1590", active_mask="0x2", app_flag="Active") + "\n"
    unconfirmed = timing.capture_gpu_clock_state(0, query_runner=_fake_smi_runner(active_default_csv))
    assert unconfirmed["available"] is True
    assert unconfirmed["gpu_mapping_verified"] is True
    assert unconfirmed["gpu_mapping_source"] == "single_gpu_host"
    assert unconfirmed["applications_clocks_limit_active"] is True
    assert unconfirmed["clock_locked"] is None  # cannot prove persistent lock from instantaneous flag alone
    assert any("not confirmed" in w.lower() for w in unconfirmed["warnings"])

    # 2. Explicit app != default override OR harness_locked_clocks=True confirms clock_locked=True.
    override_csv = _smi_row(app_gfx="1410", def_app_gfx="1590", sm="1410", gfx="1410", app_flag="Not Active") + "\n"
    locked_override = timing.capture_gpu_clock_state(0, query_runner=_fake_smi_runner(override_csv))
    assert locked_override["clock_locked"] is True
    assert locked_override["clock_lock_source"] == "applications_clock_override"
    assert locked_override["warnings"] == []

    locked_harness = timing.capture_gpu_clock_state(
        0, query_runner=_fake_smi_runner(active_default_csv), harness_locked_clocks=True
    )
    assert locked_harness["clock_locked"] is True
    assert locked_harness["clock_lock_source"] == "harness_locked_clocks"
    assert locked_harness["warnings"] == []

    # 3. Multi-GPU host under default FASTEST_FIRST (uninitialized CUDA) fails closed rather than guessing!
    two_gpu_csv = "\n".join([
        _smi_row(index=0, pci_bus_id="00000000:81:00.0", uuid="GPU-aaaa", name="GPU-B", sm="1200"),
        _smi_row(index=1, pci_bus_id="00000000:01:00.0", uuid="GPU-bbbb", name="GPU-A", sm="1800"),
    ]) + "\n"
    ambig = timing.capture_gpu_clock_state(0, query_runner=_fake_smi_runner(two_gpu_csv))
    assert ambig["available"] is False
    assert ambig["gpu_mapping_verified"] is False
    assert "FASTEST_FIRST" in (ambig["reason"] or "")

    # 4. Setting CUDA_DEVICE_ORDER=PCI_BUS_ID sorts by pci.bus_id deterministically (01:00.0 is index 0!).
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    pci_0 = timing.capture_gpu_clock_state(0, query_runner=_fake_smi_runner(two_gpu_csv))
    assert pci_0["available"] is True
    assert pci_0["gpu_mapping_source"] == "pci_bus_id_order"
    assert pci_0["gpu_name"] == "GPU-A"
    assert pci_0["sm_clock_mhz"] == pytest.approx(1800.0)

    # 5. Explicit UUID in CUDA_VISIBLE_DEVICES narrows -i directly.
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa")
    seen_cmds: list[list[str]] = []
    uuid_res = timing.capture_gpu_clock_state(
        0,
        query_runner=_fake_smi_runner(
            _smi_row(index=0, uuid="GPU-aaaa", name="GPU-B", sm="1200", active_mask="0x24", app_flag="Not Active") + "\n",
            seen_cmds=seen_cmds,
        ),
    )
    assert uuid_res["available"] is True
    assert uuid_res["gpu_mapping_source"] == "cuda_visible_devices_uuid"
    assert "-i" in seen_cmds[0] and seen_cmds[0][seen_cmds[0].index("-i") + 1] == "GPU-aaaa"
    assert set(uuid_res["throttling_reasons"]) == {"sw_power_cap", "sw_thermal_slowdown"}

    # 6. Background GPUClockMonitor catches mid-trial clock spike even when before == after!
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    seq_snaps = iter([
        _smi_row(sm="1410", app_gfx="1410", def_app_gfx="1590") + "\n",  # before
        _smi_row(sm="1860", app_gfx="1410", def_app_gfx="1590") + "\n",  # mid-trial spike!
        _smi_row(sm="1410", app_gfx="1410", def_app_gfx="1590") + "\n",  # after
    ])
    last_line = [_smi_row(sm="1410", app_gfx="1410", def_app_gfx="1590") + "\n"]

    def _seq_runner(_cmd, **_kw):
        try:
            line = next(seq_snaps)
            last_line[0] = line
        except StopIteration:
            line = last_line[0]
        return SimpleNamespace(returncode=0, stdout=line, stderr="")

    with timing.GPUClockMonitor(0, query_runner=_seq_runner, enable_background_sampling=False) as mon:
        mon.sample_now()
    assert mon.summary["in_trial_sample_count"] == 1
    assert mon.summary["sm_clock_drift_mhz"] == pytest.approx(0.0)
    assert mon.summary["sm_clock_min_mhz"] == pytest.approx(1410.0)
    assert mon.summary["sm_clock_max_mhz"] == pytest.approx(1860.0)
    assert mon.summary["sm_clock_range_mhz"] == pytest.approx(450.0)
    assert any("varied during trial window" in w for w in mon.summary["warnings"])

    # 7. Graceful offline / missing nvidia-smi handling + StepTimer backward compatibility.
    def _missing(*_a, **_kw):
        raise FileNotFoundError("nvidia-smi")

    offline = timing.capture_gpu_clock_state(0, query_runner=_missing)
    assert offline["available"] is False
    assert "not found" in (offline["reason"] or "")

    default_rec = timing.StepTimer("eval").finish(gpu_model="x", gpu_count=1, offload_enabled=False)
    assert "gpu_clock_state" not in default_rec
    clock_rec = timing.StepTimer("eval").finish(
        gpu_model="x",
        gpu_count=1,
        offload_enabled=False,
        include_gpu_clock_state=True,
        clock_query_runner=_fake_smi_runner(override_csv),
    )
    assert clock_rec["gpu_clock_state"]["clock_locked"] is True


def test_lightspeed_student_t_3sigma_critical_values_null_fpr_margin_and_zero_variance():
    alpha_3s = 0.5 * math.erfc(3.0 / math.sqrt(2.0))
    assert timing.student_t_critical(1, alpha_3s) == pytest.approx(235.8015, rel=1e-4)
    assert timing.student_t_critical(3, alpha_3s) == pytest.approx(9.2189, rel=1e-4)
    assert timing.student_t_critical(4, alpha_3s) == pytest.approx(6.6202, rel=1e-4)
    assert timing.student_t_critical(9, alpha_3s) == pytest.approx(4.0943, rel=1e-4)

    # Minimum n_pairs >= 5 enforced per Lightspeed §3.2.
    with pytest.raises(ValueError, match="at least 5"):
        timing.evaluate_paired_significance([10.0, 10.1, 9.9, 10.0], [8.0, 8.1, 7.9, 8.0])

    # Monte Carlo empirical false-positive rate check at n=5 (nominal 0.135%, old fixed z=3 bug was ~2%!).
    rng = random.Random(2026)
    false_faster = 0
    n_trials = 4000
    for _ in range(n_trials):
        a = [10.0 + rng.gauss(0.0, 0.5) for _ in range(5)]
        b = [10.0 + rng.gauss(0.0, 0.5) for _ in range(5)]
        if timing.evaluate_paired_significance(a, b, sigma_threshold=3.0)["verdict"] == "faster":
            false_faster += 1
    assert false_faster / float(n_trials) < 0.005  # well below 0.5% (expected ~0.135%)

    # Significant speedup, significant slowdown, noisy indistinguishable, and min_speedup_margin.
    ref_fast = [10.0, 10.2, 9.9, 10.1, 10.0, 10.15, 9.95, 10.05]
    cand_fast = [8.5, 8.6, 8.4, 8.55, 8.45, 8.6, 8.4, 8.5]
    sig_fast = timing.evaluate_paired_significance(ref_fast, cand_fast, sigma_threshold=3.0)
    assert sig_fast["verdict"] == "faster"
    assert sig_fast["significant"] is True
    assert sig_fast["t_statistic"] is not None and sig_fast["t_statistic"] >= sig_fast["t_critical"]
    assert sig_fast["p_value_one_sided"] is not None and sig_fast["p_value_one_sided"] <= sig_fast["alpha_one_sided"]
    assert sig_fast["geometric_speedup_ratio"] > 1.15

    # Requiring min_speedup_margin=0.25 rejects an ~18% speedup!
    sig_margin_fail = timing.evaluate_paired_significance(
        ref_fast, cand_fast, sigma_threshold=3.0, min_speedup_margin=0.25
    )
    assert sig_margin_fail["verdict"] == "indistinguishable_within_3sigma"
    assert sig_margin_fail["significant"] is False

    sig_slow = timing.evaluate_paired_significance(cand_fast, ref_fast, sigma_threshold=3.0)
    assert sig_slow["verdict"] == "slower"
    assert sig_slow["significant"] is True

    ref_noisy = [10.0, 10.8, 9.2, 10.6, 9.4, 10.5, 9.5, 10.2]
    cand_noisy = [9.7, 11.1, 9.0, 10.9, 9.1, 10.2, 9.8, 10.1]
    sig_noisy = timing.evaluate_paired_significance(ref_noisy, cand_noisy, sigma_threshold=3.0)
    assert sig_noisy["verdict"] == "indistinguishable_within_3sigma"
    assert sig_noisy["significant"] is False

    # Zero-variance constant timings MUST fail closed as indistinguishable (never divide by 0 -> faster!).
    zv_fast = timing.evaluate_paired_significance([5.0] * 6, [4.0] * 6)
    assert zv_fast["zero_variance"] is True
    assert zv_fast["t_statistic"] is None
    assert zv_fast["significant"] is False
    assert zv_fast["verdict"] == "indistinguishable_within_3sigma"
    assert zv_fast["warning"] is not None
    json.dumps(zv_fast, allow_nan=False)


def test_lightspeed_interleaved_drift_no_midloop_cache_flush_and_buffer_cloning(monkeypatch):
    # Severe linear drift ramp (+0.4 ms/call) with small realistic jitter (+/-0.02 ms) across 12 pairs.
    # Sequential AAAA...BBBB... is completely fooled into reporting SLOWER when B is genuinely 2.0 ms faster!
    jitter = [0.02, -0.01, 0.015, -0.02, 0.01, -0.015] * 2
    seq_ref = [10.0 + 0.4 * k + jitter[k] for k in range(12)]
    seq_cand = [8.0 + 0.4 * (12 + k) - jitter[k] for k in range(12)]
    assert timing.evaluate_paired_significance(seq_ref, seq_cand)["verdict"] == "slower"

    def _run_with_drift(order_mode: str, *, true_a: float, true_b: float, drift_per_call: float, n_pairs: int = 12):
        state = {"now": 0.0, "step": 0, "log": []}

        def _make_arm(name: str, base_ms: float):
            def _fn():
                j = 0.02 if (state["step"] % 3 == 0) else (-0.015 if state["step"] % 3 == 1 else 0.005)
                dur = base_ms + drift_per_call * state["step"] + j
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

    # Counterbalanced ABBA (default) & randomized_block cancel linear drift to near-zero bias!
    abba_res, abba_log = _run_with_drift("abba", true_a=10.0, true_b=8.0, drift_per_call=0.4, n_pairs=12)
    assert abba_log[:4] == ["A", "B", "A", "B"]  # interleaved warmup
    assert abba_res["execution_order"] == ["A", "B", "B", "A"] * 6
    assert abba_res["verdict"] == "faster"
    assert abba_res["paired_comparison"]["mean_diff"] == pytest.approx(2.0, abs=0.05)

    rb_null, _ = _run_with_drift("randomized_block", true_a=10.0, true_b=10.0, drift_per_call=0.4, n_pairs=12)
    assert rb_null["verdict"] == "indistinguishable_within_3sigma"
    assert abs(rb_null["paired_comparison"]["mean_diff"]) < 0.05

    abab_res, _ = _run_with_drift("abab", true_a=10.0, true_b=8.0, drift_per_call=0.4, n_pairs=12)
    assert abab_res["execution_order"] == ["A", "B"] * 12
    assert abab_res["verdict"] == "faster"

    # Verify torch.cuda.empty_cache is NEVER called inside the per-invocation benchmark loop!
    empty_cache_calls = [0]
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.__setitem__(0, empty_cache_calls[0] + 1))
    clk = {"t": 0.0, "i": 0}

    def _ref_clean():
        clk["i"] += 1
        clk["t"] += 10.0 + (0.05 if clk["i"] % 2 else -0.05)
        return torch.ones(16, dtype=torch.float64)

    def _cand_clean():
        clk["i"] += 1
        clk["t"] += 7.0 + (0.04 if clk["i"] % 2 else -0.04)
        return torch.ones(16, dtype=torch.bfloat16)

    timing.interleaved_paired_benchmark(
        _ref_clean, _cand_clean, n_pairs=6, warmup=1, sync_cuda=False, timer=lambda: clk["t"], isolate_device_state=True
    )
    assert empty_cache_calls[0] == 0

    # Verify shared/reused output buffer cannot alias across arms and mask numerical errors!
    shared_buf = torch.zeros(16, dtype=torch.float32)

    def _ref_shared():
        clk["i"] += 1
        clk["t"] += 10.0 + (0.05 if clk["i"] % 2 else -0.05)
        shared_buf.fill_(1.0)
        return shared_buf

    def _cand_shared_wrong():
        clk["i"] += 1
        clk["t"] += 6.0 + (0.04 if clk["i"] % 2 else -0.04)
        shared_buf.fill_(9.0)  # overwrites shared_buf in-place!
        return shared_buf

    override_csv = _smi_row(app_gfx="1410", def_app_gfx="1590") + "\n"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(timing, "_cuda_visible_uuids_from_torch", lambda: None)
    aliased_rec = backend_trial.run_lightspeed_comparison(
        _ref_shared,
        _cand_shared_wrong,
        n_pairs=6,
        warmup=1,
        order_mode="abab",
        sync_cuda=False,
        timer=lambda: clk["t"],
        expected_dtype=torch.float32,
        clock_query_runner=_fake_smi_runner(override_csv),
        enable_background_clock_sampling=False,
    )
    assert aliased_rec["numerical_audit"]["max_abs_err"] == pytest.approx(8.0)
    assert aliased_rec["numerical_audit"]["passed"] is False
    assert aliased_rec["accepted"] is False


def test_lightspeed_numerical_fail_closed_silent_downcast_and_fp16_canary(monkeypatch):
    g = torch.Generator().manual_seed(2026)
    ref_f64 = torch.randn((4, 32), generator=g, dtype=torch.float64) * 3.0

    # 1. Valid BF16 candidate against float64 reference passes.
    cand_bf16 = ref_f64.to(torch.bfloat16)
    ok_bf16 = timing.audit_numerical_correctness(cand_bf16, ref_f64, expected_dtype=torch.bfloat16)
    assert ok_bf16["passed"] is True
    assert ok_bf16["silent_downcast_detected"] is False

    # 2. Direct FP16 substitution & stealth FP16/BF16 cast-back are caught.
    bad_fp16 = timing.audit_numerical_correctness(
        ref_f64.to(torch.float16), ref_f64, expected_dtype="bfloat16", atol=0.1, rtol=0.1
    )
    assert bad_fp16["silent_downcast_detected"] is True and bad_fp16["passed"] is False

    bad_stealth_fp16 = timing.audit_numerical_correctness(
        ref_f64.to(torch.float16).to(torch.float32), ref_f64, expected_dtype=torch.float32, atol=0.1, rtol=0.1
    )
    assert bad_stealth_fp16["silent_downcast_detected"] is True and bad_stealth_fp16["passed"] is False

    bad_stealth_bf16 = timing.audit_numerical_correctness(
        ref_f64.to(torch.bfloat16).to(torch.float32), ref_f64, expected_dtype=torch.float32, atol=0.5, rtol=0.5
    )
    assert bad_stealth_bf16["silent_downcast_detected"] is True and bad_stealth_bf16["passed"] is False

    # 3. Lightspeed 2^16+ scale FP16 canary probe catches stealth FP16 inside BF16 even when normal outputs match!
    canary_ok = timing.probe_fp16_downcast_canary(lambda x: x * 1.0, expected_dtype=torch.bfloat16)
    assert canary_ok["passed"] is True
    assert canary_ok["silent_downcast_detected"] is False

    canary_caught = timing.probe_fp16_downcast_canary(
        lambda x: x.to(torch.float16).to(torch.bfloat16), expected_dtype=torch.bfloat16
    )
    assert canary_caught["passed"] is False
    assert canary_caught["silent_downcast_detected"] is True

    # 3b. Honor atol for small nonzero references (e.g. ref=1e-8 vs cand=0.0 with atol=1e-6 passes;
    #     ref=1e-4 vs cand=0.0 with atol=1e-6 fails; selective sub-FP16 flush alongside normal values still caught).
    tiny_ref = torch.full((4, 4), 1e-8, dtype=torch.float64)
    tiny_cand = torch.zeros((4, 4), dtype=torch.float64)
    tiny_ok = timing.audit_numerical_correctness(tiny_cand, tiny_ref, expected_dtype=torch.float64, atol=1e-6, rtol=1e-3)
    assert tiny_ok["passed"] is True
    assert tiny_ok["within_tolerance"] is True
    assert tiny_ok["relative_l2_err"] == pytest.approx(1.0)
    tiny_too_big = timing.audit_numerical_correctness(
        tiny_cand, torch.full((4, 4), 1e-4, dtype=torch.float64), expected_dtype=torch.float64, atol=1e-6, rtol=1e-3
    )
    assert tiny_too_big["passed"] is False
    assert tiny_too_big["within_tolerance"] is False
    mixed_ref = torch.cat([torch.ones(8, dtype=torch.float64), torch.full((8,), 1e-10, dtype=torch.float64)])
    mixed_flush = mixed_ref.to(torch.float16).to(torch.bfloat16)
    mixed_caught = timing.audit_numerical_correctness(mixed_flush, mixed_ref, expected_dtype=torch.bfloat16)
    assert mixed_caught["silent_downcast_detected"] is True
    assert mixed_caught["passed"] is False

    # 3b2. Small-but-meaningful outputs (|ref| ~ 0.007..0.013, above atol*sqrt(n)): internal TF32 /
    #      FP16-input with FP32-accumulation MUST be rejected by relative_l2_err <= rtol, while genuine
    #      FP32 passes; BF16 3% systematic bias on |ref| <= 1 MUST also be rejected!
    g_sm = torch.Generator().manual_seed(777)
    a_sm = torch.randn((32, 64), generator=g_sm, dtype=torch.float64) * 0.03
    b_sm = torch.randn((64, 32), generator=g_sm, dtype=torch.float64) * 0.03
    ref_sm_f64 = a_sm @ b_sm  # median |ref| ~ 0.005..0.01, well above default FP32 atol=1e-4
    cand_sm_fp32 = a_sm.to(torch.float32) @ b_sm.to(torch.float32)
    cand_sm_fp16_in = a_sm.to(torch.float16).to(torch.float32) @ b_sm.to(torch.float16).to(torch.float32)

    fp32_sm_ok = timing.audit_numerical_correctness(cand_sm_fp32, ref_sm_f64, expected_dtype=torch.float32)
    assert fp32_sm_ok["passed"] is True
    fp16_in_bad = timing.audit_numerical_correctness(cand_sm_fp16_in, ref_sm_f64, expected_dtype=torch.float32)
    assert fp16_in_bad["within_tolerance"] is False
    assert fp16_in_bad["passed"] is False
    assert any("relative_l2_err" in f for f in fp16_in_bad["failures"])

    bf16_ref = torch.linspace(0.2, 0.9, 64, dtype=torch.float64)
    bf16_bias3pct = (bf16_ref * 1.03).to(torch.bfloat16)
    bf16_bias_bad = timing.audit_numerical_correctness(bf16_bias3pct, bf16_ref, expected_dtype=torch.bfloat16)
    assert bf16_bias_bad["within_tolerance"] is False
    assert bf16_bias_bad["passed"] is False

    # 3b3. Complex tensors MUST preserve imaginary components (never silently cast complex -> real float64!).
    c_ref = torch.complex(
        torch.linspace(1.0, 4.0, 16, dtype=torch.float64),
        torch.linspace(0.5, 2.5, 16, dtype=torch.float64),
    )
    c_wrong_imag = torch.complex(c_ref.real.clone(), torch.zeros_like(c_ref.imag))
    c_bad = timing.audit_numerical_correctness(c_wrong_imag, c_ref, expected_dtype=torch.complex128)
    assert c_bad["passed"] is False
    assert c_bad["within_tolerance"] is False
    assert c_bad["max_abs_err"] == pytest.approx(2.5)

    c_ok64 = timing.audit_numerical_correctness(c_ref.to(torch.complex64), c_ref, expected_dtype=torch.complex64)
    assert c_ok64["passed"] is True
    assert c_ok64["silent_downcast_detected"] is False

    c_downcast = timing.audit_numerical_correctness(c_ref.to(torch.complex64), c_ref, expected_dtype=torch.complex128)
    assert c_downcast["silent_downcast_detected"] is True
    assert c_downcast["passed"] is False

    c_imag_nan = torch.complex(c_ref.real.clone(), torch.full_like(c_ref.imag, float("nan")))
    c_nan_rep = timing.audit_numerical_correctness(c_imag_nan, c_ref, expected_dtype=torch.complex128)
    assert c_nan_rep["has_nan"] is True
    assert c_nan_rep["passed"] is False

    c_real_dropped = timing.audit_numerical_correctness(c_ref.real.clone(), c_ref, expected_dtype=torch.complex128)
    assert c_real_dropped["silent_downcast_detected"] is True
    assert c_real_dropped["passed"] is False

    # Conjugate views (.conj() / .mH) on CPU complex128 MUST audit cleanly without RuntimeError!
    c_conj_ref = c_ref.conj()
    c_conj_ok = timing.audit_numerical_correctness(c_conj_ref, c_conj_ref, expected_dtype=torch.complex128)
    assert c_conj_ok["passed"] is True
    c_conj_bad = timing.audit_numerical_correctness(c_ref, c_conj_ref, expected_dtype=torch.complex128)
    assert c_conj_bad["passed"] is False
    assert c_conj_bad["max_abs_err"] == pytest.approx(5.0)

    # Complex128 tight default tolerance (1e-7) & stealth complex64-in-complex128 (including imaginary-only)!
    c_perturb_1e5 = torch.complex(c_ref.real.clone(), c_ref.imag + 1e-5)
    c_tight_bad = timing.audit_numerical_correctness(c_perturb_1e5, c_ref, expected_dtype=torch.complex128)
    assert c_tight_bad["passed"] is False
    c_imag_only_ref = torch.complex(torch.ones(16, dtype=torch.float64), torch.linspace(0.1, 2.3, 16, dtype=torch.float64))
    c_stealth_imag = c_imag_only_ref.to(torch.complex64).to(torch.complex128)
    c_stealth_rep = timing.audit_numerical_correctness(
        c_stealth_imag, c_imag_only_ref, expected_dtype=torch.complex128, atol=1e-2, rtol=1e-2
    )
    assert c_stealth_rep["silent_downcast_detected"] is True
    assert c_stealth_rep["passed"] is False

    # 3b4. Large int64 tensors above 2^53 MUST NOT collapse to equal under float64 rounding!
    big_int_ref = torch.tensor([2**53, 2**62, -(2**63)], dtype=torch.int64)
    big_int_bad = torch.tensor([2**53 + 1, 2**62, -(2**63)], dtype=torch.int64)
    big_int_ok = timing.audit_numerical_correctness(big_int_ref.clone(), big_int_ref)
    assert big_int_ok["passed"] is True
    assert big_int_ok["max_abs_err"] == 0.0
    big_int_diff = timing.audit_numerical_correctness(big_int_bad, big_int_ref)
    assert big_int_diff["passed"] is False
    assert big_int_diff["within_tolerance"] is False
    assert big_int_diff["max_abs_err"] == pytest.approx(1.0)
    # Full int64 span (-2^63 vs 2^63 - 1) computes cleanly without int64 subtraction overflow!
    span_bad = timing.audit_numerical_correctness(
        torch.tensor([-(2**63)], dtype=torch.int64),
        torch.tensor([2**63 - 1], dtype=torch.int64),
    )
    assert span_bad["passed"] is False
    assert span_bad["max_abs_err"] > 1e18
    # Narrowing integer downcast (int32 returned when int64 expected) and float/bool vs int mismatch caught!
    int_downcast = timing.audit_numerical_correctness(
        torch.tensor([1, 2, 3], dtype=torch.int32),
        torch.tensor([1, 2, 3], dtype=torch.int64),
        expected_dtype=torch.int64,
    )
    assert int_downcast["silent_downcast_detected"] is True
    assert int_downcast["passed"] is False
    flt_for_int = timing.audit_numerical_correctness(
        torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
        torch.tensor([1, 2, 3], dtype=torch.int64),
        expected_dtype=torch.int64,
    )
    assert flt_for_int["silent_downcast_detected"] is True and flt_for_int["passed"] is False
    bool_for_int = timing.audit_numerical_correctness(
        torch.tensor([True, False], dtype=torch.bool),
        torch.tensor([1, 0], dtype=torch.int64),
        expected_dtype=torch.int64,
    )
    assert bool_for_int["silent_downcast_detected"] is True and bool_for_int["passed"] is False
    int_for_bool = timing.audit_numerical_correctness(
        torch.tensor([1, 0], dtype=torch.uint8),
        torch.tensor([True, False], dtype=torch.bool),
        expected_dtype=torch.bool,
    )
    assert int_for_bool["silent_downcast_detected"] is True and int_for_bool["passed"] is False
    # uint64-vs-uint64 audit (when supported by PyTorch) works without NotImplementedError and detects 1-LSB diffs!
    if hasattr(torch, "uint64"):
        u64_ref = torch.tensor([0, 2**53, 2**64 - 2], dtype=torch.uint64)
        u64_bad = torch.tensor([0, 2**53 + 1, 2**64 - 2], dtype=torch.uint64)
        u64_ok = timing.audit_numerical_correctness(u64_ref.clone(), u64_ref)
        assert u64_ok["passed"] is True and u64_ok["max_abs_err"] == 0.0
        u64_diff = timing.audit_numerical_correctness(u64_bad, u64_ref)
        assert u64_diff["passed"] is False and u64_diff["max_abs_err"] == pytest.approx(1.0)
        u64_span = timing.audit_numerical_correctness(
            torch.tensor([0], dtype=torch.uint64),
            torch.tensor([2**64 - 1], dtype=torch.uint64),
        )
        assert u64_span["passed"] is False and u64_span["max_abs_err"] > 1e19
        u64_mid = timing.audit_numerical_correctness(
            torch.tensor([2**63], dtype=torch.uint64),
            torch.tensor([0], dtype=torch.uint64),
        )
        assert u64_mid["passed"] is False and u64_mid["max_abs_err"] == pytest.approx(float(2**63))

    # 3c. Non-string mapping keys ({0: t0, 1: t1}, mixed/colliding keys including {0, "0", "int:0"}, and mismatch).
    map_ok = timing.audit_numerical_correctness(
        {0: ref_f64, 1: ref_f64 * 2.0},
        {0: ref_f64, 1: ref_f64 * 2.0},
        expected_dtype=torch.float64,
    )
    assert map_ok["passed"] is True
    assert set(map_ok["per_tensor"].keys()) == {"0", "1"}
    map_key_mismatch = timing.audit_numerical_correctness(
        {0: ref_f64},
        {"0": ref_f64},
        expected_dtype=torch.float64,
    )
    assert map_key_mismatch["passed"] is False
    assert any("key mismatch" in f for f in map_key_mismatch["failures"])
    map_colliding = timing.audit_numerical_correctness(
        {0: ref_f64, "0": ref_f64 * 2.0, "int:0": ref_f64 * 3.0},
        {0: ref_f64, "0": ref_f64 * 2.0, "int:0": ref_f64 * 3.0},
        expected_dtype=torch.float64,
    )
    assert map_colliding["passed"] is True
    assert len(map_colliding["per_tensor"]) == 3
    json.dumps(map_colliding, allow_nan=False)

    # 4. run_lightspeed_comparison FAILS CLOSED when check_numerical=True and outputs are non-tensors!
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(timing, "_cuda_visible_uuids_from_torch", lambda: None)
    override_csv = _smi_row(app_gfx="1410", def_app_gfx="1590") + "\n"
    clk = {"t": 0.0, "i": 0}

    def _ref_non_tensor():
        clk["i"] += 1
        clk["t"] += 10.0 + (0.05 if clk["i"] % 2 else -0.05)
        return "not-a-tensor"

    def _cand_non_tensor():
        clk["i"] += 1
        clk["t"] += 6.0 + (0.04 if clk["i"] % 2 else -0.04)
        return "different-non-tensor"

    fc_rec = backend_trial.run_lightspeed_comparison(
        _ref_non_tensor,
        _cand_non_tensor,
        n_pairs=6,
        warmup=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        check_numerical=True,
        clock_query_runner=_fake_smi_runner(override_csv),
        enable_background_clock_sampling=False,
    )
    assert fc_rec["verdict"] == "faster"
    assert fc_rec["numerical_audit"] is not None
    assert fc_rec["numerical_audit"]["passed"] is False
    assert fc_rec["accepted"] is False

    # Passing fp16_canary_fn rejects a stealth-FP16 BF16 kernel even though its normal-range output matches BF16!
    normal_x = torch.randn((4, 16), generator=g, dtype=torch.float64)

    def _ref_normal():
        clk["i"] += 1
        clk["t"] += 10.0 + (0.05 if clk["i"] % 2 else -0.05)
        return normal_x

    def _cand_stealth_fp16():
        clk["i"] += 1
        clk["t"] += 6.0 + (0.04 if clk["i"] % 2 else -0.04)
        return normal_x.to(torch.float16).to(torch.bfloat16)

    canary_rec = backend_trial.run_lightspeed_comparison(
        _ref_normal,
        _cand_stealth_fp16,
        n_pairs=6,
        warmup=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        expected_dtype=torch.bfloat16,
        fp16_canary_fn=lambda x: x.to(torch.float16).to(torch.bfloat16),
        clock_query_runner=_fake_smi_runner(override_csv),
        enable_background_clock_sampling=False,
    )
    assert canary_rec["numerical_audit"]["passed"] is True  # normal range slipped past output-only check
    assert canary_rec["fp16_canary_audit"]["passed"] is False  # caught by 2^16+ canary!
    assert canary_rec["accepted"] is False

    # 5. Default expected_dtype=None MUST default to reference.dtype (rejecting FP32 -> FP16 downcast fail-closed!).
    ref_f32 = normal_x.to(torch.float32)

    def _ref_f32_fn():
        clk["i"] += 1
        clk["t"] += 10.0 + (0.05 if clk["i"] % 2 else -0.05)
        return ref_f32

    def _cand_fp16_downgrade():
        clk["i"] += 1
        clk["t"] += 5.0 + (0.04 if clk["i"] % 2 else -0.04)
        return ref_f32.to(torch.float16)

    default_dt_rec = backend_trial.run_lightspeed_comparison(
        _ref_f32_fn,
        _cand_fp16_downgrade,
        n_pairs=6,
        warmup=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        expected_dtype=None,  # default!
        clock_query_runner=_fake_smi_runner(override_csv),
    )
    assert default_dt_rec["verdict"] == "faster"
    assert default_dt_rec["numerical_audit"]["expected_dtype"] == "torch.float32"
    assert default_dt_rec["numerical_audit"]["expected_dtype_inferred_from_reference"] is True
    assert default_dt_rec["numerical_audit"]["silent_downcast_detected"] is True
    assert default_dt_rec["numerical_audit"]["passed"] is False
    assert default_dt_rec["accepted"] is False


def _has_attr(obj: Any, name: str) -> bool:
    """Feature-detect backend attributes safely even on PyTorch 2.1 where cuBLASModule raises AssertionError."""
    if obj is None:
        return False
    try:
        getattr(obj, name)
        return True
    except (AttributeError, AssertionError):
        return False


def test_lightspeed_device_state_isolation_comprehensive_and_rejects_flag_mutation(monkeypatch):
    has_fp32_generic = _has_attr(torch.backends, "fp32_precision")
    has_cuda_mm_fp32 = _has_attr(torch.backends.cuda.matmul, "fp32_precision")
    has_fp16_acc = _has_attr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
    has_math_red_sdp = _has_attr(torch.backends.cuda, "fp16_bf16_reduction_math_sdp_allowed") and _has_attr(
        torch.backends.cuda, "allow_fp16_bf16_reduction_math_sdp"
    )
    has_default_dev = _has_attr(torch, "get_default_device") and _has_attr(torch, "set_default_device")
    has_mode_stack = _has_attr(torch, "overrides") and _has_attr(torch.overrides, "_get_current_function_mode_stack")
    has_mkldnn_mm_fp32 = _has_attr(getattr(torch.backends.mkldnn, "matmul", None), "fp32_precision")
    has_mkldnn_conv_rnn_fp32 = _has_attr(getattr(torch.backends.mkldnn, "conv", None), "fp32_precision") and _has_attr(
        getattr(torch.backends.mkldnn, "rnn", None), "fp32_precision"
    )
    try:
        orig_autocast_cpu = torch.is_autocast_enabled("cpu")
        has_autocast_dev_arg = hasattr(torch, "set_autocast_enabled")
    except TypeError:
        orig_autocast_cpu = False
        has_autocast_dev_arg = False

    orig_tf32 = torch.backends.cuda.matmul.allow_tf32
    orig_fp32_generic = torch.backends.fp32_precision if has_fp32_generic else None
    orig_fp32_prec = torch.backends.cuda.matmul.fp32_precision if has_cuda_mm_fp32 else None
    orig_fp16_red = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    orig_fp16_acc = torch.backends.cuda.matmul.allow_fp16_accumulation if has_fp16_acc else None
    orig_flash_sdp = torch.backends.cuda.flash_sdp_enabled()
    orig_math_red_sdp = torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed() if has_math_red_sdp else None
    orig_cudnn_det = torch.backends.cudnn.deterministic
    orig_cudnn_bench = torch.backends.cudnn.benchmark
    orig_mkldnn_en = torch.backends.mkldnn.enabled
    orig_threads = torch.get_num_threads()
    orig_grad = torch.is_grad_enabled()
    orig_default_dtype = torch.get_default_dtype()
    orig_default_device = torch.get_default_device() if has_default_dev else None
    orig_mode_stack_len = len(torch.overrides._get_current_function_mode_stack()) if has_mode_stack else 0

    torch.manual_seed(314159)
    saved_state = torch.random.get_rng_state().clone()
    expected_next = torch.rand(5)
    torch.random.set_rng_state(saved_state)

    with timing.DeviceStateIsolation(sync_cuda=False) as iso:
        if has_fp32_generic:
            torch.backends.fp32_precision = "tf32"
        else:
            torch.backends.cuda.matmul.allow_tf32 = not orig_tf32
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = not orig_fp16_red
        if has_fp16_acc:
            torch.backends.cuda.matmul.allow_fp16_accumulation = not orig_fp16_acc
        torch.backends.cuda.enable_flash_sdp(not orig_flash_sdp)
        if has_math_red_sdp:
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(not orig_math_red_sdp)
        torch.backends.cudnn.deterministic = not orig_cudnn_det
        torch.backends.cudnn.benchmark = not orig_cudnn_bench
        torch.backends.mkldnn.enabled = not orig_mkldnn_en
        if has_autocast_dev_arg:
            torch.set_autocast_enabled("cpu", not orig_autocast_cpu)
        torch.set_flush_denormal(True)
        torch.set_num_threads(1 if orig_threads != 1 else 2)
        torch.set_grad_enabled(not orig_grad)
        torch.set_default_dtype(torch.float64 if orig_default_dtype != torch.float64 else torch.float32)
        if has_default_dev:
            torch.set_default_device("meta")
        torch.manual_seed(999999)
        _ = torch.rand(10)

    assert iso.report["device_state_restored"] is True
    assert iso.report["restore_errors"] == []
    expected_mutated = [
        "backends.fp32_precision" if has_fp32_generic else "cuda.matmul.allow_tf32",
        "cuda.matmul.allow_fp16_reduced_precision_reduction",
        "cuda.sdp.flash",
        "cudnn.deterministic",
        "cudnn.benchmark",
        "mkldnn.enabled",
        "flush_denormal",
        "num_threads",
        "grad_enabled",
        "default_dtype",
        "cpu_rng_state",
    ]
    if has_fp16_acc:
        expected_mutated.append("cuda.matmul.allow_fp16_accumulation")
    if has_math_red_sdp:
        expected_mutated.append("cuda.sdp.fp16_bf16_reduction_math")
    if has_autocast_dev_arg:
        expected_mutated.append("autocast.cpu.enabled")
    if has_default_dev:
        expected_mutated.append("default_device")
        if has_mode_stack:
            expected_mutated.append("default_device_mode_active")
    for field_name in expected_mutated:
        assert field_name in iso.report["mutated_fields"]

    # Every single flag (including newer fp32_precision API AND zero DeviceContext mode stack when present!) must be restored.
    if has_fp32_generic:
        assert torch.backends.fp32_precision == orig_fp32_generic
    assert torch.backends.cuda.matmul.allow_tf32 == orig_tf32
    if has_cuda_mm_fp32:
        assert torch.backends.cuda.matmul.fp32_precision == orig_fp32_prec
    assert torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction == orig_fp16_red
    if has_fp16_acc:
        assert torch.backends.cuda.matmul.allow_fp16_accumulation == orig_fp16_acc
    assert torch.backends.cuda.flash_sdp_enabled() == orig_flash_sdp
    if has_math_red_sdp:
        assert torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed() == orig_math_red_sdp
    assert torch.backends.cudnn.deterministic == orig_cudnn_det
    assert torch.backends.cudnn.benchmark == orig_cudnn_bench
    assert torch.backends.mkldnn.enabled == orig_mkldnn_en
    if has_autocast_dev_arg:
        assert torch.is_autocast_enabled("cpu") == orig_autocast_cpu
    assert float((torch.tensor(1e-40, dtype=torch.float32) * 1.0).item()) != 0.0
    assert torch.get_num_threads() == orig_threads
    assert torch.is_grad_enabled() == orig_grad
    assert torch.get_default_dtype() == orig_default_dtype
    if has_default_dev:
        assert torch.get_default_device() == orig_default_device
    if has_mode_stack:
        assert len(torch.overrides._get_current_function_mode_stack()) == orig_mode_stack_len
    assert torch.equal(torch.rand(5), expected_next)

    # Also verify legacy torch.set_float32_matmul_precision("high") restores cleanly with ZERO RuntimeError!
    with timing.DeviceStateIsolation(sync_cuda=False) as iso_leg:
        torch.set_float32_matmul_precision("high")
    assert iso_leg.report["device_state_restored"] is True
    assert iso_leg.report["restore_errors"] == []
    assert "float32_matmul_precision" in iso_leg.report["execution_mutated_fields"]
    assert torch.get_float32_matmul_precision() == "highest"
    assert torch.backends.cuda.matmul.allow_tf32 is False
    if has_mkldnn_mm_fp32:
        assert torch.backends.mkldnn.matmul.fp32_precision in ("none", "ieee")

    # A faster candidate mutating TF32/fp32_precision OR warmup-only cudnn.benchmark
    # MUST be restored AND REJECTED (Lightspeed §3.4)!
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(timing, "_cuda_visible_uuids_from_torch", lambda: None)
    override_csv = _smi_row(app_gfx="1410", def_app_gfx="1590") + "\n"
    ref_t = torch.randn((4, 16), dtype=torch.float64)
    clk = {"t": 0.0, "i": 0}

    def _ref_fn():
        clk["i"] += 1
        clk["t"] += 10.0 + (0.04 if clk["i"] % 2 else -0.04)
        return ref_t

    def _new_api_mutating_cand():
        clk["i"] += 1
        clk["t"] += 6.0 + (0.03 if clk["i"] % 2 else -0.03)
        if has_fp32_generic:
            torch.backends.fp32_precision = "tf32"
        else:
            torch.backends.cuda.matmul.allow_tf32 = not orig_tf32
        return ref_t.to(torch.bfloat16)

    manifest: dict[str, Any] = {}
    rej = backend_trial.run_lightspeed_comparison(
        _ref_fn,
        _new_api_mutating_cand,
        n_pairs=6,
        warmup=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        expected_dtype=torch.bfloat16,
        clock_query_runner=_fake_smi_runner(override_csv),
        manifest=manifest,
        trial_name="mutating_trial",
    )
    assert rej["verdict"] == "faster"
    assert rej["device_state"]["device_state_restored"] is True
    expected_tf32_field = "backends.fp32_precision" if has_fp32_generic else "cuda.matmul.allow_tf32"
    assert expected_tf32_field in rej["device_state"]["execution_mutated_fields"]
    if has_fp32_generic:
        assert torch.backends.fp32_precision == orig_fp32_generic
    assert torch.backends.cuda.matmul.allow_tf32 == orig_tf32
    assert rej["accepted"] is False
    assert any("precision state" in r for r in rej["rejection_reasons"])
    assert "mutating_trial" in manifest["backend_trials"]
    # Verify YAML dump contains NO shared anchors (&id / *id).
    dumped = yaml.safe_dump(manifest)
    assert "&id" not in dumped and "*id" not in dumped

    # Warmup-only state mutation (mutates ONLY on call 0 during warmup, clean on all measured pairs) MUST be rejected!
    warmup_calls = [0]

    def _warmup_only_mutator():
        clk["i"] += 1
        clk["t"] += 6.0 + (0.03 if clk["i"] % 2 else -0.03)
        if warmup_calls[0] == 0:
            torch.backends.cudnn.benchmark = not orig_cudnn_bench
        warmup_calls[0] += 1
        return ref_t.to(torch.bfloat16)

    rej_warmup = backend_trial.run_lightspeed_comparison(
        _ref_fn,
        _warmup_only_mutator,
        n_pairs=6,
        warmup=2,
        sync_cuda=False,
        timer=lambda: clk["t"],
        expected_dtype=torch.bfloat16,
        clock_query_runner=_fake_smi_runner(override_csv),
    )
    assert rej_warmup["verdict"] == "faster"
    assert rej_warmup["device_state"]["device_state_restored"] is True
    assert "cudnn.benchmark" in rej_warmup["device_state"]["execution_mutated_fields"]
    assert rej_warmup["device_state"]["per_call_mutations"][0]["phase"] == "warmup"
    assert rej_warmup["accepted"] is False

    # Clean faster candidate (no execution flag mutations) IS accepted!
    def _clean_cand_fn():
        clk["i"] += 1
        clk["t"] += 6.0 + (0.03 if clk["i"] % 2 else -0.03)
        return ref_t.to(torch.bfloat16)

    acc = backend_trial.run_lightspeed_comparison(
        _ref_fn,
        _clean_cand_fn,
        n_pairs=6,
        warmup=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        expected_dtype=torch.bfloat16,
        clock_query_runner=_fake_smi_runner(override_csv),
    )
    assert acc["verdict"] == "faster"
    assert acc["numerical_audit"]["passed"] is True
    assert acc["numerical_audit"]["pairs_audited"] == 6
    assert acc["numerical_audit"]["failed_pairs"] == []
    assert acc["device_state"]["execution_mutated_fields"] == []
    assert acc["accepted"] is True
    json.dumps(acc, allow_nan=False)

    # Every measured pair is audited: wrong output ONLY on pair 0 (pairs 1..5 clean) MUST be rejected!
    pair0_calls = [0]

    def _pair0_corrupt_cand():
        clk["i"] += 1
        clk["t"] += 6.0 + (0.03 if clk["i"] % 2 else -0.03)
        call_n = pair0_calls[0]
        pair0_calls[0] += 1
        # Warmup is call 0; pair 0 candidate is call 1 -> corrupt! Later pairs (2..6) are clean!
        if call_n == 1:
            return (ref_t + 5.0).to(torch.bfloat16)
        return ref_t.to(torch.bfloat16)

    pair0_bad = backend_trial.run_lightspeed_comparison(
        _ref_fn,
        _pair0_corrupt_cand,
        n_pairs=6,
        warmup=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        expected_dtype=torch.bfloat16,
        clock_query_runner=_fake_smi_runner(override_csv),
    )
    assert pair0_bad["verdict"] == "faster"
    assert pair0_bad["numerical_audit"]["pairs_audited"] == 6
    assert pair0_bad["numerical_audit"]["failed_pairs"] == [0]
    assert pair0_bad["numerical_audit"]["passed"] is False
    assert pair0_bad["accepted"] is False

    # Caller-supplied reference_output sharing a buffer overwritten during timing MUST NOT mask wrong candidate output!
    shared_ref_buf = ref_t.clone()

    def _overwriting_cand():
        clk["i"] += 1
        clk["t"] += 6.0 + (0.03 if clk["i"] % 2 else -0.03)
        shared_ref_buf.fill_(999.0)
        return shared_ref_buf.to(torch.bfloat16)

    aliased_ref_rec = backend_trial.run_lightspeed_comparison(
        _ref_fn,
        _overwriting_cand,
        reference_output=shared_ref_buf,
        n_pairs=6,
        warmup=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        expected_dtype=torch.bfloat16,
        clock_query_runner=_fake_smi_runner(override_csv),
    )
    assert aliased_ref_rec["numerical_audit"]["passed"] is False
    assert aliased_ref_rec["accepted"] is False

    # Reference arm A mutating execution state names arm ['A'] accurately in rejection_reasons.
    def _ref_mutating_arm():
        clk["i"] += 1
        clk["t"] += 10.0 + (0.04 if clk["i"] % 2 else -0.04)
        torch.backends.cudnn.benchmark = not orig_cudnn_bench
        return ref_t

    ref_mut_rec = backend_trial.run_lightspeed_comparison(
        _ref_mutating_arm,
        _clean_cand_fn,
        n_pairs=6,
        warmup=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        expected_dtype=torch.bfloat16,
        clock_query_runner=_fake_smi_runner(override_csv),
    )
    assert ref_mut_rec["accepted"] is False
    assert any("['A']" in r for r in ref_mut_rec["rejection_reasons"])

    # FP16 canary with expected_dtype=None inherits reference dtype (torch.float32) consistently with audit!
    ref_f32_c = ref_t.to(torch.float32)
    canary_inf = backend_trial.run_lightspeed_comparison(
        lambda: (clk.__setitem__("i", clk["i"] + 1), clk.__setitem__("t", clk["t"] + 10.0 + (0.04 if clk["i"] % 2 else -0.04)), ref_f32_c)[2],
        lambda: (clk.__setitem__("i", clk["i"] + 1), clk.__setitem__("t", clk["t"] + 6.0 + (0.03 if clk["i"] % 2 else -0.03)), ref_f32_c)[2],
        n_pairs=6,
        warmup=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        expected_dtype=None,
        fp16_canary_fn=lambda x: x * 1.0,
        clock_query_runner=_fake_smi_runner(override_csv),
    )
    assert canary_inf["fp16_canary_audit"]["expected_dtype"] == "torch.float32"
    assert canary_inf["fp16_canary_audit"]["passed"] is True

    # Canary inheriting reference dtype even when check_numerical=False, AND canary mutating TF32 is restored & rejected!
    canary_no_num = backend_trial.run_lightspeed_comparison(
        lambda: (clk.__setitem__("i", clk["i"] + 1), clk.__setitem__("t", clk["t"] + 10.0 + (0.04 if clk["i"] % 2 else -0.04)), ref_f32_c)[2],
        lambda: (clk.__setitem__("i", clk["i"] + 1), clk.__setitem__("t", clk["t"] + 6.0 + (0.03 if clk["i"] % 2 else -0.03)), ref_f32_c)[2],
        n_pairs=6,
        warmup=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        check_numerical=False,
        expected_dtype=None,
        fp16_canary_fn=lambda x: x * 1.0,
        clock_query_runner=_fake_smi_runner(override_csv),
    )
    assert canary_no_num["fp16_canary_audit"]["expected_dtype"] == "torch.float32"
    assert canary_no_num["accepted"] is True

    def _mutating_canary(x: torch.Tensor) -> torch.Tensor:
        torch.backends.cuda.matmul.allow_tf32 = not orig_tf32
        return x * 1.0

    canary_mut = backend_trial.run_lightspeed_comparison(
        lambda: (clk.__setitem__("i", clk["i"] + 1), clk.__setitem__("t", clk["t"] + 10.0 + (0.04 if clk["i"] % 2 else -0.04)), ref_f32_c)[2],
        lambda: (clk.__setitem__("i", clk["i"] + 1), clk.__setitem__("t", clk["t"] + 6.0 + (0.03 if clk["i"] % 2 else -0.03)), ref_f32_c)[2],
        n_pairs=6,
        warmup=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        expected_dtype=torch.float32,
        fp16_canary_fn=_mutating_canary,
        clock_query_runner=_fake_smi_runner(override_csv),
    )
    assert torch.backends.cuda.matmul.allow_tf32 == orig_tf32
    assert canary_mut["fp16_canary_audit"]["device_state"]["device_state_restored"] is True
    assert "cuda.matmul.allow_tf32" in canary_mut["fp16_canary_audit"]["device_state"]["execution_mutated_fields"]
    assert canary_mut["accepted"] is False
    assert any("fp16_canary mutated execution" in r for r in canary_mut["rejection_reasons"])

    # Legacy cuDNN allow_tf32 (True->False AND False->True), mixed matmul TF32, mkldnn.conv/rnn, and fresh-process no-op highest!
    orig_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    with timing.DeviceStateIsolation(sync_cuda=False) as iso_cd1:
        torch.backends.cudnn.allow_tf32 = not orig_cudnn_tf32
    assert iso_cd1.report["device_state_restored"] is True
    assert iso_cd1.report["restore_errors"] == []
    assert torch.backends.cudnn.allow_tf32 == orig_cudnn_tf32
    with torch.backends.cudnn.flags(enabled=True):
        pass

    torch.backends.cudnn.allow_tf32 = False
    try:
        with timing.DeviceStateIsolation(sync_cuda=False) as iso_cd2:
            torch.backends.cudnn.allow_tf32 = True
        assert iso_cd2.report["device_state_restored"] is True
        assert iso_cd2.report["restore_errors"] == []
        assert torch.backends.cudnn.allow_tf32 is False
        with torch.backends.cudnn.flags(enabled=True):
            pass
    finally:
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32

    # mkldnn.conv and mkldnn.rnn fp32_precision mutations MUST be detected and restored (PyTorch 2.9+/2.15)!
    if has_mkldnn_conv_rnn_fp32:
        orig_mkldnn_conv = torch.backends.mkldnn.conv.fp32_precision
        orig_mkldnn_rnn = torch.backends.mkldnn.rnn.fp32_precision
        with timing.DeviceStateIsolation(sync_cuda=False) as iso_mkr:
            torch.backends.mkldnn.conv.fp32_precision = "bf16"
            torch.backends.mkldnn.rnn.fp32_precision = "tf32"
        assert iso_mkr.report["device_state_restored"] is True
        assert iso_mkr.report["restore_errors"] == []
        assert "mkldnn.conv.fp32_precision" in iso_mkr.report["execution_mutated_fields"]
        assert "mkldnn.rnn.fp32_precision" in iso_mkr.report["execution_mutated_fields"]
        assert torch.backends.mkldnn.conv.fp32_precision == orig_mkldnn_conv
        assert torch.backends.mkldnn.rnn.fp32_precision == orig_mkldnn_rnn

    # Mixed legacy+new matmul inside a single trial restores without leaving RuntimeError in process!
    if has_cuda_mm_fp32:
        with timing.DeviceStateIsolation(sync_cuda=False) as iso_mix:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.fp32_precision = "ieee"
        assert iso_mix.report["device_state_restored"] is True
        assert iso_mix.report["restore_errors"] == []
        assert torch.get_float32_matmul_precision() == "highest"
        assert torch.backends.cuda.matmul.allow_tf32 is False

    # Fresh-process regression test: no-op set_float32_matmul_precision("highest") transitions
    # {cuda,mkldnn}.matmul.fp32_precision from "none" -> "ieee" (on PyTorch 2.9+) and MUST NOT flag a mutation!
    if has_cuda_mm_fp32 and has_mkldnn_mm_fp32:
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        fresh_env = dict(os.environ)
        fresh_env["PYTHONPATH"] = src_dir + (os.pathsep + fresh_env["PYTHONPATH"] if fresh_env.get("PYTHONPATH") else "")
        fresh_probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import torch; from ablator import timing; "
                    "assert torch.backends.cuda.matmul.fp32_precision == 'none'; "
                    "assert torch.backends.mkldnn.matmul.fp32_precision == 'none'; "
                    "iso = timing.DeviceStateIsolation(sync_cuda=False); "
                    "iso.__enter__(); torch.set_float32_matmul_precision('highest'); iso.__exit__(None, None, None); "
                    "assert iso.report['device_state_restored'] is True, iso.report; "
                    "assert iso.report['execution_mutated_fields'] == [], iso.report"
                ),
            ],
            env=fresh_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert fresh_probe.returncode == 0, f"fresh-process no-op highest probe failed: {fresh_probe.stderr}"

    # Starting with cuda.matmul.allow_tf32=True (while mkldnn remains IEEE) and mutating to False or medium!
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        with timing.DeviceStateIsolation(sync_cuda=False) as iso_cmm_f:
            torch.backends.cuda.matmul.allow_tf32 = False
        assert iso_cmm_f.report["device_state_restored"] is True
        assert iso_cmm_f.report["restore_errors"] == []
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"

        with timing.DeviceStateIsolation(sync_cuda=False) as iso_cmm_m:
            torch.set_float32_matmul_precision("medium")
        assert iso_cmm_m.report["device_state_restored"] is True
        assert iso_cmm_m.report["restore_errors"] == []
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = orig_tf32


def test_backend_trial_isolated_paired_comparison_and_single_engine_cli(tmp_path, monkeypatch, capsys):
    prompts_file = tmp_path / "prompts.json"
    prompts_file.write_text(json.dumps(["prompt 1", "prompt 2"]), encoding="utf-8")
    record_file = tmp_path / "record.json"

    unlocked_csv = _smi_row(sm="210", gfx="210", app_gfx="[N/A]", def_app_gfx="[N/A]", active_mask="0x1", app_flag="Not Active") + "\n"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(timing, "_cuda_visible_uuids_from_torch", lambda: None)
    # Patch timing._run_nvidia_smi cleanly without touching global subprocess.run!
    monkeypatch.setattr(timing, "_run_nvidia_smi", _fake_smi_runner(unlocked_csv))
    monkeypatch.setattr(backend, "card_free", lambda _idx: 16 * 1024 ** 3)

    orig_tf32 = torch.backends.cuda.matmul.allow_tf32

    class _FakeEngine:
        def __init__(self, settings):
            self.settings = settings

        def get_tokenizer(self):
            return None

    monkeypatch.setattr(backend, "build_vllm_engine", lambda settings, model, revision=None: _FakeEngine(settings))

    def _fake_generate(engine, prompts, budget, emit=False):
        if engine.settings.get("max_num_seqs") == 16:
            torch.backends.cuda.matmul.allow_tf32 = not orig_tf32
        return len(prompts) * 8, 0.25, ["ok"] * len(prompts)

    monkeypatch.setattr(backend, "generate_and_measure", _fake_generate)

    # 1. Single-engine child CLI stays 100% backward compatible and attaches clock + device_state.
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
    assert rec["seconds_precise"] == pytest.approx(0.25)
    assert rec["gpu_clock_state"]["available"] is True
    assert rec["gpu_clock_state"]["clock_locked"] is None
    assert rec["device_state"]["device_state_restored"] is True
    assert "cuda.matmul.allow_tf32" in rec["device_state"]["execution_mutated_fields"]
    stdout = capsys.readouterr().out
    assert backend.CHILD_RECORD_MARKER in stdout

    # 2. Process-isolated paired vLLM comparison runs each arm in its own child invocation (never 2 engines at once!).
    seen_calls: list[dict[str, Any]] = []
    call_idx = [0]

    def _fake_trial_child(model, settings, prompts, budget, **kwargs):
        idx = call_idx[0]
        call_idx[0] += 1
        seen_calls.append({"settings": dict(settings), "kwargs": dict(kwargs)})
        is_cand = settings.get("max_num_seqs") == 16
        jitter = 0.015 if idx % 3 == 0 else (-0.01 if idx % 3 == 1 else 0.005)
        sec = (0.70 if is_cand else 1.00) + jitter
        return {
            "status": "measured",
            "tokens": 64,
            "seconds": sec,
            "tokens_per_s": 64.0 / sec,
            "held_bytes": 4 * 1024 ** 3,
            "put_back_bytes": 4 * 1024 ** 3,
            "responses": ["answer 1", "answer 2"],
            "device_state": {"device_state_restored": True, "execution_mutated_fields": []},
        }

    manifest: dict[str, Any] = {}
    isolated_rec = backend_trial.run_isolated_backend_comparison(
        "dummy/model",
        {"max_num_seqs": 4},
        {"max_num_seqs": 16},
        ["prompt 1", "prompt 2"],
        32,
        n_pairs=6,
        warmup=1,
        order_mode="abba",
        emit_responses=True,
        require_exact_response_match=True,
        trial_runner=_fake_trial_child,
        clock_query_runner=_fake_smi_runner(_smi_row(app_gfx="1410", def_app_gfx="1590") + "\n"),
        enable_background_clock_sampling=False,
        manifest=manifest,
        trial_name="vllm_seq16_vs_seq4",
    )
    assert isolated_rec["process_isolated_per_trial"] is True
    assert isolated_rec["comparison_metric"] == "seconds_per_token"
    assert isolated_rec["execution_order"] == ["A", "B", "B", "A"] * 3
    assert [c["settings"]["max_num_seqs"] for c in seen_calls] == [4, 16, 16, 4] * 3
    assert isolated_rec["verdict"] == "faster"
    assert isolated_rec["response_audit"]["pairs_audited"] == 6
    assert isolated_rec["response_audit"]["all_exact_match"] is True
    assert isolated_rec["gpu_clock_state"]["clock_locked"] is True
    assert "in_trial_samples" not in isolated_rec["gpu_clock_state"]  # O(1) compact JSON
    assert isolated_rec["accepted"] is True
    assert "vllm_seq16_vs_seq4" in manifest["backend_trials"]
    json.dumps(isolated_rec, allow_nan=False)

    # 3. require_exact_response_match=True with emit_responses=False MUST fail upfront!
    with pytest.raises(ValueError, match="require_exact_response_match=True requires emit_responses=True"):
        backend_trial.run_isolated_backend_comparison(
            "dummy/model",
            {"max_num_seqs": 4},
            {"max_num_seqs": 16},
            ["p1"],
            32,
            n_pairs=6,
            emit_responses=False,
            require_exact_response_match=True,
            trial_runner=_fake_trial_child,
        )

    # 4. Candidate generating 20% fewer tokens at the SAME tokens/s throughput MUST NOT look faster!
    t_idx = [0]

    def _fewer_tokens_same_tps(model, settings, prompts, budget, **kwargs):
        idx = t_idx[0]
        t_idx[0] += 1
        is_cand = settings.get("max_num_seqs") == 16
        toks = 50 if is_cand else 64
        jitter = 0.01 if idx % 2 == 0 else -0.01
        tps = 64.0 + jitter  # identical throughput (~64 tok/s)!
        sec = toks / tps     # candidate takes 0.78s vs 1.00s ONLY because it produced 22% fewer tokens!
        return {
            "status": "measured",
            "tokens": toks,
            "seconds": sec,
            "tokens_per_s": tps,
            "responses": ["short", "answer"] if is_cand else ["full long", "answer"],
            "device_state": {"device_state_restored": True, "execution_mutated_fields": []},
        }

    shorter_rec = backend_trial.run_isolated_backend_comparison(
        "dummy/model",
        {"max_num_seqs": 4},
        {"max_num_seqs": 16},
        ["p1", "p2"],
        32,
        n_pairs=6,
        trial_runner=_fewer_tokens_same_tps,
        clock_query_runner=_fake_smi_runner(_smi_row(app_gfx="1410", def_app_gfx="1590") + "\n"),
    )
    assert shorter_rec["verdict"] == "indistinguishable_within_3sigma"
    assert shorter_rec["token_count_mismatch_pairs"] == [0, 1, 2, 3, 4, 5]
    assert shorter_rec["accepted"] is False

    # 5. Per-pair response audit catches divergence on pair 0 even when pairs 1..5 match identically!
    d_idx = [0]

    def _early_diverge_child(model, settings, prompts, budget, **kwargs):
        idx = d_idx[0]
        d_idx[0] += 1
        is_cand = settings.get("max_num_seqs") == 16
        jitter = 0.015 if idx % 3 == 0 else (-0.01 if idx % 3 == 1 else 0.005)
        sec = (0.70 if is_cand else 1.00) + jitter
        # Pair 0 (first 2 calls, idx in (0, 1)) diverges; all later pairs match!
        resp = ["WRONG_EARLY", "answer 2"] if (is_cand and idx < 2) else ["answer 1", "answer 2"]
        return {
            "status": "measured",
            "tokens": 64,
            "seconds": sec,
            "tokens_per_s": 64.0 / sec,
            "responses": resp,
            "device_state": {"device_state_restored": True, "execution_mutated_fields": []},
        }

    early_div = backend_trial.run_isolated_backend_comparison(
        "dummy/model",
        {"max_num_seqs": 4},
        {"max_num_seqs": 16},
        ["p1", "p2"],
        32,
        n_pairs=6,
        emit_responses=True,
        require_exact_response_match=True,
        trial_runner=_early_diverge_child,
        clock_query_runner=_fake_smi_runner(_smi_row(app_gfx="1410", def_app_gfx="1590") + "\n"),
    )
    assert early_div["verdict"] == "faster"
    assert early_div["response_audit"]["divergent_pairs"] == [0]
    assert early_div["response_audit"]["all_exact_match"] is False
    assert early_div["accepted"] is False

    # 6. Runaway / longer output (256 tokens in 2.76s vs 50 tokens in 0.70s: 3.9x slower wall-clock,
    #    smaller seconds/token via prefill amortization!) MUST be rejected by default!
    r_idx = [0]

    def _runaway_longer_child(model, settings, prompts, budget, **kwargs):
        idx = r_idx[0]
        r_idx[0] += 1
        is_cand = settings.get("max_num_seqs") == 16
        toks = 256 if is_cand else 50
        jitter = 0.005 if idx % 3 == 0 else (-0.004 if idx % 3 == 1 else 0.002)
        sec = (0.20 + 0.01 * toks) + jitter  # 0.70s for 50 tok vs 2.76s for 256 tok!
        return {
            "status": "measured",
            "tokens": toks,
            "seconds": round(sec, 3),
            "seconds_precise": sec,
            "tokens_per_s": toks / sec,
            "responses": ["long runaway"] if is_cand else ["short stop"],
            "device_state": {"device_state_restored": True, "execution_mutated_fields": []},
        }

    runaway_rec = backend_trial.run_isolated_backend_comparison(
        "dummy/model",
        {"max_num_seqs": 4},
        {"max_num_seqs": 16},
        ["long prompt"],
        256,
        n_pairs=6,
        trial_runner=_runaway_longer_child,
        clock_query_runner=_fake_smi_runner(_smi_row(app_gfx="1410", def_app_gfx="1590") + "\n"),
    )
    assert runaway_rec["verdict"] == "indistinguishable_within_3sigma"
    assert runaway_rec["wall_seconds_comparison"]["verdict"] == "slower"
    assert runaway_rec["token_count_mismatch_pairs"] == [0, 1, 2, 3, 4, 5]
    assert runaway_rec["accepted"] is False

    # 6b. Even with require_matching_token_counts=False, runaway 3.9x slower wall-clock candidate is STILL rejected!
    r_idx[0] = 0
    runaway_optout = backend_trial.run_isolated_backend_comparison(
        "dummy/model",
        {"max_num_seqs": 4},
        {"max_num_seqs": 16},
        ["long prompt"],
        256,
        n_pairs=6,
        require_matching_token_counts=False,
        trial_runner=_runaway_longer_child,
        clock_query_runner=_fake_smi_runner(_smi_row(app_gfx="1410", def_app_gfx="1590") + "\n"),
    )
    assert runaway_optout["wall_seconds_comparison"]["verdict"] == "slower"
    assert runaway_optout["accepted"] is False
    assert any("wall-clock seconds" in r for r in runaway_optout["rejection_reasons"])

    # 6c. Upfront validation of sigma_threshold / min_speedup_margin rejects BEFORE spawning any child trials!
    spawn_count = [0]

    def _counting_runner(*args, **kwargs):
        spawn_count[0] += 1
        return {}

    for bad_kw in (
        {"sigma_threshold": 0.0},
        {"sigma_threshold": float("nan")},
        {"sigma_threshold": True},
        {"min_speedup_margin": -0.5},
        {"min_speedup_margin": False},
    ):
        with pytest.raises(ValueError):
            backend_trial.run_isolated_backend_comparison(
                "dummy/model",
                {"max_num_seqs": 4},
                {"max_num_seqs": 16},
                ["p1"],
                32,
                n_pairs=6,
                trial_runner=_counting_runner,
                **bad_kw,
            )
    assert spawn_count[0] == 0

    # 7. Sub-millisecond seconds_precise is preserved (even when rounded seconds == 0.0) AND
    #    incomplete response lists ([] vs [] for 2 prompts) MUST fail exact-match audit!
    sub_idx = [0]

    def _subms_empty_resp_child(model, settings, prompts, budget, **kwargs):
        idx = sub_idx[0]
        sub_idx[0] += 1
        is_cand = settings.get("max_num_seqs") == 16
        jitter = 2e-5 if idx % 3 == 0 else (-1.5e-5 if idx % 3 == 1 else 0.5e-5)
        sec_prec = (0.00025 if is_cand else 0.00045) + jitter
        return {
            "status": "measured",
            "tokens": 8,
            "seconds": round(sec_prec, 3),  # rounds to 0.0!
            "seconds_precise": sec_prec,
            "tokens_per_s": 8.0 / sec_prec,
            "responses": [],  # incomplete: 0 responses for 2 prompts!
            "device_state": {"device_state_restored": True, "execution_mutated_fields": []},
        }

    subms_rec = backend_trial.run_isolated_backend_comparison(
        "dummy/model",
        {"max_num_seqs": 4},
        {"max_num_seqs": 16},
        ["p1", "p2"],
        32,
        n_pairs=6,
        emit_responses=True,
        require_exact_response_match=True,
        trial_runner=_subms_empty_resp_child,
        clock_query_runner=_fake_smi_runner(_smi_row(app_gfx="1410", def_app_gfx="1590") + "\n"),
    )
    assert subms_rec["verdict"] == "faster"  # sub-ms seconds_precise preserved!
    assert subms_rec["response_audit"]["all_exact_match"] is False
    assert subms_rec["accepted"] is False

    # 8. Missing, incomplete, unrestored, or mutated device_state in isolated child trials MUST fail closed!
    for bad_ds, expected_substr in (
        (None, "device_state report"),
        ({}, "device_state report"),
        ({"device_state_restored": True}, "device_state report"),
        ({"execution_mutated_fields": []}, "device_state report"),
        ({"device_state_restored": False, "execution_mutated_fields": []}, "failed to restore device state"),
        ({"device_state_restored": True, "execution_mutated_fields": ["cuda.matmul.allow_tf32"]}, "mutated execution state"),
    ):
        m_idx = [0]

        def _bad_ds_child(model, settings, prompts, budget, _ds=bad_ds, _idx=m_idx, **kwargs):
            idx = _idx[0]
            _idx[0] += 1
            is_cand = settings.get("max_num_seqs") == 16
            jitter = 0.015 if idx % 3 == 0 else (-0.01 if idx % 3 == 1 else 0.005)
            sec = (0.70 if is_cand else 1.00) + jitter
            rec_child: dict[str, Any] = {
                "status": "measured",
                "tokens": 64,
                "seconds": round(sec, 3),
                "seconds_precise": sec,
                "tokens_per_s": 64.0 / sec,
                "responses": ["answer 1", "answer 2"],
            }
            if _ds is not None:
                rec_child["device_state"] = _ds
            return rec_child

        bad_ds_rec = backend_trial.run_isolated_backend_comparison(
            "dummy/model",
            {"max_num_seqs": 4},
            {"max_num_seqs": 16},
            ["p1", "p2"],
            32,
            n_pairs=6,
            trial_runner=_bad_ds_child,
            clock_query_runner=_fake_smi_runner(_smi_row(app_gfx="1410", def_app_gfx="1590") + "\n"),
        )
        assert bad_ds_rec["verdict"] == "faster"
        assert bad_ds_rec["accepted"] is False
        assert any(expected_substr in r for r in bad_ds_rec["rejection_reasons"])

    # 9. Non-leading cards_used (with logical_card=None) monitors the ACTUAL GPU(s) selected by child_mapping,
    #    including when reference and candidate select different cards!
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(timing, "_cuda_visible_uuids_from_torch", lambda: None)
    multi_gpu_csv = (
        _smi_row(index=0, pci_bus_id="00000000:01:00.0", app_gfx="1410", def_app_gfx="1590", active_mask="0x0", app_flag="Not Active", uuid="GPU-0") + "\n"
        + _smi_row(index=1, pci_bus_id="00000000:02:00.0", app_gfx="1410", def_app_gfx="1590", active_mask="0x0", app_flag="Not Active", uuid="GPU-1") + "\n"
        + _smi_row(index=2, pci_bus_id="00000000:03:00.0", sm="900", gfx="900", app_gfx="[N/A]", def_app_gfx="[N/A]", active_mask="0x20", app_flag="Not Active", uuid="GPU-2") + "\n"
    )
    queried_cmds: list[list[str]] = []

    def _recording_multi_smi(cmd, **kwargs):
        queried_cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout=multi_gpu_csv, stderr="")

    call_idx[0] = 0
    card2_rec = backend_trial.run_isolated_backend_comparison(
        "dummy/model",
        {"max_num_seqs": 4, "cards_used": [2]},
        {"max_num_seqs": 16, "cards_used": [2]},
        ["p1", "p2"],
        32,
        n_pairs=6,
        logical_card=None,
        trial_runner=_fake_trial_child,
        clock_query_runner=_recording_multi_smi,
    )
    assert card2_rec["device_index"] == 2
    assert card2_rec["monitored_devices"] == [2]
    assert card2_rec["gpu_clock_state"]["clock_locked"] is None
    assert "sw_thermal_slowdown" in card2_rec["gpu_clock_state"]["throttling_reasons_observed"]

    # Reference on card 1 (locked, clean) vs candidate on card 2 (throttled) -> monitors BOTH [1, 2] fail-closed!
    call_idx[0] = 0
    split_cards_rec = backend_trial.run_isolated_backend_comparison(
        "dummy/model",
        {"max_num_seqs": 4, "cards_used": [1]},
        {"max_num_seqs": 16, "cards_used": [2]},
        ["p1", "p2"],
        32,
        n_pairs=6,
        logical_card=None,
        trial_runner=_fake_trial_child,
        clock_query_runner=_recording_multi_smi,
    )
    assert split_cards_rec["monitored_devices"] == [1, 2]
    assert split_cards_rec["reference_devices"] == [1]
    assert split_cards_rec["candidate_devices"] == [2]
    assert set(split_cards_rec["gpu_clock_state"]["per_device"].keys()) == {"1", "2"}
    assert split_cards_rec["gpu_clock_state"]["clock_locked"] is None  # card 2 unlocked -> fail-closed!
    assert "sw_thermal_slowdown" in split_cards_rec["gpu_clock_state"]["throttling_reasons_observed"]
    assert any("[device 2]" in w for w in split_cards_rec["warnings"])


def test_lightspeed_multidevice_cuda_sync(monkeypatch):
    """Synchronize the benchmarked CUDA device and all active/observed devices without touching unused GPUs."""
    synced_calls: list[Any] = []
    active_devs = [0, 1]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "_primary_context_devices", lambda: list(active_devs), raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: synced_calls.append(device))

    clk = {"t": 0.0, "i": 0}

    def _ref():
        clk["i"] += 1
        clk["t"] += 10.0 + (0.04 if clk["i"] % 2 else -0.04)
        return None

    def _cand():
        clk["i"] += 1
        clk["t"] += 6.0 + (0.03 if clk["i"] % 2 else -0.03)
        return None

    # 1. Non-current GPU 1 has an active primary context -> both GPU 0 and GPU 1 synced; unused GPUs 2, 3 untouched!
    synced_calls.clear()
    timing.interleaved_paired_benchmark(
        _ref,
        _cand,
        n_pairs=5,
        warmup=1,
        sync_cuda=True,
        isolate_device_state=False,
        timer=lambda: clk["t"],
    )
    assert set(synced_calls) == {0, 1}

    # 2. Benchmarking solely on GPU 1 with default device_index=0 MUST NOT touch GPU 0 (no stray CUDA context!),
    #    AND when read-only primary-context query is available, output payloads are NOT scanned inside the timed window!
    scan_calls = [0]
    orig_extract = timing._extract_cuda_device_indices
    monkeypatch.setattr(timing, "_extract_cuda_device_indices", lambda out: (scan_calls.__setitem__(0, scan_calls[0] + 1), orig_extract(out))[1])
    active_devs[:] = [1]
    synced_calls.clear()
    timing.interleaved_paired_benchmark(
        _ref,
        _cand,
        n_pairs=5,
        warmup=0,
        device_index=0,
        sync_cuda=True,
        isolate_device_state=False,
        timer=lambda: clk["t"],
    )
    assert set(synced_calls) == {1}
    assert scan_calls[0] == 0

    # 2b. When primary-context list is empty ([]), fall back to explicit device_index=2.
    active_devs[:] = []
    synced_calls.clear()
    timing.interleaved_paired_benchmark(
        _ref,
        _cand,
        n_pairs=5,
        warmup=0,
        device_index=2,
        sync_cuda=True,
        isolate_device_state=False,
        timer=lambda: clk["t"],
    )
    assert set(synced_calls) == {2}

    # 3. Fallback path (no _primary_context_devices / _cuda_hasPrimaryContext): syncs current device,
    #    explicit device_index, and output tensor's device!
    monkeypatch.setattr(timing, "_cuda_active_device_indices", lambda _t: None)
    monkeypatch.setattr(timing, "_extract_cuda_device_indices", lambda out: {3} if out == "on_gpu_3" else set())
    synced_calls.clear()
    timing.interleaved_paired_benchmark(
        lambda: (_ref(), "on_gpu_3")[1],
        _cand,
        n_pairs=5,
        warmup=0,
        device_index=2,
        sync_cuda=True,
        isolate_device_state=False,
        timer=lambda: clk["t"],
    )
    assert set(synced_calls) == {0, 2, 3}

    # 4. CUDA synchronization RuntimeError MUST propagate instead of silently recording bogus timings!
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: (_ for _ in ()).throw(RuntimeError("CUDA sync failed")))
    with pytest.raises(RuntimeError, match="CUDA sync failed"):
        timing.interleaved_paired_benchmark(
            _ref,
            _cand,
            n_pairs=5,
            warmup=0,
            sync_cuda=True,
            isolate_device_state=False,
            timer=lambda: clk["t"],
        )


def test_lightspeed_lazy_cuda_init_rng_fail_closed_and_warmup_handling(monkeypatch):
    """Per-active-device CUDA RNG isolation: never touches unrelated GPUs; lazy init fails closed on measured pairs."""
    cuda_init_state: dict[str, Any] = {
        "initialized": False,
        "active": [],
        "rng": {0: torch.tensor([1, 2, 3], dtype=torch.uint8), 1: torch.tensor([10, 20, 30], dtype=torch.uint8)},
        "touched_rng_devices": [],
    }

    def _fake_get_rng(device=0):
        d = int(device)
        cuda_init_state["touched_rng_devices"].append(d)
        return cuda_init_state["rng"][d].clone()

    def _fake_set_rng(state, device=0):
        d = int(device)
        cuda_init_state["touched_rng_devices"].append(d)
        cuda_init_state["rng"][d] = state.clone()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: cuda_init_state["initialized"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "_primary_context_devices", lambda: list(cuda_init_state["active"]), raising=False)
    monkeypatch.setattr(torch.cuda, "get_rng_state", _fake_get_rng)
    monkeypatch.setattr(torch.cuda, "set_rng_state", _fake_set_rng)
    # Fail loudly if get_rng_state_all / set_rng_state_all are ever called (would initialize unrelated GPUs!).
    monkeypatch.setattr(
        torch.cuda,
        "get_rng_state_all",
        lambda: (_ for _ in ()).throw(AssertionError("get_rng_state_all must not be called")),
    )
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        lambda _states: (_ for _ in ()).throw(AssertionError("set_rng_state_all must not be called")),
    )

    clk = {"t": 0.0, "i": 0}

    def _lazy_cuda_ref():
        clk["i"] += 1
        clk["t"] += 10.0 + (0.04 if clk["i"] % 2 else -0.04)
        cuda_init_state["initialized"] = True
        if 0 not in cuda_init_state["active"]:
            cuda_init_state["active"].append(0)
        cuda_init_state["rng"][0] = cuda_init_state["rng"][0] + 1
        return None

    def _lazy_cuda_cand():
        clk["i"] += 1
        clk["t"] += 6.0 + (0.03 if clk["i"] % 2 else -0.03)
        cuda_init_state["initialized"] = True
        if 0 not in cuda_init_state["active"]:
            cuda_init_state["active"].append(0)
        cuda_init_state["rng"][0] = cuda_init_state["rng"][0] + 1
        return None

    # 1. warmup=0 with include_cuda_rng=None: pair 0 arm A lazily initializes CUDA -> fails closed!
    cuda_init_state["initialized"] = False
    cuda_init_state["active"] = []
    cuda_init_state["touched_rng_devices"].clear()
    bench_w0 = timing.interleaved_paired_benchmark(
        _lazy_cuda_ref,
        _lazy_cuda_cand,
        n_pairs=5,
        warmup=0,
        sync_cuda=False,
        isolate_device_state=True,
        include_cuda_rng=None,
        timer=lambda: clk["t"],
    )
    assert bench_w0["device_state"]["device_state_restored"] is False
    assert "cuda_rng_state" in bench_w0["device_state"]["rng_mutated_fields"]
    assert any("lazily initialized" in e for e in bench_w0["device_state"]["restore_errors"])
    assert set(cuda_init_state["touched_rng_devices"]) == {0}  # GPUs 1, 2, 3 never touched!

    # 2. warmup=1 with include_cuda_rng=None: warmup initializes CUDA before pair 0, all measured pairs restore cleanly!
    cuda_init_state["initialized"] = False
    cuda_init_state["active"] = []
    cuda_init_state["rng"][0] = torch.tensor([1, 2, 3], dtype=torch.uint8)
    bench_w1 = timing.interleaved_paired_benchmark(
        _lazy_cuda_ref,
        _lazy_cuda_cand,
        n_pairs=5,
        warmup=1,
        sync_cuda=False,
        isolate_device_state=True,
        include_cuda_rng=None,
        timer=lambda: clk["t"],
    )
    assert bench_w1["device_state"]["device_state_restored"] is True
    assert bench_w1["device_state"]["restore_errors"] == []
    assert "cuda_rng_state" in bench_w1["device_state"]["rng_mutated_fields"]  # measured pairs DID draw RNG!

    # 2b. Clean deterministic CUDA op (initializes CUDA in warmup, does NOT consume RNG!) with reject_rng_mutation=True
    #     MUST have rng_mutated_fields == [] and accepted=True (no false RNG warning/rejection from warmup init!).
    ref_t = torch.randn((4, 8), dtype=torch.float32)

    def _det_cuda_ref():
        clk["i"] += 1
        clk["t"] += 10.0 + (0.04 if clk["i"] % 2 else -0.04)
        cuda_init_state["initialized"] = True
        if 1 not in cuda_init_state["active"]:
            cuda_init_state["active"].append(1)
        return ref_t

    def _det_cuda_cand():
        clk["i"] += 1
        clk["t"] += 6.0 + (0.03 if clk["i"] % 2 else -0.03)
        cuda_init_state["initialized"] = True
        if 1 not in cuda_init_state["active"]:
            cuda_init_state["active"].append(1)
        return ref_t

    cuda_init_state["initialized"] = False
    cuda_init_state["active"] = []
    cuda_init_state["touched_rng_devices"].clear()
    det_rec = backend_trial.run_lightspeed_comparison(
        _det_cuda_ref,
        _det_cuda_cand,
        n_pairs=5,
        warmup=1,
        device_index=1,
        sync_cuda=False,
        timer=lambda: clk["t"],
        reject_rng_mutation=True,
        clock_query_runner=_fake_smi_runner(_smi_row(app_gfx="1410", def_app_gfx="1590") + "\n"),
    )
    assert det_rec["device_state"]["device_state_restored"] is True
    assert det_rec["device_state"]["rng_mutated_fields"] == []
    assert det_rec["accepted"] is True
    assert set(cuda_init_state["touched_rng_devices"]) == {1}  # ONLY active GPU 1 touched, NOT GPUs 0, 2, 3!

    # 3. include_cuda_rng=True with warmup=0 captures active/benchmarked device upfront and restores cleanly!
    cuda_init_state["initialized"] = False
    cuda_init_state["active"] = []
    cuda_init_state["touched_rng_devices"].clear()
    cuda_init_state["rng"][0] = torch.tensor([7, 8, 9], dtype=torch.uint8)
    bench_explicit = timing.interleaved_paired_benchmark(
        _lazy_cuda_ref,
        _lazy_cuda_cand,
        n_pairs=5,
        warmup=0,
        device_index=0,
        sync_cuda=False,
        isolate_device_state=True,
        include_cuda_rng=True,
        timer=lambda: clk["t"],
    )
    assert bench_explicit["device_state"]["device_state_restored"] is True
    assert torch.equal(cuda_init_state["rng"][0], torch.tensor([7, 8, 9], dtype=torch.uint8))
    assert set(cuda_init_state["touched_rng_devices"]) == {0}

    # 4. include_cuda_rng=False explicitly disables CUDA RNG failure even when CUDA lazily initializes inside block.
    cuda_init_state["initialized"] = False
    cuda_init_state["active"] = []
    with timing.DeviceStateIsolation(sync_cuda=False, include_cuda_rng=False) as iso_off:
        cuda_init_state["initialized"] = True
        cuda_init_state["active"] = [1]
    assert iso_off.report["device_state_restored"] is True
    assert iso_off.report["restore_errors"] == []

    # 5. Adding a second active GPU inside a measured isolated block fails closed!
    cuda_init_state["initialized"] = True
    cuda_init_state["active"] = [0]
    with timing.DeviceStateIsolation(sync_cuda=False, include_cuda_rng=None) as iso_new_gpu:
        cuda_init_state["active"] = [0, 1]
    assert iso_new_gpu.report["device_state_restored"] is False
    assert iso_new_gpu.report["cuda_lazily_initialized"] is True
    assert any("device(s) [1]" in e for e in iso_new_gpu.report["restore_errors"])

    # 6. include_cuda_rng=True with device_index=1 when GPU 0 is ALREADY active captures BOTH {0, 1} upfront!
    cuda_init_state["initialized"] = True
    cuda_init_state["active"] = [0]
    cuda_init_state["touched_rng_devices"].clear()
    cuda_init_state["rng"][1] = torch.tensor([11, 22, 33], dtype=torch.uint8)
    with timing.DeviceStateIsolation(sync_cuda=False, include_cuda_rng=True, device_index=1) as iso_dev1:
        cuda_init_state["active"] = [0, 1]
        cuda_init_state["rng"][1] = cuda_init_state["rng"][1] + 5
    assert iso_dev1.report["device_state_restored"] is True
    assert iso_dev1.report["restore_errors"] == []
    assert torch.equal(cuda_init_state["rng"][1], torch.tensor([11, 22, 33], dtype=torch.uint8))
    assert set(cuda_init_state["touched_rng_devices"]) == {0, 1}


def test_dace_vlm_text_decoder_discovery_vision_exclusion_and_text_config_hybrid():
    """Issue #1516 (Defect 4): DACE prefers edit.weights.text_decoder_layers (e.g. model.language_model.layers),
    excludes vision/audio/encoder/projector modules in named_modules() fallback, and reads hybrid
    layer_types from nested config.text_config even without get_text_config()."""
    from ablator.evaluate.dace_diagnostics import (
        _find_decoder_layer_modules,
        _hybrid_layer_indices_from_config,
    )

    class _VisionBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))

    class _VLMWithLanguageModel(nn.Module):
        def __init__(self, *, layer_types: list[str] | None = None) -> None:
            super().__init__()
            text_cfg = SimpleNamespace(hidden_act="silu")
            if layer_types is not None:
                text_cfg.layer_types = layer_types
            self.config = SimpleNamespace(model_type="vlm_test", text_config=text_cfg)
            self.model = nn.Module()
            # Put vision blocks BEFORE language_model so naive named_modules() would let vision hijack layers.
            self.model.visual = nn.Module()
            self.model.visual.blocks = nn.ModuleList([_VisionBlock() for _ in range(4)])
            self.model.vision_tower = nn.Module()
            self.model.vision_tower.encoder = nn.Module()
            self.model.vision_tower.encoder.layers = nn.ModuleList([_VisionBlock() for _ in range(4)])
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([DummySwiGLULayer(12, 16) for _ in range(3)])

    # 1. Pure Dense SwiGLU VLM: finds model.language_model.layers.{0,1,2}, ignores vision blocks!
    vlm = _VLMWithLanguageModel()
    found = _find_decoder_layer_modules(vlm)
    assert list(found.keys()) == [0, 1, 2]
    assert all(name.startswith("model.language_model.layers.") for name, _ in found.values())
    val = validate_swiglu_architecture(vlm)
    assert val["supported"] is True
    assert val["num_layers"] == 3
    specs, _ = discover_swiglu_layers(vlm, layer_fraction=1.0)
    assert [s.down_proj_name for s in specs] == [
        "model.language_model.layers.0.mlp.down_proj",
        "model.language_model.layers.1.mlp.down_proj",
        "model.language_model.layers.2.mlp.down_proj",
    ]

    # 2. Nested config.text_config.layer_types hybrid detection without get_text_config()
    hybrid_vlm = _VLMWithLanguageModel(layer_types=["linear_attention", "full_attention", "linear_attention"])
    assert _hybrid_layer_indices_from_config(hybrid_vlm.config) == {0, 2}
    h_val = validate_swiglu_architecture(hybrid_vlm)
    assert h_val["supported"] is False
    assert h_val["hybrid_linear_attention_layers"] == [0, 2]
    with pytest.raises(UnsupportedDACEArchitectureError, match="hybrid"):
        discover_swiglu_layers(hybrid_vlm)

    # 3. named_modules() fallback excludes vision/audio/encoder/projector subtrees
    class _CustomWrapperVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_act="silu"))
            self.vision_encoder = nn.Module()
            self.vision_encoder.layers = nn.ModuleList([_VisionBlock() for _ in range(3)])
            self.audio_tower = nn.Module()
            self.audio_tower.layers = nn.ModuleList([_VisionBlock() for _ in range(2)])
            self.mm_projector = nn.Module()
            self.mm_projector.layers = nn.ModuleList([_VisionBlock() for _ in range(2)])
            self.custom_decoder = nn.Module()
            self.custom_decoder.layers = nn.ModuleList([DummySwiGLULayer(12, 16) for _ in range(2)])

    custom_vlm = _CustomWrapperVLM()
    fallback_found = _find_decoder_layer_modules(custom_vlm)
    assert list(fallback_found.keys()) == [0, 1]
    assert all(name.startswith("custom_decoder.layers.") for name, _ in fallback_found.values())
    assert validate_swiglu_architecture(custom_vlm)["supported"] is True
