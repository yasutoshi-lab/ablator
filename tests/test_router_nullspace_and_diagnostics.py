"""Deterministic CPU unit tests for Softmax router 50% nullspace preprocessing, Sigmoid guard,
early-1/3 layer weighting, gate mass moved vs null, and affected-token KL diagnostics (issue #1165)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ablator import heal
from ablator.edit import router as router_mod
from ablator.extract import routing as routing_mod


class _TinyMoELayer(nn.Module):
    def __init__(self, hidden: int, n_experts: int, *, bias: bool = False, sigmoid_bias: bool = False):
        super().__init__()
        self.gate = nn.Linear(hidden, n_experts, bias=bias)
        if sigmoid_bias:
            self.gate.e_score_correction_bias = nn.Parameter(torch.zeros(n_experts))
        self.experts = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(n_experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.gate(x)
        probs = torch.softmax(logits, dim=-1)
        out = torch.zeros_like(x)
        for i, exp in enumerate(self.experts):
            out = out + probs[..., i : i + 1] * exp(x)
        return x + 0.1 * out


class _TinyMoELM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, n_layers: int = 6, n_experts: int = 4,
                 *, scoring_func: str | None = "softmax", sigmoid_bias: bool = False):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=hidden,
            num_local_experts=n_experts,
            scoring_func=scoring_func,
        )
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([
            _TinyMoELayer(hidden, n_experts, sigmoid_bias=sigmoid_bias) for _ in range(n_layers)
        ])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


class _TinyTokenizer:
    eos_token_id = 2
    pad_token_id = 0
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [(ord(c) % 28) + 3 for c in text][:12] or [3]

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors=None):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": ids}


def test_classify_router_kind_detects_softmax_and_sigmoid():
    m_soft = _TinyMoELM(scoring_func="softmax")
    kind, _ = router_mod.classify_router_kind(m_soft)
    assert kind == "softmax"

    m_sig_cfg = _TinyMoELM(scoring_func="sigmoid")
    kind_cfg, _ = router_mod.classify_router_kind(m_sig_cfg)
    assert kind_cfg == "sigmoid"

    m_sig_mod = _TinyMoELM(scoring_func=None, sigmoid_bias=True)
    kind_mod, _ = router_mod.classify_router_kind(m_sig_mod)
    assert kind_mod == "sigmoid"


def test_softmax_nullspace_projection_preserves_softmax_and_eq9_centering():
    torch.manual_seed(0)
    w = torch.randn(8, 16) + torch.randn(1, 16) * 2.0  # strong common-mode nullspace energy
    b = torch.randn(8)
    x = torch.randn(5, 16)
    mu = torch.randn(16)

    energy = router_mod.softmax_nullspace_energy(w)
    assert energy["nullspace_energy_fraction"] > 0.5
    assert energy["nullspace_energy_fraction"] + energy["orthogonal_energy_fraction"] == pytest.approx(1.0, abs=1e-5)

    # Pure W_r^perp projection preserves exact Softmax probabilities
    proj = router_mod.project_softmax_router_nullspace(w, router_kind="softmax")
    w_perp = proj["weight"]
    assert torch.allclose(w_perp.mean(dim=0), torch.zeros(16), atol=1e-6)
    p_orig = torch.softmax(x @ w.T, dim=-1)
    p_proj = torch.softmax(x @ w_perp.T, dim=-1)
    torch.testing.assert_close(p_orig, p_proj, rtol=1e-5, atol=1e-5)

    # Eq. 9 corpus centering: W_r^perp(x - mu) + b_0 == W_r x + b under Softmax
    proj_c = router_mod.project_softmax_router_nullspace(
        w, router_kind="softmax", bias=b, corpus_mean=mu, mean_source="corpus_balanced",
    )
    p_orig_b = torch.softmax(x @ w.T + b, dim=-1)
    p_eq9 = torch.softmax((x - mu) @ proj_c["weight"].T + proj_c["bias"], dim=-1)
    torch.testing.assert_close(p_orig_b, p_eq9, rtol=1e-5, atol=1e-5)

    # bias=False checkpoint constraint is explicitly recorded
    proj_bf = router_mod.project_softmax_router_nullspace(
        w, router_kind="softmax", bias=None, corpus_mean=mu,
        mean_source="corpus_balanced", preserve_bias_free=True,
    )
    assert proj_bf["weight_only_preserves_function"] is False
    assert "bias=False" in proj_bf["bias_free_constraint"]


def test_softmax_nullspace_projection_refuses_sigmoid_and_per_document_mean():
    w = torch.randn(8, 16)
    mu = torch.randn(16)

    with pytest.raises(ValueError, match="Sigmoid"):
        router_mod.project_softmax_router_nullspace(w, router_kind="sigmoid")

    with pytest.raises(ValueError, match="per-document"):
        router_mod.project_softmax_router_nullspace(
            w, router_kind="softmax", corpus_mean=mu, mean_source="per_document",
        )


def test_router_layer_weights_early_third_and_protect_late_third():
    names = [f"layers.{i}.gate" for i in range(6)]
    w_early = router_mod.router_layer_weights(names, schedule="early_third", early_weight=2.5, mid_weight=1.0, late_weight=0.25)
    assert w_early["layers.0.gate"] == 2.5 and w_early["layers.1.gate"] == 2.5
    assert w_early["layers.2.gate"] == 1.0 and w_early["layers.3.gate"] == 1.0
    assert w_early["layers.4.gate"] == 0.25 and w_early["layers.5.gate"] == 0.25

    w_prot = router_mod.router_layer_weights(names, schedule="early_third", protect_late_third=True)
    assert w_prot["layers.4.gate"] == 0.0 and w_prot["layers.5.gate"] == 0.0
    assert w_prot["layers.0.gate"] == 2.0


def test_train_router_kd_nullspace_zero_sum_and_late_protection():
    torch.manual_seed(7)
    model = _TinyMoELM(n_layers=6, n_experts=4, scoring_func="softmax")
    # Inject strong common-mode nullspace into layer 0 router
    with torch.no_grad():
        model.layers[0].gate.weight.add_(torch.ones(4, 16) * 1.5)
    late_before = model.layers[5].gate.weight.detach().clone()

    tok = _TinyTokenizer()
    pairs = [{"prompt": "hello world", "target": "good answer"}, {"prompt": "test math", "target": "result 42"}]
    terminator, _ = heal.response_terminator(tok, model)
    tokenized = [heal.training_sequences(tok, [p], terminator) for p in pairs]
    teacher_cache = heal.cache_teacher_topk_logits(model, tokenized, top_k=8)

    rec = heal.train_router_kd(
        model, tok, pairs, teacher_cache,
        steps=4, lr=1e-2, seed=0,
        nullspace_preprocess=True,
        zero_sum_constraint=True,
        layer_weight_schedule="early_third",
        protect_late_third=True,
    )
    assert rec["trained"] is True
    assert rec["router_kind"] == "softmax"
    assert rec["nullspace_preprocessing"]["zero_sum_constraint"] is True
    assert rec["layer_weighting"]["protect_late_third"] is True
    # Late-third router was protected (frozen)
    torch.testing.assert_close(model.layers[5].gate.weight.detach(), late_before)
    # Early router remains strictly zero-sum across experts after optimization
    assert torch.allclose(model.layers[0].gate.weight.detach().mean(dim=0), torch.zeros(16), atol=1e-5)

    # Sigmoid model must refuse nullspace_preprocess
    sig_model = _TinyMoELM(n_layers=3, n_experts=4, scoring_func="sigmoid")
    sig_cache = heal.cache_teacher_topk_logits(sig_model, tokenized, top_k=8)
    with pytest.raises(ValueError, match="Sigmoid"):
        heal.train_router_kd(sig_model, tok, pairs, sig_cache, steps=2, nullspace_preprocess=True)


def test_gate_mass_moved_vs_null_and_affected_token_kl_diagnostics():
    torch.manual_seed(0)
    lb = torch.randn(32, 8)
    # Identical -> 0 TV
    p0 = torch.softmax(lb, dim=-1)
    same = routing_mod.gate_mass_moved(p0, p0, top_k=2)
    assert same["mean_tv"] == pytest.approx(0.0, abs=1e-7)
    assert same["topk_flip_rate"] == 0.0

    # Structured shift concentrated on expert 0 vs size-matched random noise
    delta = torch.zeros_like(lb)
    delta[:, 0] = 3.0
    vs_null = routing_mod.gate_mass_moved_vs_null(lb, lb + delta, normalization="softmax", top_k=2, n_null_draws=8, seed=42)
    assert vs_null["observed_mean_tv"] > 0.0
    assert vs_null["null_mean_tv"] > 0.0
    assert "excess_tv" in vs_null and "tv_ratio_vs_null" in vs_null
    assert "null_topk_flip_rate" in vs_null

    # Affected-token KL: 1 of 20 tokens has a large routing-induced logit spike; 19 tokens are unchanged
    vocab_before = torch.zeros(20, 16)
    vocab_after = vocab_before.clone()
    vocab_after[0, 0] = 4.0  # localized spike on token 0
    gate_tv = torch.zeros(20)
    gate_tv[0] = 0.25

    kl_stats = routing_mod.affected_token_kl_stats(vocab_before, vocab_after, gate_tv=gate_tv, tv_threshold=1e-2)
    assert kl_stats["affected_tokens"]["n"] == 1
    assert kl_stats["unaffected_tokens"]["n"] == 19
    assert kl_stats["unaffected_tokens"]["mean"] == pytest.approx(0.0, abs=1e-7)
    assert kl_stats["affected_to_all_mean_ratio"] == pytest.approx(20.0, rel=1e-4)
    assert kl_stats["affected_tokens"]["max"] > kl_stats["all_tokens"]["mean"] * 10.0
